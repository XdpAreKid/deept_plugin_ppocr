#include "paddleocr_vl_engine.h"

#include <net.h>

#define STBI_FAILURE_USERMSG
#include <stb_image.h>

#if NCNN_VULKAN
#include <command.h>
#include <gpu.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr int kPatch = 14;
constexpr int kFactor = 28;
constexpr int kVisionWidth = 1152;
constexpr int kPositionGrid = 27;
constexpr int kDecoderLayers = 18;
constexpr int kVocab = 103424;
constexpr int kImageToken = 100295;
constexpr int kEos = 2;
constexpr float kMasked = -std::numeric_limits<float>::infinity();

using File = std::unique_ptr<std::FILE, decltype(&std::fclose)>;

File Open(const fs::path& path) {
#ifdef _WIN32
    File file(_wfopen(path.c_str(), L"rb"), std::fclose);
#else
    File file(std::fopen(path.c_str(), "rb"), std::fclose);
#endif
    if (!file) throw std::runtime_error("Cannot open " + path.u8string());
    return file;
}

std::uint32_t ReadUint(std::istream& input) {
    std::array<unsigned char, 4> bytes{};
    if (!input.read(reinterpret_cast<char*>(bytes.data()), bytes.size()))
        throw std::runtime_error("Incomplete tokenizer.bin");
    return bytes[0] | (std::uint32_t(bytes[1]) << 8) |
           (std::uint32_t(bytes[2]) << 16) | (std::uint32_t(bytes[3]) << 24);
}

struct Tokenizer {
    explicit Tokenizer(const fs::path& path) {
        std::ifstream input(path, std::ios::binary);
        if (!input) throw std::runtime_error("Cannot open " + path.u8string());
        const auto count = ReadUint(input);
        if (count < 3 || count > 128) throw std::runtime_error("Invalid OCR prompt");
        for (std::uint32_t i = 0; i < count; ++i) {
            const auto id = ReadUint(input);
            if (id >= kVocab) throw std::runtime_error("Invalid prompt token ID");
            prompt.push_back(static_cast<int>(id));
        }
        if (std::count(prompt.begin(), prompt.end(), kImageToken) != 1)
            throw std::runtime_error("Invalid OCR image placeholder");
        pieces.resize(kVocab);
        for (auto& piece : pieces) {
            const auto length = ReadUint(input);
            if (length > 65536) throw std::runtime_error("Invalid tokenizer piece length");
            piece.resize(length);
            if (!input.read(piece.data(), length)) throw std::runtime_error("Incomplete tokenizer piece");
        }
    }

    std::vector<int> prompt;
    std::vector<std::string> pieces;
};

void LoadNet(ncnn::Net& net, const fs::path& folder, const std::string& name, int threads,
             int gpu, bool fp32 = false) {
    net.opt.num_threads = threads;
    net.opt.use_vulkan_compute = gpu >= 0;
#if NCNN_VULKAN
    if (gpu >= 0) net.set_vulkan_device(gpu);
#endif
    if (fp32) {
        net.opt.use_fp16_packed = false;
        net.opt.use_fp16_storage = false;
        net.opt.use_fp16_arithmetic = false;
        net.opt.use_fp16_uniform = false;
    }
    auto params = Open(folder / (name + ".ncnn.param"));
    auto weights = Open(folder / (name + ".ncnn.bin"));
    if (net.load_param(params.get()) != 0 || net.load_model(weights.get()) != 0)
        throw std::runtime_error("Cannot load ncnn network " + name);
}

void Input(ncnn::Extractor& ex, const std::string& name, const ncnn::Mat& data) {
    if (ex.input(name.c_str(), data) != 0) throw std::runtime_error("Cannot set input " + name);
}

ncnn::Mat Extract(ncnn::Extractor& ex, const std::string& name, int type = 0) {
    ncnn::Mat data;
    if (ex.extract(name.c_str(), data, type) != 0 || data.empty())
        throw std::runtime_error("Cannot extract " + name);
    return data;
}

#if NCNN_VULKAN
class VulkanInstance {
public:
    explicit VulkanInstance(int gpu) : active_(gpu >= 0) {
        if (!active_) return;
        if (ncnn::create_gpu_instance() != 0)
            throw std::runtime_error("Cannot initialize Vulkan");
        if (gpu >= ncnn::get_gpu_count()) {
            ncnn::destroy_gpu_instance();
            throw std::runtime_error("Vulkan device index out of range");
        }
    }

    ~VulkanInstance() {
        if (active_) ncnn::destroy_gpu_instance();
    }

private:
    bool active_;
};

class VulkanPool {
public:
    explicit VulkanPool(const ncnn::VulkanDevice* device)
        : device_(device), blob_(device->acquire_blob_allocator()),
          staging_(device->acquire_staging_allocator()) {}

    ~VulkanPool() {
        device_->reclaim_staging_allocator(staging_);
        device_->reclaim_blob_allocator(blob_);
    }

    ncnn::Option Configure(ncnn::Extractor& ex, ncnn::Option opt) const {
        ex.set_blob_vkallocator(blob_);
        ex.set_workspace_vkallocator(blob_);
        ex.set_staging_vkallocator(staging_);
        opt.blob_vkallocator = blob_;
        opt.workspace_vkallocator = blob_;
        opt.staging_vkallocator = staging_;
        return opt;
    }

private:
    const ncnn::VulkanDevice* device_;
    ncnn::VkAllocator* blob_;
    ncnn::VkAllocator* staging_;
};

void Input(ncnn::Extractor& ex, const std::string& name, const ncnn::VkMat& data) {
    if (ex.input(name.c_str(), data) != 0) throw std::runtime_error("Cannot set Vulkan input " + name);
}

ncnn::VkMat Extract(ncnn::Extractor& ex, const std::string& name, ncnn::VkCompute& cmd) {
    ncnn::VkMat data;
    if (ex.extract(name.c_str(), data, cmd) != 0 || data.empty())
        throw std::runtime_error("Cannot extract Vulkan output " + name);
    return data;
}

ncnn::Mat Download(const ncnn::VkMat& data, ncnn::VkCompute& cmd, const ncnn::Option& opt) {
    ncnn::Mat output;
    cmd.record_download(data, output, opt);
    if (cmd.submit_and_wait() != 0 || output.empty() || output.elembits() != 32)
        throw std::runtime_error("Cannot download Vulkan output");
    if (output.elempack == 1) return output;
    ncnn::Mat unpacked;
    ncnn::convert_packing(output, unpacked, 1, opt);
    if (unpacked.empty()) throw std::runtime_error("Cannot unpack Vulkan output");
    return unpacked;
}
#endif

std::array<int, 2> ResizeForPatches(int width, int height) {
    constexpr int minPixels = 112896;
    constexpr int maxPixels = 1003520;
    double w = width;
    double h = height;
    const double shortest = std::min(w, h);
    if (std::max(w, h) > 200 * shortest)
        throw std::runtime_error("Image aspect ratio must be at most 200:1");
    if (shortest < kFactor) {
        w *= kFactor / shortest;
        h *= kFactor / shortest;
    }
    int rw = static_cast<int>(std::nearbyint(w / kFactor)) * kFactor;
    int rh = static_cast<int>(std::nearbyint(h / kFactor)) * kFactor;
    if (rw * rh > maxPixels) {
        const double scale = std::sqrt(maxPixels / (w * h));
        rw = std::max(1, static_cast<int>(w * scale / kFactor)) * kFactor;
        rh = std::max(1, static_cast<int>(h * scale / kFactor)) * kFactor;
        if (rw * rh > maxPixels) {
            if (rw > rh) rw = maxPixels / rh / kFactor * kFactor;
            else rh = maxPixels / rw / kFactor * kFactor;
        }
    } else if (rw * rh < minPixels) {
        const double scale = std::sqrt(minPixels / (w * h));
        rw = static_cast<int>(std::ceil(w * scale / kFactor)) * kFactor;
        rh = static_cast<int>(std::ceil(h * scale / kFactor)) * kFactor;
    }
    return {rw, rh};
}

ncnn::Mat ReadImage(const fs::path& path, const ncnn::Option& options) {
    auto file = Open(path);
    int w = 0, h = 0, channels = 0;
    if (!stbi_info_from_file(file.get(), &w, &h, &channels) ||
        w <= 0 || h <= 0 || std::int64_t(w) * h > 64 * 1024 * 1024)
        throw std::runtime_error("Unsupported image or image larger than 64 MP");
    const auto size = ResizeForPatches(w, h);
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load_from_file(file.get(), &w, &h, &channels, 3), stbi_image_free);
    if (!pixels) throw std::runtime_error("Cannot decode image " + path.u8string());
    ncnn::Mat image = ncnn::Mat::from_pixels(pixels.get(), ncnn::Mat::PIXEL_RGB, w, h);
    if (image.empty()) throw std::runtime_error("Cannot allocate input image");
    ncnn::Mat resized;
    ncnn::resize_bicubic(image, resized, size[0], size[1], options);
    if (resized.empty()) throw std::runtime_error("Cannot resize input image");
    return resized;
}

struct Mix {
    int left;
    int right;
    float fraction;
};

Mix InterpolateIndex(int output, int length) {
    const float coord = std::clamp((output + .5f) * kPositionGrid / length - .5f,
                                   0.f, float(kPositionGrid - 1));
    int left = static_cast<int>(coord);
    return {left, std::min(left + 1, kPositionGrid - 1), coord - left};
}

float MixValues(float a, float b, float t) { return (1 - t) * a + t * b; }

class Recognizer {
public:
    Recognizer(const fs::path& folder, int threads, int gpu)
        : tokenizer_(folder / "tokenizer.bin"),
          splitProjector_(fs::exists(folder / "projector.ncnn.param")) {
        const auto path = folder / "vision_positions.f32";
        std::ifstream file(path, std::ios::binary);
        visualPositions_.resize(kPositionGrid * kPositionGrid * kVisionWidth);
        if (!file.read(reinterpret_cast<char*>(visualPositions_.data()),
                       visualPositions_.size() * sizeof(float)))
            throw std::runtime_error("Cannot read " + path.u8string());
        LoadNet(vision_, folder, "vision", threads, gpu);
        if (splitProjector_) LoadNet(projector_, folder, "projector", threads, gpu, true);
        LoadNet(embed_, folder, "embed", threads, -1);
        LoadDecoder(folder, threads, gpu);
        LoadNet(head_, folder, "head", threads, gpu, fs::exists(folder / "head.fp32"));
    }

    std::string Run(const fs::path& path, int maxTokens, bool& truncated) const {
        const ncnn::Mat image = ReadImage(path, vision_.opt);
        return RunImage(image, maxTokens, truncated);
    }

    const ncnn::Option& ImageOptions() const { return vision_.opt; }

    std::string RunImage(const ncnn::Mat& image, int maxTokens, bool& truncated) const {
        const ncnn::Mat features = EncodeImage(image);
        const int columns = image.w / kFactor;
        const int rows = image.h / kFactor;
        const int imageCount = rows * columns;
        const auto placeholder = std::find(tokenizer_.prompt.begin(), tokenizer_.prompt.end(), kImageToken);
        const int start = static_cast<int>(placeholder - tokenizer_.prompt.begin());
        std::vector<int> tokens(tokenizer_.prompt.begin(), placeholder);
        tokens.insert(tokens.end(), imageCount, kImageToken);
        tokens.insert(tokens.end(), placeholder + 1, tokenizer_.prompt.end());
        ncnn::Mat embeddings = Embed(tokens);
        if (features.w != embeddings.w || features.h != imageCount)
            throw std::runtime_error("Unexpected vision projector shape");
        for (int i = 0; i < imageCount; ++i)
            std::copy_n(features.row(i), features.w, embeddings.row(start + i));

        using Position = std::array<int, 3>;
        std::vector<Position> positions;
        for (int i = 0; i < start; ++i) positions.push_back({i, i, i});
        for (int y = 0; y < rows; ++y)
            for (int x = 0; x < columns; ++x) positions.push_back({start, start + y, start + x});
        int position = start + std::max(rows, columns);
        while (positions.size() < tokens.size()) {
            positions.push_back({position, position, position});
            ++position;
        }

        const int count = static_cast<int>(tokens.size());
        ncnn::Mat mask(count, count);
        for (int i = 0; i < count; ++i) {
            std::fill_n(mask.row(i), i + 1, 0.f);
            std::fill(mask.row(i) + i + 1, mask.row(i) + count, kMasked);
        }
        Cache cache;
        int token = Decode(embeddings, positions, mask, cache);
        std::string text;
        for (int i = 0; i < maxTokens && token != kEos; ++i) {
            text += tokenizer_.pieces[token];
            if (i + 1 == maxTokens) {
                truncated = true;
                break;
            }
            mask.create(count + i + 1, 1);
            mask.fill(0.f);
            token = Decode(Embed({token}), {{position, position, position}}, mask, cache);
            ++position;
        }
        return text;
    }

private:
    struct DecoderSegment {
        int start;
        int end;
        std::unique_ptr<ncnn::Net> net;
    };

    struct Cache {
        std::array<ncnn::Mat, kDecoderLayers * 2> cpu;
#if NCNN_VULKAN
        std::unique_ptr<VulkanPool> pool;
        std::array<ncnn::VkMat, kDecoderLayers * 2> gpu;
        std::unique_ptr<ncnn::VkCompute> command;
#endif
    };

    void LoadDecoder(const fs::path& folder, int threads, int gpu) {
        const auto path = folder / "decoder_segments.txt";
        if (!fs::exists(path)) {
            auto net = std::make_unique<ncnn::Net>();
            LoadNet(*net, folder, "decoder", threads, gpu);
            decoder_.push_back({0, kDecoderLayers, std::move(net)});
            return;
        }
        std::ifstream manifest(path);
        if (!manifest) throw std::runtime_error("Cannot open " + path.u8string());
        int next = 0;
        int start, end, fp32;
        while (manifest >> start) {
            if (!(manifest >> end >> fp32) || start != next || end <= start ||
                end > kDecoderLayers || (fp32 != 0 && fp32 != 1))
                throw std::runtime_error("Invalid decoder segment");
            auto net = std::make_unique<ncnn::Net>();
            LoadNet(*net, folder, "decoder_" + std::to_string(start), threads, gpu, fp32 != 0);
            decoder_.push_back({start, end, std::move(net)});
            next = end;
        }
        if (!manifest.eof() || next != kDecoderLayers)
            throw std::runtime_error("Incomplete decoder segment manifest");
    }

    ncnn::Mat EncodeImage(const ncnn::Mat& image) const {
        const int height = image.h / kPatch;
        const int width = image.w / kPatch;
        const int count = height * width;
        ncnn::Mat patches(3 * kPatch * kPatch, count);
        ncnn::Mat positions(kVisionWidth, count);
        ncnn::Mat cos(36, count), sin(36, count);
        std::array<float, 18> frequencies{};
        for (int i = 0; i < 18; ++i) frequencies[i] = std::pow(10000.f, -float(i) / 18);
        // Consecutive tokens form one 2x2 projector cell. All per-patch
        // positions use the same order as the pixel rows.
        for (int i = 0; i < count; ++i) {
            const int y = (i / 4 / (width / 2)) * 2 + i % 4 / 2;
            const int x = (i / 4 % (width / 2)) * 2 + i % 2;
            float* pixel = patches.row(i);
            for (int c = 0; c < 3; ++c) {
                const ncnn::Mat plane = image.channel(c);
                for (int py = 0; py < kPatch; ++py) {
                    const float* row = plane.row(y * kPatch + py) + x * kPatch;
                    for (int px = 0; px < kPatch; ++px)
                        *pixel++ = std::clamp(row[px], 0.f, 255.f) * (2.f / 255) - 1.f;
                }
            }
            const Mix a = InterpolateIndex(x, width);
            const Mix b = InterpolateIndex(y, height);
            auto table = [&](int row, int col) {
                return visualPositions_.data() + (row * kPositionGrid + col) * kVisionWidth;
            };
            const float* tl = table(b.left, a.left);
            const float* tr = table(b.left, a.right);
            const float* bl = table(b.right, a.left);
            const float* br = table(b.right, a.right);
            for (int j = 0; j < kVisionWidth; ++j)
                positions.row(i)[j] = MixValues(MixValues(tl[j], tr[j], a.fraction),
                                                MixValues(bl[j], br[j], a.fraction), b.fraction);
            for (int j = 0; j < 36; ++j) {
                const float angle = (j < 18 ? y : x) * frequencies[j % 18];
                cos.row(i)[j] = std::cos(angle);
                sin.row(i)[j] = std::sin(angle);
            }
        }
#if NCNN_VULKAN
        std::unique_ptr<VulkanPool> pool;
        if (splitProjector_ && vision_.opt.use_vulkan_compute)
            pool = std::make_unique<VulkanPool>(vision_.vulkan_device());
#endif
        auto ex = vision_.create_extractor();
        Input(ex, "patches", patches);
        Input(ex, "positions", positions);
        Input(ex, "cos", cos);
        Input(ex, "sin", sin);
        if (!splitProjector_) return Extract(ex, "image_embeds");

        auto projector = projector_.create_extractor();
#if NCNN_VULKAN
        if (pool) {
            const auto encoderOpt = pool->Configure(ex, vision_.opt);
            const auto projectorOpt = pool->Configure(projector, projector_.opt);
            ncnn::VkCompute cmd(vision_.vulkan_device());
            const auto hidden = Extract(ex, "vision_hidden", cmd);
            ncnn::VkMat fp32;
            constexpr int kCastToFp32 = 1;
            vision_.vulkan_device()->convert_packing(hidden, fp32, hidden.elempack,
                                                      kCastToFp32, cmd, encoderOpt);
            if (fp32.empty()) throw std::runtime_error("Cannot cast the vision output to FP32");
            Input(projector, "vision_hidden", fp32);
            const auto features = Extract(projector, "image_embeds", cmd);
            return Download(features, cmd, projectorOpt);
        }
#endif
        Input(projector, "vision_hidden", Extract(ex, "vision_hidden"));
        return Extract(projector, "image_embeds");
    }

    ncnn::Mat Embed(const std::vector<int>& ids) const {
        ncnn::Mat tokens(static_cast<int>(ids.size()));
        std::copy(ids.begin(), ids.end(), static_cast<int*>(tokens.data));
        auto ex = embed_.create_extractor();
        Input(ex, "tokens", tokens);
        return Extract(ex, "embeds");
    }

    int Decode(const ncnn::Mat& embeds, const std::vector<std::array<int, 3>>& positions,
               const ncnn::Mat& mask, Cache& cache) const {
        ncnn::Mat cos(64, embeds.h), sin(64, embeds.h);
        for (int j = 0; j < 64; ++j) {
            const float frequency = std::pow(500000.f, -float(j) / 64);
            const int axis = j < 16 ? 0 : j < 40 ? 1 : 2;
            for (int i = 0; i < embeds.h; ++i) {
                const float angle = frequency * positions[i][axis];
                cos.row(i)[j] = std::cos(angle);
                sin.row(i)[j] = std::sin(angle);
            }
        }
        const ncnn::Mat logits = DecodeLogits(embeds, mask, cos, sin, cache);
        const float* begin = logits;
        if (logits.w != kVocab) throw std::runtime_error("Unexpected language head shape");
        return static_cast<int>(std::max_element(begin, begin + kVocab) - begin);
    }

    ncnn::Mat DecodeLogits(const ncnn::Mat& embeds, const ncnn::Mat& mask,
                           const ncnn::Mat& cos, const ncnn::Mat& sin, Cache& cache) const {
#if NCNN_VULKAN
        if (decoder_.front().net->opt.use_vulkan_compute) {
            const auto* device = decoder_.front().net->vulkan_device();
            if (!cache.pool) cache.pool = std::make_unique<VulkanPool>(device);
            if (!cache.command) cache.command = std::make_unique<ncnn::VkCompute>(device);
            auto& cmd = *cache.command;
            ncnn::VkMat hidden;
            ncnn::Option opt;
            for (const auto& segment : decoder_) {
                const auto previousOpt = opt;
                auto ex = segment.net->create_extractor();
                opt = cache.pool->Configure(ex, segment.net->opt);
                if (hidden.empty()) {
                    Input(ex, "embeds", embeds);
                } else {
                    const bool fp16 = opt.use_fp16_storage || (opt.use_fp16_packed && hidden.elempack > 1);
                    ncnn::VkMat converted;
                    constexpr int kCastToFp32 = 1, kCastToFp16 = 2;
                    device->convert_packing(hidden, converted, hidden.elempack,
                                            fp16 ? kCastToFp16 : kCastToFp32, cmd, previousOpt);
                    if (converted.empty()) throw std::runtime_error("Cannot cast decoder activations");
                    Input(ex, "embeds", converted);
                }
                Input(ex, "mask", mask);
                Input(ex, "cos", cos);
                Input(ex, "sin", sin);
                for (int i = segment.start; i < segment.end; ++i) {
                    if (cache.gpu[2 * i].empty()) continue;
                    Input(ex, "key" + std::to_string(i), cache.gpu[2 * i]);
                    Input(ex, "value" + std::to_string(i), cache.gpu[2 * i + 1]);
                }
                for (int i = segment.start; i < segment.end; ++i) {
                    cache.gpu[2 * i] = Extract(ex, "next_key" + std::to_string(i), cmd);
                    cache.gpu[2 * i + 1] = Extract(ex, "next_value" + std::to_string(i), cmd);
                }
                hidden = Extract(ex, "hidden", cmd);
            }
            if (hidden.h * hidden.elempack > 1 || !head_.opt.use_vulkan_compute) {
                const auto prefill = Download(hidden, cmd, opt);
                if (cmd.reset() != 0) throw std::runtime_error("Cannot reset Vulkan command");
                return HeadLogits(prefill);
            }
            auto head = head_.create_extractor();
            const auto headOpt = cache.pool->Configure(head, head_.opt);
            ncnn::VkMat lastHidden;
            constexpr int kCastToFp32 = 1, kCastToFp16 = 2;
            device->convert_packing(hidden, lastHidden, 1,
                                    headOpt.use_fp16_storage ? kCastToFp16 : kCastToFp32, cmd, opt);
            if (lastHidden.empty()) throw std::runtime_error("Cannot cast language head input");
            Input(head, "last_hidden", lastHidden);
            const auto logits = Extract(head, "logits", cmd);
            const auto output = Download(logits, cmd, headOpt);
            if (cmd.reset() != 0) throw std::runtime_error("Cannot reset Vulkan command");
            return output;
        }
#endif
        ncnn::Mat hidden = embeds;
        for (const auto& segment : decoder_) {
            auto ex = segment.net->create_extractor();
            Input(ex, "embeds", hidden);
            Input(ex, "mask", mask);
            Input(ex, "cos", cos);
            Input(ex, "sin", sin);
            for (int i = segment.start; i < segment.end; ++i) {
                if (cache.cpu[2 * i].empty()) continue;
                Input(ex, "key" + std::to_string(i), cache.cpu[2 * i]);
                Input(ex, "value" + std::to_string(i), cache.cpu[2 * i + 1]);
            }
            for (int i = segment.start; i < segment.end; ++i) {
                cache.cpu[2 * i] = Extract(ex, "next_key" + std::to_string(i), 1);
                cache.cpu[2 * i + 1] = Extract(ex, "next_value" + std::to_string(i), 1);
            }
            hidden = Extract(ex, "hidden");
        }
        return HeadLogits(hidden);
    }

    ncnn::Mat HeadLogits(const ncnn::Mat& hidden) const {
        auto head = head_.create_extractor();
        Input(head, "last_hidden", hidden.row_range(hidden.h - 1, 1));
        return Extract(head, "logits");
    }

    Tokenizer tokenizer_;
    std::vector<float> visualPositions_;
    bool splitProjector_;
    ncnn::Net vision_, projector_, embed_, head_;
    std::vector<DecoderSegment> decoder_;
};

void Usage(std::ostream& out) {
    out << "Usage: paddleocr_vl_ncnn MODEL_DIR IMAGE [--threads N] [--max-tokens N] [--vulkan DEVICE]\n";
}

int Run(int argc, const fs::path* args) {
    if (argc == 2 && args[1] == "--help") {
        Usage(std::cout);
        return 0;
    }
    if (argc < 3 || argc % 2 == 0) {
        Usage(std::cerr);
        return 2;
    }
    int threads = 4;
    int maxTokens = 512;
    int gpu = -1;
    for (int i = 3; i < argc; i += 2) {
        const std::string value = args[i + 1].string();
        std::size_t consumed = 0;
        const int n = std::stoi(value, &consumed);
        if (consumed != value.size()) throw std::runtime_error("Expected an integer");
        if (args[i] == "--threads" && n > 0) threads = n;
        else if (args[i] == "--max-tokens" && n > 0 && n <= 16384) maxTokens = n;
        else if (args[i] == "--vulkan" && n >= 0) gpu = n;
        else throw std::runtime_error("Invalid OCR option or token limit");
    }
    const auto start = std::chrono::steady_clock::now();
#if NCNN_VULKAN
    const VulkanInstance vulkan(gpu);
#else
    if (gpu >= 0) throw std::runtime_error("This build of ncnn does not include Vulkan");
#endif
    bool truncated = false;
    const auto text = Recognizer(args[1], threads, gpu).Run(args[2], maxTokens, truncated);
    std::cout << text << '\n';
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::cerr << elapsed.count() << "s" << (truncated ? " (token limit reached)" : "") << '\n';
    return 0;
}

} // namespace

namespace deept::ocr {

struct PaddleOcrVlEngine::Impl {
#if NCNN_VULKAN
    std::unique_ptr<VulkanInstance> vulkan;
#endif
    std::unique_ptr<Recognizer> recognizer;
};

PaddleOcrVlEngine::PaddleOcrVlEngine(std::string model_dir)
    : model_dir_(std::move(model_dir)), impl_(std::make_unique<Impl>()) {
    if (model_dir_.empty()) {
        if (const char* env = std::getenv("DEEPT_PADDLEOCR_VL_MODEL_DIR")) model_dir_ = env;
    }
    if (const char* env = std::getenv("DEEPT_PADDLEOCR_VL_THREADS")) threads_ = std::max(1, std::atoi(env));
    if (const char* env = std::getenv("DEEPT_PADDLEOCR_VL_VULKAN")) gpu_ = std::atoi(env);
    if (const char* env = std::getenv("DEEPT_PADDLEOCR_VL_MAX_TOKENS")) max_tokens_ = std::max(1, std::atoi(env));
}

PaddleOcrVlEngine::~PaddleOcrVlEngine() = default;
const char* PaddleOcrVlEngine::BackendName() const { return "paddleocr-vl-1.8"; }

bool PaddleOcrVlEngine::EnsureInitialized() {
    if (initialized_) return true;
    if (model_dir_.empty()) { init_error_ = "PaddleOCR-VL model directory is not configured"; return false; }
    const fs::path dir(model_dir_);
    const char* required[] = {"tokenizer.bin", "vision.ncnn.param", "vision.ncnn.bin", "embed.ncnn.param", "embed.ncnn.bin", "head.ncnn.param", "head.ncnn.bin", "vision_positions.f32"};
    for (const char* file : required) if (!fs::exists(dir / file)) { init_error_ = "PaddleOCR-VL model file is missing: " + (dir / file).string(); return false; }
    try {
#if NCNN_VULKAN
        if (gpu_ >= 0) impl_->vulkan = std::make_unique<VulkanInstance>(gpu_);
#else
        if (gpu_ >= 0) throw std::runtime_error("ncnn was built without Vulkan");
#endif
        impl_->recognizer = std::make_unique<Recognizer>(dir, threads_, gpu_);
        initialized_ = true;
        return true;
    } catch (const std::exception& e) { init_error_ = e.what(); return false; }
}

bool PaddleOcrVlEngine::IsAvailable() const { return const_cast<PaddleOcrVlEngine*>(this)->EnsureInitialized(); }

OcrResult PaddleOcrVlEngine::Recognize(const OcrImageView& image) {
    OcrResult result;
    if (!EnsureInitialized()) { result.message = init_error_; return result; }
    if (!image.data || image.width <= 0 || image.height <= 0 || image.step <= 0) { result.message = "Invalid OCR image input"; return result; }
    if (image.type != 1 && image.type != 3 && image.type != 4) { result.message = "Unsupported image channel count for PaddleOCR-VL"; return result; }
    try {
        const int channels = image.type;
        std::vector<unsigned char> rgb(static_cast<size_t>(image.width) * image.height * 3);
        for (int y = 0; y < image.height; ++y) {
            const auto* row = static_cast<const unsigned char*>(image.data) + static_cast<size_t>(y) * image.step;
            auto* dst = rgb.data() + static_cast<size_t>(y) * image.width * 3;
            for (int x = 0; x < image.width; ++x) {
                if (channels == 1) dst[3*x] = dst[3*x+1] = dst[3*x+2] = row[x];
                else { dst[3*x] = row[channels*x+2]; dst[3*x+1] = row[channels*x+1]; dst[3*x+2] = row[channels*x]; }
            }
        }
        ncnn::Mat source = ncnn::Mat::from_pixels(rgb.data(), ncnn::Mat::PIXEL_RGB, image.width, image.height);
        const auto size = ResizeForPatches(image.width, image.height);
        ncnn::Mat resized;
        ncnn::resize_bicubic(source, resized, size[0], size[1], impl_->recognizer->ImageOptions());
        bool truncated = false;
        result.text = impl_->recognizer->RunImage(resized, max_tokens_, truncated);
        result.success = !result.text.empty();
        if (truncated) result.message = "Token limit reached";
        if (result.success) result.lines.push_back(result.text);
        else if (result.message.empty()) result.message = "No text recognized";
    } catch (const std::exception& e) { result.message = e.what(); }
    return result;
}

} // namespace deept::ocr
