#include "ppocr_engine.h"

#include "liteocr.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>

#ifdef _WIN32
#include <windows.h>
#else
#include <limits.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace deept::ocr {
namespace {

constexpr const char *kBackendName = "ppocr";

std::mutex g_init_mutex;
std::string g_default_model_dir;

std::string WideToUtf8(const std::wstring &wide) {
  if (wide.empty()) {
    return {};
  }

#ifdef _WIN32
  const int length = WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), -1, nullptr,
                                         0, nullptr, nullptr);
  if (length <= 0) {
    return {};
  }

  std::string utf8(static_cast<size_t>(length), '\0');
  if (!WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), -1, utf8.data(), length,
                           nullptr, nullptr)) {
    return {};
  }
  if (!utf8.empty() && utf8.back() == '\0') {
    utf8.pop_back();
  }
  return utf8;
#else
  (void)wide;
  return {};
#endif
}

std::string GetPluginModulePath() {
#ifdef _WIN32
  wchar_t path[MAX_PATH];
  HMODULE module = nullptr;
  // Get the module handle that contains this function.
  if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                          reinterpret_cast<LPCWSTR>(GetPluginModulePath),
                          &module)) {
    return {};
  }

  const DWORD len =
      GetModuleFileNameW(module, path, static_cast<DWORD>(MAX_PATH));
  if (len == 0 || len >= MAX_PATH) {
    return {};
  }
  return WideToUtf8(std::wstring(path, len));
#else
  char path[PATH_MAX];
  const ssize_t len = readlink("/proc/self/exe", path, sizeof(path) - 1);
  if (len <= 0) {
    return {};
  }
  path[len] = '\0';
  return std::string(path);
#endif
}

std::string GetExecutableDir() {
#ifdef _WIN32
  wchar_t path[MAX_PATH];
  const DWORD len =
      GetModuleFileNameW(nullptr, path, static_cast<DWORD>(MAX_PATH));
  if (len == 0 || len >= MAX_PATH) {
    return {};
  }
  return WideToUtf8(fs::path(std::wstring(path, len)).parent_path().wstring());
#else
  char path[PATH_MAX];
  const ssize_t len = readlink("/proc/self/exe", path, sizeof(path) - 1);
  if (len <= 0) {
    return {};
  }
  path[len] = '\0';
  return fs::path(path).parent_path().string();
#endif
}

std::string NormalizeModelDir(std::string dir) {
  if (dir.empty()) {
    return dir;
  }

  std::error_code ec;
  fs::path p = fs::absolute(fs::path(dir), ec);
  if (ec) {
    return dir;
  }
  return p.lexically_normal().string();
}

std::string FindDefaultModelDir() {
  std::error_code ec;

  // 1) Environment override.
  if (const char *env = std::getenv("DEEPT_PPOCR_MODEL_DIR")) {
    if (*env) {
      fs::path p(env);
      if (fs::exists(p, ec) && fs::is_directory(p, ec)) {
        return NormalizeModelDir(env);
      }
    }
  }

  // 2) Models next to the plugin DLL: <plugin_dir>/models
  const std::string plugin_path = GetPluginModulePath();
  if (!plugin_path.empty()) {
    fs::path p = fs::path(plugin_path).parent_path() / "models";
    if (fs::exists(p, ec) && fs::is_directory(p, ec)) {
      return NormalizeModelDir(p.string());
    }
  }

  // 3) Models next to the executable: <exe_dir>/models/ppocr
  const std::string exe_dir = GetExecutableDir();
  if (!exe_dir.empty()) {
    fs::path p = fs::path(exe_dir) / "models" / "ppocr";
    if (fs::exists(p, ec) && fs::is_directory(p, ec)) {
      return NormalizeModelDir(p.string());
    }

    // 4) Models directly next to executable: <exe_dir>/models
    p = fs::path(exe_dir) / "models";
    if (fs::exists(p, ec) && fs::is_directory(p, ec)) {
      return NormalizeModelDir(p.string());
    }
  }

  // 5) Working directory /models/ppocr
  fs::path p = fs::current_path(ec) / "models" / "ppocr";
  if (!ec && fs::exists(p, ec) && fs::is_directory(p, ec)) {
    return NormalizeModelDir(p.string());
  }

  return {};
}

std::string GetDefaultModelDir() {
  std::lock_guard<std::mutex> lock(g_init_mutex);
  if (g_default_model_dir.empty()) {
    g_default_model_dir = FindDefaultModelDir();
  }
  return g_default_model_dir;
}

bool HasRequiredModelFiles(const std::string &dir) {
  if (dir.empty()) {
    return false;
  }

  std::error_code ec;
  const fs::path base(dir);
  if (!fs::exists(base, ec) || ec || !fs::is_directory(base, ec)) {
    return false;
  }

  // LiteOCR can run with just det/rec/vocab. Direction models are optional.
  const char *required[] = {
      "PP-OCRv6_small_det.param", "PP-OCRv6_small_det.bin",
      "PP-OCRv6_small_rec.param", "PP-OCRv6_small_rec.bin",
      "PP-OCRv6_vocab.txt"};

  for (const char *name : required) {
    if (!fs::exists(base / name, ec) || ec) {
      return false;
    }
  }
  return true;
}

} // namespace

PpOcrEngine::PpOcrEngine(std::string model_dir)
    : model_dir_(std::move(model_dir)) {
  const char *vl_env = std::getenv("DEEPT_PADDLEOCR_VL_MODEL_DIR");
  if (model_dir_.empty() && vl_env && *vl_env) {
    model_dir_ = NormalizeModelDir(vl_env);
    paddleocr_vl_ = std::make_unique<PaddleOcrVlEngine>(model_dir_);
    return;
  }
  if (model_dir_.empty()) {
    model_dir_ = GetDefaultModelDir();
  }
  const fs::path vl_dir = model_dir_.empty() ? fs::path{} : fs::path(model_dir_);
  if (!vl_dir.empty() && fs::exists(vl_dir / "vision.ncnn.param")) {
    paddleocr_vl_ = std::make_unique<PaddleOcrVlEngine>(model_dir_);
  }
}

PpOcrEngine::~PpOcrEngine() {
  if (engine_) {
    liteocr_engine_destroy(engine_);
    engine_ = nullptr;
  }
}

const char *PpOcrEngine::BackendName() const {
  return paddleocr_vl_ ? paddleocr_vl_->BackendName() : kBackendName;
}

bool PpOcrEngine::EnsureInitialized() {
  if (initialized_) {
    return true;
  }

  if (paddleocr_vl_) {
    initialized_ = paddleocr_vl_->IsAvailable();
    if (!initialized_) init_error_ = "PaddleOCR-VL initialization failed";
    return initialized_;
  }

  if (engine_) {
    return initialized_;
  }

  if (model_dir_.empty()) {
    init_error_ = "PPOCR model directory is not configured";
    return false;
  }

  if (!HasRequiredModelFiles(model_dir_)) {
    init_error_ = "PPOCR model directory is missing required model files: " +
                  model_dir_;
    return false;
  }

  engine_ = liteocr_engine_create();
  if (!engine_) {
    init_error_ = "Failed to create LiteOCR engine";
    return false;
  }

  const fs::path base(model_dir_);
  liteocr_ocr_model_paths_t paths = {};
  const std::string det_param = (base / "PP-OCRv6_small_det.param").string();
  const std::string det_bin = (base / "PP-OCRv6_small_det.bin").string();
  const std::string rec_param = (base / "PP-OCRv6_small_rec.param").string();
  const std::string rec_bin = (base / "PP-OCRv6_small_rec.bin").string();
  const std::string vocab = (base / "PP-OCRv6_vocab.txt").string();
  const std::string ori_param =
      (base / "PP-LCNet_x1_0_textline_ori.param").string();
  const std::string ori_bin =
      (base / "PP-LCNet_x1_0_textline_ori.bin").string();

  paths.det_param = det_param.c_str();
  paths.det_bin = det_bin.c_str();
  paths.rec_param = rec_param.c_str();
  paths.rec_bin = rec_bin.c_str();
  paths.vocab = vocab.c_str();

  std::error_code ec;
  if (fs::exists(base / "PP-LCNet_x1_0_textline_ori.param", ec) && !ec) {
    paths.ori_param = ori_param.c_str();
    paths.ori_bin = ori_bin.c_str();
  }

  liteocr_infer_option_t opt = {};
  opt.num_threads = 4;
  opt.gpu_device_id = -1;
  opt.use_fp16 = 0;
  opt.use_int8 = 0;
  opt.textline_ori_model_type = LITEOCR_TEXTLINE_ORI_PADDLE;

  if (liteocr_engine_load_model(engine_, &paths, &opt) != 0) {
    init_error_ = "Failed to load LiteOCR models from " + model_dir_;
    liteocr_engine_destroy(engine_);
    engine_ = nullptr;
    return false;
  }

  initialized_ = true;
  return true;
}

bool PpOcrEngine::IsAvailable() const {
  return const_cast<PpOcrEngine *>(this)->EnsureInitialized();
}

OcrResult PpOcrEngine::Recognize(const OcrImageView &image) {
  OcrResult result;
  if (paddleocr_vl_) return paddleocr_vl_->Recognize(image);
  if (!EnsureInitialized()) {
    result.message = init_error_;
    return result;
  }

  if (!image.data || image.width <= 0 || image.height <= 0 || image.step <= 0) {
    result.message = "Invalid OCR image input";
    return result;
  }

  // OcrImageView.type carries channel count (1, 3 or 4). LiteOCR's
  // recognize_raw accepts the same channel counts and internally converts
  // GRAY/BGRA to BGR.
  const int channels = image.type;
  if (channels != 1 && channels != 3 && channels != 4) {
    result.message = "Unsupported image channel count for PPOCR";
    return result;
  }

  const int stride = static_cast<int>(image.step);
  if (image.step != stride) {
    result.message = "Image stride too large for PPOCR";
    return result;
  }

  liteocr_text_box_t *boxes = nullptr;
  int box_count = 0;
  liteocr_text_line_t *lines = nullptr;
  int line_count = 0;

  const int rc = liteocr_engine_recognize_raw(
      engine_, static_cast<const unsigned char *>(image.data), image.width,
      image.height, channels, stride, &boxes, &box_count, &lines,
      &line_count);

  if (rc != 0 || !lines || line_count <= 0) {
    result.message = "PPOCR recognition failed";
    if (boxes) {
      liteocr_free_text_boxes(boxes, box_count);
    }
    if (lines) {
      liteocr_free_text_lines(lines, line_count);
    }
    return result;
  }

  for (int i = 0; i < line_count; ++i) {
    if (lines[i].text) {
      result.lines.emplace_back(lines[i].text);
      if (!result.text.empty()) {
        result.text += '\n';
      }
      result.text += lines[i].text;
    }
  }

  liteocr_free_text_boxes(boxes, box_count);
  liteocr_free_text_lines(lines, line_count);

  result.success = !result.text.empty();
  if (!result.success) {
    result.message = "No text recognized";
  }
  return result;
}

} // namespace deept::ocr
