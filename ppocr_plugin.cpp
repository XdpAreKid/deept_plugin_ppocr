#include "ppocr_engine.h"
#include "include/ocr_types.h"
#include "include/plugin_api.h"

#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>

using namespace deept;

namespace {

struct PpOcrPluginInstance {
  std::unique_ptr<ocr::PpOcrEngine> engine;
};

std::mutex g_pluginMutex;
std::unique_ptr<PpOcrPluginInstance> g_pluginInstance;

PpOcrPluginInstance *GetOrCreateInstance() {
  std::lock_guard<std::mutex> lock(g_pluginMutex);
  if (g_pluginInstance && g_pluginInstance->engine->IsAvailable()) {
    return g_pluginInstance.get();
  }

  auto instance = std::make_unique<PpOcrPluginInstance>();
  instance->engine = std::make_unique<ocr::PpOcrEngine>(std::string{});

  if (!instance->engine->IsAvailable()) {
    ocr::OcrResult probe = instance->engine->Recognize({});
    fprintf(stderr, "[ppocr_plugin] PPOCR init failed: %s\n",
            probe.message.c_str());
    return nullptr;
  }

  fprintf(stderr, "[ppocr_plugin] PPOCR initialized successfully\n");
  g_pluginInstance = std::move(instance);
  return g_pluginInstance.get();
}

struct OcrApiContext {
  ocr::PpOcrEngine *engine;
};

int OcrIsAvailable(DeepTOcrPluginHandle instance) {
  auto *ctx = static_cast<OcrApiContext *>(instance);
  return ctx && ctx->engine && ctx->engine->IsAvailable() ? 1 : 0;
}

int OcrRecognize(DeepTOcrPluginHandle instance,
                 const DeepTOcrImageViewV1 *image,
                 DeepTOcrResultV1 *result) {
  auto *ctx = static_cast<OcrApiContext *>(instance);
  if (!ctx || !ctx->engine || !image || !result) {
    if (result) {
      result->success = 0;
      result->text_utf8 = "";
      result->message_utf8 = "Invalid parameters";
    }
    return 0;
  }

  ocr::OcrImageView view;
  view.type = image->type;
  view.width = image->width;
  view.height = image->height;
  view.step = image->step;
  view.data = image->data;

  auto ocrResult = ctx->engine->Recognize(view);

  auto copyStr = [](const std::string &s) -> char * {
    char *buf = new char[s.size() + 1];
    std::memcpy(buf, s.c_str(), s.size() + 1);
    return buf;
  };

  result->success = ocrResult.success ? 1 : 0;
  result->text_utf8 = copyStr(ocrResult.text);
  result->message_utf8 = copyStr(ocrResult.message);
  return 1;
}

void OcrDestroy(DeepTOcrPluginHandle instance) {
  delete static_cast<OcrApiContext *>(instance);
}

void OcrFreeResult(DeepTOcrResultV1 *result) {
  if (!result) return;
  delete[] const_cast<char *>(result->text_utf8);
  delete[] const_cast<char *>(result->message_utf8);
  result->text_utf8 = nullptr;
  result->message_utf8 = nullptr;
}

void ShutdownPlugin() {
  std::lock_guard<std::mutex> lock(g_pluginMutex);
  if (g_pluginInstance) {
    fprintf(stderr, "[ppocr_plugin] Shutting down\n");
    g_pluginInstance.reset();
  }
}

} // namespace

extern "C" {

#ifdef _WIN32
#define DEEPT_PLUGIN_API __declspec(dllexport)
#else
#define DEEPT_PLUGIN_API __attribute__((visibility("default")))
#endif

DEEPT_PLUGIN_API int DeepT_QueryPluginV1(DeepTPluginInfoV1 *info) {
  if (!info) return 0;

  info->abi_version = DEEPT_PLUGIN_ABI_VERSION;
  info->plugin_id = strdup("builtin.ppocr");
  info->display_name = strdup("PPOCR");
  info->vendor = strdup("PaddleOCR / LiteOCR");
  info->version = strdup("1");
  info->description = strdup("PaddleOCR inference via LiteOCR");
  info->capability_flags = DEEPT_CAPABILITY_OCR;
  return 1;
}

DEEPT_PLUGIN_API int DeepT_CreateOcrApiV1(DeepTOcrApiV1 *api) {
  if (!api) return 0;

  auto *instance = GetOrCreateInstance();
  if (!instance || !instance->engine) return 0;

  auto *ctx = new OcrApiContext{instance->engine.get()};

  api->struct_size = sizeof(DeepTOcrApiV1);
  api->instance = ctx;
  api->backend_name = instance->engine->BackendName();
  api->is_available = OcrIsAvailable;
  api->recognize = OcrRecognize;
  api->destroy = OcrDestroy;
  api->free_result = OcrFreeResult;
  return 1;
}

DEEPT_PLUGIN_API void DeepT_ShutdownV1() { ShutdownPlugin(); }

} // extern "C"
