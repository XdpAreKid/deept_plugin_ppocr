#pragma once

#include <stdint.h>

#define DEEPT_PLUGIN_ABI_VERSION 1u

enum DeepTCapabilityFlags : uint64_t {
  DEEPT_CAPABILITY_OCR = 1ull << 0,
  DEEPT_CAPABILITY_IMAGE_CODEC = 1ull << 1,
  DEEPT_CAPABILITY_IMAGE_GENERATION = 1ull << 2,
  DEEPT_CAPABILITY_SEGMENTATION = 1ull << 3,
};

extern "C" {

struct DeepTPluginInfoV1 {
  uint32_t abi_version;
  const char *plugin_id;
  const char *display_name;
  const char *vendor;
  const char *version;
  const char *description;
  uint64_t capability_flags;
};

struct DeepTOcrImageViewV1 {
  int32_t type;
  int32_t width;
  int32_t height;
  int64_t step;
  const void *data;
};

struct DeepTOcrResultV1 {
  int32_t success;
  const char *text_utf8;
  const char *message_utf8;
};

typedef void *DeepTOcrPluginHandle;
typedef int (*DeepTOcrIsAvailableFn)(DeepTOcrPluginHandle instance);
typedef int (*DeepTOcrRecognizeFn)(DeepTOcrPluginHandle instance,
                                   const DeepTOcrImageViewV1 *image,
                                   DeepTOcrResultV1 *result);
typedef void (*DeepTOcrDestroyFn)(DeepTOcrPluginHandle instance);
typedef void (*DeepTOcrFreeResultFn)(DeepTOcrResultV1 *result);

struct DeepTOcrApiV1 {
  uint32_t struct_size;
  DeepTOcrPluginHandle instance;
  const char *backend_name;
  DeepTOcrIsAvailableFn is_available;
  DeepTOcrRecognizeFn recognize;
  DeepTOcrDestroyFn destroy;
  DeepTOcrFreeResultFn free_result;
};

typedef int (*DeepTQueryPluginV1Fn)(DeepTPluginInfoV1 *info);
typedef int (*DeepTCreateOcrApiV1Fn)(DeepTOcrApiV1 *api);

} // extern "C"
