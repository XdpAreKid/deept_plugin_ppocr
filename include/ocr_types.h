#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace deept::ocr {

struct OcrImageView {
  int32_t type = 0;
  int32_t width = 0;
  int32_t height = 0;
  int64_t step = 0;
  const void *data = nullptr;
};

struct OcrResult {
  bool success = false;
  std::string text;
  std::vector<std::string> lines;
  std::string message;
};

class IOcrEngine {
public:
  virtual ~IOcrEngine() = default;

  virtual const char *BackendName() const = 0;
  virtual const char *GetVersion() const { return "unknown"; }
  virtual bool IsAvailable() const = 0;
  virtual OcrResult Recognize(const OcrImageView &image) = 0;
};

} // namespace deept::ocr
