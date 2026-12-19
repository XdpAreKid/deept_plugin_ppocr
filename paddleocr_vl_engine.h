#pragma once

#include "include/ocr_types.h"
#include <memory>
#include <string>

namespace deept::ocr {

class PaddleOcrVlEngine final : public IOcrEngine {
public:
  explicit PaddleOcrVlEngine(std::string model_dir);
  ~PaddleOcrVlEngine() override;
  const char *BackendName() const override;
  bool IsAvailable() const override;
  OcrResult Recognize(const OcrImageView &image) override;
private:
  bool EnsureInitialized();
  std::string model_dir_;
  std::string init_error_;
  bool initialized_ = false;
  int threads_ = 4;
  int gpu_ = -1;
  int max_tokens_ = 512;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace deept::ocr
