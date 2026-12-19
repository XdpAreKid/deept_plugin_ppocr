#pragma once

#include "include/ocr_types.h"

#include <memory>
#include <string>

#include "paddleocr_vl_engine.h"

struct liteocr_engine;

namespace deept::ocr {

class PpOcrEngine final : public IOcrEngine {
public:
  static constexpr const char *kPluginId = "builtin.ppocr";

  explicit PpOcrEngine(std::string model_dir);
  ~PpOcrEngine() override;

  const char *BackendName() const override;
  bool IsAvailable() const override;
  OcrResult Recognize(const OcrImageView &image) override;

private:
  bool EnsureInitialized();

  std::string model_dir_;
  std::string init_error_;
  bool initialized_ = false;
  liteocr_engine *engine_ = nullptr;
  std::unique_ptr<PaddleOcrVlEngine> paddleocr_vl_;
};

} // namespace deept::ocr
