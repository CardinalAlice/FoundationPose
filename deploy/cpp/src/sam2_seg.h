#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fp {

// One prompt point in original-image pixel coordinates.
struct PromptPoint {
  float x = 0.0f;
  float y = 0.0f;
  int label = 1;  // 1 = positive point, 0 = negative point; 2/3 are box corners (internal)
};

// SAM2 image segmentation backed by two static TensorRT engines.
class Sam2Seg {
 public:
  static constexpr int kMaxPromptPoints = 10;

  Sam2Seg(const std::string& encoder_plan, const std::string& decoder_plan, int device_id = 0);
  ~Sam2Seg();

  Sam2Seg(const Sam2Seg&) = delete;
  Sam2Seg& operator=(const Sam2Seg&) = delete;

  // Runs the encoder and caches the embeddings for the given RGB frame (HWC uint8).
  void set_image(const uint8_t* rgb, int width, int height);

  // Returns a W*H uint8 mask (0/255) for the given prompt points.
  // iou_out receives the 3 mask-quality predictions.
  std::vector<uint8_t> segment(const std::vector<PromptPoint>& points,
                               std::array<float, 3>* iou_out = nullptr);

  // Convenience: encodes the box as two corner prompts (classes 2 and 3).
  std::vector<uint8_t> segment(const std::array<float, 4>& box_xyxy,
                               std::array<float, 3>* iou_out = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace fp
