#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "realsense_camera.h"

struct fp_handle;  // opaque C ABI handle
typedef struct fp_handle fp_handle_t;

namespace fp {

struct FpOptions {
  std::string mesh;
  std::string refine_onnx;
  std::string score_onnx;
  std::string engine_cache_dir;
  int width = 640;
  int height = 480;
  int n_hypotheses = 252;
  int batch_size = 63;
  int refine_iters = 5;
  int track_iters = 2;
  int precision = 1;  // fp_precision_t: 0=FP32, 1=TF32, 2=FP16, 3=BF16
  float mesh_unit_scale = 1.0f;  // 1.0 for meters, 0.001 for millimeters
  bool compute_track_fit = true;
};

struct PoseResult {
  std::array<float, 16> pose{};
  float score = 0.0f;
  float fit = 0.0f;
};

class FpEstimator {
 public:
  explicit FpEstimator(const FpOptions& options);
  ~FpEstimator();

  FpEstimator(const FpEstimator&) = delete;
  FpEstimator& operator=(const FpEstimator&) = delete;

  void prepare();
  PoseResult register_frame(const CameraFrame& frame, const std::vector<uint8_t>& mask);
  PoseResult track(const CameraFrame& frame, int n_refine = -1);
  void set_pose(const std::array<float, 16>& pose);

 private:
  FpOptions options_;
  fp_handle_t* handle_ = nullptr;
};

}  // namespace fp
