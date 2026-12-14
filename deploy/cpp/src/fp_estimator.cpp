#include "fp_estimator.h"

#include <foundation_pose_nvidia/c_api.h>

#include <stdexcept>

namespace fp {
namespace {

void throw_fp_error(const char* what, const char* err) {
  throw std::runtime_error(std::string(what) + ": " + err);
}

}  // namespace

FpEstimator::FpEstimator(const FpOptions& options) : options_(options) {
  fp_config_t config;
  fp_default_config(&config);
  config.n_hypotheses = options_.n_hypotheses;
  config.batch_size = options_.batch_size;
  config.n_refine_iters = options_.refine_iters;
  config.n_track_iters = options_.track_iters;
  config.max_image_width = options_.width;
  config.max_image_height = options_.height;
  config.tensorrt_precision = options_.precision;
  config.compute_track_fit = options_.compute_track_fit ? 1 : 0;

  fp_create_options_t create{};
  create.cad_path = options_.mesh.c_str();
  create.device_id = 0;
  create.mesh_unit_scale = options_.mesh_unit_scale;
  create.refine_model_path = options_.refine_onnx.c_str();
  create.score_model_path = options_.score_onnx.c_str();
  create.engine_cache_dir = options_.engine_cache_dir.c_str();
  create.rendered_input_name = "A";
  create.observed_input_name = "B";
  create.refine_translation_output_name = "trans";
  create.refine_rotation_output_name = "rot";
  create.score_output_name = "score_logit";

  char err[4096] = {0};
  handle_ = fp_create(&create, &config, err, sizeof(err));
  if (handle_ == nullptr) throw_fp_error("fp_create failed", err);
}

FpEstimator::~FpEstimator() {
  if (handle_ != nullptr) fp_destroy(handle_);
}

void FpEstimator::prepare() {
  char err[4096] = {0};
  if (fp_prepare(handle_, options_.n_hypotheses, err, sizeof(err)) != 0) {
    throw_fp_error("fp_prepare (register) failed", err);
  }
  // Pre-build the batch-1 track context so the first tracked frame is steady-state.
  if (fp_prepare(handle_, 1, err, sizeof(err)) != 0) {
    throw_fp_error("fp_prepare (track) failed", err);
  }
}

PoseResult FpEstimator::register_frame(const CameraFrame& frame,
                                       const std::vector<uint8_t>& mask) {
  if (mask.size() != static_cast<size_t>(frame.width) * frame.height) {
    throw std::runtime_error("mask size does not match frame size");
  }
  fp_image_view_t view{};
  view.width = frame.width;
  view.height = frame.height;
  view.rgb_u8 = frame.rgb.data();
  view.depth_m = frame.depth.data();
  view.mask_u8 = mask.data();
  view.k_row_major = frame.k.data();

  fp_pose_result_t result{};
  char err[4096] = {0};
  if (fp_register_frame(handle_, &view, -1, -1, &result, err, sizeof(err)) != 0) {
    throw_fp_error("fp_register_frame failed", err);
  }
  PoseResult out;
  for (int i = 0; i < 16; ++i) out.pose[i] = result.pose_row_major[i];
  out.score = result.score;
  out.fit = result.fit;
  return out;
}

PoseResult FpEstimator::track(const CameraFrame& frame, int n_refine) {
  fp_image_view_t view{};
  view.width = frame.width;
  view.height = frame.height;
  view.rgb_u8 = frame.rgb.data();
  view.depth_m = frame.depth.data();
  view.mask_u8 = nullptr;
  view.k_row_major = frame.k.data();

  fp_pose_result_t result{};
  char err[4096] = {0};
  if (fp_track_frame(handle_, &view, n_refine, &result, err, sizeof(err)) != 0) {
    throw_fp_error("fp_track_frame failed", err);
  }
  PoseResult out;
  for (int i = 0; i < 16; ++i) out.pose[i] = result.pose_row_major[i];
  out.score = result.score;
  out.fit = result.fit;
  return out;
}

void FpEstimator::set_pose(const std::array<float, 16>& pose) {
  char err[4096] = {0};
  if (fp_set_pose(handle_, pose.data(), err, sizeof(err)) != 0) {
    throw_fp_error("fp_set_pose failed", err);
  }
}

}  // namespace fp
