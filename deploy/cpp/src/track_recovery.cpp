#include "track_recovery.h"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

namespace fp {
namespace {

bool fit_ok(float fit, bool pose_valid, float threshold) {
  return pose_valid && std::isfinite(fit) && fit >= threshold;
}

bool fit_lost(float fit, bool pose_valid, float threshold) {
  return !pose_valid || !std::isfinite(fit) || fit < threshold;
}

}  // namespace

const char* health_name(Health health) {
  switch (health) {
    case Health::kHealthy:
      return "HEALTHY";
    case Health::kSuspect:
      return "SUSPECT";
    case Health::kLost:
      return "LOST";
  }
  return "UNKNOWN";
}

TrackRecovery::TrackRecovery(const RecoveryConfig& config) : config_(config) {}

void TrackRecovery::reset_healthy() {
  health_ = Health::kHealthy;
  low_streak_ = 0;
  ok_streak_ = 0;
  lost_start_frame_ = -1;
  last_attempt_frame_ = -1;
  fallback_reported_ = false;
  accept_pose_ = false;
  attempt_global_ = false;
  fallback_manual_ = false;
}

void TrackRecovery::observe(float fit, bool pose_valid) {
  ++frame_;
  accept_pose_ = false;
  attempt_global_ = false;
  fallback_manual_ = false;
  const bool ok = fit_ok(fit, pose_valid, config_.s_ok);
  const bool lost = fit_lost(fit, pose_valid, config_.s_lost);

  if (health_ == Health::kHealthy) {
    if (ok) {
      accept_pose_ = true;
    } else {
      health_ = Health::kSuspect;
      ok_streak_ = 0;
      low_streak_ = lost ? 1 : 0;
      if (lost && low_streak_ >= config_.lost_frames) {
        health_ = Health::kLost;
        lost_start_frame_ = frame_;
        last_attempt_frame_ = -1;
      }
    }
    return;
  }

  if (ok) {
    ++ok_streak_;
    low_streak_ = 0;
    if (ok_streak_ >= config_.recover_frames) {
      health_ = Health::kHealthy;
      accept_pose_ = true;
      ok_streak_ = 0;
      lost_start_frame_ = -1;
      last_attempt_frame_ = -1;
      fallback_reported_ = false;
    }
    return;
  }

  ok_streak_ = 0;
  low_streak_ = lost ? low_streak_ + 1 : 0;

  if (health_ == Health::kSuspect) {
    if (lost && low_streak_ >= config_.lost_frames) {
      health_ = Health::kLost;
      lost_start_frame_ = frame_;
      last_attempt_frame_ = -1;
    }
    return;
  }

  const int elapsed = frame_ - lost_start_frame_;
  if (elapsed >= config_.lost_timeout_frames && !fallback_reported_) {
    fallback_reported_ = true;
    fallback_manual_ = true;
    return;
  }
  if (elapsed >= config_.reacquire_delay_frames &&
      (last_attempt_frame_ < 0 ||
       frame_ - last_attempt_frame_ >= config_.reacquire_period_frames)) {
    last_attempt_frame_ = frame_;
    attempt_global_ = true;
  }
}

int TrackRecovery::lost_frames_elapsed() const {
  if (health_ != Health::kLost) {
    return 0;
  }
  return frame_ - lost_start_frame_;
}

int TrackRecovery::frames_until_attempt() const {
  if (health_ != Health::kLost) {
    return 0;
  }
  const int elapsed = frame_ - lost_start_frame_;
  if (elapsed < config_.reacquire_delay_frames) {
    return config_.reacquire_delay_frames - elapsed;
  }
  if (last_attempt_frame_ < 0) {
    return 0;
  }
  return std::max(0, config_.reacquire_period_frames - (frame_ - last_attempt_frame_));
}

std::vector<PromptPoint> make_mask_prompt_points(const std::vector<uint8_t>& mask,
                                                 int width, int height, int max_points) {
  std::vector<PromptPoint> points;
  if (width <= 0 || height <= 0 || max_points <= 0 ||
      mask.size() != static_cast<std::size_t>(width) * height) {
    return points;
  }
  cv::Mat binary(height, width, CV_8UC1, const_cast<uint8_t*>(mask.data()));
  const int nonzero = cv::countNonZero(binary);
  if (nonzero == 0 || static_cast<std::size_t>(nonzero) == mask.size()) {
    return points;
  }
  cv::Mat dist;
  cv::distanceTransform(binary, dist, cv::DIST_L2, 5);
  double max_val = 0.0;
  cv::minMaxLoc(dist, nullptr, &max_val);
  if (max_val <= 0.0) {
    return points;
  }
  const double min_sep = std::max(5.0, max_val * 0.3);
  for (int iter = 0; iter < max_points; ++iter) {
    double best = 0.0;
    cv::Point best_pt;
    cv::minMaxLoc(dist, nullptr, &best, nullptr, &best_pt);
    if (best <= 0.0) {
      break;
    }
    PromptPoint point;
    point.x = static_cast<float>(best_pt.x);
    point.y = static_cast<float>(best_pt.y);
    point.label = 1;
    points.push_back(point);
    cv::circle(dist, best_pt, static_cast<int>(std::lround(min_sep)), cv::Scalar(0), -1);
  }
  return points;
}

bool project_center_prompt(const float pose[16], const std::array<float, 9>& k,
                           const float center_obj[3], int width, int height,
                           PromptPoint* point) {
  if (point == nullptr) {
    return false;
  }
  float cam[3];
  for (int r = 0; r < 3; ++r) {
    cam[r] = pose[r * 4 + 0] * center_obj[0] + pose[r * 4 + 1] * center_obj[1] +
             pose[r * 4 + 2] * center_obj[2] + pose[r * 4 + 3];
  }
  if (!(cam[2] > 1e-6f)) {
    return false;
  }
  const float u = k[0] * cam[0] / cam[2] + k[2];
  const float v = k[4] * cam[1] / cam[2] + k[5];
  if (!std::isfinite(u) || !std::isfinite(v)) {
    return false;
  }
  if (u < 0.0f || v < 0.0f || u >= static_cast<float>(width) ||
      v >= static_cast<float>(height)) {
    return false;
  }
  point->x = u;
  point->y = v;
  point->label = 1;
  return true;
}

bool reacquire_mask_ok(std::size_t pixels, std::size_t valid_depth, int width, int height) {
  if (width <= 0 || height <= 0 || pixels == 0) {
    return false;
  }
  const double area = static_cast<double>(width) * static_cast<double>(height);
  if (pixels < 100 || static_cast<double>(pixels) > 0.4 * area) {
    return false;
  }
  return static_cast<double>(valid_depth) >= 0.6 * static_cast<double>(pixels);
}

bool reacquire_pose_ok(float translation_z, bool has_mesh_box, bool center_in_image) {
  if (!(translation_z >= 0.05f && translation_z <= 5.0f)) {
    return false;
  }
  return !has_mesh_box || center_in_image;
}

bool reacquire_fit_ok(float fit, float s_ok) {
  return std::isfinite(fit) && fit >= s_ok;
}

bool pose_jump_ok(const float prev_pose[16], const float cur_pose[16],
                  float max_translation_m, float max_rotation_deg) {
  if (prev_pose == nullptr || cur_pose == nullptr) {
    return false;
  }
  for (int i = 0; i < 16; ++i) {
    if (!std::isfinite(prev_pose[i]) || !std::isfinite(cur_pose[i])) {
      return false;
    }
  }
  const float dx = cur_pose[3] - prev_pose[3];
  const float dy = cur_pose[7] - prev_pose[7];
  const float dz = cur_pose[11] - prev_pose[11];
  if (std::sqrt(dx * dx + dy * dy + dz * dz) > max_translation_m) {
    return false;
  }
  float trace = 0.0f;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      trace += cur_pose[r * 4 + c] * prev_pose[r * 4 + c];
    }
  }
  const float cos_angle = std::clamp((trace - 1.0f) * 0.5f, -1.0f, 1.0f);
  const float angle_deg = std::acos(cos_angle) * 180.0f / 3.14159265358979323846f;
  return angle_deg <= max_rotation_deg;
}

}  // namespace fp
