#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "sam2_seg.h"

namespace fp {

enum class Health { kHealthy, kSuspect, kLost };

struct RecoveryConfig {
  float s_ok = 0.4f;              // fit acceptance threshold
  float s_lost = 0.3f;            // fit loss threshold
  int lost_frames = 3;            // consecutive fit < s_lost -> LOST
  int recover_frames = 2;         // consecutive fit >= s_ok -> HEALTHY
  int retry_iters = 5;            // track iterations while SUSPECT/LOST
  int reacquire_delay_frames = 45;   // first global attempt after LOST (~1.5 s)
  int reacquire_period_frames = 60;  // global attempt period (~2 s)
  int lost_timeout_frames = 300;     // manual fallback (~10 s)
};

const char* health_name(Health health);

class TrackRecovery {
 public:
  explicit TrackRecovery(const RecoveryConfig& config = {});

  void reset_healthy();

  // Call once per tracked frame with the render-depth fit. pose_valid=false
  // (exception / non-finite pose) is treated as fit=0.
  void observe(float fit, bool pose_valid);

  Health health() const { return health_; }
  bool accept_pose() const { return accept_pose_; }
  bool attempt_global() const { return attempt_global_; }
  bool fallback_manual() const { return fallback_manual_; }
  int retry_iters() const { return config_.retry_iters; }
  int lost_frames_elapsed() const;
  int frames_until_attempt() const;
  const RecoveryConfig& config() const { return config_; }

 private:
  RecoveryConfig config_;
  Health health_ = Health::kHealthy;
  int frame_ = 0;
  int low_streak_ = 0;
  int ok_streak_ = 0;
  int lost_start_frame_ = -1;
  int last_attempt_frame_ = -1;
  bool fallback_reported_ = false;
  bool accept_pose_ = false;
  bool attempt_global_ = false;
  bool fallback_manual_ = false;
};

// Up to `max_points` positive prompt points sampled at local maxima of the mask
// distance transform (image pixel coordinates).
std::vector<PromptPoint> make_mask_prompt_points(const std::vector<uint8_t>& mask,
                                                 int width, int height, int max_points);

// Projects `center_obj` through `pose` (object->camera) and intrinsics.
// Returns false when behind the camera or outside the image.
bool project_center_prompt(const float pose[16], const std::array<float, 9>& k,
                           const float center_obj[3], int width, int height,
                           PromptPoint* point);

// Pure gates for global re-acquisition (mask gate: >=100 px, <=40% area, depth ratio >=0.6;
// pose gate: z in [0.05, 5.0] m and center projection when a mesh box exists).
bool reacquire_mask_ok(std::size_t pixels, std::size_t valid_depth, int width, int height);
bool reacquire_pose_ok(float translation_z, bool has_mesh_box, bool center_in_image);
bool reacquire_fit_ok(float fit, float s_ok);

// Auxiliary coarse filter: rejects implausible single-frame pose jumps.
// Compares translation jump and rotation angle between two object-to-camera poses.
bool pose_jump_ok(const float prev_pose[16], const float cur_pose[16],
                  float max_translation_m = 0.1f, float max_rotation_deg = 30.0f);

}  // namespace fp
