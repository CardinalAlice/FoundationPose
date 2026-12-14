#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "track_recovery.h"

int main() {
  using fp::Health;
  bool ok = true;

  auto expect = [&ok](bool cond, const char* name) {
    std::printf("%s %s\n", cond ? "PASS" : "FAIL", name);
    if (!cond) ok = false;
  };

  {
    fp::RecoveryConfig cfg;
    cfg.lost_frames = 3;
    cfg.recover_frames = 2;
    fp::TrackRecovery tr(cfg);
    tr.observe(0.9f, true);
    expect(tr.accept_pose() && tr.health() == Health::kHealthy, "healthy accepts");
    tr.observe(0.9f, true);
    tr.observe(0.1f, true);
    expect(tr.health() == Health::kSuspect && !tr.accept_pose(), "enters suspect");
    tr.observe(0.1f, true);
    tr.observe(0.1f, true);
    expect(tr.health() == Health::kLost, "enters lost after 3 low fits");
    expect(tr.lost_frames_elapsed() == 0, "lost elapsed starts at zero");
    tr.observe(0.8f, true);
    expect(tr.health() == Health::kLost && !tr.accept_pose(), "one high fit is not enough");
    tr.observe(0.8f, true);
    expect(tr.health() == Health::kHealthy && tr.accept_pose(), "recovers after 2 high fits");
  }

  {
    fp::RecoveryConfig cfg;
    cfg.lost_frames = 1;
    cfg.reacquire_delay_frames = 2;
    cfg.reacquire_period_frames = 3;
    cfg.lost_timeout_frames = 100;
    fp::TrackRecovery tr(cfg);
    tr.observe(0.1f, true);
    expect(tr.health() == Health::kLost, "lost_frames=1 enters lost immediately");
    tr.observe(0.1f, true);
    expect(!tr.attempt_global(), "no attempt before delay");
    tr.observe(0.1f, true);
    expect(tr.attempt_global(), "attempt after delay");
    tr.observe(0.1f, true);
    expect(!tr.attempt_global(), "no attempt before period");
    tr.observe(0.1f, true);
    tr.observe(0.1f, true);
    expect(tr.attempt_global(), "attempt again after period");
  }

  {
    fp::RecoveryConfig cfg;
    cfg.lost_frames = 1;
    cfg.reacquire_delay_frames = 1000;
    cfg.lost_timeout_frames = 3;
    fp::TrackRecovery tr(cfg);
    tr.observe(0.1f, true);
    tr.observe(0.1f, true);
    tr.observe(0.1f, true);
    expect(!tr.fallback_manual(), "no fallback before timeout");
    tr.observe(0.1f, true);
    expect(tr.fallback_manual(), "fallback at timeout");
    tr.observe(0.1f, true);
    expect(!tr.fallback_manual(), "fallback reported once");
    tr.reset_healthy();
    tr.observe(0.9f, true);
    expect(tr.health() == Health::kHealthy, "reset after fallback");
  }

  {
    std::vector<std::uint8_t> mask(100 * 100, 0);
    for (int y = 30; y < 70; ++y) {
      for (int x = 30; x < 70; ++x) {
        mask[y * 100 + x] = 255;
      }
    }
    const auto points = fp::make_mask_prompt_points(mask, 100, 100, 5);
    expect(points.size() == 5, "mask prompt count");
    bool inside = true;
    for (const auto& p : points) {
      if (p.x < 30.0f || p.x >= 70.0f || p.y < 30.0f || p.y >= 70.0f) {
        inside = false;
      }
    }
    expect(inside, "mask prompts inside mask");
    if (!points.empty()) {
      expect(points[0].label == 1, "positive label");
    }
  }

  {
    const float pose[16] = {1, 0, 0, 0.1f, 0, 1, 0, 0.2f, 0, 0, 1, 0.8f, 0, 0, 0, 1};
    const std::array<float, 9> k = {500, 0, 320, 0, 500, 240, 0, 0, 1};
    const float center[3] = {0, 0, 0};
    fp::PromptPoint p;
    expect(fp::project_center_prompt(pose, k, center, 640, 480, &p), "center projects");
    expect(std::fabs(p.x - 382.5f) < 1e-3f && std::fabs(p.y - 365.0f) < 1e-3f,
           "center pixel");
    const float behind[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, -0.8f, 0, 0, 0, 1};
    expect(!fp::project_center_prompt(behind, k, center, 640, 480, &p),
           "behind camera rejected");
    const float outside[16] = {1, 0, 0, 5.0f, 0, 1, 0, 0.2f, 0, 0, 1, 0.8f, 0, 0, 0, 1};
    expect(!fp::project_center_prompt(outside, k, center, 640, 480, &p),
           "outside image rejected");
  }

  {
    fp::RecoveryConfig cfg;
    cfg.lost_frames = 1;
    cfg.reacquire_delay_frames = 5;
    cfg.reacquire_period_frames = 7;
    cfg.lost_timeout_frames = 1000;
    cfg.recover_frames = 2;
    fp::TrackRecovery tr(cfg);
    tr.observe(0.1f, true);
    expect(tr.health() == Health::kLost && !tr.attempt_global(),
           "schedule: observe 1 enters lost");
    expect(tr.frames_until_attempt() == 5, "schedule: 5 frames until first attempt");
    char name[80];
    for (int i = 2; i <= 5; ++i) {
      tr.observe(0.1f, true);
      std::snprintf(name, sizeof(name), "schedule: no attempt during delay #%d", i);
      expect(!tr.attempt_global(), name);
    }
    expect(tr.frames_until_attempt() == 1,
           "schedule: 1 frame until attempt after observe 5");
    tr.observe(0.1f, true);
    expect(tr.attempt_global(), "schedule: attempt at observe 6");
    expect(tr.frames_until_attempt() == 7, "schedule: 7 frames until next attempt");
    for (int i = 7; i <= 12; ++i) {
      tr.observe(0.1f, true);
      std::snprintf(name, sizeof(name), "schedule: no attempt before period #%d", i);
      expect(!tr.attempt_global(), name);
    }
    expect(tr.frames_until_attempt() == 1,
           "schedule: 1 frame until second attempt after observe 12");
    tr.observe(0.1f, true);
    expect(tr.attempt_global(), "schedule: attempt at observe 13");
    expect(tr.frames_until_attempt() == 7, "schedule: 7 frames until third attempt");
  }

  {
    fp::RecoveryConfig cfg;  // defaults: s_ok=0.4, s_lost=0.3, lost=3, recover=2
    fp::TrackRecovery tr(cfg);
    tr.observe(0.35f, true);
    expect(tr.health() == Health::kSuspect && !tr.accept_pose(),
           "mid: 0.35 from healthy enters suspect");
    for (int i = 0; i < 3; ++i) {
      tr.observe(0.35f, true);
    }
    expect(tr.health() == Health::kSuspect && !tr.accept_pose(),
           "mid: repeated 0.35 stays suspect and resets low streak");
    tr.observe(0.6f, true);
    expect(tr.health() == Health::kSuspect && !tr.accept_pose(),
           "mid: 0.6 equality counts as one ok frame but not enough");
    tr.observe(0.7f, true);
    expect(tr.health() == Health::kHealthy && tr.accept_pose(),
           "mid: second ok frame recovers");
    tr.observe(0.3f, true);
    expect(tr.health() == Health::kSuspect && !tr.accept_pose(),
           "mid: 0.3 equality is not lost but below s_ok");
    tr.observe(0.29f, true);
    tr.observe(0.29f, true);
    expect(tr.health() == Health::kSuspect, "mid: two 0.29 frames stay suspect");
    tr.observe(0.29f, true);
    expect(tr.health() == Health::kLost, "mid: three 0.29 frames enter lost");
  }

  {
    fp::RecoveryConfig cfg;
    cfg.lost_frames = 1;
    cfg.recover_frames = 2;
    cfg.lost_timeout_frames = 1000;
    fp::TrackRecovery tr(cfg);
    tr.observe(0.9f, true);
    tr.observe(0.1f, true);
    expect(tr.health() == Health::kLost, "streak: enters lost");
    tr.observe(0.8f, true);
    expect(tr.health() == Health::kLost && !tr.accept_pose(),
           "streak: first high fit stays lost");
    tr.observe(0.35f, true);
    expect(tr.health() == Health::kLost && !tr.accept_pose(),
           "streak: mid fit keeps lost");
    tr.observe(0.8f, true);
    expect(tr.health() == Health::kLost && !tr.accept_pose(),
           "streak: ok streak reset by interruption");
    tr.observe(0.8f, true);
    expect(tr.health() == Health::kHealthy && tr.accept_pose(),
           "streak: two consecutive high fits recover");
  }

  {
    fp::RecoveryConfig cfg;
    cfg.lost_frames = 2;
    cfg.recover_frames = 2;
    fp::TrackRecovery tr(cfg);
    tr.observe(0.9f, false);
    expect(tr.health() == Health::kSuspect && !tr.accept_pose(),
           "pose_valid=false enters suspect");
    tr.observe(std::numeric_limits<float>::quiet_NaN(), true);
    expect(tr.health() == Health::kLost, "NaN fit enters lost");
  }

  {
    fp::RecoveryConfig cfg;
    cfg.lost_frames = 1;
    fp::TrackRecovery tr(cfg);
    tr.observe(0.9f, false);
    expect(tr.health() == Health::kLost,
           "pose_valid=false lost immediately with lost_frames=1");
    tr.reset_healthy();
    tr.observe(std::numeric_limits<float>::quiet_NaN(), true);
    expect(tr.health() == Health::kLost,
           "NaN fit lost immediately with lost_frames=1");
  }

  {
    fp::RecoveryConfig cfg;
    cfg.lost_frames = 1;
    cfg.reacquire_delay_frames = 2;
    cfg.reacquire_period_frames = 2;
    cfg.lost_timeout_frames = 2;
    fp::TrackRecovery tr(cfg);
    tr.observe(0.1f, true);
    expect(tr.health() == Health::kLost && !tr.fallback_manual() && !tr.attempt_global(),
           "fallback: frame 1 enters lost without fallback");
    tr.observe(0.1f, true);
    expect(!tr.fallback_manual() && !tr.attempt_global(),
           "fallback: frame 2 elapsed 1 triggers neither");
    tr.observe(0.1f, true);
    expect(tr.fallback_manual(), "fallback: frame 3 elapsed 2 triggers manual fallback");
    expect(!tr.attempt_global(),
           "fallback: manual fallback takes priority over global attempt");
  }

  {
    const std::vector<std::uint8_t> empty(100, 0);
    expect(fp::make_mask_prompt_points(empty, 10, 10, 5).empty(),
           "mask prompt: empty mask yields 0 points");

    std::vector<std::uint8_t> single(100, 0);
    single[5 * 10 + 4] = 255;
    const auto single_points = fp::make_mask_prompt_points(single, 10, 10, 5);
    expect(single_points.size() == 1, "mask prompt: single pixel yields 1 point");
    if (!single_points.empty()) {
      expect(single_points[0].x == 4.0f && single_points[0].y == 5.0f &&
                 single_points[0].label == 1,
             "mask prompt: single pixel coordinates and label");
    }

    std::vector<std::uint8_t> block(100, 0);
    for (int y = 3; y < 7; ++y) {
      for (int x = 3; x < 7; ++x) {
        block[y * 10 + x] = 255;
      }
    }
    expect(fp::make_mask_prompt_points(block, 10, 10, 0).empty(),
           "mask prompt: max_points=0 yields 0 points");
    expect(fp::make_mask_prompt_points(block, 11, 10, 5).empty(),
           "mask prompt: wrong-size mask yields 0 points");

    std::vector<std::uint8_t> all_foreground(100, 255);
    expect(fp::make_mask_prompt_points(all_foreground, 10, 10, 5).empty(),
           "mask prompt: all-foreground mask yields 0 points");
  }

  {
    const std::array<float, 9> k = {500, 0, 320, 0, 500, 240, 0, 0, 1};
    const float identity_t_z1[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1};
    const float center_offset[3] = {0.1f, 0.0f, 0.0f};
    fp::PromptPoint p;
    expect(fp::project_center_prompt(identity_t_z1, k, center_offset, 640, 480, &p),
           "projection: offset center accepted");
    expect(std::fabs(p.x - 370.0f) < 1e-3f && std::fabs(p.y - 240.0f) < 1e-3f,
           "projection: offset center pixel");

    const float rotated_pose[16] = {0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1};
    expect(fp::project_center_prompt(rotated_pose, k, center_offset, 640, 480, &p),
           "projection: rotated pose accepted");
    expect(std::fabs(p.x - 320.0f) < 1e-3f && std::fabs(p.y - 290.0f) < 1e-3f,
           "projection: rotated pose pixel");

    const float edge_pose[16] = {1, 0, 0, 0.64f, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1};
    const float origin[3] = {0.0f, 0.0f, 0.0f};
    expect(!fp::project_center_prompt(edge_pose, k, origin, 640, 480, &p),
           "projection: u == width rejected");

    expect(!fp::project_center_prompt(identity_t_z1, k, origin, 640, 480, nullptr),
           "projection: null point rejected");

    const float nan_center[3] = {std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
    expect(!fp::project_center_prompt(identity_t_z1, k, nan_center, 640, 480, &p),
           "projection: NaN center rejected");

    const float nan_pose[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
                                std::numeric_limits<float>::quiet_NaN(), 0, 0, 0, 1};
    expect(!fp::project_center_prompt(nan_pose, k, origin, 640, 480, &p),
           "projection: NaN pose rejected");

    const std::array<float, 9> inf_k = {std::numeric_limits<float>::infinity(), 0, 320,
                                        0, 500, 240, 0, 0, 1};
    const float offset_center[3] = {0.1f, 0.0f, 0.0f};
    expect(!fp::project_center_prompt(identity_t_z1, inf_k, offset_center, 640, 480, &p),
           "projection: non-finite intrinsics rejected");
  }

  {
    expect(!fp::reacquire_mask_ok(99, 99, 640, 480), "mask gate rejects small mask");
    expect(fp::reacquire_mask_ok(100, 60, 640, 480), "mask gate accepts at threshold");
    expect(!fp::reacquire_mask_ok(100, 59, 640, 480), "mask gate rejects low depth ratio");
    expect(!fp::reacquire_mask_ok(122881, 122881, 640, 480), "mask gate rejects >40% area");
    expect(!fp::reacquire_mask_ok(0, 0, 640, 480), "mask gate rejects empty");
    expect(!fp::reacquire_mask_ok(100, 60, 0, 480), "mask gate rejects bad dims");

    expect(!fp::reacquire_pose_ok(0.049f, false, false), "pose gate rejects near z");
    expect(fp::reacquire_pose_ok(0.05f, false, false), "pose gate accepts min z");
    expect(fp::reacquire_pose_ok(5.0f, false, false), "pose gate accepts max z");
    expect(!fp::reacquire_pose_ok(5.01f, false, false), "pose gate rejects far z");
    expect(!fp::reacquire_pose_ok(std::nanf(""), false, false), "pose gate rejects NaN");
    expect(!fp::reacquire_pose_ok(0.5f, true, false), "pose gate rejects off-image center");
    expect(fp::reacquire_pose_ok(0.5f, false, false), "pose gate ignores center without mesh box");

    expect(!fp::reacquire_fit_ok(std::nanf(""), 0.5f), "fit gate rejects NaN");
    expect(!fp::reacquire_fit_ok(0.49f, 0.5f), "fit gate rejects below threshold");
    expect(fp::reacquire_fit_ok(0.5f, 0.5f), "fit gate accepts at threshold");
  }

  {
    const float pose_a[16] = {1, 0, 0, 0.0f, 0, 1, 0, 0.0f, 0, 0, 1, 1.0f, 0, 0, 0, 1};
    expect(fp::pose_jump_ok(pose_a, pose_a), "jump allows identical pose");
    float near_pose[16];
    for (int i = 0; i < 16; ++i) near_pose[i] = pose_a[i];
    near_pose[3] += 0.09f;
    expect(fp::pose_jump_ok(pose_a, near_pose), "jump allows 9cm translation");
    float far_pose[16];
    for (int i = 0; i < 16; ++i) far_pose[i] = pose_a[i];
    far_pose[3] += 0.11f;
    expect(!fp::pose_jump_ok(pose_a, far_pose), "jump rejects 11cm translation");
    constexpr float kPi = 3.14159265358979323846f;
    const float c20 = std::cos(20.0f * kPi / 180.0f);
    const float s20 = std::sin(20.0f * kPi / 180.0f);
    const float rot20[16] = {c20, -s20, 0, 0, s20, c20, 0, 0, 0, 0, 1, 1.0f, 0, 0, 0, 1};
    expect(fp::pose_jump_ok(pose_a, rot20), "jump allows 20 degree rotation");
    const float c40 = std::cos(40.0f * kPi / 180.0f);
    const float s40 = std::sin(40.0f * kPi / 180.0f);
    const float rot40[16] = {c40, -s40, 0, 0, s40, c40, 0, 0, 0, 0, 1, 1.0f, 0, 0, 0, 1};
    expect(!fp::pose_jump_ok(pose_a, rot40), "jump rejects 40 degree rotation");
    float nan_pose[16];
    for (int i = 0; i < 16; ++i) nan_pose[i] = pose_a[i];
    nan_pose[3] = std::nanf("");
    expect(!fp::pose_jump_ok(pose_a, nan_pose), "jump rejects NaN pose");
  }
  {
    fp::RecoveryConfig cfg;  // defaults: s_ok=0.4, s_lost=0.3
    fp::TrackRecovery tr(cfg);
    tr.observe(0.4f, true);
    expect(tr.accept_pose() && tr.health() == Health::kHealthy, "fit == s_ok accepted");
    fp::TrackRecovery tr2(cfg);
    tr2.observe(0.39f, true);
    expect(!tr2.accept_pose() && tr2.health() == Health::kSuspect, "fit below s_ok rejected");
  }

  std::printf(ok ? "track_recovery_test=PASS\n" : "track_recovery_test=FAIL\n");
  return ok ? 0 : 1;
}
