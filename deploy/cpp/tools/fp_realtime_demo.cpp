#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "fp_estimator.h"
#include "pose_vis.h"
#include "realsense_camera.h"
#include "sam2_seg.h"
#include "scene_source.h"
#include "track_recovery.h"

namespace {

enum class State { kSelectPoints, kRegister, kTracking };

constexpr int kMinMaskPixels = 100;

struct Args {
  std::string mesh = "obj/box/box.ply";
  std::string vis_mesh;  // optional OBJ used only for the overlay box (defaults to box.obj for the default PLY)
  std::string refine = "deploy/onnx/artifacts/refiner_net.onnx";
  std::string score = "deploy/onnx/artifacts/score_net.onnx";
  std::string sam2_encoder = "deploy/cpp/engines/sam2_encoder_fp16.plan";
  std::string sam2_decoder = "deploy/cpp/engines/sam2_decoder_fp16.plan";
  std::string cache = "deploy/cpp/build/engine_cache";
  int width = 640;
  int height = 480;
  int fps = 30;
  int n_hypotheses = 252;
  int batch_size = 63;
  int refine_iters = 5;
  int track_iters = 2;
  int precision = 2;  // fp_precision_t: 0=FP32, 1=TF32, 2=FP16, 3=BF16
  float mesh_scale = 1.0f;
  std::array<float, 4> box{};
  bool has_box = false;
  std::string replay;
  int num_frames = 0;
  bool headless = false;
  bool track_fit = true;
  int retry_iters = 5;
  float s_ok = 0.4f;
  float s_lost = 0.3f;
  int lost_frames = 3;
  int recover_frames = 2;
  int reacquire_delay_frames = 45;
  int reacquire_period_frames = 60;
  int lost_timeout_frames = 300;
};

struct App {
  State state = State::kSelectPoints;
  fp::CameraFrame select_frame;
  fp::CameraFrame live_frame;
  bool live_frame_valid = false;
  bool frozen = false;
  bool need_encoding = false;
  bool points_dirty = false;
  std::vector<fp::PromptPoint> points;
  std::vector<uint8_t> current_mask;
  bool mask_ready = false;
  bool use_ready_mask = false;
  std::array<float, 3> prompt_ious{};
  std::array<float, 4> pending_box{};
  bool pending_register = false;
  fp::PoseResult pose;
  bool has_pose = false;
  std::string status;
  double encoder_ms = 0.0;
  double decoder_ms = 0.0;
  double register_ms = 0.0;
  double track_ms = 0.0;
  int image_width = 0;
  int image_height = 0;
  int frame_counter = 0;
  int live_frame_index = -1;
  int select_frame_index = -1;
  fp::Health health = fp::Health::kHealthy;
  fp::TrackRecovery recovery;
  fp::PoseResult last_good;
  bool has_last_good = false;
  std::vector<fp::PromptPoint> mask_prompt_points;
  bool prompt_b_next = false;
  float current_fit = 0.0f;
};

std::array<float, 4> parse_box(const std::string& text) {
  std::array<float, 4> box{};
  char extra = 0;
  if (std::sscanf(text.c_str(), "%f,%f,%f,%f%c", &box[0], &box[1], &box[2], &box[3], &extra) != 4) {
    throw std::runtime_error("invalid --box (expected x1,y1,x2,y2): " + text);
  }
  for (float v : box) {
    if (!std::isfinite(v)) throw std::runtime_error("--box values must be finite: " + text);
  }
  if (!(box[0] < box[2] && box[1] < box[3])) {
    throw std::runtime_error("--box requires x1<x2 and y1<y2: " + text);
  }
  return box;
}

int parse_precision(const std::string& value) {
  if (value == "fp32") return 0;
  if (value == "tf32") return 1;
  if (value == "fp16") return 2;
  if (value == "bf16") return 3;
  throw std::runtime_error("unknown --precision: " + value);
}

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
      return argv[++i];
    };
    if (arg == "--mesh") a.mesh = next();
    else if (arg == "--vis-mesh") a.vis_mesh = next();
    else if (arg == "--mesh-scale") a.mesh_scale = std::stof(next());
    else if (arg == "--refine") a.refine = next();
    else if (arg == "--score") a.score = next();
    else if (arg == "--sam2-encoder") a.sam2_encoder = next();
    else if (arg == "--sam2-decoder") a.sam2_decoder = next();
    else if (arg == "--cache") a.cache = next();
    else if (arg == "--width") a.width = std::stoi(next());
    else if (arg == "--height") a.height = std::stoi(next());
    else if (arg == "--fps") a.fps = std::stoi(next());
    else if (arg == "--n-hypotheses") a.n_hypotheses = std::stoi(next());
    else if (arg == "--batch-size") a.batch_size = std::stoi(next());
    else if (arg == "--refine-iters") a.refine_iters = std::stoi(next());
    else if (arg == "--track-iters") a.track_iters = std::stoi(next());
    else if (arg == "--precision") a.precision = parse_precision(next());
    else if (arg == "--box") {
      a.box = parse_box(next());
      a.has_box = true;
    } else if (arg == "--replay") a.replay = next();
    else if (arg == "--num-frames") a.num_frames = std::stoi(next());
    else if (arg == "--headless") a.headless = true;
    else if (arg == "--no-track-fit") a.track_fit = false;
    else if (arg == "--retry-iters") a.retry_iters = std::stoi(next());
    else if (arg == "--s-ok") a.s_ok = std::stof(next());
    else if (arg == "--s-lost") a.s_lost = std::stof(next());
    else if (arg == "--lost-frames") a.lost_frames = std::stoi(next());
    else if (arg == "--recover-frames") a.recover_frames = std::stoi(next());
    else if (arg == "--reacquire-delay-frames") a.reacquire_delay_frames = std::stoi(next());
    else if (arg == "--reacquire-period-frames") a.reacquire_period_frames = std::stoi(next());
    else if (arg == "--lost-timeout-frames") a.lost_timeout_frames = std::stoi(next());
    else {
      throw std::runtime_error("unknown argument: " + arg);
    }
  }
  if (a.headless && a.replay.empty()) {
    throw std::runtime_error("--headless requires --replay");
  }
  if (a.num_frames < 0) {
    throw std::runtime_error("--num-frames must be non-negative");
  }
  if (a.width <= 0 || a.height <= 0 || a.fps <= 0) {
    throw std::runtime_error("width, height, and fps must be positive");
  }
  if (a.n_hypotheses <= 0 || a.batch_size <= 0 || a.refine_iters < 0 || a.track_iters < 0) {
    throw std::runtime_error("invalid n-hypotheses/batch-size/refine-iters/track-iters");
  }
  if (!std::isfinite(a.mesh_scale) || !(a.mesh_scale > 0.0f)) {
    throw std::runtime_error("--mesh-scale must be a positive finite number");
  }
  if (a.retry_iters <= 0 || a.lost_frames <= 0 || a.recover_frames <= 0 ||
      a.reacquire_period_frames <= 0 || a.lost_timeout_frames <= 0 ||
      a.reacquire_delay_frames < 0) {
    throw std::runtime_error("recovery frame counts must be positive and delay non-negative");
  }
  if (a.s_ok <= a.s_lost) {
    throw std::runtime_error("--s-ok must be greater than --s-lost");
  }
  if (!std::isfinite(a.s_ok) || !std::isfinite(a.s_lost)) {
    throw std::runtime_error("--s-ok/--s-lost must be finite");
  }
  if (a.s_lost < 0.0f || a.s_ok > 1.0f) {
    throw std::runtime_error("--s-lost must be >= 0 and --s-ok must be <= 1");
  }
  return a;
}

double now_ms() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void ensure_finite_pose(const fp::PoseResult& pose, const char* action) {
  for (float v : pose.pose) {
    if (!std::isfinite(v)) {
      throw std::runtime_error(std::string(action) + " returned a non-finite pose");
    }
  }
}

void print_register_diagnostics(const fp::CameraFrame& frame,
                                const std::vector<uint8_t>& mask,
                                const fp::PoseResult& pose) {
  size_t mask_pixels = 0;
  for (uint8_t v : mask) {
    if (v != 0) ++mask_pixels;
  }
  std::vector<float> depths;
  depths.reserve(mask_pixels / 2);
  for (size_t i = 0; i < mask.size(); ++i) {
    if (mask[i] != 0 && frame.depth[i] > 0.0f) depths.push_back(frame.depth[i]);
  }
  if (depths.empty()) {
    std::printf("mask depth: 0/%zu valid pixels; registration is unreliable\n", mask_pixels);
  } else {
    std::sort(depths.begin(), depths.end());
    const double coverage =
        mask_pixels ? 100.0 * static_cast<double>(depths.size()) / mask_pixels : 0.0;
    const float med = depths[depths.size() / 2];
    std::printf("mask depth: valid=%zu/%zu (%.1f%%) min=%.3f med=%.3f max=%.3f m\n",
                depths.size(), mask_pixels, coverage, depths.front(), med, depths.back());
    if (coverage < 60.0) {
      std::printf("warning: low depth coverage in the mask; move the object to 0.5-1.0 m, "
                  "avoid glare, and exclude background with right-clicks\n");
    }
    if (med < 0.4f) {
      std::printf("warning: mask depth median %.3f m is at/below the D455F reliable range; "
                  "move the object to 0.5-1.0 m\n", med);
    }
  }
  std::printf("pose:\n");
  for (int r = 0; r < 4; ++r) {
    std::printf("  %9.5f %9.5f %9.5f %9.5f\n", pose.pose[r * 4 + 0], pose.pose[r * 4 + 1],
                pose.pose[r * 4 + 2], pose.pose[r * 4 + 3]);
  }
}

cv::Mat frame_to_bgr(const fp::CameraFrame& frame) {
  cv::Mat bgr;
  cv::cvtColor(cv::Mat(frame.height, frame.width, CV_8UC3,
                       const_cast<uint8_t*>(frame.rgb.data())),
               bgr, cv::COLOR_RGB2BGR);
  return bgr;
}

bool window_alive(const char* window) {
  const double visible = cv::getWindowProperty(window, cv::WND_PROP_VISIBLE);
  if (visible >= 0) return visible >= 1;
  // Some backends (e.g. GTK3) do not implement WND_PROP_VISIBLE and return -1;
  // WND_PROP_AUTOSIZE still reports whether the window exists there.
  return cv::getWindowProperty(window, cv::WND_PROP_AUTOSIZE) >= 0;
}

void draw_text_lines(cv::Mat& img, const std::string& text, cv::Point origin, double scale,
                     const cv::Scalar& color) {
  std::istringstream lines(text);
  std::string line;
  int y = origin.y;
  while (std::getline(lines, line)) {
    cv::putText(img, line, cv::Point(origin.x, y), cv::FONT_HERSHEY_SIMPLEX, scale, color, 2);
    y += 24;
  }
}

void clear_selection(App* app) {
  app->points.clear();
  app->frozen = false;
  app->need_encoding = false;
  app->points_dirty = false;
  app->mask_ready = false;
  app->current_mask.clear();
  app->use_ready_mask = false;
  app->pending_register = false;
  app->live_frame_valid = false;
  app->status.clear();
}

void add_point(App* app, int x, int y, int label) {
  x = std::clamp(x, 0, std::max(0, app->image_width - 1));
  y = std::clamp(y, 0, std::max(0, app->image_height - 1));
  if (static_cast<int>(app->points.size()) >= fp::Sam2Seg::kMaxPromptPoints) {
    app->status = "max " + std::to_string(fp::Sam2Seg::kMaxPromptPoints) + " points";
    return;
  }
  if (!app->frozen) {
    if (!app->live_frame_valid) return;
    app->select_frame = app->live_frame;
    app->select_frame_index = app->live_frame_index;
    app->frozen = true;
    app->need_encoding = true;
  }
  fp::PromptPoint point;
  point.x = static_cast<float>(x);
  point.y = static_cast<float>(y);
  point.label = label;
  app->points.push_back(point);
  app->points_dirty = true;
  app->mask_ready = false;
  app->status.clear();
}

void on_mouse(int event, int x, int y, int, void* userdata) {
  auto* app = static_cast<App*>(userdata);
  if (app->state != State::kSelectPoints) return;
  if (event == cv::EVENT_LBUTTONDOWN) {
    add_point(app, x, y, 1);
  } else if (event == cv::EVENT_RBUTTONDOWN) {
    add_point(app, x, y, 0);
  }
}

bool attempt_reacquire(App* app, const fp::CameraFrame& frame, int frame_index,
                       fp::FpEstimator* estimator, fp::Sam2Seg* sam2,
                       const fp::MeshBox& mesh_box) {
  std::vector<fp::PromptPoint> points;
  if (app->prompt_b_next && mesh_box.valid) {
    fp::PromptPoint center;
    if (fp::project_center_prompt(app->last_good.pose.data(), frame.k, mesh_box.center,
                                  frame.width, frame.height, &center)) {
      points.push_back(center);
    }
  }
  app->prompt_b_next = !app->prompt_b_next;
  if (points.empty()) {
    points = app->mask_prompt_points;
  }
  if (points.empty()) {
    std::printf("recovery frame=%d event=reacquire_skipped fit=0.0000 score=0.0000 reason=no_prompt\n",
                frame_index);
    return false;
  }

  try {
    sam2->set_image(frame.rgb.data(), frame.width, frame.height);
    const std::vector<uint8_t> mask = sam2->segment(points);
    if (mask.size() != frame.depth.size()) {
      std::printf("recovery frame=%d event=reacquire_skipped fit=0.0000 score=0.0000 reason=mask_size\n",
                  frame_index);
      return false;
    }
    std::size_t pixels = 0;
    std::size_t valid_depth = 0;
    for (std::size_t i = 0; i < mask.size(); ++i) {
      if (mask[i] != 0) {
        ++pixels;
        if (frame.depth[i] > 0.0f) {
          ++valid_depth;
        }
      }
    }
    const double depth_ratio =
        pixels > 0 ? static_cast<double>(valid_depth) / static_cast<double>(pixels) : 0.0;
    std::printf("recovery frame=%d event=reacquire_mask fit=0.0000 score=0.0000 pixels=%zu depth=%.3f\n",
                frame_index, pixels, depth_ratio);
    if (!fp::reacquire_mask_ok(pixels, valid_depth, frame.width, frame.height)) {
      return false;
    }

    const fp::PoseResult pose = estimator->register_frame(frame, mask);
    ensure_finite_pose(pose, "reacquire register");
    const float z = pose.pose[11];
    bool center_ok = false;
    if (mesh_box.valid) {
      fp::PromptPoint center;
      center_ok = fp::project_center_prompt(pose.pose.data(), frame.k, mesh_box.center,
                                            frame.width, frame.height, &center);
    }
    bool pose_ok = fp::reacquire_pose_ok(z, mesh_box.valid, center_ok);
    const char* reject_reason = pose_ok ? nullptr : "pose";
    float check_fit = 0.0f;
    if (pose_ok) {
      estimator->set_pose(pose.pose);
      const fp::PoseResult check = estimator->track(frame, 0);
      ensure_finite_pose(check, "reacquire check");
      check_fit = check.fit;
      if (!fp::reacquire_fit_ok(check_fit, app->recovery.config().s_ok)) {
        pose_ok = false;
        reject_reason = "fit";
      }
    }
    if (!pose_ok) {
      std::printf("recovery frame=%d event=global_rejected fit=%.4f score=%.4f z=%.3f reason=%s\n",
                  frame_index, check_fit, pose.score, z, reject_reason);
      return false;
    }

    app->pose = pose;
    app->pose.fit = check_fit;
    app->current_fit = check_fit;
    app->has_pose = true;
    app->has_last_good = true;
    app->last_good = app->pose;
    app->mask_prompt_points =
        fp::make_mask_prompt_points(mask, frame.width, frame.height, 5);
    app->health = fp::Health::kHealthy;
    app->recovery.reset_healthy();
    std::printf("recovery frame=%d event=global_accepted fit=%.4f score=%.4f\n",
                frame_index, check_fit, pose.score);
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "reacquire failed (frame %d): %s\n", frame_index, e.what());
    return false;
  }
}

std::string format_hud(const App& app, double fps_ema) {
  char hud[1024];
  const char* state = "SELECT_POINTS";
  if (app.state == State::kRegister) state = "REGISTER";
  else if (app.state == State::kTracking) state = "TRACKING";
  const fp::PoseResult& shown = app.has_last_good ? app.last_good : app.pose;
  const double lost_s = app.recovery.lost_frames_elapsed() / 30.0;
  std::snprintf(hud, sizeof(hud),
                "state: %s\nhealth: %s\nfps: %.1f\ntrack: %.1f ms\nfit: %.3f\n"
                "enc: %.1f ms\ndec: %.1f ms\nregister: %.1f ms\nscore: %.3f\n"
                "t=(%.3f %.3f %.3f)\nlost: %d f (%.1fs)  next: %d f\n%s",
                state, fp::health_name(app.health), fps_ema, app.track_ms, app.current_fit,
                app.encoder_ms, app.decoder_ms, app.register_ms, shown.score,
                shown.pose[3], shown.pose[7], shown.pose[11],
                app.recovery.lost_frames_elapsed(), lost_s,
                app.recovery.frames_until_attempt(), app.status.c_str());
  return hud;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const Args args = parse_args(argc, argv);

    std::unique_ptr<fp::RsCamera> camera;
    std::unique_ptr<fp::SceneSource> replay;
    int stream_width = args.width;
    int stream_height = args.height;
    if (!args.replay.empty()) {
      replay = std::make_unique<fp::SceneSource>(args.replay, args.num_frames);
      stream_width = replay->width();
      stream_height = replay->height();
      std::printf("replay: %s (%dx%d)\n", args.replay.c_str(), stream_width, stream_height);
    } else {
      camera = std::make_unique<fp::RsCamera>(args.width, args.height, args.fps);
      std::printf("camera: %s\n", camera->device_name().c_str());
    }
    std::printf("loading SAM2 TensorRT engines...\n");
    fp::Sam2Seg sam2(args.sam2_encoder, args.sam2_decoder);
    std::printf("SAM2 engines ready\n");

    fp::FpOptions fp_options;
    fp_options.mesh = args.mesh;
    fp_options.refine_onnx = args.refine;
    fp_options.score_onnx = args.score;
    fp_options.engine_cache_dir = args.cache;
    fp_options.width = stream_width;
    fp_options.height = stream_height;
    fp_options.n_hypotheses = args.n_hypotheses;
    fp_options.batch_size = args.batch_size;
    fp_options.refine_iters = args.refine_iters;
    fp_options.track_iters = args.track_iters;
    fp_options.precision = args.precision;
    fp_options.mesh_unit_scale = args.mesh_scale;
    fp_options.compute_track_fit = args.track_fit;
    std::printf("creating FoundationPose estimator (mesh + engines)...\n");
    fp::FpEstimator estimator(fp_options);
    std::printf("estimator ready\n");
    std::printf("preparing TensorRT contexts (this can take a while on first run)...\n");
    estimator.prepare();
    std::printf("TensorRT contexts ready\n");

    std::string vis_mesh = args.vis_mesh;
    if (vis_mesh.empty()) {
      vis_mesh = args.mesh == "obj/box/box.ply" ? "obj/box/box.obj" : args.mesh;
    }
    fp::MeshBox mesh_box = fp::load_mesh_box(vis_mesh);
    if (mesh_box.valid && args.mesh_scale != 1.0f) {
      for (int i = 0; i < 3; ++i) {
        mesh_box.center[i] *= args.mesh_scale;
        mesh_box.half_extents[i] *= args.mesh_scale;
      }
      mesh_box.max_extent *= args.mesh_scale;
    }
    if (!mesh_box.valid) {
      std::printf("warning: could not compute mesh bounding box "
                  "(pass --vis-mesh <obj> when --mesh is a PLY)\n");
    }

    App app;
    fp::RecoveryConfig recovery_config;
    recovery_config.s_ok = args.s_ok;
    recovery_config.s_lost = args.s_lost;
    recovery_config.lost_frames = args.lost_frames;
    recovery_config.recover_frames = args.recover_frames;
    recovery_config.retry_iters = args.retry_iters;
    recovery_config.reacquire_delay_frames = args.reacquire_delay_frames;
    recovery_config.reacquire_period_frames = args.reacquire_period_frames;
    recovery_config.lost_timeout_frames = args.lost_timeout_frames;
    app.recovery = fp::TrackRecovery(recovery_config);
    if (args.has_box) {
      app.pending_box = args.box;
      app.pending_register = true;
    }
    double last_display = now_ms();
    double fps_ema = 0.0;
    const char* window = "FoundationPose D455F";
    if (!args.headless) {
      cv::namedWindow(window, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
      cv::resizeWindow(window, 1280, 960);
      cv::setMouseCallback(window, on_mouse, &app);
    }
    auto ui_show = [&](const cv::Mat& image) {
      if (!args.headless) cv::imshow(window, image);
    };
    auto ui_key = [&](int delay) -> int { return args.headless ? -1 : cv::waitKey(delay); };
    auto ui_alive = [&]() { return args.headless ? true : window_alive(window); };

    auto log_replay = [&](int idx, fp::Health health, float fit, const fp::PoseResult& shown) {
      if (args.replay.empty() || idx < 0) return;
      std::printf("replay frame=%d health=%s fit=%.4f pose=", idx,
                  fp::health_name(health), fit);
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          std::printf("%.6f ", shown.pose[r * 4 + c]);
        }
      }
      std::printf("%.6f %.6f %.6f\n", shown.pose[3], shown.pose[7], shown.pose[11]);
      std::fflush(stdout);
    };

    int tracked_frames = 0;
    while (true) {
      if (app.state == State::kRegister) {
        cv::Mat bgr = frame_to_bgr(app.select_frame);
        cv::putText(bgr, "Registering...", cv::Point(10, 24), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                    cv::Scalar(0, 255, 255), 2);
        ui_show(bgr);
        ui_key(1);
        if (!ui_alive()) break;

        try {
          std::array<float, 3> ious = app.prompt_ious;
          std::vector<uint8_t> mask;
          if (app.use_ready_mask) {
            mask = app.current_mask;
          } else {
            const double t_enc = now_ms();
            sam2.set_image(app.select_frame.rgb.data(), app.select_frame.width,
                           app.select_frame.height);
            app.encoder_ms = now_ms() - t_enc;
            const double t_dec = now_ms();
            mask = sam2.segment(app.pending_box, &ious);
            app.decoder_ms = now_ms() - t_dec;
          }

          int pixels = 0;
          for (uint8_t v : mask) pixels += v != 0;
          if (pixels < kMinMaskPixels) {
            app.state = State::kSelectPoints;
            if (app.use_ready_mask) {
              app.mask_ready = false;
              app.points_dirty = true;
              app.status = "mask too small (" + std::to_string(pixels) +
                           "px), adjust points";
            } else {
              clear_selection(&app);
              app.status = "mask too small (" + std::to_string(pixels) +
                           "px), click the object";
            }
            continue;
          }
          const double t_reg = now_ms();
          app.pose = estimator.register_frame(app.select_frame, mask);
          ensure_finite_pose(app.pose, "register");
          app.register_ms = now_ms() - t_reg;
          std::printf("sam2_enc=%.1f sam2_dec=%.1f register=%.1f score=%.4f mask_px=%d iou=(%.3f,%.3f,%.3f) t=(%.3f %.3f %.3f)\n",
                      app.encoder_ms, app.decoder_ms, app.register_ms, app.pose.score, pixels,
                      ious[0], ious[1], ious[2], app.pose.pose[3], app.pose.pose[7],
                      app.pose.pose[11]);
          print_register_diagnostics(app.select_frame, mask, app.pose);
          app.has_last_good = true;
          app.last_good = app.pose;
          app.mask_prompt_points = fp::make_mask_prompt_points(
              mask, app.select_frame.width, app.select_frame.height, 5);
          app.health = fp::Health::kHealthy;
          app.recovery.reset_healthy();
          app.has_pose = true;
          app.state = State::kTracking;
          app.current_fit = 0.0f;
          log_replay(app.select_frame_index, fp::Health::kHealthy, 0.0f, app.pose);
          clear_selection(&app);
          last_display = now_ms();
          fps_ema = 0.0;
        } catch (const std::exception& e) {
          app.state = State::kSelectPoints;
          if (!app.use_ready_mask) {
            clear_selection(&app);
          }
          app.status = e.what();
          std::fprintf(stderr, "register failed: %s\n", e.what());
        }
        continue;
      }

      fp::CameraFrame frame;
      bool got = false;
      if (camera) {
        got = camera->grab(&frame);
      } else {
        got = replay->grab(&frame);
        if (!got) break;
      }
      if (!got) {
        const int key = ui_key(1);
        if (key == 'q' || key == 'Q') break;
        if (!ui_alive()) break;
        continue;
      }
      const int frame_index = app.frame_counter++;
      app.image_width = frame.width;
      app.image_height = frame.height;

      if (app.state == State::kSelectPoints) {
        // Live preview until the first click; that click freezes this frame.
        if (!app.frozen) {
          app.live_frame = frame;
          app.live_frame_valid = true;
          app.live_frame_index = frame_index;
        }

        try {
          if (app.frozen && app.need_encoding) {
            const double t_enc = now_ms();
            sam2.set_image(app.select_frame.rgb.data(), app.select_frame.width,
                           app.select_frame.height);
            app.encoder_ms = now_ms() - t_enc;
            app.need_encoding = false;
            app.points_dirty = true;
          }
          if (app.frozen && app.points_dirty && !app.points.empty()) {
            std::array<float, 3> ious{};
            const double t_dec = now_ms();
            app.current_mask = sam2.segment(app.points, &ious);
            app.decoder_ms = now_ms() - t_dec;
            app.prompt_ious = ious;
            app.points_dirty = false;
            int pixels = 0;
            for (uint8_t v : app.current_mask) pixels += v != 0;
            app.mask_ready = pixels >= kMinMaskPixels;
            if (app.mask_ready) {
              app.status.clear();
            } else {
              app.status = "mask too small (" + std::to_string(pixels) +
                           "px), add points or undo";
            }
          }
        } catch (const std::exception& e) {
          clear_selection(&app);
          app.status = std::string("sam2 failed: ") + e.what();
          std::fprintf(stderr, "sam2 failed: %s\n", e.what());
        }

        if (app.points.empty()) {
          app.current_mask.clear();
          app.mask_ready = false;
        }

        const double display_now = now_ms();
        const double inst_fps = 1000.0 / std::max(1.0, display_now - last_display);
        last_display = display_now;
        fps_ema = fps_ema == 0.0 ? inst_fps : 0.9 * fps_ema + 0.1 * inst_fps;

        cv::Mat bgr = frame_to_bgr(app.frozen ? app.select_frame : frame);
        if (app.mask_ready && app.current_mask.size() == static_cast<size_t>(bgr.total())) {
          cv::Mat overlay = bgr.clone();
          const cv::Mat mask(bgr.rows, bgr.cols, CV_8UC1, app.current_mask.data());
          overlay.setTo(cv::Scalar(0, 255, 0), mask);
          cv::addWeighted(overlay, 0.35, bgr, 0.65, 0.0, bgr);
        }
        for (const fp::PromptPoint& point : app.points) {
          const cv::Scalar color =
              point.label == 1 ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
          cv::circle(bgr, cv::Point(cvRound(point.x), cvRound(point.y)), 6, color, -1);
        }
        cv::putText(bgr, "L-click: + | R-click: - | Enter: register | U: undo | R: reset",
                    cv::Point(10, 24), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0, 255, 255), 2);
        if (!app.status.empty()) {
          draw_text_lines(bgr, app.status, cv::Point(10, 50), 0.6, cv::Scalar(0, 0, 255));
        }
        draw_text_lines(bgr, format_hud(app, fps_ema), cv::Point(10, 80), 0.6,
                        cv::Scalar(0, 255, 255));
        ui_show(bgr);
        const int key = ui_key(1);
        if (key == 'q' || key == 'Q') break;
        if (key == 13 || key == 32) {
          if (app.mask_ready) {
            app.use_ready_mask = true;
            app.pending_register = true;
          } else {
            app.status = "click the object first / mask too small";
          }
        }
        if (key == 'u' || key == 'U' || key == 8) {
          if (!app.points.empty()) {
            app.points.pop_back();
            app.points_dirty = true;
            app.mask_ready = false;
            if (app.points.empty()) {
              app.current_mask.clear();
              app.frozen = false;
              app.need_encoding = false;
              app.status = "click the object to add a point";
            }
          }
        }
        if (key == 'r' || key == 'R') {
          clear_selection(&app);
        }
        if (key == 27) {
          clear_selection(&app);
          if (app.has_pose) {
            app.state = State::kTracking;
          } else {
            break;
          }
        }
        if (!ui_alive()) break;
        if (app.pending_register) {
          if (!app.frozen) {
            app.select_frame = app.live_frame;
            app.select_frame_index = app.live_frame_index;
            app.frozen = true;
            app.use_ready_mask = false;  // --box path: SAM2 runs in the register step
          }
          app.pending_register = false;
          app.state = State::kRegister;
        }
        continue;
      }

      bool pose_valid = true;
      const bool retry = app.recovery.health() != fp::Health::kHealthy;
      std::string track_error;
      try {
        if (retry && app.has_last_good) {
          estimator.set_pose(app.last_good.pose);
        }
        const double t0 = now_ms();
        const fp::PoseResult tracked =
            estimator.track(frame, retry ? app.recovery.retry_iters() : -1);
        ensure_finite_pose(tracked, "track");
        app.pose = tracked;
        app.track_ms = now_ms() - t0;
      } catch (const std::exception& e) {
        pose_valid = false;
        track_error = e.what();
        std::fprintf(stderr, "track failed (frame %d): %s\n", frame_index, e.what());
      }

      app.current_fit = pose_valid && std::isfinite(app.pose.fit) ? app.pose.fit : 0.0f;
      if (args.track_fit && pose_valid && app.has_last_good) {
        bool plausible = fp::pose_jump_ok(app.last_good.pose.data(), app.pose.pose.data());
        if (plausible && mesh_box.valid) {
          fp::PromptPoint center;
          plausible = fp::project_center_prompt(app.pose.pose.data(), frame.k, mesh_box.center,
                                                frame.width, frame.height, &center);
        }
        if (!plausible) {
          app.current_fit = 0.0f;
        }
      }
      if (args.track_fit) {
        app.recovery.observe(app.current_fit, pose_valid);
        const fp::Health prev_health = app.health;
        app.health = app.recovery.health();
        if (app.recovery.accept_pose()) {
          app.has_pose = true;
          app.has_last_good = true;
          app.last_good = app.pose;
        }
        if (app.health != prev_health) {
          if (app.health == fp::Health::kSuspect) {
            std::printf("recovery frame=%d event=suspect fit=%.4f score=0.0000\n", frame_index,
                        app.current_fit);
          } else if (app.health == fp::Health::kLost) {
            std::printf("recovery frame=%d event=lost fit=%.4f score=0.0000\n", frame_index,
                        app.current_fit);
          } else if (app.health == fp::Health::kHealthy) {
            std::printf("recovery frame=%d event=recovered fit=%.4f score=0.0000\n", frame_index,
                        app.current_fit);
          }
        }
      } else if (pose_valid) {
        app.health = fp::Health::kHealthy;
        app.has_pose = true;
        app.has_last_good = true;
        app.last_good = app.pose;
      } else {
        app.has_pose = false;
        clear_selection(&app);
        app.status = std::string("track failed: ") + track_error;
        app.state = State::kSelectPoints;
        continue;
      }

      if (app.recovery.attempt_global()) {
        std::printf("recovery frame=%d event=global_attempt fit=%.4f score=0.0000\n", frame_index,
                    app.current_fit);
        if (!args.headless) {
          cv::Mat bgr = frame_to_bgr(frame);
          cv::putText(bgr, "REACQUIRING...", cv::Point(10, 24), cv::FONT_HERSHEY_SIMPLEX,
                      0.8, cv::Scalar(0, 255, 255), 2);
          cv::imshow(window, bgr);
          cv::waitKey(1);
        }
        attempt_reacquire(&app, frame, frame_index, &estimator, &sam2, mesh_box);
      }

      if (app.recovery.fallback_manual()) {
        std::printf("recovery frame=%d event=fallback_manual fit=%.4f score=0.0000\n",
                    frame_index, app.current_fit);
        clear_selection(&app);
        app.status = "lost: click the object to re-register";
        app.state = State::kSelectPoints;
        continue;
      }

      cv::Mat bgr = frame_to_bgr(frame);
      const double display_now = now_ms();
      const double inst_fps = 1000.0 / std::max(1.0, display_now - last_display);
      last_display = display_now;
      fps_ema = fps_ema == 0.0 ? inst_fps : 0.9 * fps_ema + 0.1 * inst_fps;

      if (++tracked_frames % 30 == 0) {
        std::printf("track ms=%.1f fps=%.1f fit=%.3f\n", app.track_ms, fps_ema,
                    app.current_fit);
      }

      if (!args.replay.empty()) {
        const fp::PoseResult& shown = app.has_last_good ? app.last_good : app.pose;
        log_replay(frame_index, app.health, app.current_fit, shown);
      }

      const bool draw_good = app.health == fp::Health::kHealthy && app.has_pose;
      const float* draw_pose =
          draw_good || !app.has_last_good ? app.pose.pose.data() : app.last_good.pose.data();
      const cv::Scalar overlay_color =
          draw_good ? cv::Scalar(0, 255, 0) : cv::Scalar(160, 160, 160);
      fp::draw_pose_overlay(bgr, draw_pose, frame.k, mesh_box, format_hud(app, fps_ema),
                            overlay_color, draw_good);
      ui_show(bgr);
      const int key = ui_key(1);
      if (key == 'q' || key == 'Q') break;
      if (key == 'r' || key == 'R') {
        clear_selection(&app);
        app.state = State::kSelectPoints;
        app.status = "left-click + / right-click -";
      }
      if (!ui_alive()) break;
    }
    return 0;
  } catch (const std::exception& e) {
    std::string msg = e.what();
    if (msg.find("engine file") != std::string::npos) {
      msg += " (hint: run deploy/sam2/export_sam2_onnx.py, then deploy/cpp/scripts/build_sam2_engines.sh)";
    }
    std::fprintf(stderr, "error: %s\n", msg.c_str());
    return 1;
  }
}
