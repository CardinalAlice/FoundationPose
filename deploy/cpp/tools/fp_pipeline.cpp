#include <foundation_pose_nvidia/c_api.h>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Options {
  std::string mesh;
  std::string refine;
  std::string score;
  std::string frames;
  std::string scene;
  std::string out;
  std::string cache;
  std::string vis;
  std::string precision = "tf32";
  int n_hypotheses = 252;
  int batch_size = 63;
  int refine_iters = 5;
  int track_iters = 2;
  int num_frames = 5;
  int display_ms = 1;
  bool display = false;
  bool no_save = false;
  bool recovery_selftest = false;
};

struct FrameData {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> rgb;
  std::vector<float> depth;
  std::vector<std::uint8_t> mask;
};

struct MeshBox {
  bool valid = false;
  float center[3] = {};
  float axes[3][3] = {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
  float half_extents[3] = {};
  float max_extent = 0.0f;
};

void usage(const char* exe) {
  std::fprintf(stderr,
               "usage: %s --mesh <cad> --refine <onnx> --score <onnx> "
               "(--scene <dir> [--num-frames N] | --frames <raw-dir>) [--out <dir>] [--vis <dir>] "
               "[--display] [--display-ms N] [--no-save] [--cache <dir>] "
               "[--precision tf32|fp16|fp32] [--n-hypotheses N] "
               "[--batch-size N] [--refine-iters N] [--track-iters N] "
               "[--recovery-selftest]\n",
               exe);
}

Options parseArgs(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
      return argv[++i];
    };
    if (arg == "--mesh") o.mesh = value();
    else if (arg == "--refine") o.refine = value();
    else if (arg == "--score") o.score = value();
    else if (arg == "--frames") o.frames = value();
    else if (arg == "--scene") o.scene = value();
    else if (arg == "--out") o.out = value();
    else if (arg == "--cache") o.cache = value();
    else if (arg == "--vis") o.vis = value();
    else if (arg == "--precision") o.precision = value();
    else if (arg == "--n-hypotheses") o.n_hypotheses = std::stoi(value());
    else if (arg == "--batch-size") o.batch_size = std::stoi(value());
    else if (arg == "--refine-iters") o.refine_iters = std::stoi(value());
    else if (arg == "--track-iters") o.track_iters = std::stoi(value());
    else if (arg == "--num-frames") o.num_frames = std::stoi(value());
    else if (arg == "--display") o.display = true;
    else if (arg == "--display-ms") o.display_ms = std::stoi(value());
    else if (arg == "--no-save") o.no_save = true;
    else if (arg == "--recovery-selftest") o.recovery_selftest = true;
    else throw std::runtime_error("unknown argument: " + arg);
  }
  if (o.mesh.empty() || o.refine.empty() || o.score.empty() ||
      (!o.no_save && !o.recovery_selftest && o.out.empty())) {
    throw std::runtime_error("missing required arguments");
  }
  if (o.scene.empty() == o.frames.empty()) {
    throw std::runtime_error("specify exactly one of --scene or --frames");
  }
  return o;
}

std::vector<std::uint8_t> readU8(const std::string& path, std::size_t count) {
  std::vector<std::uint8_t> data(count);
  std::ifstream f(path, std::ios::binary);
  if (!f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(count))) {
    throw std::runtime_error("cannot read " + path);
  }
  return data;
}

std::vector<float> readF32(const std::string& path, std::size_t count) {
  std::vector<float> data(count);
  std::ifstream f(path, std::ios::binary);
  if (!f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(count * sizeof(float)))) {
    throw std::runtime_error("cannot read " + path);
  }
  return data;
}

std::string framePath(const std::string& dir, const char* kind, int i) {
  char name[64];
  std::snprintf(name, sizeof(name), "%s_%06d.bin", kind, i);
  return dir + "/" + name;
}

std::vector<std::string> listPngs(const std::string& dir) {
  std::vector<std::string> files;
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".png") {
      files.push_back(entry.path().string());
    }
  }
  std::sort(files.begin(), files.end());
  return files;
}

std::array<float, 9> readKText(const std::string& path) {
  std::array<float, 9> k{};
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  for (float& v : k) f >> v;
  if (!f) throw std::runtime_error("invalid intrinsics file " + path);
  return k;
}

FrameData loadRawFrame(const std::string& dir, int i, int width, int height, bool need_mask) {
  FrameData frame;
  frame.width = width;
  frame.height = height;
  frame.rgb = readU8(framePath(dir, "rgb", i), static_cast<std::size_t>(width) * height * 3);
  frame.depth = readF32(framePath(dir, "depth", i), static_cast<std::size_t>(width) * height);
  if (need_mask) {
    frame.mask = readU8(framePath(dir, "mask", i), static_cast<std::size_t>(width) * height);
  }
  return frame;
}

FrameData loadSceneFrame(const std::string& scene, const std::string& rgb_path, bool need_mask) {
  FrameData frame;
  cv::Mat image = cv::imread(rgb_path, cv::IMREAD_UNCHANGED);
  if (image.empty()) throw std::runtime_error("cannot read " + rgb_path);
  cv::Mat rgb;
  if (image.channels() == 4) {
    cv::cvtColor(image, rgb, cv::COLOR_BGRA2RGB);
  } else if (image.channels() == 3) {
    cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);
  } else if (image.channels() == 1) {
    cv::cvtColor(image, rgb, cv::COLOR_GRAY2RGB);
  } else {
    throw std::runtime_error("unsupported RGB channel count in " + rgb_path);
  }
  if (!rgb.isContinuous()) rgb = rgb.clone();
  frame.width = rgb.cols;
  frame.height = rgb.rows;
  frame.rgb.assign(rgb.data, rgb.data + rgb.total() * 3);

  const std::string name = fs::path(rgb_path).filename().string();
  const std::string depth_path = (fs::path(scene) / "depth" / name).string();
  cv::Mat depth = cv::imread(depth_path, cv::IMREAD_UNCHANGED);
  if (depth.empty()) throw std::runtime_error("cannot read " + depth_path);
  cv::Mat depth_f;
  if (depth.type() == CV_16U) {
    depth.convertTo(depth_f, CV_32F, 1e-3);
  } else if (depth.type() == CV_32F) {
    depth_f = depth;
  } else {
    throw std::runtime_error("unsupported depth format in " + depth_path);
  }
  frame.depth.assign(depth_f.ptr<float>(), depth_f.ptr<float>() + depth_f.total());
  for (float& d : frame.depth) {
    if (d < 0.001f) d = 0.0f;
  }

  if (need_mask) {
    const std::string mask_path = (fs::path(scene) / "masks" / name).string();
    cv::Mat mask = cv::imread(mask_path, cv::IMREAD_GRAYSCALE);
    if (mask.empty()) throw std::runtime_error("cannot read " + mask_path);
    frame.mask.resize(mask.total());
    for (std::size_t i = 0; i < frame.mask.size(); ++i) {
      frame.mask[i] = mask.data[i] > 0 ? 255 : 0;
    }
  }
  return frame;
}

MeshBox loadMeshBox(const std::string& path) {
  MeshBox box;
  if (fs::path(path).extension() != ".obj") return box;
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open mesh " + path);

  std::vector<Eigen::Vector3f> points;
  std::string line;
  while (std::getline(f, line)) {
    if (line.size() < 3 || line[0] != 'v' || (line[1] != ' ' && line[1] != '\t')) continue;
    std::istringstream is(line.substr(2));
    float x, y, z;
    if (!(is >> x >> y >> z)) continue;
    points.emplace_back(x, y, z);
  }
  if (points.empty()) return box;

  Eigen::Vector3f mean = Eigen::Vector3f::Zero();
  for (const auto& p : points) mean += p;
  mean /= static_cast<float>(points.size());

  Eigen::Matrix3f cov = Eigen::Matrix3f::Zero();
  for (const auto& p : points) {
    const Eigen::Vector3f d = p - mean;
    cov.noalias() += d * d.transpose();
  }
  cov /= static_cast<float>(points.size());

  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(cov);
  if (solver.info() != Eigen::Success) return box;
  // Eigenvalues are ascending; use the largest-variance axis first.
  Eigen::Vector3f axes[3] = {solver.eigenvectors().col(2), solver.eigenvectors().col(1),
                             solver.eigenvectors().col(0)};
  if (axes[0].cross(axes[1]).dot(axes[2]) < 0.0f) axes[2] = -axes[2];

  float mn[3] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                 std::numeric_limits<float>::max()};
  float mx[3] = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                 std::numeric_limits<float>::lowest()};
  for (const auto& p : points) {
    const Eigen::Vector3f d = p - mean;
    for (int k = 0; k < 3; ++k) {
      const float proj = d.dot(axes[k]);
      mn[k] = std::min(mn[k], proj);
      mx[k] = std::max(mx[k], proj);
    }
  }

  Eigen::Vector3f center = mean;
  for (int k = 0; k < 3; ++k) {
    center += axes[k] * (0.5f * (mn[k] + mx[k]));
    box.half_extents[k] = 0.5f * (mx[k] - mn[k]);
    for (int c = 0; c < 3; ++c) box.axes[k][c] = axes[k][c];
  }
  for (int c = 0; c < 3; ++c) box.center[c] = center[c];
  box.max_extent = std::max({2.0f * box.half_extents[0], 2.0f * box.half_extents[1],
                             2.0f * box.half_extents[2]});
  box.valid = box.max_extent > 0.0f;
  return box;
}

fp_precision_t parsePrecision(const std::string& value) {
  if (value == "fp32") return FP_PRECISION_FP32;
  if (value == "tf32") return FP_PRECISION_TF32;
  if (value == "fp16") return FP_PRECISION_FP16;
  if (value == "bf16") return FP_PRECISION_BF16;
  throw std::runtime_error("unknown precision: " + value);
}

std::array<double, 6> poseTo6D(const float m[16]) {
  const double r00 = m[0], r10 = m[4], r20 = m[8], r21 = m[9], r22 = m[10];
  const double pitch = std::asin(std::clamp(-r20, -1.0, 1.0));
  const double roll = std::atan2(r21, r22);
  const double yaw = std::atan2(r10, r00);
  constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
  return {m[3], m[7], m[11], roll * kRadToDeg, pitch * kRadToDeg, yaw * kRadToDeg};
}

void writePose(const std::string& path, const fp_pose_result_t& pose) {
  std::ofstream f(path);
  f << std::setprecision(9);
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      f << pose.pose_row_major[r * 4 + c] << (c == 3 ? '\n' : ' ');
    }
  }
}

void transformPoint(const float m[16], const float p[3], float out[3]) {
  for (int r = 0; r < 3; ++r) {
    out[r] = m[r * 4 + 0] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3];
  }
}

bool projectPoint(const float k[9], const float p[3], cv::Point2f& uv) {
  if (p[2] <= 1e-6f) return false;
  uv.x = k[0] * p[0] / p[2] + k[2];
  uv.y = k[4] * p[1] / p[2] + k[5];
  return true;
}

void drawSegment(cv::Mat& image, const float k[9], const float p0[3], const float p1[3], const cv::Scalar& color) {
  cv::Point2f a, b;
  if (!projectPoint(k, p0, a) || !projectPoint(k, p1, b)) return;
  cv::line(image, a, b, color, 2, cv::LINE_AA);
}

cv::Mat makeVis(const FrameData& frame, const float pose[16], const std::array<float, 9>& k,
                const MeshBox& box, const std::array<double, 6>& p6, int index) {
  cv::Mat rgb(frame.height, frame.width, CV_8UC3, const_cast<std::uint8_t*>(frame.rgb.data()));
  cv::Mat vis;
  cv::cvtColor(rgb, vis, cv::COLOR_RGB2BGR);

  if (box.valid) {
    float transformed[8][3];
    for (int i = 0; i < 8; ++i) {
      float corner[3] = {box.center[0], box.center[1], box.center[2]};
      for (int k = 0; k < 3; ++k) {
        const float sign = (i & (1 << k)) ? 1.0f : -1.0f;
        for (int c = 0; c < 3; ++c) corner[c] += sign * box.half_extents[k] * box.axes[k][c];
      }
      transformPoint(pose, corner, transformed[i]);
    }
    for (int i = 0; i < 8; ++i) {
      for (int axis = 0; axis < 3; ++axis) {
        const int j = i ^ (1 << axis);
        if (j > i) drawSegment(vis, k.data(), transformed[i], transformed[j], cv::Scalar(0, 255, 0));
      }
    }
  }

  const float axis_len = std::max(0.05f, 0.5f * box.max_extent);
  const float origin[3] = {pose[3], pose[7], pose[11]};
  const float axes[3][3] = {
      {pose[0] * axis_len, pose[4] * axis_len, pose[8] * axis_len},
      {pose[1] * axis_len, pose[5] * axis_len, pose[9] * axis_len},
      {pose[2] * axis_len, pose[6] * axis_len, pose[10] * axis_len},
  };
  const cv::Scalar colors[3] = {cv::Scalar(0, 0, 255), cv::Scalar(0, 255, 0), cv::Scalar(255, 0, 0)};
  const char* labels[3] = {"X", "Y", "Z"};
  for (int a = 0; a < 3; ++a) {
    const float end[3] = {origin[0] + axes[a][0], origin[1] + axes[a][1], origin[2] + axes[a][2]};
    drawSegment(vis, k.data(), origin, end, colors[a]);
    cv::Point2f uv;
    if (projectPoint(k.data(), end, uv)) {
      cv::putText(vis, labels[a], uv, cv::FONT_HERSHEY_SIMPLEX, 0.6, colors[a], 2);
    }
  }

  char text[256];
  std::snprintf(text, sizeof(text), "frame %d  t=(%.3f %.3f %.3f) m  rpy=(%.1f %.1f %.1f) deg", index,
                p6[0], p6[1], p6[2], p6[3], p6[4], p6[5]);
  cv::putText(vis, text, cv::Point(10, 26), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 2);
  return vis;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parseArgs(argc, argv);

    std::string scene = opt.scene;
    std::vector<std::string> rgb_paths;
    int W = 0, H = 0, N = 0;
    std::array<float, 9> K{};

    if (!scene.empty()) {
      rgb_paths = listPngs((fs::path(scene) / "rgb").string());
      if (rgb_paths.empty()) throw std::runtime_error("no RGB frames found in " + scene);
      N = opt.num_frames > 0 ? std::min(opt.num_frames, static_cast<int>(rgb_paths.size()))
                             : static_cast<int>(rgb_paths.size());
      K = readKText((fs::path(scene) / "cam_K.txt").string());
    } else {
      int meta_frames = 0;
      std::ifstream meta(opt.frames + "/meta.txt");
      if (!meta) throw std::runtime_error("cannot open " + opt.frames + "/meta.txt");
      meta >> W >> H >> meta_frames;
      for (float& v : K) meta >> v;
      if (!meta || W <= 0 || H <= 0 || meta_frames <= 0) throw std::runtime_error("invalid meta.txt");
      N = opt.num_frames > 0 ? std::min(opt.num_frames, meta_frames) : meta_frames;
    }

    FrameData first = scene.empty() ? loadRawFrame(opt.frames, 0, W, H, true)
                                    : loadSceneFrame(scene, rgb_paths[0], true);
    W = first.width;
    H = first.height;

    fp_config_t cfg{};
    fp_default_config(&cfg);
    cfg.n_hypotheses = opt.n_hypotheses;
    cfg.batch_size = opt.batch_size;
    cfg.n_refine_iters = opt.refine_iters;
    cfg.n_track_iters = opt.track_iters;
    cfg.max_image_width = W;
    cfg.max_image_height = H;
    cfg.tensorrt_precision = static_cast<int>(parsePrecision(opt.precision));
    cfg.compute_track_fit = opt.recovery_selftest ? 1 : 0;

    fp_create_options_t create{};
    create.cad_path = opt.mesh.c_str();
    create.device_id = 0;
    create.mesh_unit_scale = 1.0f;
    create.refine_model_path = opt.refine.c_str();
    create.score_model_path = opt.score.c_str();
    create.engine_cache_dir = opt.cache.c_str();
    create.rendered_input_name = "A";
    create.observed_input_name = "B";
    create.refine_translation_output_name = "trans";
    create.refine_rotation_output_name = "rot";
    create.score_output_name = "score_logit";

    std::array<char, 4096> error{};
    fp_handle_t* handle = fp_create(&create, &cfg, error.data(), error.size());
    if (!handle) {
      std::fprintf(stderr, "fp_create failed: %s\n", error.data());
      return 1;
    }
    if (fp_prepare(handle, cfg.n_hypotheses, error.data(), error.size()) != 0) {
      std::fprintf(stderr, "fp_prepare failed: %s\n", error.data());
      fp_destroy(handle);
      return 1;
    }

    if (opt.recovery_selftest) {
      fp_image_view_t view{};
      view.width = first.width;
      view.height = first.height;
      view.rgb_u8 = first.rgb.data();
      view.depth_m = first.depth.data();
      view.mask_u8 = first.mask.data();
      view.k_row_major = K.data();

      fp_pose_result_t reg{};
      if (fp_register_frame(handle, &view, -1, -1, &reg, error.data(), error.size()) != 0) {
        std::fprintf(stderr, "selftest register failed: %s\n", error.data());
        fp_destroy(handle);
        return 1;
      }
      view.mask_u8 = nullptr;

      fp_pose_result_t visible{};
      if (fp_track_frame(handle, &view, 0, &visible, error.data(), error.size()) != 0) {
        std::fprintf(stderr, "selftest visible track failed: %s\n", error.data());
        fp_destroy(handle);
        return 1;
      }

      FrameData blank = first;
      std::fill(blank.depth.begin(), blank.depth.end(), 0.0f);
      fp_image_view_t blank_view = view;
      blank_view.depth_m = blank.depth.data();
      fp_pose_result_t blank_pose{};
      if (fp_track_frame(handle, &blank_view, 0, &blank_pose, error.data(), error.size()) != 0) {
        std::fprintf(stderr, "selftest blank track failed: %s\n", error.data());
        fp_destroy(handle);
        return 1;
      }

      std::printf("selftest fit_visible=%.4f fit_blank=%.4f\n", visible.fit, blank_pose.fit);
      if (!(visible.fit >= 0.5f && blank_pose.fit <= 0.1f)) {
        std::fprintf(stderr, "selftest fit separation FAILED\n");
        fp_destroy(handle);
        return 2;
      }
      std::printf("selftest register_fit=%.4f\n", reg.fit);
      if (reg.fit != 0.0f) {
        std::fprintf(stderr, "selftest register fit nonzero: %.4f\n", reg.fit);
        fp_destroy(handle);
        return 2;
      }
      std::printf("selftest fit_separation=OK\n");

      if (N < 2) {
        std::fprintf(stderr, "selftest requires at least 2 frames\n");
        fp_destroy(handle);
        return 1;
      }
      FrameData second = scene.empty() ? loadRawFrame(opt.frames, 1, W, H, false)
                                       : loadSceneFrame(scene, rgb_paths[1], false);
      fp_image_view_t second_view{};
      second_view.width = second.width;
      second_view.height = second.height;
      second_view.rgb_u8 = second.rgb.data();
      second_view.depth_m = second.depth.data();
      second_view.mask_u8 = nullptr;
      second_view.k_row_major = K.data();

      fp_pose_result_t pose_a{};
      if (fp_track_frame(handle, &second_view, -1, &pose_a, error.data(), error.size()) != 0) {
        std::fprintf(stderr, "selftest track A failed: %s\n", error.data());
        fp_destroy(handle);
        return 1;
      }
      if (fp_set_pose(handle, reg.pose_row_major, error.data(), error.size()) != 0) {
        std::fprintf(stderr, "selftest set_pose failed: %s\n", error.data());
        fp_destroy(handle);
        return 1;
      }
      fp_pose_result_t pose_b{};
      if (fp_track_frame(handle, &second_view, -1, &pose_b, error.data(), error.size()) != 0) {
        std::fprintf(stderr, "selftest track B failed: %s\n", error.data());
        fp_destroy(handle);
        return 1;
      }
      float rot_diff = 0.0f;
      float trans_diff = 0.0f;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          rot_diff = std::max(rot_diff, std::fabs(pose_a.pose_row_major[r * 4 + c] -
                                                  pose_b.pose_row_major[r * 4 + c]));
        }
        trans_diff = std::max(trans_diff, std::fabs(pose_a.pose_row_major[r * 4 + 3] -
                                                    pose_b.pose_row_major[r * 4 + 3]));
      }
      std::printf("selftest set_pose_rot=%.6f set_pose_trans=%.6f\n", rot_diff, trans_diff);
      if (rot_diff > 1e-3f || trans_diff > 1e-4f) {
        std::fprintf(stderr, "selftest set_pose determinism FAILED\n");
        fp_destroy(handle);
        return 2;
      }

      float perturbed[16];
      std::copy(std::begin(reg.pose_row_major), std::end(reg.pose_row_major), perturbed);
      perturbed[3] += 0.05f;
      perturbed[7] -= 0.03f;
      perturbed[11] += 0.02f;
      if (fp_set_pose(handle, perturbed, error.data(), error.size()) != 0) {
        std::fprintf(stderr, "selftest set_pose perturbed failed: %s\n", error.data());
        fp_destroy(handle);
        return 2;
      }
      fp_pose_result_t roundtrip{};
      if (fp_track_frame(handle, &second_view, 0, &roundtrip, error.data(), error.size()) != 0) {
        std::fprintf(stderr, "selftest roundtrip track failed: %s\n", error.data());
        fp_destroy(handle);
        return 2;
      }
      rot_diff = 0.0f;
      trans_diff = 0.0f;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          rot_diff = std::max(rot_diff, std::fabs(roundtrip.pose_row_major[r * 4 + c] -
                                                  perturbed[r * 4 + c]));
        }
        trans_diff = std::max(trans_diff, std::fabs(roundtrip.pose_row_major[r * 4 + 3] -
                                                    perturbed[r * 4 + 3]));
      }
      const float moved =
          std::fabs(roundtrip.pose_row_major[3] - pose_a.pose_row_major[3]);
      std::printf("selftest set_pose_roundtrip_rot=%.6f trans=%.6f moved=%.4f\n",
                  rot_diff, trans_diff, moved);
      if (rot_diff > 1e-3f || trans_diff > 1e-4f || moved < 0.02f) {
        std::fprintf(stderr, "selftest set_pose roundtrip FAILED\n");
        fp_destroy(handle);
        return 2;
      }

      char probe_err[256] = {0};
      const bool null_rejected =
          fp_set_pose(handle, nullptr, probe_err, sizeof(probe_err)) != 0;
      float nan_pose[16];
      std::copy(std::begin(reg.pose_row_major), std::end(reg.pose_row_major), nan_pose);
      nan_pose[3] = std::numeric_limits<float>::quiet_NaN();
      const bool nan_rejected =
          fp_set_pose(handle, nan_pose, probe_err, sizeof(probe_err)) != 0;
      float bad_r[16];
      std::copy(std::begin(reg.pose_row_major), std::end(reg.pose_row_major), bad_r);
      bad_r[0] = 2.0f;
      const bool bad_rot_rejected =
          fp_set_pose(handle, bad_r, probe_err, sizeof(probe_err)) != 0;
      std::printf("selftest set_pose_invalid null=%d nan=%d bad_rot=%d\n",
                  null_rejected ? 1 : 0, nan_rejected ? 1 : 0, bad_rot_rejected ? 1 : 0);
      if (!(null_rejected && nan_rejected && bad_rot_rejected)) {
        std::fprintf(stderr, "selftest set_pose invalid input rejection FAILED\n");
        fp_destroy(handle);
        return 2;
      }
      std::printf("selftest set_pose=OK\n");
      std::printf("recovery_selftest=PASS\n");
      fp_destroy(handle);
      return 0;
    }

    std::string pose_dir;
    std::ofstream pose6d;
    if (!opt.no_save) {
      pose_dir = opt.out + "/" + opt.precision;
      fs::create_directories(pose_dir);
      pose6d.open(opt.out + "/pose_6d.txt");
    }
    if (!opt.vis.empty()) fs::create_directories(opt.vis);
    const MeshBox box = loadMeshBox(opt.mesh);
    bool display = opt.display;
    bool window_ready = false;
    constexpr const char* kWindowName = "FoundationPose TRT";
    if (display) {
      std::printf("display: opening window '%s' at top-left; press any key in the window to exit\n",
                  kWindowName);
      std::fflush(stdout);
    }

    auto process = [&](int i, const FrameData& frame) {
      fp_image_view_t view{};
      view.width = frame.width;
      view.height = frame.height;
      view.rgb_u8 = frame.rgb.data();
      view.depth_m = frame.depth.data();
      view.mask_u8 = i == 0 ? frame.mask.data() : nullptr;
      view.k_row_major = K.data();

      fp_pose_result_t pose{};
      auto t0 = std::chrono::steady_clock::now();
      const int status = i == 0
                             ? fp_register_frame(handle, &view, -1, -1, &pose, error.data(), error.size())
                             : fp_track_frame(handle, &view, -1, &pose, error.data(), error.size());
      auto t1 = std::chrono::steady_clock::now();
      if (status != 0) throw std::runtime_error("frame " + std::to_string(i) + " failed: " + error.data());

      const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      const std::array<double, 6> p6 = poseTo6D(pose.pose_row_major);
      std::printf("frame=%d mode=%s ms=%.2f score=%.4f t=[%.4f %.4f %.4f] rpy_deg=[%.2f %.2f %.2f]\n", i,
                  i == 0 ? "register" : "track", ms, pose.score, p6[0], p6[1], p6[2], p6[3], p6[4], p6[5]);
      std::fflush(stdout);

      if (!opt.no_save) {
        char name[32];
        std::snprintf(name, sizeof(name), "%06d.txt", i);
        writePose(pose_dir + "/" + name, pose);

        pose6d << std::fixed << std::setprecision(6) << i;
        for (double v : p6) pose6d << ' ' << v;
        pose6d << '\n';
        pose6d.flush();
      }

      if (!opt.vis.empty() || display) {
        cv::Mat vis = makeVis(frame, pose.pose_row_major, K, box, p6, i);
        if (!opt.vis.empty()) {
          char img_name[32];
          std::snprintf(img_name, sizeof(img_name), "%06d.png", i);
          cv::imwrite(opt.vis + "/" + img_name, vis);
        }
        if (display) {
          try {
            if (!window_ready) {
              cv::namedWindow(kWindowName, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
              cv::resizeWindow(kWindowName, 1280, 960);
              cv::moveWindow(kWindowName, 80, 80);
              try {
                cv::setWindowProperty(kWindowName, cv::WND_PROP_TOPMOST, 1);
              } catch (const cv::Exception&) {
              }
              window_ready = true;
            }
            cv::imshow(kWindowName, vis);
            cv::waitKey(std::max(1, opt.display_ms));
          } catch (const cv::Exception& e) {
            std::fprintf(stderr, "display disabled: %s\n", e.what());
            display = false;
          }
        }
      }
    };

    process(0, first);
    for (int i = 1; i < N; ++i) {
      FrameData frame = scene.empty() ? loadRawFrame(opt.frames, i, W, H, false)
                                      : loadSceneFrame(scene, rgb_paths[i], false);
      process(i, frame);
    }

    if (display) {
      std::printf("display: finished; window '%s' stays open until a key is pressed\n", kWindowName);
      std::fflush(stdout);
      cv::waitKey(0);
    }
    fp_destroy(handle);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
