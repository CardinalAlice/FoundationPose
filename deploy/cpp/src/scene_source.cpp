// Replay frame loader. Intentionally mirrors the scene loader in
// fp_pipeline.cpp; keep the two in sync if fixing loading issues.

#include "scene_source.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace fs = std::filesystem;

namespace fp {
namespace {

std::vector<std::string> list_pngs(const std::string& dir) {
  std::vector<std::string> files;
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".png") {
      files.push_back(entry.path().string());
    }
  }
  std::sort(files.begin(), files.end());
  return files;
}

std::array<float, 9> read_k(const std::string& path) {
  std::array<float, 9> k{};
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  for (float& v : k) f >> v;
  if (!f) throw std::runtime_error("invalid intrinsics file " + path);
  return k;
}

}  // namespace

SceneSource::SceneSource(const std::string& dir, int max_frames) : dir_(dir) {
  rgb_paths_ = list_pngs((fs::path(dir_) / "rgb").string());
  if (rgb_paths_.empty()) throw std::runtime_error("no RGB frames found in " + dir_);
  if (max_frames > 0 && static_cast<int>(rgb_paths_.size()) > max_frames) {
    rgb_paths_.resize(static_cast<std::size_t>(max_frames));
  }
  k_ = read_k((fs::path(dir_) / "cam_K.txt").string());
  const cv::Mat probe = cv::imread(rgb_paths_.front(), cv::IMREAD_UNCHANGED);
  if (probe.empty()) throw std::runtime_error("cannot read " + rgb_paths_.front());
  width_ = probe.cols;
  height_ = probe.rows;
}

bool SceneSource::grab(CameraFrame* out) {
  if (out == nullptr || next_ >= rgb_paths_.size()) return false;
  const std::string& rgb_path = rgb_paths_[next_++];
  const cv::Mat image = cv::imread(rgb_path, cv::IMREAD_UNCHANGED);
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
  if (rgb.cols != width_ || rgb.rows != height_) {
    throw std::runtime_error("frame size mismatch for " + rgb_path);
  }
  if (!rgb.isContinuous()) rgb = rgb.clone();
  out->width = rgb.cols;
  out->height = rgb.rows;
  out->rgb.assign(rgb.data, rgb.data + rgb.total() * 3);

  const std::string name = fs::path(rgb_path).filename().string();
  const cv::Mat depth =
      cv::imread((fs::path(dir_) / "depth" / name).string(), cv::IMREAD_UNCHANGED);
  if (depth.empty()) throw std::runtime_error("cannot read depth for " + name);
  if (depth.cols != rgb.cols || depth.rows != rgb.rows) {
    throw std::runtime_error("depth size mismatch for " + name);
  }
  cv::Mat depth_f;
  if (depth.type() == CV_16U) {
    depth.convertTo(depth_f, CV_32F, 1e-3);
  } else if (depth.type() == CV_32F) {
    depth_f = depth;
  } else {
    throw std::runtime_error("unsupported depth format for " + name);
  }
  out->depth.assign(depth_f.ptr<float>(), depth_f.ptr<float>() + depth_f.total());
  for (float& d : out->depth) {
    if (!(d >= 0.001f)) d = 0.0f;
  }
  out->k = k_;
  return true;
}

}  // namespace fp
