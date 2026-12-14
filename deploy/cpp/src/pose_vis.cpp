#include "pose_vis.h"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace fp {
namespace {

bool project_point(const std::array<float, 9>& k, const float p[3], cv::Point2f* uv) {
  if (p[2] <= 1e-6f) return false;
  uv->x = k[0] * p[0] / p[2] + k[2];
  uv->y = k[4] * p[1] / p[2] + k[5];
  return true;
}

void draw_segment(cv::Mat& image, const std::array<float, 9>& k, const float p0[3],
                  const float p1[3], const cv::Scalar& color) {
  cv::Point2f a, b;
  if (!project_point(k, p0, &a) || !project_point(k, p1, &b)) return;
  cv::line(image, a, b, color, 2, cv::LINE_AA);
}

void transform_point(const float m[16], const float p[3], float out[3]) {
  for (int r = 0; r < 3; ++r) {
    out[r] = m[r * 4 + 0] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3];
  }
}

}  // namespace

MeshBox load_mesh_box(const std::string& path) {
  MeshBox box;
  if (path.size() < 4 || path.substr(path.size() - 4) != ".obj") return box;
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open mesh " + path);

  std::vector<Eigen::Vector3f> points;
  std::string line;
  while (std::getline(f, line)) {
    if (line.size() < 2 || line[0] != 'v' || (line[1] != ' ' && line[1] != '\t')) continue;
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

void draw_pose_overlay(cv::Mat& bgr, const float pose[16], const std::array<float, 9>& k,
                       const MeshBox& box, const std::string& hud,
                       const cv::Scalar& color, bool draw_axes) {
  if (box.valid) {
    float transformed[8][3];
    for (int i = 0; i < 8; ++i) {
      float corner[3] = {box.center[0], box.center[1], box.center[2]};
      for (int axis = 0; axis < 3; ++axis) {
        const float sign = (i & (1 << axis)) ? 1.0f : -1.0f;
        for (int c = 0; c < 3; ++c) corner[c] += sign * box.half_extents[axis] * box.axes[axis][c];
      }
      transform_point(pose, corner, transformed[i]);
    }
    for (int i = 0; i < 8; ++i) {
      for (int axis = 0; axis < 3; ++axis) {
        const int j = i ^ (1 << axis);
        if (j > i) draw_segment(bgr, k, transformed[i], transformed[j], color);
      }
    }
  }

  if (draw_axes) {
    const float axis_len = std::max(0.05f, 0.5f * box.max_extent);
    const float origin[3] = {pose[3], pose[7], pose[11]};
    const float axes[3][3] = {
        {pose[0] * axis_len, pose[4] * axis_len, pose[8] * axis_len},
        {pose[1] * axis_len, pose[5] * axis_len, pose[9] * axis_len},
        {pose[2] * axis_len, pose[6] * axis_len, pose[10] * axis_len},
    };
    const cv::Scalar colors[3] = {cv::Scalar(0, 0, 255), cv::Scalar(0, 255, 0),
                                  cv::Scalar(255, 0, 0)};
    const char* labels[3] = {"X", "Y", "Z"};
    for (int a = 0; a < 3; ++a) {
      const float end[3] = {origin[0] + axes[a][0], origin[1] + axes[a][1],
                            origin[2] + axes[a][2]};
      draw_segment(bgr, k, origin, end, colors[a]);
      cv::Point2f uv;
      if (project_point(k, end, &uv)) {
        cv::putText(bgr, labels[a], uv, cv::FONT_HERSHEY_SIMPLEX, 0.6, colors[a], 2);
      }
    }
  }

  int y = 24;
  std::istringstream lines(hud);
  std::string line;
  while (std::getline(lines, line)) {
    cv::putText(bgr, line, cv::Point(10, y), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                cv::Scalar(0, 255, 255), 2);
    y += 24;
  }
}

}  // namespace fp
