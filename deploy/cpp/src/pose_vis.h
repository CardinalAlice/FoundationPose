#pragma once

#include <array>
#include <opencv2/core.hpp>
#include <string>

namespace fp {

struct MeshBox {
  bool valid = false;
  float center[3] = {};
  float axes[3][3] = {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
  float half_extents[3] = {};
  float max_extent = 0.0f;
};

// Oriented bounding box from OBJ vertices (PCA), same convention as fp_pipeline.
MeshBox load_mesh_box(const std::string& path);

// Draws a 3D box + XYZ axes onto a BGR image and writes hud text at top-left.
void draw_pose_overlay(cv::Mat& bgr, const float pose[16], const std::array<float, 9>& k,
                       const MeshBox& box, const std::string& hud,
                       const cv::Scalar& color = cv::Scalar(0, 255, 0),
                       bool draw_axes = true);

}  // namespace fp
