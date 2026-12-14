#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include "realsense_camera.h"

namespace fp {

// Replays a PNG scene directory: rgb/*.png (sorted) + depth/<same name>
// (uint16 mm or float32 m) + cam_K.txt — the same layout as fp_pipeline --scene.
class SceneSource {
 public:
  SceneSource(const std::string& dir, int max_frames);

  int width() const { return width_; }
  int height() const { return height_; }
  const std::array<float, 9>& k() const { return k_; }
  bool grab(CameraFrame* out);

 private:
  std::string dir_;
  std::vector<std::string> rgb_paths_;
  std::array<float, 9> k_{};
  int width_ = 0;
  int height_ = 0;
  std::size_t next_ = 0;
};

}  // namespace fp
