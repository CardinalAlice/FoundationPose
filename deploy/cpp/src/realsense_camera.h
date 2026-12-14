#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fp {

struct CameraFrame {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> rgb;   // HWC RGB, width*height*3
  std::vector<float> depth;   // HW meters, invalid = 0
  std::array<float, 9> k{};   // row-major intrinsics
};

class RsCamera {
 public:
  RsCamera(int width, int height, int fps);
  ~RsCamera();

  RsCamera(const RsCamera&) = delete;
  RsCamera& operator=(const RsCamera&) = delete;

  // Returns false on a timeout. Throws on stream/device errors.
  // Default timeout is short so a stalled camera cannot freeze a realtime loop.
  bool grab(CameraFrame* out, int timeout_ms = 1000);
  const std::string& device_name() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace fp
