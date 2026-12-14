#include "realsense_camera.h"

#include <librealsense2/rs.hpp>

#include <cstring>
#include <stdexcept>

namespace fp {

struct RsCamera::Impl {
  rs2::pipeline pipe;
  rs2::align align{RS2_STREAM_COLOR};
  std::array<float, 9> k{};
  std::string name;
};

RsCamera::RsCamera(int width, int height, int fps) : impl_(new Impl) {
  rs2::config cfg;
  cfg.enable_stream(RS2_STREAM_COLOR, width, height, RS2_FORMAT_RGB8, fps);
  cfg.enable_stream(RS2_STREAM_DEPTH, width, height, RS2_FORMAT_Z16, fps);
  try {
    rs2::pipeline_profile profile = impl_->pipe.start(cfg);
    impl_->name = profile.get_device().get_info(RS2_CAMERA_INFO_NAME);
    auto color_profile = profile.get_stream(RS2_STREAM_COLOR).as<rs2::video_stream_profile>();
    const rs2_intrinsics intr = color_profile.get_intrinsics();
    impl_->k = {intr.fx, 0.0f, intr.ppx, 0.0f, intr.fy, intr.ppy, 0.0f, 0.0f, 1.0f};
    for (int i = 0; i < 5; ++i) {
      impl_->pipe.wait_for_frames();
    }
  } catch (const rs2::error& e) {
    throw std::runtime_error(std::string("RealSense error: ") + e.what());
  }
}

RsCamera::~RsCamera() {
  try {
    impl_->pipe.stop();
  } catch (const rs2::error&) {
  }
}

bool RsCamera::grab(CameraFrame* out, int timeout_ms) {
  if (out == nullptr) throw std::runtime_error("RsCamera::grab got null output");
  rs2::frameset frames;
  const bool got = impl_->pipe.poll_for_frames(&frames);
  if (!got) {
    try {
      frames = impl_->pipe.wait_for_frames(timeout_ms);
    } catch (const rs2::error& e) {
      const std::string msg = e.what();
      const bool timeout = e.get_type() == RS2_EXCEPTION_TYPE_COUNT &&
                           msg.find("didn't arrive within") != std::string::npos;
      if (timeout) return false;
      throw std::runtime_error(std::string("RealSense wait_for_frames failed: ") + msg);
    }
  }

  rs2::frameset aligned;
  try {
    aligned = impl_->align.process(frames);
  } catch (const rs2::error& e) {
    throw std::runtime_error(std::string("depth alignment failed: ") + e.what());
  }
  rs2::video_frame color = aligned.get_color_frame();
  rs2::depth_frame depth = aligned.get_depth_frame();
  if (!color || !depth) {
    throw std::runtime_error("aligned frameset is missing color or depth frame");
  }

  const int w = color.get_width();
  const int h = color.get_height();
  out->width = w;
  out->height = h;
  out->k = impl_->k;
  const size_t color_bytes = static_cast<size_t>(w) * h * 3;
  out->rgb.resize(color_bytes);
  std::memcpy(out->rgb.data(), color.get_data(), color_bytes);

  const uint16_t* depth_data = reinterpret_cast<const uint16_t*>(depth.get_data());
  out->depth.resize(static_cast<size_t>(w) * h);
  for (size_t i = 0; i < out->depth.size(); ++i) {
    out->depth[i] = depth_data[i] < 1 ? 0.0f : static_cast<float>(depth_data[i]) * 0.001f;
  }
  return true;
}

const std::string& RsCamera::device_name() const { return impl_->name; }

}  // namespace fp
