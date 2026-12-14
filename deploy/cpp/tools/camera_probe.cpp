#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "realsense_camera.h"

namespace {

int parse_int(const std::string& option, const std::string& value) {
  try {
    size_t pos = 0;
    const int parsed = std::stoi(value, &pos);
    if (pos != value.size()) throw std::invalid_argument("trailing characters");
    return parsed;
  } catch (const std::exception&) {
    std::fprintf(stderr, "error: invalid integer '%s' for %s\n", value.c_str(), option.c_str());
    std::exit(2);
  }
}

}  // namespace

int main(int argc, char** argv) {
  int width = 640, height = 480, fps = 30;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto require_value = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "error: missing value for %s\n", arg.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--width") {
      width = parse_int(arg, require_value());
    } else if (arg == "--height") {
      height = parse_int(arg, require_value());
    } else if (arg == "--fps") {
      fps = parse_int(arg, require_value());
    } else {
      std::fprintf(stderr, "error: unknown argument '%s'\n", arg.c_str());
      return 2;
    }
  }
  if (width <= 0 || height <= 0 || fps <= 0) {
    std::fprintf(stderr, "error: width, height, and fps must be positive (got %dx%d @ %d fps)\n",
                 width, height, fps);
    return 2;
  }
  try {
    fp::RsCamera camera(width, height, fps);
    fp::CameraFrame frame;
    if (!camera.grab(&frame)) {
      std::fprintf(stderr, "timeout waiting for frames\n");
      return 1;
    }
    size_t valid = 0;
    float min_d = 1e9f, max_d = 0.0f;
    for (float d : frame.depth) {
      if (d > 0.0f) {
        ++valid;
        min_d = d < min_d ? d : min_d;
        max_d = d > max_d ? d : max_d;
      }
    }
    std::printf("device: %s\n", camera.device_name().c_str());
    std::printf("size: %dx%d\n", frame.width, frame.height);
    std::printf("K: [%.2f %.2f %.2f; %.2f %.2f %.2f; %.2f %.2f %.2f]\n",
                frame.k[0], frame.k[1], frame.k[2], frame.k[3], frame.k[4], frame.k[5],
                frame.k[6], frame.k[7], frame.k[8]);
    if (valid == 0) {
      std::printf("depth valid pixels: %zu / %zu, range: n/a\n", valid, frame.depth.size());
    } else {
      std::printf("depth valid pixels: %zu / %zu, range: %.3f..%.3f m\n", valid,
                  frame.depth.size(), min_d, max_d);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
