#include <opencv2/opencv.hpp>

#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sam2_seg.h"

namespace {

struct Args {
  std::string encoder = "deploy/cpp/engines/sam2_encoder_fp16.plan";
  std::string decoder = "deploy/cpp/engines/sam2_decoder_fp16.plan";
  std::string rgb;
  std::string dump_mask;
  int width = 640;
  int height = 480;
  std::array<float, 4> box{};
  bool has_box = false;
  std::vector<fp::PromptPoint> points;
  bool has_points = false;
};

std::array<float, 4> parse_box(const std::string& text) {
  std::array<float, 4> box{};
  char extra = '\0';
  if (std::sscanf(text.c_str(), "%f,%f,%f,%f%c", &box[0], &box[1], &box[2], &box[3], &extra) != 4) {
    throw std::runtime_error("invalid --box (expected x1,y1,x2,y2): " + text);
  }
  for (float v : box) {
    if (!std::isfinite(v)) {
      throw std::runtime_error("invalid --box (values must be finite): " + text);
    }
  }
  if (!(box[0] < box[2] && box[1] < box[3])) {
    throw std::runtime_error("invalid --box (require x1<x2 and y1<y2): " + text);
  }
  return box;
}

// Parses "x,y" or "x,y,label"; label defaults to 1 (positive point).
fp::PromptPoint parse_prompt_point(const std::string& token) {
  auto bad = [&](const std::string& why) {
    return std::runtime_error("invalid --points entry '" + token + "': " + why);
  };

  std::vector<std::string> parts;
  size_t start = 0;
  while (true) {
    const size_t comma = token.find(',', start);
    parts.push_back(
        token.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  if (parts.size() != 2 && parts.size() != 3) {
    throw bad("expected x,y or x,y,label");
  }

  auto to_float = [&](const std::string& part) {
    char* end = nullptr;
    const float v = std::strtof(part.c_str(), &end);
    if (end == part.c_str() || *end != '\0') throw bad("'" + part + "' is not a number");
    if (!std::isfinite(v)) throw bad("coordinates must be finite");
    return v;
  };

  fp::PromptPoint p;
  p.x = to_float(parts[0]);
  p.y = to_float(parts[1]);
  if (parts.size() == 3) {
    char* end = nullptr;
    const long label = std::strtol(parts[2].c_str(), &end, 10);
    if (end == parts[2].c_str() || *end != '\0') {
      throw bad("'" + parts[2] + "' is not an integer label");
    }
    if (label != 0 && label != 1) {
      throw bad("label must be 0 (negative) or 1 (positive)");
    }
    p.label = static_cast<int>(label);
  }
  return p;
}

std::vector<fp::PromptPoint> parse_points(const std::string& text) {
  auto trim = [](std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())) != 0) {
      s.erase(s.begin());
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())) != 0) {
      s.pop_back();
    }
    return s;
  };

  std::vector<fp::PromptPoint> points;
  size_t start = 0;
  while (true) {
    const size_t semi = text.find(';', start);
    const std::string entry =
        trim(text.substr(start, semi == std::string::npos ? std::string::npos : semi - start));
    if (entry.empty()) {
      throw std::runtime_error("invalid --points (empty prompt entry): " + text);
    }
    if (points.size() >= static_cast<size_t>(fp::Sam2Seg::kMaxPromptPoints)) {
      throw std::runtime_error("invalid --points (at most " +
                               std::to_string(fp::Sam2Seg::kMaxPromptPoints) + " points): " + text);
    }
    points.push_back(parse_prompt_point(entry));
    if (semi == std::string::npos) break;
    start = semi + 1;
  }
  return points;
}

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
      return argv[++i];
    };
    if (arg == "--encoder") a.encoder = next();
    else if (arg == "--decoder") a.decoder = next();
    else if (arg == "--rgb") a.rgb = next();
    else if (arg == "--dump-mask") a.dump_mask = next();
    else if (arg == "--width") a.width = std::stoi(next());
    else if (arg == "--height") a.height = std::stoi(next());
    else if (arg == "--box") {
      a.box = parse_box(next());
      a.has_box = true;
    } else if (arg == "--points") {
      a.points = parse_points(next());
      a.has_points = true;
    } else {
      throw std::runtime_error("unknown argument: " + arg);
    }
  }
  if (a.rgb.empty() || a.dump_mask.empty()) {
    throw std::runtime_error(
        "usage: sam2_offline --rgb <raw rgb> --dump-mask <png> [--width W --height H] "
        "(--box x1,y1,x2,y2 | --points \"x1,y1[,label];...\")");
  }
  if (a.width <= 0 || a.height <= 0) {
    throw std::runtime_error("--width and --height must be positive");
  }
  if (!a.has_points && !a.has_box) {
    throw std::runtime_error("either --box or --points is required");
  }
  return a;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    std::ifstream in(args.rgb, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + args.rgb);
    std::vector<uint8_t> rgb(static_cast<size_t>(args.width) * args.height * 3);
    if (!in.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()))) {
      throw std::runtime_error("short RGB file: " + args.rgb);
    }

    fp::Sam2Seg sam2(args.encoder, args.decoder);
    sam2.set_image(rgb.data(), args.width, args.height);
    std::array<float, 3> ious{};
    const std::vector<uint8_t> mask =
        args.has_points ? sam2.segment(args.points, &ious) : sam2.segment(args.box, &ious);

    cv::Mat mask_img(args.height, args.width, CV_8UC1, const_cast<uint8_t*>(mask.data()));
    if (!cv::imwrite(args.dump_mask, mask_img)) {
      throw std::runtime_error("cannot write " + args.dump_mask);
    }
    std::printf("ious=%.4f,%.4f,%.4f mask_pixels=%zu\n", ious[0], ious[1], ious[2],
                static_cast<size_t>(cv::countNonZero(mask_img)));
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
