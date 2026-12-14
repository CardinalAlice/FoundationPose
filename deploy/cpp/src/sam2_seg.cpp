#include "sam2_seg.h"

#include <cuda_runtime_api.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#include "trt_runner.h"

namespace fp {
namespace {

constexpr int kImageSize = 1024;
constexpr int kMaskSize = 256;
constexpr int kNumMasks = 3;
constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};

void cuda_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

size_t static_bytes(const TensorDesc& t) {
  nvinfer1::Dims dims = t.dims;
  for (int32_t i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] < 0) throw std::runtime_error("engine tensor has dynamic dims: " + t.name);
  }
  return volume(dims) * sizeof(float);
}

void require_dims(const TensorDesc& t, std::initializer_list<int> expected, const char* label) {
  const nvinfer1::Dims& d = t.dims;
  bool ok = (d.nbDims == static_cast<int32_t>(expected.size()));
  int i = 0;
  if (ok) {
    for (int v : expected) {
      if (d.d[i++] != v) {
        ok = false;
        break;
      }
    }
  }
  if (!ok) {
    std::string want;
    for (int v : expected) {
      if (!want.empty()) want += ",";
      want += std::to_string(v);
    }
    throw std::runtime_error(std::string(label) + " expected shape [" + want + "], got [" +
                             dims_to_string(d) + "]");
  }
}

void* alloc_device(size_t bytes, const char* what) {
  void* ptr = nullptr;
  cuda_check(cudaMalloc(&ptr, bytes), what);
  return ptr;
}

// Per-axis filter taps for torchvision-compatible bilinear resize with
// antialias=True (align_corners=False). CSR layout: output o uses taps
// indices[offsets[o] .. offsets[o+1]) with the matching weights.
struct AxisWeights {
  int out_size = 0;
  std::vector<int> offsets;   // size out_size + 1, CSR offsets
  std::vector<int> indices;   // taps
  std::vector<float> weights;
};

AxisWeights build_axis_weights(int in_size, int out_size) {
  if (in_size <= 0 || out_size <= 0) {
    throw std::runtime_error("invalid size in build_axis_weights");
  }
  AxisWeights aw;
  aw.out_size = out_size;
  aw.offsets.assign(static_cast<size_t>(out_size) + 1, 0);

  // Triangle filter: r = in/out, support s = max(1, r); pixel j is centered at
  // j + 0.5 and output o at (o + 0.5) * r (pixel-area coordinates).
  const double r = static_cast<double>(in_size) / static_cast<double>(out_size);
  const double s = std::max(1.0, r);
  std::vector<double> raw;
  for (int o = 0; o < out_size; ++o) {
    const double center = (static_cast<double>(o) + 0.5) * r;
    int j0 = static_cast<int>(std::floor(center - s));
    int j1 = static_cast<int>(std::ceil(center + s));
    j0 = std::max(j0, 0);
    j1 = std::min(j1, in_size - 1);

    const size_t start = aw.indices.size();
    raw.clear();
    double sum = 0.0;
    for (int j = j0; j <= j1; ++j) {
      const double w =
          std::max(0.0, 1.0 - std::fabs((static_cast<double>(j) + 0.5) - center) / s);
      if (w <= 0.0) continue;
      aw.indices.push_back(j);
      raw.push_back(w);
      sum += w;
    }

    if (raw.empty() || sum <= 0.0) {
      // Defensive fallback: nearest source pixel (should not happen).
      aw.indices.resize(start);
      int nearest = static_cast<int>(std::floor(center));
      nearest = std::min(in_size - 1, std::max(0, nearest));
      aw.indices.push_back(nearest);
      aw.weights.push_back(1.0f);
    } else {
      aw.weights.reserve(aw.weights.size() + raw.size());
      for (double w : raw) {
        aw.weights.push_back(static_cast<float>(w / sum));
      }
    }
    aw.offsets[static_cast<size_t>(o) + 1] = static_cast<int>(aw.indices.size());
  }
  return aw;
}

// HWC float resize with separable axis weights. tmp holds in_h * out_w * 3
// floats; dst receives out_h * out_w * 3 floats.
void resize_hwc_antialias(const float* src, int in_h, int in_w,
                          int out_h, int out_w, float* tmp, float* dst,
                          const AxisWeights& wy, const AxisWeights& wx) {
  // Horizontal pass: (in_h, in_w, 3) -> tmp (in_h, out_w, 3).
  for (int y = 0; y < in_h; ++y) {
    const float* src_row = src + static_cast<size_t>(y) * in_w * 3;
    float* tmp_row = tmp + static_cast<size_t>(y) * out_w * 3;
    for (int xo = 0; xo < out_w; ++xo) {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
      const int begin = wx.offsets[xo];
      const int end = wx.offsets[xo + 1];
      for (int k = begin; k < end; ++k) {
        const float w = wx.weights[k];
        const float* p = src_row + static_cast<size_t>(wx.indices[k]) * 3;
        a0 += w * p[0];
        a1 += w * p[1];
        a2 += w * p[2];
      }
      float* q = tmp_row + static_cast<size_t>(xo) * 3;
      q[0] = a0;
      q[1] = a1;
      q[2] = a2;
    }
  }
  // Vertical pass: (in_h, out_w, 3) -> dst (out_h, out_w, 3).
  for (int yo = 0; yo < out_h; ++yo) {
    const int begin = wy.offsets[yo];
    const int end = wy.offsets[yo + 1];
    float* dst_row = dst + static_cast<size_t>(yo) * out_w * 3;
    for (int x = 0; x < out_w; ++x) {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
      for (int k = begin; k < end; ++k) {
        const float w = wy.weights[k];
        const float* p = tmp + (static_cast<size_t>(wy.indices[k]) * out_w + x) * 3;
        a0 += w * p[0];
        a1 += w * p[1];
        a2 += w * p[2];
      }
      float* q = dst_row + static_cast<size_t>(x) * 3;
      q[0] = a0;
      q[1] = a1;
      q[2] = a2;
    }
  }
}

}  // namespace

struct Sam2Seg::Impl {
  std::unique_ptr<TrtRunner> encoder;
  std::unique_ptr<TrtRunner> decoder;
  int width = 0;
  int height = 0;

  void* enc_in = nullptr;
  size_t enc_in_bytes = 0;
  const char* enc_out_names[3] = {"image_embed", "feat_s0", "feat_s1"};
  void* enc_out[3] = {nullptr, nullptr, nullptr};
  void* point_coords_in = nullptr;
  void* point_onehot_in = nullptr;
  void* masks_out = nullptr;
  void* iou_out = nullptr;

  std::vector<float> host_in;
  std::vector<float> host_masks;
  std::vector<float> host_iou;

  // Cached torchvision-compatible antialiased resize state.
  AxisWeights wx_;
  AxisWeights wy_;
  int cached_w_ = 0;
  int cached_h_ = 0;
  std::vector<float> resize_tmp_;
  std::vector<float> resized_hwc_;

  ~Impl() {
    if (enc_in) cudaFree(enc_in);
    for (void* p : enc_out) {
      if (p) cudaFree(p);
    }
    if (point_coords_in) cudaFree(point_coords_in);
    if (point_onehot_in) cudaFree(point_onehot_in);
    if (masks_out) cudaFree(masks_out);
    if (iou_out) cudaFree(iou_out);
  }
};

Sam2Seg::Sam2Seg(const std::string& encoder_plan, const std::string& decoder_plan, int device_id)
    : impl_(new Impl) {
  impl_->encoder.reset(new TrtRunner(encoder_plan, device_id));
  impl_->decoder.reset(new TrtRunner(decoder_plan, device_id));

  const TensorDesc& image = impl_->encoder->tensor("image");
  if (image.dtype != nvinfer1::DataType::kFLOAT) {
    throw std::runtime_error("encoder input 'image' must be float32");
  }
  require_dims(image, {1, 3, kImageSize, kImageSize}, "encoder input 'image'");
  impl_->enc_in_bytes = static_bytes(image);
  impl_->enc_in = alloc_device(impl_->enc_in_bytes, "cudaMalloc encoder input");
  impl_->encoder->set_address("image", impl_->enc_in);

  nvinfer1::Dims enc_out_dims[3];
  for (int i = 0; i < 3; ++i) {
    const TensorDesc& t = impl_->encoder->tensor(impl_->enc_out_names[i]);
    if (t.dtype != nvinfer1::DataType::kFLOAT) {
      throw std::runtime_error(std::string("encoder output must be float32: ") + t.name);
    }
    switch (i) {
      case 0:
        require_dims(t, {1, 256, 64, 64}, "encoder output 'image_embed'");
        break;
      case 1:
        require_dims(t, {1, 32, 256, 256}, "encoder output 'feat_s0'");
        break;
      default:
        require_dims(t, {1, 64, 128, 128}, "encoder output 'feat_s1'");
        break;
    }
    enc_out_dims[i] = t.dims;
    impl_->enc_out[i] = alloc_device(static_bytes(t), "cudaMalloc encoder output");
    impl_->encoder->set_address(t.name, impl_->enc_out[i]);
  }

  const char* dec_inputs[3] = {"image_embed", "feat_s0", "feat_s1"};
  for (int i = 0; i < 3; ++i) {
    const TensorDesc& t = impl_->decoder->tensor(dec_inputs[i]);
    if (t.dtype != nvinfer1::DataType::kFLOAT) {
      throw std::runtime_error(std::string("decoder input must be float32: ") + t.name);
    }
    switch (i) {
      case 0:
        require_dims(t, {1, 256, 64, 64}, "decoder input 'image_embed'");
        break;
      case 1:
        require_dims(t, {1, 32, 256, 256}, "decoder input 'feat_s0'");
        break;
      default:
        require_dims(t, {1, 64, 128, 128}, "decoder input 'feat_s1'");
        break;
    }
    // A plan mix-up must fail loudly instead of binding mismatched buffers.
    const nvinfer1::Dims& enc = enc_out_dims[i];
    bool same = (t.dims.nbDims == enc.nbDims);
    for (int32_t k = 0; same && k < enc.nbDims; ++k) {
      same = (t.dims.d[k] == enc.d[k]);
    }
    if (!same) {
      throw std::runtime_error(std::string("decoder input '") + t.name + "' shape [" +
                               dims_to_string(t.dims) + "] does not match encoder output shape [" +
                               dims_to_string(enc) + "]");
    }
    impl_->decoder->set_address(t.name, impl_->enc_out[i]);
  }
  const TensorDesc& point_coords = impl_->decoder->tensor("point_coords");
  if (point_coords.dtype != nvinfer1::DataType::kFLOAT) {
    throw std::runtime_error("decoder input 'point_coords' must be float32");
  }
  require_dims(point_coords, {1, kMaxPromptPoints, 2}, "decoder input 'point_coords'");
  impl_->point_coords_in = alloc_device(static_bytes(point_coords), "cudaMalloc point_coords input");
  impl_->decoder->set_address("point_coords", impl_->point_coords_in);

  const TensorDesc& point_onehot = impl_->decoder->tensor("point_onehot");
  if (point_onehot.dtype != nvinfer1::DataType::kFLOAT) {
    throw std::runtime_error("decoder input 'point_onehot' must be float32");
  }
  require_dims(point_onehot, {1, kMaxPromptPoints, 5}, "decoder input 'point_onehot'");
  impl_->point_onehot_in = alloc_device(static_bytes(point_onehot), "cudaMalloc point_onehot input");
  impl_->decoder->set_address("point_onehot", impl_->point_onehot_in);

  const TensorDesc& masks = impl_->decoder->tensor("masks");
  if (masks.dtype != nvinfer1::DataType::kFLOAT) {
    throw std::runtime_error("decoder output 'masks' must be float32");
  }
  require_dims(masks, {1, kNumMasks, kMaskSize, kMaskSize}, "decoder output 'masks'");
  impl_->masks_out = alloc_device(static_bytes(masks), "cudaMalloc masks");
  impl_->decoder->set_address("masks", impl_->masks_out);

  const TensorDesc& iou = impl_->decoder->tensor("iou");
  if (iou.dtype != nvinfer1::DataType::kFLOAT) {
    throw std::runtime_error("decoder output 'iou' must be float32");
  }
  require_dims(iou, {1, kNumMasks}, "decoder output 'iou'");
  impl_->iou_out = alloc_device(static_bytes(iou), "cudaMalloc iou");
  impl_->decoder->set_address("iou", impl_->iou_out);
}

Sam2Seg::~Sam2Seg() = default;

void Sam2Seg::set_image(const uint8_t* rgb, int width, int height) {
  if (rgb == nullptr || width <= 0 || height <= 0) {
    throw std::runtime_error("invalid image passed to Sam2Seg::set_image");
  }

  cv::Mat rgb8(height, width, CV_8UC3, const_cast<uint8_t*>(rgb));
  cv::Mat rgb_f;
  rgb8.convertTo(rgb_f, CV_32FC3, 1.0 / 255.0);

  // Match torchvision Resize((1024,1024), bilinear, align_corners=False,
  // antialias=True): separable triangle filter. Normalization follows below,
  // which is equivalent because the filter weights sum to 1.
  if (impl_->cached_w_ != width || impl_->cached_h_ != height) {
    impl_->wx_ = build_axis_weights(width, kImageSize);
    impl_->wy_ = build_axis_weights(height, kImageSize);
    impl_->cached_w_ = width;
    impl_->cached_h_ = height;
  }
  impl_->resize_tmp_.resize(static_cast<size_t>(height) * kImageSize * 3);
  impl_->resized_hwc_.resize(static_cast<size_t>(kImageSize) * kImageSize * 3);
  // cv::Mat::convertTo allocates its destination, so the output is continuous.
  const float* src_hwc = rgb_f.ptr<float>();
  resize_hwc_antialias(src_hwc, height, width, kImageSize, kImageSize,
                       impl_->resize_tmp_.data(), impl_->resized_hwc_.data(),
                       impl_->wy_, impl_->wx_);
  cv::Mat resized(kImageSize, kImageSize, CV_32FC3, impl_->resized_hwc_.data());

  std::vector<cv::Mat> ch(3);
  cv::split(resized, ch);
  const size_t plane = static_cast<size_t>(kImageSize) * kImageSize;
  impl_->host_in.resize(3 * plane);
  for (int c = 0; c < 3; ++c) {
    cv::Mat norm = (ch[c] - kMean[c]) * (1.0f / kStd[c]);
    std::memcpy(impl_->host_in.data() + c * plane, norm.ptr<float>(), plane * sizeof(float));
  }

  cuda_check(cudaMemcpy(impl_->enc_in, impl_->host_in.data(), impl_->enc_in_bytes,
                        cudaMemcpyHostToDevice),
             "cudaMemcpy encoder input");
  impl_->encoder->infer();
  // Commit the frame size only after the embedding is valid; a throwing infer must
  // not leave segment() decoding a stale embedding with new dimensions.
  impl_->width = width;
  impl_->height = height;
}

std::vector<uint8_t> Sam2Seg::segment(const std::vector<PromptPoint>& points,
                                      std::array<float, 3>* iou_out) {
  if (impl_->width <= 0 || impl_->height <= 0) {
    throw std::runtime_error("Sam2Seg::set_image must be called before segment");
  }
  if (points.empty()) {
    throw std::runtime_error("Sam2Seg::segment requires at least one prompt point");
  }
  if (points.size() > static_cast<size_t>(kMaxPromptPoints)) {
    throw std::runtime_error("too many prompt points: " + std::to_string(points.size()) +
                             " (max " + std::to_string(kMaxPromptPoints) + ")");
  }

  // Unused slots carry class 4 (padding) with (0,0) coordinates.
  std::array<float, kMaxPromptPoints * 2> coords{};
  std::array<float, kMaxPromptPoints * 5> onehot{};
  for (int i = 0; i < kMaxPromptPoints; ++i) onehot[static_cast<size_t>(i) * 5 + 4] = 1.0f;

  const float sx = static_cast<float>(kImageSize) / static_cast<float>(impl_->width);
  const float sy = static_cast<float>(kImageSize) / static_cast<float>(impl_->height);
  for (size_t i = 0; i < points.size(); ++i) {
    const PromptPoint& p = points[i];
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
      throw std::runtime_error("prompt point " + std::to_string(i) + " has non-finite coordinates");
    }
    if (p.label < 0 || p.label > 3) {
      throw std::runtime_error("prompt point " + std::to_string(i) + " has invalid label " +
                               std::to_string(p.label) +
                               " (expected 0=negative, 1=positive, 2/3=box corner)");
    }
    coords[i * 2] = p.x * sx;
    coords[i * 2 + 1] = p.y * sy;
    std::fill_n(onehot.begin() + static_cast<std::ptrdiff_t>(i) * 5, 5, 0.0f);
    onehot[i * 5 + static_cast<size_t>(p.label)] = 1.0f;
  }

  cuda_check(cudaMemcpy(impl_->point_coords_in, coords.data(),
                        coords.size() * sizeof(float), cudaMemcpyHostToDevice),
             "cudaMemcpy point_coords");
  cuda_check(cudaMemcpy(impl_->point_onehot_in, onehot.data(),
                        onehot.size() * sizeof(float), cudaMemcpyHostToDevice),
             "cudaMemcpy point_onehot");

  impl_->decoder->infer();

  impl_->host_masks.resize(static_cast<size_t>(kNumMasks) * kMaskSize * kMaskSize);
  impl_->host_iou.resize(kNumMasks);
  cuda_check(cudaMemcpy(impl_->host_masks.data(), impl_->masks_out,
                        impl_->host_masks.size() * sizeof(float), cudaMemcpyDeviceToHost),
             "cudaMemcpy masks");
  cuda_check(cudaMemcpy(impl_->host_iou.data(), impl_->iou_out,
                        impl_->host_iou.size() * sizeof(float), cudaMemcpyDeviceToHost),
             "cudaMemcpy iou");

  int best = 0;
  for (int i = 1; i < kNumMasks; ++i) {
    if (impl_->host_iou[i] > impl_->host_iou[best]) best = i;
  }
  if (iou_out != nullptr) {
    for (int i = 0; i < kNumMasks; ++i) (*iou_out)[i] = impl_->host_iou[i];
  }

  cv::Mat logits(kMaskSize, kMaskSize, CV_32FC1,
                 impl_->host_masks.data() + static_cast<size_t>(best) * kMaskSize * kMaskSize);
  cv::Mat full;
  cv::resize(logits, full, cv::Size(impl_->width, impl_->height), 0, 0, cv::INTER_LINEAR);

  std::vector<uint8_t> mask(static_cast<size_t>(impl_->width) * impl_->height, 0);
  for (int y = 0; y < impl_->height; ++y) {
    const float* row = full.ptr<float>(y);
    uint8_t* out = mask.data() + static_cast<size_t>(y) * impl_->width;
    for (int x = 0; x < impl_->width; ++x) {
      if (row[x] > 0.0f) out[x] = 255;
    }
  }
  return mask;
}

std::vector<uint8_t> Sam2Seg::segment(const std::array<float, 4>& box_xyxy,
                                      std::array<float, 3>* iou_out) {
  for (float v : box_xyxy) {
    if (!std::isfinite(v)) {
      throw std::runtime_error("box prompt values must be finite");
    }
  }
  if (!(box_xyxy[0] < box_xyxy[2] && box_xyxy[1] < box_xyxy[3])) {
    throw std::runtime_error("box prompt requires x1<x2 and y1<y2");
  }
  const std::vector<PromptPoint> points = {
      {box_xyxy[0], box_xyxy[1], 2},
      {box_xyxy[2], box_xyxy[3], 3},
  };
  return segment(points, iou_out);
}

}  // namespace fp
