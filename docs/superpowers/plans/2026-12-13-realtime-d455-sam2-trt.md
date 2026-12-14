# 实时 D455F + SAM2 + FoundationPose TensorRT Demo 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在主机上构建一个 C++ 实时程序：D455F 采集 RGB-D，SAM2（TensorRT）在画框时生成 mask，FoundationPose（TensorRT，经 `foundation_pose_nvidia` C ABI）完成 register/track，窗口实时显示 6D 位姿。

**Architecture:** 单进程 C++ 主循环。SAM2 拆成静态 encoder / decoder 两个 TRT 引擎，仅在初始化/按 R 时执行；后续每帧只跑 FP `fp_track_frame`。FoundationPose 的 ScoreNet/RefineNet 由 `foundation_pose_nvidia` 库内部构建并执行 TRT 引擎。

**Tech Stack:** C++17、CMake、librealsense2（/usr/local，2.54）、OpenCV 4.5.4、CUDA 12.6、TensorRT 10.10（`/home/pswaction/TensorRT-10.10.0.31`）、`foundation_pose_nvidia` C ABI（`deploy/cpp/third_party`）、PyTorch 2.11（仅用于 SAM2 ONNX 导出，`/home/pswaction/Action/CameraCode/sam2/.venv/bin/python`）。

---

## 全局约束

- 所有命令在仓库根目录 `/media/pswaction/Action/CameraCode/FoundationPose` 下执行。
- 构建/运行在主机原生环境（不要进 Docker）。
- 不修改现有 Python FoundationPose 管线与 `deploy/onnx` ORT 后端；新增代码全部在 `deploy/` 下。
- 已有资产（勿改动）：`deploy/onnx/artifacts/refiner_net.onnx`、`score_net.onnx`、`deploy/cpp/third_party/include/foundation_pose_nvidia/c_api.h`、`deploy/cpp/third_party/build/libfoundation_pose_nvidia.so`、`deploy/cpp/src/trt_runner.{h,cpp}`。
- TensorRT 可执行文件：`/home/pswaction/TensorRT-10.10.0.31/bin/trtexec`。
- SAM2 导出用的 Python：`/home/pswaction/Action/CameraCode/sam2/.venv/bin/python`。
- 模型：`/home/pswaction/Action/CameraCode/sam2/checkpoints/sam2.1_hiera_base_plus.pt`，Hydra 配置名 `configs/sam2.1/sam2.1_hiera_b+.yaml`。
- 相机：Intel RealSense D455F，640×480@30，颜色 RGB8、深度 Z16，深度对齐到彩色。
- `obj/3DModel.obj` 以米为单位（包围盒 0.3127×0.5410×0.3332 m），`mesh_unit_scale=1.0`。

## 文件结构（本计划新增/修改）

| 文件 | 责任 |
|---|---|
| `deploy/sam2/export_sam2_onnx.py` | 新增：SAM2 encoder/decoder ONNX 导出 + PyTorch↔ORT parity |
| `deploy/cpp/scripts/build_sam2_engines.sh` | 新增：trtexec 构建两个 FP16 引擎 |
| `deploy/cpp/scripts/sam2_parity.py` | 新增：Python 参考 mask ↔ C++ mask parity |
| `deploy/cpp/src/sam2_seg.{h,cpp}` | 新增：SAM2 预处理/执行/后处理 |
| `deploy/cpp/src/realsense_camera.{h,cpp}` | 新增：D455F 采集 |
| `deploy/cpp/src/fp_estimator.{h,cpp}` | 新增：`fp_*` C ABI 封装 |
| `deploy/cpp/src/pose_vis.{h,cpp}` | 新增：3D 包围盒/坐标轴/HUD 绘制 |
| `deploy/cpp/tools/sam2_offline.cpp` | 新增：SAM2 离线诊断工具（parity 用） |
| `deploy/cpp/tools/camera_probe.cpp` | 新增：相机诊断工具 |
| `deploy/cpp/tools/fp_realtime_demo.cpp` | 新增：主程序 |
| `deploy/cpp/CMakeLists.txt` | 修改：分阶段加入新目标 |
| `.gitignore` | 修改：忽略引擎与缓存产物 |

---

## Task 1: 导出 SAM2 ONNX（encoder + decoder）并做 ORT parity

**Files:**
- Create: `deploy/sam2/export_sam2_onnx.py`

- [ ] **Step 1: 在 sam2 venv 安装导出依赖**

Run:
```bash
/home/pswaction/Action/CameraCode/sam2/.venv/bin/python -m pip install onnx onnxruntime
```
Expected: `Successfully installed onnx-... onnxruntime-...`

- [ ] **Step 2: 写导出脚本**

Create `deploy/sam2/export_sam2_onnx.py` with exactly:

```python
#!/usr/bin/env python3
"""Export SAM2.1 Hiera base+ image encoder and mask decoder to ONNX (static shapes).

Encoder: image (1,3,1024,1024) -> image_embed (1,256,64,64), feat_s0 (1,32,256,256), feat_s1 (1,64,128,128)
Decoder: image_embed, feat_s0, feat_s1, box (1,4) -> masks (1,3,256,256), iou (1,3)

The decoder wrapper mirrors SAM2ImagePredictor._predict for a single box prompt.
A PyTorch <-> ONNXRuntime parity check runs before exiting.
"""

import argparse
import math
import os

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

from sam2.build_sam import build_sam2

CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
IMAGE_SIZE = 1024


def manual_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    scale_factor = 1.0 / math.sqrt(query.size(-1)) if scale is None else scale
    attn = torch.matmul(query, key.transpose(-2, -1)) * scale_factor
    if attn_mask is not None:
        attn = attn + attn_mask
    return torch.matmul(torch.softmax(attn, dim=-1), value)


class EncoderExport(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        backbone_out = self.model.forward_image(image)
        _, vision_feats, _, feat_sizes = self.model._prepare_backbone_features(backbone_out)
        if self.model.directly_add_no_mem_embed:
            vision_feats[-1] = vision_feats[-1] + self.model.no_mem_embed
        feats = [
            feat.permute(1, 2, 0).view(1, -1, *feat_size)
            for feat, feat_size in zip(vision_feats[::-1], feat_sizes[::-1])
        ][::-1]
        return feats[-1], feats[0], feats[1]


class DecoderExport(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image_embed, feat_s0, feat_s1, box):
        box_coords = box.reshape(-1, 2, 2)
        box_labels = torch.tensor([[2, 3]], dtype=torch.int, device=box.device)
        sparse, dense = self.model.sam_prompt_encoder(
            points=(box_coords, box_labels), boxes=None, masks=None
        )
        low_res_masks, iou_pred, _, _ = self.model.sam_mask_decoder(
            image_embeddings=image_embed,
            image_pe=self.model.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=True,
            repeat_image=False,
            high_res_features=[feat_s0, feat_s1],
        )
        return low_res_masks, iou_pred


def export_module(module, args, path, input_names, output_names):
    torch.onnx.export(
        module,
        args,
        path,
        opset_version=17,
        input_names=input_names,
        output_names=output_names,
        do_constant_folding=True,
        training=torch.onnx.TrainingMode.EVAL,
        dynamo=False,
    )
    onnx.checker.check_model(path)
    print(f"exported {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def postprocess(low_res_masks, iou_pred, orig_hw):
    full = F.interpolate(low_res_masks.float(), orig_hw, mode="bilinear", align_corners=False)
    best = int(iou_pred[0].argmax().item())
    return (full[0, best] > 0.0).cpu().numpy(), best


def mask_iou(a, b):
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="/home/pswaction/Action/CameraCode/sam2/checkpoints/sam2.1_hiera_base_plus.pt")
    parser.add_argument("--out_dir", default="deploy/onnx/artifacts")
    parser.add_argument("--sample_image", default="demo_data/kinect_driller_seq/rgb/0000001.png")
    parser.add_argument("--box", default="200,100,440,400", help="x1,y1,x2,y2 in original pixels")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.nn.functional.scaled_dot_product_attention = manual_sdpa

    model = build_sam2(CONFIG, args.ckpt, device="cuda", mode="eval")
    model.eval()

    encoder = EncoderExport(model).eval()
    decoder = DecoderExport(model).eval()

    dummy_image = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device="cuda")
    with torch.no_grad():
        embed, s0, s1 = encoder(dummy_image)

    enc_path = os.path.join(args.out_dir, "sam2_encoder.onnx")
    dec_path = os.path.join(args.out_dir, "sam2_decoder.onnx")
    export_module(encoder, (dummy_image,), enc_path, ["image"], ["image_embed", "feat_s0", "feat_s1"])
    dummy_box = torch.tensor([[0.0, 0.0, IMAGE_SIZE, IMAGE_SIZE]], device="cuda")
    export_module(
        decoder,
        (embed, s0, s1, dummy_box),
        dec_path,
        ["image_embed", "feat_s0", "feat_s1", "box"],
        ["masks", "iou"],
    )

    # ---------------- parity: PyTorch wrapper vs ORT vs official predictor ----------------
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from sam2.utils.transforms import SAM2Transforms

    image_bgr = cv2.imread(args.sample_image)
    if image_bgr is None:
        raise SystemExit(f"cannot read sample image: {args.sample_image}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    orig_hw = image_rgb.shape[:2]
    box = np.array([float(v) for v in args.box.split(",")], dtype=np.float32)

    transforms = SAM2Transforms(resolution=IMAGE_SIZE, mask_threshold=0.0)
    input_tensor = transforms(image_rgb)[None].to("cuda")
    with torch.no_grad():
        embed, s0, s1 = encoder(input_tensor)
        box_t = torch.as_tensor(box, dtype=torch.float, device="cuda")[None]
        box_scaled = transforms.transform_boxes(box_t, normalize=True, orig_hw=orig_hw)
        low, iou = decoder(embed, s0, s1, box_scaled.reshape(1, 4))
    torch_mask, torch_best = postprocess(low.cpu(), iou.cpu(), orig_hw)

    predictor = SAM2ImagePredictor(model)
    predictor.set_image(image_rgb)
    ref_masks, ref_ious, _ = predictor.predict(box=box, multimask_output=True)
    ref_best = int(np.argmax(ref_ious))
    ref_mask = ref_masks[ref_best]

    sess_e = ort.InferenceSession(enc_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    sess_d = ort.InferenceSession(dec_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    ort_embed, ort_s0, ort_s1 = sess_e.run(None, {"image": input_tensor.cpu().numpy()})
    ort_masks, ort_iou = sess_d.run(
        None,
        {
            "image_embed": ort_embed,
            "feat_s0": ort_s0,
            "feat_s1": ort_s1,
            "box": box_scaled.reshape(1, 4).cpu().numpy(),
        },
    )
    ort_mask, _ = postprocess(torch.from_numpy(ort_masks), torch.from_numpy(ort_iou), orig_hw)

    print(f"torch ious={iou[0].detach().cpu().numpy()} best={torch_best}")
    print(f"ref   ious={np.asarray(ref_ious)} best={ref_best}")
    print(f"ort   ious={ort_iou[0]} best={int(np.argmax(ort_iou[0]))}")
    print(f"iou torch-vs-ref  = {mask_iou(torch_mask, ref_mask):.4f}")
    print(f"iou torch-vs-ort  = {mask_iou(torch_mask, ort_mask):.4f}")
    if mask_iou(torch_mask, ref_mask) < 0.99 or mask_iou(torch_mask, ort_mask) < 0.99:
        raise SystemExit("parity check failed (threshold 0.99)")
    print("SAM2 export parity PASSED")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: 运行导出并验证 parity**

Run:
```bash
/home/pswaction/Action/CameraCode/sam2/.venv/bin/python deploy/sam2/export_sam2_onnx.py
```
Expected: 生成 `deploy/onnx/artifacts/sam2_encoder.onnx`（约 300+MB）与 `sam2_decoder.onnx`；最后两行 `iou torch-vs-ref = 1.0000`（或 ≥0.99）、`SAM2 export parity PASSED`。

- [ ] **Step 4: Commit**

```bash
git add deploy/sam2/export_sam2_onnx.py
git commit -m "Add SAM2 encoder/decoder ONNX export with ORT parity check"
```

---

## Task 2: 构建 SAM2 TensorRT 引擎

**Files:**
- Create: `deploy/cpp/scripts/build_sam2_engines.sh`
- Modify: `.gitignore`

- [ ] **Step 1: 写构建脚本**

Create `deploy/cpp/scripts/build_sam2_engines.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TRTEXEC="${TRTEXEC:-/home/pswaction/TensorRT-10.10.0.31/bin/trtexec}"
ONNX_DIR="${ROOT}/deploy/onnx/artifacts"
ENGINE_DIR="${ROOT}/deploy/cpp/engines"

mkdir -p "${ENGINE_DIR}"

"${TRTEXEC}" \
  --onnx="${ONNX_DIR}/sam2_encoder.onnx" \
  --saveEngine="${ENGINE_DIR}/sam2_encoder_fp16.plan" \
  --fp16 --memPoolSize=workspace:4096

"${TRTEXEC}" \
  --onnx="${ONNX_DIR}/sam2_decoder.onnx" \
  --saveEngine="${ENGINE_DIR}/sam2_decoder_fp16.plan" \
  --fp16 --memPoolSize=workspace:4096
```

- [ ] **Step 2: 运行构建脚本**

Run:
```bash
chmod +x deploy/cpp/scripts/build_sam2_engines.sh
bash deploy/cpp/scripts/build_sam2_engines.sh
```
Expected: 两个引擎构建完成，出现 `&&&& PASSED`；`deploy/cpp/engines/sam2_encoder_fp16.plan` 与 `sam2_decoder_fp16.plan` 存在（encoder 约 100MB 级）。

- [ ] **Step 3: 引擎加载冒烟测试**

Run:
```bash
ls -lh deploy/cpp/engines/
/home/pswaction/TensorRT-10.10.0.31/bin/trtexec --loadEngine=deploy/cpp/engines/sam2_decoder_fp16.plan --iterations=1 --noDataTransfers 2>&1 | tail -5
```
Expected: 输出 `&&&& PASSED TensorRT.trtexec`（或 `Engine deserialized` 且无错误）。

- [ ] **Step 4: 更新 .gitignore**

在 `.gitignore` 末尾追加：

```gitignore
deploy/cpp/engines/
deploy/cpp/engine_cache/
```

- [ ] **Step 5: Commit**

```bash
git add deploy/cpp/scripts/build_sam2_engines.sh .gitignore
git commit -m "Add SAM2 TensorRT engine build script and ignore generated engines"
```

---

## Task 3: C++ SAM2 推理模块 + 离线工具 + Python↔C++ parity

**Files:**
- Create: `deploy/cpp/scripts/sam2_parity.py`
- Create: `deploy/cpp/src/sam2_seg.h`
- Create: `deploy/cpp/src/sam2_seg.cpp`
- Create: `deploy/cpp/tools/sam2_offline.cpp`
- Modify: `deploy/cpp/CMakeLists.txt`

> 设计文档中的“主程序 `--offline` 模式”由独立诊断工具 `sam2_offline` 提供（功能等价：不开相机、不跑 FP、只输出 SAM2 mask），便于 parity 测试与排障。

- [ ] **Step 1: 先写 parity 测试脚本**

Create `deploy/cpp/scripts/sam2_parity.py`:

```python
#!/usr/bin/env python3
"""Compare C++ SAM2 mask (sam2_offline) against the Python SAM2ImagePredictor."""

import argparse
import os
import subprocess
import sys

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="demo_data/kinect_driller_seq/rgb/0000001.png")
    parser.add_argument("--box", default="200,100,440,400")
    parser.add_argument("--tool", default="deploy/cpp/build/sam2_offline")
    parser.add_argument("--encoder", default="deploy/cpp/engines/sam2_encoder_fp16.plan")
    parser.add_argument("--decoder", default="deploy/cpp/engines/sam2_decoder_fp16.plan")
    parser.add_argument("--ckpt", default="/home/pswaction/Action/CameraCode/sam2/checkpoints/sam2.1_hiera_base_plus.pt")
    args = parser.parse_args()

    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        raise SystemExit(f"cannot read {args.image}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]
    box = [float(v) for v in args.box.split(",")]

    tmp_rgb = "/tmp/sam2_parity_rgb.bin"
    tmp_mask = "/tmp/sam2_parity_cpp_mask.png"
    image_rgb.tofile(tmp_rgb)

    cmd = [
        args.tool,
        "--encoder", args.encoder,
        "--decoder", args.decoder,
        "--rgb", tmp_rgb,
        "--width", str(w),
        "--height", str(h),
        "--box", args.box,
        "--dump-mask", tmp_mask,
    ]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    cpp_mask_img = cv2.imread(tmp_mask, cv2.IMREAD_GRAYSCALE)
    if cpp_mask_img is None:
        raise SystemExit("C++ tool did not write a mask")
    cpp_mask = cpp_mask_img > 0

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    model = build_sam2("configs/sam2.1/sam2.1_hiera_b+.yaml", args.ckpt, device="cuda", mode="eval")
    predictor = SAM2ImagePredictor(model)
    predictor.set_image(image_rgb)
    masks, ious, _ = predictor.predict(box=np.array(box, dtype=np.float32), multimask_output=True)
    ref_mask = masks[int(np.argmax(ious))]

    union = np.logical_or(cpp_mask, ref_mask).sum()
    iou = 1.0 if union == 0 else float(np.logical_and(cpp_mask, ref_mask).sum() / union)
    print(f"mask IoU C++ vs Python = {iou:.4f}")
    if iou < 0.99:
        raise SystemExit("parity FAILED (iou < 0.99)")
    print("SAM2 C++ parity PASSED")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 运行测试确认失败**

Run:
```bash
/home/pswaction/Action/CameraCode/sam2/.venv/bin/python deploy/cpp/scripts/sam2_parity.py
```
Expected: FAIL，`FileNotFoundError` 或 `No such file or directory: 'deploy/cpp/build/sam2_offline'`（实现尚未编写）。

- [ ] **Step 3: 写 `sam2_seg.h`**

Create `deploy/cpp/src/sam2_seg.h`:

```cpp
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fp {

// SAM2 image segmentation backed by two static TensorRT engines.
class Sam2Seg {
 public:
  Sam2Seg(const std::string& encoder_plan, const std::string& decoder_plan, int device_id = 0);
  ~Sam2Seg();

  Sam2Seg(const Sam2Seg&) = delete;
  Sam2Seg& operator=(const Sam2Seg&) = delete;

  // Runs the encoder and caches the embeddings for the given RGB frame (HWC uint8).
  void set_image(const uint8_t* rgb, int width, int height);

  // Returns a W*H uint8 mask (0/255) for the box prompt (pixels, XYXY).
  // iou_out receives the 3 mask-quality predictions.
  std::vector<uint8_t> segment(const std::array<float, 4>& box_xyxy,
                               std::array<float, 3>* iou_out = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace fp
```

- [ ] **Step 4: 写 `sam2_seg.cpp`**

Create `deploy/cpp/src/sam2_seg.cpp`:

```cpp
#include "sam2_seg.h"

#include <cuda_runtime_api.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cstring>
#include <stdexcept>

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

void* alloc_device(size_t bytes, const char* what) {
  void* ptr = nullptr;
  cuda_check(cudaMalloc(&ptr, bytes), what);
  return ptr;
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
  void* box_in = nullptr;
  void* masks_out = nullptr;
  void* iou_out = nullptr;

  std::vector<float> host_in;
  std::vector<float> host_masks;
  std::vector<float> host_iou;

  ~Impl() {
    if (enc_in) cudaFree(enc_in);
    for (void* p : enc_out) {
      if (p) cudaFree(p);
    }
    if (box_in) cudaFree(box_in);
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
  impl_->enc_in_bytes = static_bytes(image);
  impl_->enc_in = alloc_device(impl_->enc_in_bytes, "cudaMalloc encoder input");
  impl_->encoder->set_address("image", impl_->enc_in);

  for (int i = 0; i < 3; ++i) {
    const TensorDesc& t = impl_->encoder->tensor(impl_->enc_out_names[i]);
    if (t.dtype != nvinfer1::DataType::kFLOAT) {
      throw std::runtime_error(std::string("encoder output must be float32: ") + t.name);
    }
    impl_->enc_out[i] = alloc_device(static_bytes(t), "cudaMalloc encoder output");
    impl_->encoder->set_address(t.name, impl_->enc_out[i]);
  }

  const char* dec_inputs[3] = {"image_embed", "feat_s0", "feat_s1"};
  for (int i = 0; i < 3; ++i) {
    const TensorDesc& t = impl_->decoder->tensor(dec_inputs[i]);
    if (t.dtype != nvinfer1::DataType::kFLOAT) {
      throw std::runtime_error(std::string("decoder input must be float32: ") + t.name);
    }
    impl_->decoder->set_address(t.name, impl_->enc_out[i]);
  }
  const TensorDesc& box = impl_->decoder->tensor("box");
  if (box.dtype != nvinfer1::DataType::kFLOAT) {
    throw std::runtime_error("decoder input 'box' must be float32");
  }
  impl_->box_in = alloc_device(static_bytes(box), "cudaMalloc box input");
  impl_->decoder->set_address("box", impl_->box_in);

  const TensorDesc& masks = impl_->decoder->tensor("masks");
  if (masks.dtype != nvinfer1::DataType::kFLOAT) {
    throw std::runtime_error("decoder output 'masks' must be float32");
  }
  if (volume(masks.dims) != static_cast<size_t>(kNumMasks) * kMaskSize * kMaskSize) {
    throw std::runtime_error("unexpected 'masks' shape: " + dims_to_string(masks.dims));
  }
  impl_->masks_out = alloc_device(static_bytes(masks), "cudaMalloc masks");
  impl_->decoder->set_address("masks", impl_->masks_out);

  const TensorDesc& iou = impl_->decoder->tensor("iou");
  if (iou.dtype != nvinfer1::DataType::kFLOAT) {
    throw std::runtime_error("decoder output 'iou' must be float32");
  }
  if (volume(iou.dims) != kNumMasks) {
    throw std::runtime_error("unexpected 'iou' shape: " + dims_to_string(iou.dims));
  }
  impl_->iou_out = alloc_device(static_bytes(iou), "cudaMalloc iou");
  impl_->decoder->set_address("iou", impl_->iou_out);
}

Sam2Seg::~Sam2Seg() = default;

void Sam2Seg::set_image(const uint8_t* rgb, int width, int height) {
  if (rgb == nullptr || width <= 0 || height <= 0) {
    throw std::runtime_error("invalid image passed to Sam2Seg::set_image");
  }
  impl_->width = width;
  impl_->height = height;

  cv::Mat rgb8(height, width, CV_8UC3, const_cast<uint8_t*>(rgb));
  cv::Mat rgb_f;
  rgb8.convertTo(rgb_f, CV_32FC3, 1.0 / 255.0);
  cv::Mat resized;
  cv::resize(rgb_f, resized, cv::Size(kImageSize, kImageSize), 0, 0, cv::INTER_LINEAR);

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
}

std::vector<uint8_t> Sam2Seg::segment(const std::array<float, 4>& box_xyxy,
                                      std::array<float, 3>* iou_out) {
  if (impl_->width <= 0 || impl_->height <= 0) {
    throw std::runtime_error("Sam2Seg::set_image must be called before segment");
  }

  const float sx = static_cast<float>(kImageSize) / static_cast<float>(impl_->width);
  const float sy = static_cast<float>(kImageSize) / static_cast<float>(impl_->height);
  const float scaled[4] = {box_xyxy[0] * sx, box_xyxy[1] * sy, box_xyxy[2] * sx, box_xyxy[3] * sy};
  cuda_check(cudaMemcpy(impl_->box_in, scaled, sizeof(scaled), cudaMemcpyHostToDevice),
             "cudaMemcpy box");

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

}  // namespace fp
```

- [ ] **Step 5: 写离线工具 `sam2_offline.cpp`**

Create `deploy/cpp/tools/sam2_offline.cpp`:

```cpp
#include <opencv2/opencv.hpp>

#include <array>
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
};

std::array<float, 4> parse_box(const std::string& text) {
  std::array<float, 4> box{};
  if (std::sscanf(text.c_str(), "%f,%f,%f,%f", &box[0], &box[1], &box[2], &box[3]) != 4) {
    throw std::runtime_error("invalid --box (expected x1,y1,x2,y2): " + text);
  }
  return box;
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
    else if (arg == "--box") a.box = parse_box(next());
    else throw std::runtime_error("unknown argument: " + arg);
  }
  if (a.rgb.empty() || a.dump_mask.empty()) {
    throw std::runtime_error("usage: sam2_offline --rgb <raw rgb> --dump-mask <png> [--width W --height H --box x1,y1,x2,y2]");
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
    const std::vector<uint8_t> mask = sam2.segment(args.box, &ious);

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
```

- [ ] **Step 6: 在 CMake 中加入 SAM2 模块与工具**

在 `deploy/cpp/CMakeLists.txt` 末尾追加：

```cmake
add_library(fp_realtime_core STATIC
  src/sam2_seg.cpp)
target_include_directories(fp_realtime_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${OpenCV_INCLUDE_DIRS})
target_link_libraries(fp_realtime_core PUBLIC
  fp_trt
  ${OpenCV_LIBS}
  CUDA::cudart)

add_executable(sam2_offline tools/sam2_offline.cpp)
target_link_libraries(sam2_offline PRIVATE fp_realtime_core)
```

- [ ] **Step 7: 构建**

Run:
```bash
cmake -S deploy/cpp -B deploy/cpp/build
cmake --build deploy/cpp/build -j$(nproc)
```
Expected: `sam2_offline` 构建成功，无错误。

- [ ] **Step 8: 运行 Python↔C++ parity**

Run:
```bash
/home/pswaction/Action/CameraCode/sam2/.venv/bin/python deploy/cpp/scripts/sam2_parity.py
```
Expected: 打印 `mask IoU C++ vs Python = 0.99xx` 与 `SAM2 C++ parity PASSED`（阈值 0.99；若略低，先检查输出张量顺序/插值，不要放宽阈值）。

- [ ] **Step 9: Commit**

```bash
git add deploy/cpp/scripts/sam2_parity.py deploy/cpp/src/sam2_seg.h deploy/cpp/src/sam2_seg.cpp deploy/cpp/tools/sam2_offline.cpp deploy/cpp/CMakeLists.txt
git commit -m "Add TensorRT SAM2 segmentation module with C++/Python mask parity test"
```

---

## Task 4: D455F 相机模块 + 探针工具

**Files:**
- Create: `deploy/cpp/src/realsense_camera.h`
- Create: `deploy/cpp/src/realsense_camera.cpp`
- Create: `deploy/cpp/tools/camera_probe.cpp`
- Modify: `deploy/cpp/CMakeLists.txt`

- [ ] **Step 1: 写相机头文件**

Create `deploy/cpp/src/realsense_camera.h`:

```cpp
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
  bool grab(CameraFrame* out, int timeout_ms = 5000);
  const std::string& device_name() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace fp
```

- [ ] **Step 2: 写相机实现**

Create `deploy/cpp/src/realsense_camera.cpp`:

```cpp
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
    } catch (const rs2::error&) {
      return false;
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
  if (!color || !depth) return false;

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
```

- [ ] **Step 3: 写探针工具**

Create `deploy/cpp/tools/camera_probe.cpp`:

```cpp
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "realsense_camera.h"

int main(int argc, char** argv) {
  int width = 640, height = 480, fps = 30;
  for (int i = 1; i + 1 < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--width") width = std::stoi(argv[++i]);
    else if (arg == "--height") height = std::stoi(argv[++i]);
    else if (arg == "--fps") fps = std::stoi(argv[++i]);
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
    std::printf("depth valid pixels: %zu / %zu, range: %.3f..%.3f m\n", valid,
                frame.depth.size(), min_d, max_d);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
```

- [ ] **Step 4: 更新 CMake**

修改 `deploy/cpp/CMakeLists.txt` 中 `fp_realtime_core` 的源码列表（在 Task 3 追加块内）：

```cmake
add_library(fp_realtime_core STATIC
  src/sam2_seg.cpp
  src/realsense_camera.cpp)
```

并在该块后追加：

```cmake
find_path(REALSENSE_INCLUDE_DIR librealsense2/rs.hpp HINTS /usr/local/include /usr/include)
find_library(REALSENSE_LIBRARY realsense2 HINTS /usr/local/lib /usr/lib/x86_64-linux-gnu)
if(NOT REALSENSE_INCLUDE_DIR OR NOT REALSENSE_LIBRARY)
  message(FATAL_ERROR "librealsense2 not found (expected headers in /usr/local/include, lib in /usr/local/lib)")
endif()
target_include_directories(fp_realtime_core PUBLIC ${REALSENSE_INCLUDE_DIR})
target_link_libraries(fp_realtime_core PUBLIC ${REALSENSE_LIBRARY})

add_executable(camera_probe tools/camera_probe.cpp)
target_link_libraries(camera_probe PRIVATE fp_realtime_core)
```

- [ ] **Step 5: 构建并运行探针**

Run:
```bash
cmake -S deploy/cpp -B deploy/cpp/build
cmake --build deploy/cpp/build -j$(nproc)
./deploy/cpp/build/camera_probe --width 640 --height 480 --fps 30
```
Expected: 打印 `device: Intel RealSense D455F`、`size: 640x480`、K 值、`depth valid pixels: ...`（>0）。

- [ ] **Step 6: Commit**

```bash
git add deploy/cpp/src/realsense_camera.h deploy/cpp/src/realsense_camera.cpp deploy/cpp/tools/camera_probe.cpp deploy/cpp/CMakeLists.txt
git commit -m "Add D455F RealSense capture module and probe tool"
```

---

## Task 5: FpEstimator 封装 + 位姿可视化 + 主程序（CLI 固定框）

**Files:**
- Create: `deploy/cpp/src/fp_estimator.h`
- Create: `deploy/cpp/src/fp_estimator.cpp`
- Create: `deploy/cpp/src/pose_vis.h`
- Create: `deploy/cpp/src/pose_vis.cpp`
- Create: `deploy/cpp/tools/fp_realtime_demo.cpp`
- Modify: `deploy/cpp/CMakeLists.txt`

- [ ] **Step 1: 写 `fp_estimator.h`**

Create `deploy/cpp/src/fp_estimator.h`:

```cpp
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "realsense_camera.h"

struct fp_handle;  // opaque C ABI handle
typedef struct fp_handle fp_handle_t;

namespace fp {

struct FpOptions {
  std::string mesh;
  std::string refine_onnx;
  std::string score_onnx;
  std::string engine_cache_dir;
  int width = 640;
  int height = 480;
  int n_hypotheses = 252;
  int batch_size = 63;
  int refine_iters = 5;
  int track_iters = 2;
  int precision = 1;  // fp_precision_t: 0=FP32, 1=TF32, 2=FP16, 3=BF16
};

struct PoseResult {
  std::array<float, 16> pose{};
  float score = 0.0f;
};

class FpEstimator {
 public:
  explicit FpEstimator(const FpOptions& options);
  ~FpEstimator();

  FpEstimator(const FpEstimator&) = delete;
  FpEstimator& operator=(const FpEstimator&) = delete;

  void prepare();
  PoseResult register_frame(const CameraFrame& frame, const std::vector<uint8_t>& mask);
  PoseResult track(const CameraFrame& frame);

 private:
  FpOptions options_;
  fp_handle_t* handle_ = nullptr;
};

}  // namespace fp
```

- [ ] **Step 2: 写 `fp_estimator.cpp`**

Create `deploy/cpp/src/fp_estimator.cpp`:

```cpp
#include "fp_estimator.h"

#include <foundation_pose_nvidia/c_api.h>

#include <stdexcept>

namespace fp {
namespace {

void throw_fp_error(const char* what, const char* err) {
  throw std::runtime_error(std::string(what) + ": " + err);
}

}  // namespace

FpEstimator::FpEstimator(const FpOptions& options) : options_(options) {
  fp_config_t config;
  fp_default_config(&config);
  config.n_hypotheses = options_.n_hypotheses;
  config.batch_size = options_.batch_size;
  config.n_refine_iters = options_.refine_iters;
  config.n_track_iters = options_.track_iters;
  config.max_image_width = options_.width;
  config.max_image_height = options_.height;
  config.tensorrt_precision = options_.precision;

  fp_create_options_t create{};
  create.cad_path = options_.mesh.c_str();
  create.device_id = 0;
  create.mesh_unit_scale = 1.0f;
  create.refine_model_path = options_.refine_onnx.c_str();
  create.score_model_path = options_.score_onnx.c_str();
  create.engine_cache_dir = options_.engine_cache_dir.c_str();
  create.rendered_input_name = "A";
  create.observed_input_name = "B";
  create.refine_translation_output_name = "trans";
  create.refine_rotation_output_name = "rot";
  create.score_output_name = "score_logit";

  char err[4096] = {0};
  handle_ = fp_create(&create, &config, err, sizeof(err));
  if (handle_ == nullptr) throw_fp_error("fp_create failed", err);
}

FpEstimator::~FpEstimator() {
  if (handle_ != nullptr) fp_destroy(handle_);
}

void FpEstimator::prepare() {
  char err[4096] = {0};
  if (fp_prepare(handle_, options_.n_hypotheses, err, sizeof(err)) != 0) {
    throw_fp_error("fp_prepare (register) failed", err);
  }
  // Pre-build the batch-1 track context so the first tracked frame is steady-state.
  if (fp_prepare(handle_, 1, err, sizeof(err)) != 0) {
    throw_fp_error("fp_prepare (track) failed", err);
  }
}

PoseResult FpEstimator::register_frame(const CameraFrame& frame,
                                       const std::vector<uint8_t>& mask) {
  if (mask.size() != static_cast<size_t>(frame.width) * frame.height) {
    throw std::runtime_error("mask size does not match frame size");
  }
  fp_image_view_t view{};
  view.width = frame.width;
  view.height = frame.height;
  view.rgb_u8 = frame.rgb.data();
  view.depth_m = frame.depth.data();
  view.mask_u8 = mask.data();
  view.k_row_major = frame.k.data();

  fp_pose_result_t result{};
  char err[4096] = {0};
  if (fp_register_frame(handle_, &view, -1, -1, &result, err, sizeof(err)) != 0) {
    throw_fp_error("fp_register_frame failed", err);
  }
  PoseResult out;
  for (int i = 0; i < 16; ++i) out.pose[i] = result.pose_row_major[i];
  out.score = result.score;
  return out;
}

PoseResult FpEstimator::track(const CameraFrame& frame) {
  fp_image_view_t view{};
  view.width = frame.width;
  view.height = frame.height;
  view.rgb_u8 = frame.rgb.data();
  view.depth_m = frame.depth.data();
  view.mask_u8 = nullptr;
  view.k_row_major = frame.k.data();

  fp_pose_result_t result{};
  char err[4096] = {0};
  if (fp_track_frame(handle_, &view, -1, &result, err, sizeof(err)) != 0) {
    throw_fp_error("fp_track_frame failed", err);
  }
  PoseResult out;
  for (int i = 0; i < 16; ++i) out.pose[i] = result.pose_row_major[i];
  out.score = result.score;
  return out;
}

}  // namespace fp
```

- [ ] **Step 3: 写 `pose_vis.h`**

Create `deploy/cpp/src/pose_vis.h`:

```cpp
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
                       const MeshBox& box, const std::string& hud);

}  // namespace fp
```

- [ ] **Step 4: 写 `pose_vis.cpp`**

Create `deploy/cpp/src/pose_vis.cpp`:

```cpp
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
                       const MeshBox& box, const std::string& hud) {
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
        if (j > i) draw_segment(bgr, k, transformed[i], transformed[j], cv::Scalar(0, 255, 0));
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
  const cv::Scalar colors[3] = {cv::Scalar(0, 0, 255), cv::Scalar(0, 255, 0),
                                cv::Scalar(255, 0, 0)};
  const char* labels[3] = {"X", "Y", "Z"};
  for (int a = 0; a < 3; ++a) {
    const float end[3] = {origin[0] + axes[a][0], origin[1] + axes[a][1], origin[2] + axes[a][2]};
    draw_segment(bgr, k, origin, end, colors[a]);
    cv::Point2f uv;
    if (project_point(k, end, &uv)) {
      cv::putText(bgr, labels[a], uv, cv::FONT_HERSHEY_SIMPLEX, 0.6, colors[a], 2);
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
```

- [ ] **Step 5: 写主程序（固定框版本）**

Create `deploy/cpp/tools/fp_realtime_demo.cpp` with exactly:

```cpp
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "fp_estimator.h"
#include "pose_vis.h"
#include "realsense_camera.h"
#include "sam2_seg.h"

namespace {

struct Args {
  std::string mesh = "obj/3DModel.obj";
  std::string refine = "deploy/onnx/artifacts/refiner_net.onnx";
  std::string score = "deploy/onnx/artifacts/score_net.onnx";
  std::string sam2_encoder = "deploy/cpp/engines/sam2_encoder_fp16.plan";
  std::string sam2_decoder = "deploy/cpp/engines/sam2_decoder_fp16.plan";
  std::string cache = "deploy/cpp/engine_cache";
  int width = 640;
  int height = 480;
  int fps = 30;
  int n_hypotheses = 252;
  int batch_size = 63;
  int refine_iters = 5;
  int track_iters = 2;
  int precision = 1;
  std::array<float, 4> box{};
  bool has_box = false;
};

std::array<float, 4> parse_box(const std::string& text) {
  std::array<float, 4> box{};
  if (std::sscanf(text.c_str(), "%f,%f,%f,%f", &box[0], &box[1], &box[2], &box[3]) != 4) {
    throw std::runtime_error("invalid --box (expected x1,y1,x2,y2): " + text);
  }
  return box;
}

int parse_precision(const std::string& value) {
  if (value == "fp32") return 0;
  if (value == "tf32") return 1;
  if (value == "fp16") return 2;
  if (value == "bf16") return 3;
  throw std::runtime_error("unknown --precision: " + value);
}

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
      return argv[++i];
    };
    if (arg == "--mesh") a.mesh = next();
    else if (arg == "--refine") a.refine = next();
    else if (arg == "--score") a.score = next();
    else if (arg == "--sam2-encoder") a.sam2_encoder = next();
    else if (arg == "--sam2-decoder") a.sam2_decoder = next();
    else if (arg == "--cache") a.cache = next();
    else if (arg == "--width") a.width = std::stoi(next());
    else if (arg == "--height") a.height = std::stoi(next());
    else if (arg == "--fps") a.fps = std::stoi(next());
    else if (arg == "--n-hypotheses") a.n_hypotheses = std::stoi(next());
    else if (arg == "--batch-size") a.batch_size = std::stoi(next());
    else if (arg == "--refine-iters") a.refine_iters = std::stoi(next());
    else if (arg == "--track-iters") a.track_iters = std::stoi(next());
    else if (arg == "--precision") a.precision = parse_precision(next());
    else if (arg == "--box") {
      a.box = parse_box(next());
      a.has_box = true;
    } else {
      throw std::runtime_error("unknown argument: " + arg);
    }
  }
  return a;
}

double now_ms() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);

    fp::RsCamera camera(args.width, args.height, args.fps);
    std::printf("camera: %s\n", camera.device_name().c_str());
    fp::Sam2Seg sam2(args.sam2_encoder, args.sam2_decoder);

    fp::FpOptions fp_options;
    fp_options.mesh = args.mesh;
    fp_options.refine_onnx = args.refine;
    fp_options.score_onnx = args.score;
    fp_options.engine_cache_dir = args.cache;
    fp_options.width = args.width;
    fp_options.height = args.height;
    fp_options.n_hypotheses = args.n_hypotheses;
    fp_options.batch_size = args.batch_size;
    fp_options.refine_iters = args.refine_iters;
    fp_options.track_iters = args.track_iters;
    fp_options.precision = args.precision;
    fp::FpEstimator estimator(fp_options);
    std::printf("preparing TensorRT contexts (this can take a while on first run)...\n");
    estimator.prepare();

    const fp::MeshBox mesh_box = fp::load_mesh_box(args.mesh);
    if (!mesh_box.valid) std::printf("warning: could not compute mesh bounding box\n");

    bool tracking = false;
    fp::PoseResult pose;
    double register_ms = 0.0;
    double track_ms = 0.0;
    double last_display = now_ms();
    double fps_ema = 0.0;
    const char* window = "FoundationPose D455F";
    cv::namedWindow(window, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
    cv::resizeWindow(window, 1280, 960);

    while (true) {
      fp::CameraFrame frame;
      if (!camera.grab(&frame)) continue;

      cv::Mat bgr;
      cv::cvtColor(cv::Mat(frame.height, frame.width, CV_8UC3,
                           const_cast<uint8_t*>(frame.rgb.data())),
                   bgr, cv::COLOR_RGB2BGR);

      if (!tracking) {
        if (!args.has_box) {
          throw std::runtime_error("no --box given and interactive selection is not implemented yet");
        }
        const double t0 = now_ms();
        sam2.set_image(frame.rgb.data(), frame.width, frame.height);
        std::array<float, 3> ious{};
        const std::vector<uint8_t> mask = sam2.segment(args.box, &ious);
        pose = estimator.register_frame(frame, mask);
        register_ms = now_ms() - t0;
        tracking = true;
        std::printf("register ms=%.1f score=%.4f iou=(%.3f,%.3f,%.3f) t=(%.3f %.3f %.3f)\n",
                    register_ms, pose.score, ious[0], ious[1], ious[2], pose.pose[3],
                    pose.pose[7], pose.pose[11]);
      } else {
        const double t0 = now_ms();
        pose = estimator.track(frame);
        track_ms = now_ms() - t0;
      }

      char hud[512];
      const double display_now = now_ms();
      const double inst_fps = 1000.0 / std::max(1.0, display_now - last_display);
      last_display = display_now;
      fps_ema = fps_ema == 0.0 ? inst_fps : 0.9 * fps_ema + 0.1 * inst_fps;
      std::snprintf(hud, sizeof(hud),
                    "state: %s\nfps: %.1f\ntrack: %.1f ms\nregister: %.0f ms\nscore: %.3f\nt=(%.3f %.3f %.3f)",
                    tracking ? "TRACKING" : "REGISTERED", fps_ema, track_ms, register_ms,
                    pose.score, pose.pose[3], pose.pose[7], pose.pose[11]);
      fp::draw_pose_overlay(bgr, pose.pose.data(), frame.k, mesh_box, hud);
      cv::imshow(window, bgr);
      const int key = cv::waitKey(1);
      if (key == 'q' || key == 'Q' || key == 27) break;
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
```

- [ ] **Step 6: 更新 CMake**

把 Task 3/4 追加的整段 CMake（从 `find_path(REALSENSE_INCLUDE_DIR ...)` 到 `camera_probe` 目标，或若 Task 4 尚未合并则从 `add_library(fp_realtime_core ...)` 起）替换为以下最终块：

```cmake
find_path(REALSENSE_INCLUDE_DIR librealsense2/rs.hpp HINTS /usr/local/include /usr/include)
find_library(REALSENSE_LIBRARY realsense2 HINTS /usr/local/lib /usr/lib/x86_64-linux-gnu)
if(NOT REALSENSE_INCLUDE_DIR OR NOT REALSENSE_LIBRARY)
  message(FATAL_ERROR "librealsense2 not found (expected headers in /usr/local/include, lib in /usr/local/lib)")
endif()

add_library(fp_realtime_core STATIC
  src/sam2_seg.cpp
  src/realsense_camera.cpp
  src/fp_estimator.cpp
  src/pose_vis.cpp)
target_include_directories(fp_realtime_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${OpenCV_INCLUDE_DIRS}
  ${FP_NVIDIA_INCLUDE_DIR}
  ${REALSENSE_INCLUDE_DIR})
target_link_libraries(fp_realtime_core PUBLIC
  fp_trt
  ${OpenCV_LIBS}
  ${REALSENSE_LIBRARY}
  ${FP_NVIDIA_LIBRARY}
  Eigen3::Eigen
  CUDA::cudart)

add_executable(sam2_offline tools/sam2_offline.cpp)
target_link_libraries(sam2_offline PRIVATE fp_realtime_core)

add_executable(camera_probe tools/camera_probe.cpp)
target_link_libraries(camera_probe PRIVATE fp_realtime_core)

add_executable(fp_realtime_demo tools/fp_realtime_demo.cpp)
target_link_libraries(fp_realtime_demo PRIVATE fp_realtime_core)
set_target_properties(fp_realtime_demo PROPERTIES
  BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/third_party/build;${TENSORRT_ROOT}/lib;${CUDAToolkit_LIBRARY_DIR}")
```

- [ ] **Step 7: 构建**

Run:
```bash
cmake -S deploy/cpp -B deploy/cpp/build
cmake --build deploy/cpp/build -j$(nproc)
```
Expected: `fp_realtime_demo` 构建成功。

- [ ] **Step 8: 首次实机验证（固定框）**

把物体放在相机前，保证框内包含物体，Run:
```bash
./deploy/cpp/build/fp_realtime_demo \
  --box 200,120,440,420
```
Expected:
- 控制台先打印 `preparing TensorRT contexts ...`（首次建引擎可能数十秒到数分钟，之后走缓存）；
- 出现窗口，显示绿色 3D 包围盒与坐标轴；
- 控制台打印 `register ms=... score=... t=(...)`；
- 随后持续刷新 HUD：`state: TRACKING`、`track: X ms`、`fps: Y`；移动物体时框跟随。

- [ ] **Step 9: Commit**

```bash
git add deploy/cpp/src/fp_estimator.h deploy/cpp/src/fp_estimator.cpp deploy/cpp/src/pose_vis.h deploy/cpp/src/pose_vis.cpp deploy/cpp/tools/fp_realtime_demo.cpp deploy/cpp/CMakeLists.txt
git commit -m "Add FoundationPose C ABI wrapper, pose overlay, and live TRT demo skeleton"
```

---

## Task 6: 交互状态机（鼠标画框、R 重定位、Esc 取消）

**Files:**
- Modify: `deploy/cpp/tools/fp_realtime_demo.cpp`（整文件替换）

- [ ] **Step 1: 用完整交互版本替换主程序**

Replace `deploy/cpp/tools/fp_realtime_demo.cpp` with exactly:

```cpp
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "fp_estimator.h"
#include "pose_vis.h"
#include "realsense_camera.h"
#include "sam2_seg.h"

namespace {

enum class State { kSelectBox, kRegister, kTracking };

struct Args {
  std::string mesh = "obj/3DModel.obj";
  std::string refine = "deploy/onnx/artifacts/refiner_net.onnx";
  std::string score = "deploy/onnx/artifacts/score_net.onnx";
  std::string sam2_encoder = "deploy/cpp/engines/sam2_encoder_fp16.plan";
  std::string sam2_decoder = "deploy/cpp/engines/sam2_decoder_fp16.plan";
  std::string cache = "deploy/cpp/engine_cache";
  int width = 640;
  int height = 480;
  int fps = 30;
  int n_hypotheses = 252;
  int batch_size = 63;
  int refine_iters = 5;
  int track_iters = 2;
  int precision = 1;
  std::array<float, 4> box{};
  bool has_box = false;
};

struct App {
  State state = State::kSelectBox;
  fp::CameraFrame select_frame;
  bool has_select_frame = false;
  bool dragging = false;
  cv::Point drag_start{-1, -1};
  cv::Point drag_end{-1, -1};
  std::array<float, 4> pending_box{};
  bool pending_register = false;
  fp::PoseResult pose;
  bool has_pose = false;
  std::string status;
  double register_ms = 0.0;
  double track_ms = 0.0;
  int image_width = 0;
  int image_height = 0;
};

std::array<float, 4> parse_box(const std::string& text) {
  std::array<float, 4> box{};
  if (std::sscanf(text.c_str(), "%f,%f,%f,%f", &box[0], &box[1], &box[2], &box[3]) != 4) {
    throw std::runtime_error("invalid --box (expected x1,y1,x2,y2): " + text);
  }
  return box;
}

int parse_precision(const std::string& value) {
  if (value == "fp32") return 0;
  if (value == "tf32") return 1;
  if (value == "fp16") return 2;
  if (value == "bf16") return 3;
  throw std::runtime_error("unknown --precision: " + value);
}

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
      return argv[++i];
    };
    if (arg == "--mesh") a.mesh = next();
    else if (arg == "--refine") a.refine = next();
    else if (arg == "--score") a.score = next();
    else if (arg == "--sam2-encoder") a.sam2_encoder = next();
    else if (arg == "--sam2-decoder") a.sam2_decoder = next();
    else if (arg == "--cache") a.cache = next();
    else if (arg == "--width") a.width = std::stoi(next());
    else if (arg == "--height") a.height = std::stoi(next());
    else if (arg == "--fps") a.fps = std::stoi(next());
    else if (arg == "--n-hypotheses") a.n_hypotheses = std::stoi(next());
    else if (arg == "--batch-size") a.batch_size = std::stoi(next());
    else if (arg == "--refine-iters") a.refine_iters = std::stoi(next());
    else if (arg == "--track-iters") a.track_iters = std::stoi(next());
    else if (arg == "--precision") a.precision = parse_precision(next());
    else if (arg == "--box") {
      a.box = parse_box(next());
      a.has_box = true;
    } else {
      throw std::runtime_error("unknown argument: " + arg);
    }
  }
  return a;
}

double now_ms() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

cv::Mat frame_to_bgr(const fp::CameraFrame& frame) {
  cv::Mat bgr;
  cv::cvtColor(cv::Mat(frame.height, frame.width, CV_8UC3,
                       const_cast<uint8_t*>(frame.rgb.data())),
               bgr, cv::COLOR_RGB2BGR);
  return bgr;
}

void on_mouse(int event, int x, int y, int, void* userdata) {
  auto* app = static_cast<App*>(userdata);
  x = std::clamp(x, 0, std::max(0, app->image_width - 1));
  y = std::clamp(y, 0, std::max(0, app->image_height - 1));
  if (event == cv::EVENT_LBUTTONDOWN && app->state == State::kSelectBox) {
    app->dragging = true;
    app->drag_start = cv::Point(x, y);
    app->drag_end = app->drag_start;
  } else if (event == cv::EVENT_MOUSEMOVE && app->dragging) {
    app->drag_end = cv::Point(x, y);
  } else if (event == cv::EVENT_LBUTTONUP && app->dragging) {
    app->dragging = false;
    app->drag_end = cv::Point(x, y);
    const int x1 = std::min(app->drag_start.x, app->drag_end.x);
    const int y1 = std::min(app->drag_start.y, app->drag_end.y);
    const int x2 = std::max(app->drag_start.x, app->drag_end.x);
    const int y2 = std::max(app->drag_start.y, app->drag_end.y);
    if (x2 - x1 >= 10 && y2 - y1 >= 10) {
      app->pending_box = {static_cast<float>(x1), static_cast<float>(y1),
                          static_cast<float>(x2), static_cast<float>(y2)};
      app->pending_register = true;
    } else {
      app->status = "box too small, draw again";
    }
  }
}

std::string format_hud(const App& app, double fps_ema) {
  char hud[512];
  const char* state = "SELECT_BOX";
  if (app.state == State::kRegister) state = "REGISTER";
  else if (app.state == State::kTracking) state = "TRACKING";
  std::snprintf(hud, sizeof(hud),
                "state: %s\nfps: %.1f\ntrack: %.1f ms\nregister: %.0f ms\nscore: %.3f\nt=(%.3f %.3f %.3f)\n%s",
                state, fps_ema, app.track_ms, app.register_ms, app.pose.score, app.pose.pose[3],
                app.pose.pose[7], app.pose.pose[11], app.status.c_str());
  return hud;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);

    fp::RsCamera camera(args.width, args.height, args.fps);
    std::printf("camera: %s\n", camera.device_name().c_str());
    fp::Sam2Seg sam2(args.sam2_encoder, args.sam2_decoder);

    fp::FpOptions fp_options;
    fp_options.mesh = args.mesh;
    fp_options.refine_onnx = args.refine;
    fp_options.score_onnx = args.score;
    fp_options.engine_cache_dir = args.cache;
    fp_options.width = args.width;
    fp_options.height = args.height;
    fp_options.n_hypotheses = args.n_hypotheses;
    fp_options.batch_size = args.batch_size;
    fp_options.refine_iters = args.refine_iters;
    fp_options.track_iters = args.track_iters;
    fp_options.precision = args.precision;
    fp::FpEstimator estimator(fp_options);
    std::printf("preparing TensorRT contexts (this can take a while on first run)...\n");
    estimator.prepare();

    const fp::MeshBox mesh_box = fp::load_mesh_box(args.mesh);
    if (!mesh_box.valid) std::printf("warning: could not compute mesh bounding box\n");

    App app;
    if (args.has_box) {
      app.pending_box = args.box;
      app.pending_register = true;
    }
    double last_display = now_ms();
    double fps_ema = 0.0;
    const char* window = "FoundationPose D455F";
    cv::namedWindow(window, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
    cv::resizeWindow(window, 1280, 960);
    cv::setMouseCallback(window, on_mouse, &app);

    while (true) {
      fp::CameraFrame frame;
      if (!camera.grab(&frame)) continue;
      app.image_width = frame.width;
      app.image_height = frame.height;

      if (app.state == State::kSelectBox && !app.has_select_frame) {
        app.select_frame = frame;
        app.has_select_frame = true;
      }

      if (app.state == State::kRegister) {
        cv::Mat bgr = frame_to_bgr(app.select_frame);
        cv::putText(bgr, "Registering...", cv::Point(10, 24), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                    cv::Scalar(0, 255, 255), 2);
        cv::imshow(window, bgr);
        cv::waitKey(1);

        try {
          const double t0 = now_ms();
          sam2.set_image(app.select_frame.rgb.data(), app.select_frame.width,
                         app.select_frame.height);
          std::array<float, 3> ious{};
          const std::vector<uint8_t> mask = sam2.segment(app.pending_box, &ious);
          int pixels = 0;
          for (uint8_t v : mask) pixels += v != 0;
          if (pixels < 100) {
            app.status = "mask too small (" + std::to_string(pixels) + "px), draw again";
            app.state = State::kSelectBox;
            continue;
          }
          app.pose = estimator.register_frame(app.select_frame, mask);
          app.has_pose = true;
          app.state = State::kTracking;
          app.register_ms = now_ms() - t0;
          app.status.clear();
          std::printf("register ms=%.1f score=%.4f mask_px=%d iou=(%.3f,%.3f,%.3f) t=(%.3f %.3f %.3f)\n",
                      app.register_ms, app.pose.score, pixels, ious[0], ious[1], ious[2],
                      app.pose.pose[3], app.pose.pose[7], app.pose.pose[11]);
        } catch (const std::exception& e) {
          app.status = e.what();
          app.state = State::kSelectBox;
          std::fprintf(stderr, "register failed: %s\n", e.what());
        }
        continue;
      }

      cv::Mat bgr;
      if (app.state == State::kTracking) {
        try {
          const double t0 = now_ms();
          app.pose = estimator.track(frame);
          app.track_ms = now_ms() - t0;
        } catch (const std::exception& e) {
          app.status = std::string("track failed: ") + e.what();
          app.has_pose = false;
          app.select_frame = frame;
          app.has_select_frame = true;
          app.state = State::kSelectBox;
          std::fprintf(stderr, "track failed: %s\n", e.what());
          continue;
        }
        bgr = frame_to_bgr(frame);
      } else {
        bgr = frame_to_bgr(app.select_frame);
      }

      const double display_now = now_ms();
      const double inst_fps = 1000.0 / std::max(1.0, display_now - last_display);
      last_display = display_now;
      fps_ema = fps_ema == 0.0 ? inst_fps : 0.9 * fps_ema + 0.1 * inst_fps;

      if (app.state == State::kSelectBox) {
        if (app.dragging) {
          cv::rectangle(bgr, app.drag_start, app.drag_end, cv::Scalar(0, 255, 255), 2);
        }
        cv::putText(bgr, "Drag a box around the object", cv::Point(10, 24),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 2);
        if (!app.status.empty()) {
          cv::putText(bgr, app.status, cv::Point(10, 50), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                      cv::Scalar(0, 0, 255), 2);
        }
        cv::putText(bgr, format_hud(app, fps_ema), cv::Point(10, 80), cv::FONT_HERSHEY_SIMPLEX,
                    0.6, cv::Scalar(0, 255, 255), 2);
        cv::imshow(window, bgr);
        const int key = cv::waitKey(1);
        if (key == 'q' || key == 'Q') break;
        if (key == 'r' || key == 'R') {
          app.has_select_frame = false;
          continue;
        }
        if (key == 27) {
          if (app.has_pose) {
            app.state = State::kTracking;
            app.has_select_frame = false;
            app.status.clear();
          } else {
            break;
          }
        }
        if (app.pending_register) {
          app.pending_register = false;
          app.state = State::kRegister;
        }
        continue;
      }

      fp::draw_pose_overlay(bgr, app.pose.pose.data(), frame.k, mesh_box,
                            format_hud(app, fps_ema));
      cv::imshow(window, bgr);
      const int key = cv::waitKey(1);
      if (key == 'q' || key == 'Q') break;
      if (key == 'r' || key == 'R') {
        app.select_frame = frame;
        app.has_select_frame = true;
        app.state = State::kSelectBox;
        app.dragging = false;
        app.status = "drag a box, then release to re-register";
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
```

- [ ] **Step 2: 构建**

Run:
```bash
cmake --build deploy/cpp/build -j$(nproc)
```
Expected: 编译无错误、无未使用函数告警（若有 `-Wall` 告警可忽略）。

- [ ] **Step 3: 实机交互测试**

Run:
```bash
./deploy/cpp/build/fp_realtime_demo
```
Expected:
1. 窗口出现实时画面，提示 `Drag a box around the object`；
2. 鼠标拖拽框选物体并松开 → 显示 `Registering...`（约 0.5–2s）→ 出现 6D 包围盒并开始跟踪；
3. 移动物体验证框跟随；
4. 按 `R` → 画面冻结，重新画框 → 再次 register 成功；
5. 在空白区域画框 → 显示 `mask too small (...)px, draw again`，留在选择状态；
6. `Esc`（有跟踪位姿时）取消选择回到跟踪；`Q` 退出。

- [ ] **Step 4: Commit**

```bash
git add deploy/cpp/tools/fp_realtime_demo.cpp
git commit -m "Add interactive box selection, SAM2 re-registration, and tracking state machine"
```

---

## Task 7: 收尾验证与性能记录

**Files:**
- Modify: `deploy/cpp/tools/fp_realtime_demo.cpp`（仅当发现以下问题时）
- 无新增产物

- [ ] **Step 1: 完整构建**

Run:
```bash
cmake -S deploy/cpp -B deploy/cpp/build
cmake --build deploy/cpp/build -j$(nproc)
```
Expected: 所有目标（`fp_trt_run`、`fp_trt_build`、`fp_pipeline`、`sam2_offline`、`camera_probe`、`fp_realtime_demo`）构建成功。

- [ ] **Step 2: 回归：SAM2 parity**

Run:
```bash
/home/pswaction/Action/CameraCode/sam2/.venv/bin/python deploy/cpp/scripts/sam2_parity.py
```
Expected: `SAM2 C++ parity PASSED`。

FP 库与两个 FP ONNX 在本计划中未被修改，FP 回归以实机 register/track 为准；如需额外回归，可在 `foundationpose` 容器运行时执行 `pytest deploy/cpp/scripts/test_library_pipeline.py -q`（非必需）。

- [ ] **Step 3: 相机探针**

Run:
```bash
./deploy/cpp/build/camera_probe
```
Expected: `device: Intel RealSense D455F`，`depth valid pixels` > 0。

- [ ] **Step 4: 实机性能测量**

Run（物体在视野内）:
```bash
./deploy/cpp/build/fp_realtime_demo 2>&1 | tee /tmp/fp_realtime.log
```
操作：画框注册 → 移动物体 30 秒 → 按 R 重定位一次 → Q 退出。
记录 HUD/日志中的 `track` ms 与 `fps`；若 fps < 30，先用 `--track-iters 1` 重跑对比，把两组数字记录在最终汇报中（不写入代码默认值，除非用户确认）。

Expected: 注册成功；跟踪阶段帧率稳定（目标 30 FPS）；物体移出视野后跟踪发散可用 R 恢复。

- [ ] **Step 5: 错误路径检查**

- 拔掉相机后启动：`./deploy/cpp/build/fp_realtime_demo` → 应打印 `RealSense error: ...` 并退出码 1，不崩溃。
- 引擎文件缺失：临时改名 `deploy/cpp/engines/sam2_decoder_fp16.plan`，启动 → 应打印 `cannot open engine file: ...`；恢复文件名。
- 在无物体区域画框 → 窗口黄字提示且留在选择状态。

- [ ] **Step 6: 检查工作区并最终提交**

Run:
```bash
git status --short
```
Expected: 只有本计划涉及的文件被修改/新增（加上用户原有的未提交文件，如 `deploy/` 其余内容不应被意外改动）。
如需修正错误路径或日志文案，提交：
```bash
git add deploy/cpp/tools/fp_realtime_demo.cpp deploy/cpp/CMakeLists.txt
git commit -m "Polish realtime demo error handling"
```

---

## 验收对照（来自设计文档）

- [ ] 实机 640×480@30 下 TRACKING 帧率目标 30 FPS（记录实测值）。
- [ ] 首次画框后 register 成功并持续跟踪物体。
- [ ] SAM2 mask 与 Python 参考实现 IoU ≥0.99（Task 3/7）。
- [ ] 错误路径均有提示而不崩溃（Task 6/7）。
- [ ] 运行时无 PyTorch/ONNX Runtime 依赖；FP 的 ScoreNet/RefineNet 与 SAM2 全部走 TRT 引擎。

## 风险与兜底

- **SAM2 ONNX 导出失败或 TRT parser 不支持某算子**：脚本已用 `manual_sdpa` 替换 SDPA 并以 opset 17 导出；若仍失败，定位报错算子并做 ONNX 图手术（如 roll→pad/slice）。最后兜底是把 encoder+decoder 合并成单引擎（方案二），但接口与 C++ 侧保持 `segment(box)` 不变。
- **parity 略低于 0.99**：先检查 `image_embed/feat_s0/feat_s1` 的输出顺序、box 缩放（x*1024/W, y*1024/H）、归一化顺序（/255 → resize → mean/std）；不要直接放宽阈值。
- **register 时间较长（0.5–2s）**：仅在画框/按 R 时发生，可接受；不要放入跟踪帧。
- **引擎与机器绑定**：换 GPU/TRT 版本后必须重建 `deploy/cpp/engines/*.plan` 与 `engine_cache/`。
