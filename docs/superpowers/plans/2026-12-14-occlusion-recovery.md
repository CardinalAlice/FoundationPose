# 遮挡跟丢自愈（Occlusion Tracking Recovery）实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `fp_realtime_demo` 的 C++ 管线中加入遮挡/跟丢自愈：基于 track 时渲染深度一致性 `fit` 的检测、冻结种子重试、SAM2+register 全局重捕与超时手动兜底。

**Architecture:** 库侧新增两个小接口：`compute_track_fit`（track 时计算渲染深度内点比例，写入 `fp_pose_result_t.fit`）与 `fp_set_pose`（重置跟踪种子）。App 侧新增纯逻辑状态机模块 `track_recovery`（HEALTHY/SUSPECT/LOST），demo 每帧 `observe(fit)` 后决定接受位姿、冻结重试、全局重捕或转手动；全局重捕用保存的 prompt 点重跑 SAM2 decoder + 全局 register，并以 register 的 ScoreNet 分数门控。

**Tech Stack:** C++17、CMake（Unix Makefiles）、CUDA 12.6、TensorRT 10.10、OpenCV 4.10、librealsense2 2.54、vendored `foundation_pose_nvidia`（Apache-2.0）。

---

## 全局约束

- 所有命令在仓库根目录 `/media/pswaction/Action/CameraCode/FoundationPose` 下执行。
- 构建/运行在主机原生环境（不要进 Docker）；Python 测试用主机 `/usr/bin/python3`（pytest 6.2.5、numpy、cv2 已装）。
- 库构建：`cd deploy/cpp/third_party/build && make -j$(nproc)`。
- App 构建：`cd deploy/cpp/build && make -j$(nproc)`。
- 不要修改 Python FoundationPose 管线与 `deploy/onnx` ORT 后端。
- 既有资产（勿删改）：`deploy/onnx/artifacts/refiner_net.onnx`、`score_net.onnx`、`deploy/cpp/engines/sam2_*_fp16.plan`、`deploy/cpp/engine_cache/`、`demo_data/mustard0/`。
- 所有阈值/计时都按 spec：`s_ok=0.6`、`s_lost=0.3`、`s_reg=5.0`、帧计数计时。
- 每个 Task 结束必须构建通过并跑对应测试，再 commit。

## 文件结构（本计划新增/修改）

| 文件 | 责任 |
|---|---|
| `deploy/cpp/third_party/include/foundation_pose_nvidia/config.hpp` | 改：`Config::compute_track_fit` |
| `deploy/cpp/third_party/include/foundation_pose_nvidia/types.hpp` | 改：`PoseEstimate::fit` |
| `deploy/cpp/third_party/include/foundation_pose_nvidia/cuda_pipeline.hpp` | 改：`DevicePoseResult::fit`、fit kernel 声明 |
| `deploy/cpp/third_party/src/cuda_pipeline.cu` | 改：`poseFitKernel` + `computePoseFitOnDevice` |
| `deploy/cpp/third_party/include/foundation_pose_nvidia/foundation_pose.hpp` | 改：`setPose` 声明 |
| `deploy/cpp/third_party/src/foundation_pose.cpp` | 改：track fit、`setPose`、`readBestResult` 拷贝 fit |
| `deploy/cpp/third_party/include/foundation_pose_nvidia/c_api.h` | 改：`compute_track_fit`、`fit` 字段、`fp_set_pose` |
| `deploy/cpp/third_party/src/c_api.cpp` | 改：配置映射、`fp_set_pose`、`writeResult` 拷贝 fit |
| `deploy/cpp/third_party/MODIFICATIONS.md` | 改：记录补丁 |
| `deploy/cpp/src/track_recovery.{h,cpp}` | 新增：状态机 + prompt 点生成/投影 |
| `deploy/cpp/src/scene_source.{h,cpp}` | 新增：离线回放帧源（rgb/depth PNG + cam_K.txt） |
| `deploy/cpp/src/fp_estimator.{h,cpp}` | 改：fit、`set_pose`、`track(n_refine)` |
| `deploy/cpp/src/pose_vis.{h,cpp}` | 改：OBB 颜色/坐标轴开关 |
| `deploy/cpp/tools/fp_pipeline.cpp` | 改：`--recovery-selftest` |
| `deploy/cpp/tools/fp_realtime_demo.cpp` | 改：状态机接入、HUD、CLI、回放/headless |
| `deploy/cpp/tools/track_recovery_test.cpp` | 新增：状态机/prompt 单测二进制 |
| `deploy/cpp/CMakeLists.txt` | 改：新增源文件与测试目标 |
| `deploy/cpp/scripts/test_track_recovery.py` | 新增：T1/T2/T3 测试 |

---

## Task 1: 库侧 fit 指标 + `fp_pipeline --recovery-selftest`（fit 分离）

**Files:**
- Modify: `deploy/cpp/third_party/include/foundation_pose_nvidia/config.hpp`
- Modify: `deploy/cpp/third_party/include/foundation_pose_nvidia/types.hpp`
- Modify: `deploy/cpp/third_party/include/foundation_pose_nvidia/cuda_pipeline.hpp`
- Modify: `deploy/cpp/third_party/src/cuda_pipeline.cu`
- Modify: `deploy/cpp/third_party/src/foundation_pose.cpp`
- Modify: `deploy/cpp/third_party/include/foundation_pose_nvidia/c_api.h`
- Modify: `deploy/cpp/third_party/src/c_api.cpp`
- Modify: `deploy/cpp/third_party/MODIFICATIONS.md`
- Modify: `deploy/cpp/tools/fp_pipeline.cpp`
- Test: `deploy/cpp/scripts/test_track_recovery.py`

- [ ] **Step 1: 写失败测试**

Create `deploy/cpp/scripts/test_track_recovery.py` with exactly:

```python
import os
import re
import shutil
import subprocess

import cv2
import numpy as np
import pytest

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
CPP_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
PIPELINE_BIN = os.path.join(CPP_DIR, 'build', 'fp_pipeline')
DEMO_BIN = os.path.join(CPP_DIR, 'build', 'fp_realtime_demo')
RECOVERY_TEST_BIN = os.path.join(CPP_DIR, 'build', 'track_recovery_test')
THIRD_PARTY_BUILD = os.path.join(CPP_DIR, 'third_party', 'build')
TRT_LIB = '/home/pswaction/TensorRT-10.10.0.31/lib'
CUDA_LIB = '/usr/local/cuda-12.6/lib64'
SCENE_DIR = os.path.join(CODE_DIR, 'demo_data', 'mustard0')
CACHE_DIR = os.path.join(CPP_DIR, 'build', 'engine_cache')
DATA_DIR = os.path.join(CPP_DIR, 'build', 'testdata')


def _env():
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = ':'.join(
        [THIRD_PARTY_BUILD, TRT_LIB, CUDA_LIB, env.get('LD_LIBRARY_PATH', '')]
    )
    return env


def _run_selftest():
    cmd = [
        PIPELINE_BIN,
        '--mesh', os.path.join(SCENE_DIR, 'mesh', 'textured_simple.obj'),
        '--refine', os.path.join(CODE_DIR, 'deploy', 'onnx', 'artifacts', 'refiner_net.onnx'),
        '--score', os.path.join(CODE_DIR, 'deploy', 'onnx', 'artifacts', 'score_net.onnx'),
        '--scene', SCENE_DIR,
        '--cache', CACHE_DIR,
        '--precision', 'fp16',
        '--recovery-selftest',
    ]
    return subprocess.run(cmd, capture_output=True, text=True, env=_env(), timeout=900)


def test_recovery_selftest():
    result = _run_selftest()
    assert result.returncode == 0, f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'
    assert 'fit_separation=OK' in result.stdout, result.stdout
    assert 'recovery_selftest=PASS' in result.stdout, result.stdout
```

- [ ] **Step 2: 运行测试确认失败**

Run:
```bash
python3 -m pytest deploy/cpp/scripts/test_track_recovery.py -v
```
Expected: FAIL，stderr 含 `unknown argument: --recovery-selftest`。

- [ ] **Step 3: Config 增加开关**

在 `config.hpp` 的 `struct Config` 末尾（`int batch_size = 252;` 之后）追加：

```cpp
  int batch_size = 252;  // RefineNet mini-batch chunk size (effective bs = min(n_hypotheses, batch_size); ScoreNet is not micro-batched)
  // Non-zero: trackFrame measures render-depth inlier ratio into PoseEstimate::fit.
  bool compute_track_fit = false;
```

- [ ] **Step 4: 类型与 kernel 声明**

`types.hpp` 的 `struct PoseEstimate` 改为：

```cpp
struct PoseEstimate {
  Mat4f pose = Mat4f::identity();  // Object-to-camera, original mesh frame.
  float score = 0.0f;
  float fit = 0.0f;  // Render-depth inlier ratio in [0,1] (track, compute_track_fit).
};
```

`cuda_pipeline.hpp` 的 `struct DevicePoseResult` 改为：

```cpp
struct DevicePoseResult {
  Mat4f pose;
  float score = 0.0f;
  float fit = 0.0f;
  int index = -1;
};
```

在 `cuda_pipeline.hpp` 的 `selectBestPoseOnDevice` 声明之后追加：

```cpp
void computePoseFitOnDevice(const float* network_rendered,
                            const float* network_observed,
                            int crop_pixels,
                            float tolerance,
                            DevicePoseResult* result,
                            cudaStream_t stream);
```

- [ ] **Step 5: 实现 fit kernel**

在 `cuda_pipeline.cu` 的匿名 namespace 内、`selectBestPoseKernel` 之后（`}  // namespace` 之前）追加：

```cpp
__global__ void poseFitKernel(const float* rendered,
                              const float* observed,
                              int crop_pixels,
                              float tolerance_sq,
                              DevicePoseResult* result) {
  __shared__ int fg_shared[256];
  __shared__ int inlier_shared[256];
  int fg = 0;
  int inliers = 0;
  for (int i = threadIdx.x; i < crop_pixels; i += blockDim.x) {
    const float rx = rendered[3 * crop_pixels + i];
    const float ry = rendered[4 * crop_pixels + i];
    const float rz = rendered[5 * crop_pixels + i];
    if (rx == 0.0f && ry == 0.0f && rz == 0.0f) {
      continue;  // rendered background / invalid
    }
    ++fg;
    const float ox = observed[3 * crop_pixels + i];
    const float oy = observed[4 * crop_pixels + i];
    const float oz = observed[5 * crop_pixels + i];
    if (ox == 0.0f && oy == 0.0f && oz == 0.0f) {
      continue;  // observed depth invalid
    }
    const float dx = ox - rx;
    const float dy = oy - ry;
    const float dz = oz - rz;
    if (dx * dx + dy * dy + dz * dz <= tolerance_sq) {
      ++inliers;
    }
  }
  fg_shared[threadIdx.x] = fg;
  inlier_shared[threadIdx.x] = inliers;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      fg_shared[threadIdx.x] += fg_shared[threadIdx.x + stride];
      inlier_shared[threadIdx.x] += inlier_shared[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const int min_pixels = max(100, crop_pixels / 100);
    result->fit = fg >= min_pixels
                      ? static_cast<float>(inlier_shared[0]) / static_cast<float>(fg)
                      : 0.0f;
  }
}
```

同时把 `selectBestPoseKernel` 结尾改为（新增 `fit` 清零，保证 register 返回 0）：

```cpp
  result->score = best_score;
  result->fit = 0.0f;
  result->index = best;
}
```

在 `cuda_pipeline.cu` 的 `selectBestPoseOnDevice` 实现之后追加：

```cpp
void computePoseFitOnDevice(const float* network_rendered,
                            const float* network_observed,
                            int crop_pixels,
                            float tolerance,
                            DevicePoseResult* result,
                            cudaStream_t stream) {
  poseFitKernel<<<1, 256, 0, stream>>>(network_rendered, network_observed, crop_pixels,
                                       tolerance * tolerance, result);
  checkCuda(cudaGetLastError(), "poseFitKernel");
}
```

- [ ] **Step 6: track 中计算 fit**

`foundation_pose.cpp` 的 `trackFrame` 末尾，把：

```cpp
  const float score_one = 1.0f;
  checkCuda(cudaMemcpyAsync(workspace_->scores.data(), &score_one, sizeof(float),
                            cudaMemcpyHostToDevice, stream_->get()),
            "cudaMemcpyAsync tracking score");
  selectBestPoseOnDevice(poses, workspace_->scores.as<float>(), 1, mesh_.center,
                         workspace_->best_result.as<DevicePoseResult>(),
                         stream_->get());
  copyPoseOnDevice(poses, workspace_->previous_centered_pose.as<float>(), stream_->get());
  return readBestResult();
```

替换为：

```cpp
  const float score_one = 1.0f;
  checkCuda(cudaMemcpyAsync(workspace_->scores.data(), &score_one, sizeof(float),
                            cudaMemcpyHostToDevice, stream_->get()),
            "cudaMemcpyAsync tracking score");
  selectBestPoseOnDevice(poses, workspace_->scores.as<float>(), 1, mesh_.center,
                         workspace_->best_result.as<DevicePoseResult>(),
                         stream_->get());
  if (config_.compute_track_fit) {
    prepareNetworkInputs(poses, 1, width, height, intrinsics, 0.1f);
    computePoseFitOnDevice(workspace_->network_rendered.as<float>(),
                           workspace_->network_observed.as<float>(),
                           workspace_->crop_pixels, 0.1f,
                           workspace_->best_result.as<DevicePoseResult>(),
                           stream_->get());
  }
  copyPoseOnDevice(poses, workspace_->previous_centered_pose.as<float>(), stream_->get());
  return readBestResult();
```

并把 `readBestResult` 中改为：

```cpp
  PoseEstimate estimate;
  estimate.pose = result.pose;
  estimate.score = result.score;
  estimate.fit = result.fit;
  return estimate;
```

- [ ] **Step 7: C API 暴露开关与字段**

`c_api.h` 的 `fp_config_t` 末尾追加：

```c
  int compute_track_fit; /**< Non-zero: fp_track_frame measures the render-depth inlier
                              ratio into fp_pose_result_t::fit (adds one render + a
                              small crop statistic per tracked frame). */
```

`fp_pose_result_t` 末尾追加：

```c
  float fit; /**< Render-depth inlier ratio in [0,1] from track when
                  compute_track_fit is enabled; 0 otherwise (register always 0). */
```

`c_api.cpp` 的 `toConfig` 在 `if (input->batch_size > 0)` 之后追加：

```cpp
  config.compute_track_fit = input->compute_track_fit != 0;
```

`fp_default_config` 末尾追加：

```cpp
  config->compute_track_fit = defaults.compute_track_fit ? 1 : 0;
```

`writeResult` 末尾追加：

```cpp
  result->fit = estimate.fit;
```

`MODIFICATIONS.md` 末尾追加：

```markdown
3. Added occlusion-recovery support: `Config::compute_track_fit` makes `trackFrame`
   report a render-depth inlier ratio (`PoseEstimate::fit`,
   `fp_pose_result_t::fit`) computed by `computePoseFitKernel`; `selectBestPoseKernel`
   zeroes `fit` so register stays unaffected.
```

- [ ] **Step 8: fp_pipeline 自测（fit 部分）**

`fp_pipeline.cpp` 的 `Options` 增加：

```cpp
  bool recovery_selftest = false;
```

`parseArgs` 增加：

```cpp
    else if (arg == "--recovery-selftest") o.recovery_selftest = true;
```

把必填参数检查改为：

```cpp
  if (o.mesh.empty() || o.refine.empty() || o.score.empty() ||
      (!o.no_save && !o.recovery_selftest && o.out.empty())) {
    throw std::runtime_error("missing required arguments");
  }
```

usage 字符串追加 `[--recovery-selftest]`。

在 `cfg.tensorrt_precision = ...` 之后追加：

```cpp
    cfg.compute_track_fit = opt.recovery_selftest ? 1 : 0;
```

在 `fp_prepare` 成功之后、`pose_dir` 初始化之前插入：

```cpp
    if (opt.recovery_selftest) {
      fp_image_view_t view{};
      view.width = first.width;
      view.height = first.height;
      view.rgb_u8 = first.rgb.data();
      view.depth_m = first.depth.data();
      view.mask_u8 = first.mask.data();
      view.k_row_major = K.data();

      fp_pose_result_t reg{};
      if (fp_register_frame(handle, &view, -1, -1, &reg, error.data(), error.size()) != 0) {
        std::fprintf(stderr, "selftest register failed: %s\n", error.data());
        fp_destroy(handle);
        return 1;
      }
      view.mask_u8 = nullptr;

      fp_pose_result_t visible{};
      if (fp_track_frame(handle, &view, 0, &visible, error.data(), error.size()) != 0) {
        std::fprintf(stderr, "selftest visible track failed: %s\n", error.data());
        fp_destroy(handle);
        return 1;
      }

      FrameData blank = first;
      std::fill(blank.depth.begin(), blank.depth.end(), 0.0f);
      fp_image_view_t blank_view = view;
      blank_view.depth_m = blank.depth.data();
      fp_pose_result_t blank_pose{};
      if (fp_track_frame(handle, &blank_view, 0, &blank_pose, error.data(), error.size()) != 0) {
        std::fprintf(stderr, "selftest blank track failed: %s\n", error.data());
        fp_destroy(handle);
        return 1;
      }

      std::printf("selftest fit_visible=%.4f fit_blank=%.4f\n", visible.fit, blank_pose.fit);
      if (!(visible.fit >= 0.5f && blank_pose.fit <= 0.1f)) {
        std::fprintf(stderr, "selftest fit separation FAILED\n");
        fp_destroy(handle);
        return 2;
      }
      std::printf("selftest fit_separation=OK\n");
      std::printf("recovery_selftest=PASS\n");
      fp_destroy(handle);
      return 0;
    }
```

- [ ] **Step 9: 构建并跑测试**

Run:
```bash
cd deploy/cpp/third_party/build && make -j$(nproc)
cd deploy/cpp/build && make -j$(nproc) fp_pipeline
python3 -m pytest deploy/cpp/scripts/test_track_recovery.py -v
```
Expected: `1 passed`；stdout 含 `selftest fit_visible=... fit_blank=...`、`selftest fit_separation=OK`、`recovery_selftest=PASS`。

若 `fit_visible < 0.5`：先打印实测值，确认 register 位姿正确后把容差 0.1 按 0.05/0.15 各试一次并记录；仍不达标则停止并回报数据，不要放宽测试。

- [ ] **Step 10: Commit**

```bash
git add deploy/cpp/third_party/include/foundation_pose_nvidia/config.hpp \
        deploy/cpp/third_party/include/foundation_pose_nvidia/types.hpp \
        deploy/cpp/third_party/include/foundation_pose_nvidia/cuda_pipeline.hpp \
        deploy/cpp/third_party/include/foundation_pose_nvidia/c_api.h \
        deploy/cpp/third_party/src/cuda_pipeline.cu \
        deploy/cpp/third_party/src/foundation_pose.cpp \
        deploy/cpp/third_party/src/c_api.cpp \
        deploy/cpp/third_party/MODIFICATIONS.md \
        deploy/cpp/tools/fp_pipeline.cpp \
        deploy/cpp/scripts/test_track_recovery.py
git commit -m "Add render-depth fit metric for tracked poses"
```

---

## Task 2: `fp_set_pose`（种子重置）+ 自测扩展

**Files:**
- Modify: `deploy/cpp/third_party/include/foundation_pose_nvidia/foundation_pose.hpp`
- Modify: `deploy/cpp/third_party/src/foundation_pose.cpp`
- Modify: `deploy/cpp/third_party/include/foundation_pose_nvidia/c_api.h`
- Modify: `deploy/cpp/third_party/src/c_api.cpp`
- Modify: `deploy/cpp/third_party/MODIFICATIONS.md`
- Modify: `deploy/cpp/tools/fp_pipeline.cpp`
- Test: `deploy/cpp/scripts/test_track_recovery.py`

- [ ] **Step 1: 扩展失败测试**

在 `test_recovery_selftest` 中加入：

```python
    assert 'set_pose=OK' in result.stdout, result.stdout
```

Run:
```bash
python3 -m pytest deploy/cpp/scripts/test_track_recovery.py -v
```
Expected: FAIL（stdout 无 `set_pose=OK`）。

- [ ] **Step 2: 声明 setPose**

`foundation_pose.hpp` 的 public 区（`trackFrame` 之后）追加：

```cpp
  // Resets the internal tracking seed (original-mesh object-to-camera pose).
  void setPose(const float* pose_row_major);
```

- [ ] **Step 3: 实现 setPose**

`foundation_pose.cpp` 在 `trackFrame` 之后追加：

```cpp
void FoundationPose::setPose(const float* pose_row_major) {
  if (pose_row_major == nullptr) {
    throw FoundationPoseError("Pose pointer is required");
  }
  for (int i = 0; i < 16; ++i) {
    if (!std::isfinite(pose_row_major[i])) {
      throw FoundationPoseError("Pose contains non-finite values");
    }
  }
  // selectBestPoseKernel stores the centered-mesh form (t - R * center); invert it.
  float centered[16] = {};
  const float center[3] = {mesh_.center.x, mesh_.center.y, mesh_.center.z};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      centered[r * 4 + c] = pose_row_major[r * 4 + c];
    }
    centered[r * 4 + 3] = pose_row_major[r * 4 + 3];
    for (int c = 0; c < 3; ++c) {
      centered[r * 4 + 3] += pose_row_major[r * 4 + c] * center[c];
    }
  }
  centered[15] = 1.0f;
  checkCuda(cudaMemcpyAsync(workspace_->previous_centered_pose.data(), centered,
                            16 * sizeof(float), cudaMemcpyHostToDevice, stream_->get()),
            "cudaMemcpyAsync setPose");
  stream_->synchronize();
  has_previous_pose_ = true;
}
```

- [ ] **Step 4: C API 包装**

`c_api.h` 在 `fp_track_frame` 声明之后追加：

```c
/**
 * @brief Override the tracking seed (e.g. freeze the last confident pose while
 *        the object is occluded). `pose_row_major` is a 4x4 object-to-camera
 *        transform in meters.
 * @return `0` on success, non-zero on failure (see @p error_buffer).
 */
FP_API int fp_set_pose(fp_handle_t* handle,
                       const float* pose_row_major,
                       char* error_buffer,
                       size_t error_buffer_size);
```

`c_api.cpp` 在 `fp_track_frame` 之后追加：

```cpp
int fp_set_pose(fp_handle_t* handle,
                const float* pose_row_major,
                char* error_buffer,
                size_t error_buffer_size) {
  try {
    if (handle == nullptr || handle->estimator == nullptr || pose_row_major == nullptr) {
      throw FoundationPoseError("Invalid handle or pose");
    }
    handle->estimator->setPose(pose_row_major);
    writeError(error_buffer, error_buffer_size, "");
    return 0;
  } catch (const std::exception& e) {
    writeError(error_buffer, error_buffer_size, e.what());
    return 1;
  }
}
```

`MODIFICATIONS.md` 追加：

```markdown
4. Added `fp_set_pose` / `FoundationPose::setPose` to reset the tracking seed
   (needed to freeze the last confident pose during occlusion).
```

- [ ] **Step 5: 自测扩展（种子重置确定性）**

在 `fp_pipeline.cpp` 的自测块中，把：

```cpp
      std::printf("selftest fit_separation=OK\n");
      std::printf("recovery_selftest=PASS\n");
```

替换为：

```cpp
      std::printf("selftest fit_separation=OK\n");

      if (N < 2) {
        std::fprintf(stderr, "selftest requires at least 2 frames\n");
        fp_destroy(handle);
        return 1;
      }
      FrameData second = scene.empty() ? loadRawFrame(opt.frames, 1, W, H, false)
                                       : loadSceneFrame(scene, rgb_paths[1], false);
      fp_image_view_t second_view{};
      second_view.width = second.width;
      second_view.height = second.height;
      second_view.rgb_u8 = second.rgb.data();
      second_view.depth_m = second.depth.data();
      second_view.mask_u8 = nullptr;
      second_view.k_row_major = K.data();

      fp_pose_result_t pose_a{};
      if (fp_track_frame(handle, &second_view, -1, &pose_a, error.data(), error.size()) != 0) {
        std::fprintf(stderr, "selftest track A failed: %s\n", error.data());
        fp_destroy(handle);
        return 1;
      }
      if (fp_set_pose(handle, reg.pose_row_major, error.data(), error.size()) != 0) {
        std::fprintf(stderr, "selftest set_pose failed: %s\n", error.data());
        fp_destroy(handle);
        return 1;
      }
      fp_pose_result_t pose_b{};
      if (fp_track_frame(handle, &second_view, -1, &pose_b, error.data(), error.size()) != 0) {
        std::fprintf(stderr, "selftest track B failed: %s\n", error.data());
        fp_destroy(handle);
        return 1;
      }
      float rot_diff = 0.0f;
      float trans_diff = 0.0f;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          rot_diff = std::max(rot_diff, std::fabs(pose_a.pose_row_major[r * 4 + c] -
                                                  pose_b.pose_row_major[r * 4 + c]));
        }
        trans_diff = std::max(trans_diff, std::fabs(pose_a.pose_row_major[r * 4 + 3] -
                                                    pose_b.pose_row_major[r * 4 + 3]));
      }
      std::printf("selftest set_pose_rot=%.6f set_pose_trans=%.6f\n", rot_diff, trans_diff);
      if (rot_diff > 1e-3f || trans_diff > 1e-4f) {
        std::fprintf(stderr, "selftest set_pose determinism FAILED\n");
        fp_destroy(handle);
        return 2;
      }
      std::printf("selftest set_pose=OK\n");
      std::printf("recovery_selftest=PASS\n");
```

- [ ] **Step 6: 构建并跑测试**

Run:
```bash
cd deploy/cpp/third_party/build && make -j$(nproc)
cd deploy/cpp/build && make -j$(nproc) fp_pipeline
python3 -m pytest deploy/cpp/scripts/test_track_recovery.py -v
```
Expected: `1 passed`；stdout 含 `set_pose=OK`、`recovery_selftest=PASS`。

- [ ] **Step 7: Commit**

```bash
git add deploy/cpp/third_party/include/foundation_pose_nvidia/foundation_pose.hpp \
        deploy/cpp/third_party/include/foundation_pose_nvidia/c_api.h \
        deploy/cpp/third_party/src/foundation_pose.cpp \
        deploy/cpp/third_party/src/c_api.cpp \
        deploy/cpp/third_party/MODIFICATIONS.md \
        deploy/cpp/tools/fp_pipeline.cpp \
        deploy/cpp/scripts/test_track_recovery.py
git commit -m "Add fp_set_pose to reset the tracking seed"
```

---

## Task 3: `track_recovery` 状态机与 prompt 工具

**Files:**
- Create: `deploy/cpp/src/track_recovery.h`
- Create: `deploy/cpp/src/track_recovery.cpp`
- Create: `deploy/cpp/tools/track_recovery_test.cpp`
- Modify: `deploy/cpp/CMakeLists.txt`
- Test: `deploy/cpp/scripts/test_track_recovery.py`

- [ ] **Step 1: 扩展失败测试**

在 `test_track_recovery.py` 追加：

```python
def test_state_machine_and_prompts():
    result = subprocess.run([RECOVERY_TEST_BIN], capture_output=True, text=True,
                            env=_env(), timeout=120)
    assert result.returncode == 0, f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'
    assert 'track_recovery_test=PASS' in result.stdout, result.stdout
```

Run:
```bash
cd deploy/cpp/build && make -j$(nproc) track_recovery_test
```
Expected: 构建失败（`No rule to make target 'track_recovery_test'`）。

- [ ] **Step 2: 写头文件**

Create `deploy/cpp/src/track_recovery.h` with exactly:

```cpp
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "sam2_seg.h"

namespace fp {

enum class Health { kHealthy, kSuspect, kLost };

struct RecoveryConfig {
  float s_ok = 0.6f;              // fit acceptance threshold
  float s_lost = 0.3f;            // fit loss threshold
  float s_reg = 5.0f;             // register ScoreNet logit acceptance threshold
  int lost_frames = 3;            // consecutive fit < s_lost -> LOST
  int recover_frames = 2;         // consecutive fit >= s_ok -> HEALTHY
  int retry_iters = 5;            // track iterations while SUSPECT/LOST
  int reacquire_delay_frames = 45;   // first global attempt after LOST (~1.5 s)
  int reacquire_period_frames = 60;  // global attempt period (~2 s)
  int lost_timeout_frames = 300;     // manual fallback (~10 s)
};

const char* health_name(Health health);

class TrackRecovery {
 public:
  explicit TrackRecovery(const RecoveryConfig& config = {});

  void reset_healthy();

  // Call once per tracked frame with the render-depth fit. pose_valid=false
  // (exception / non-finite pose) is treated as fit=0.
  void observe(float fit, bool pose_valid);

  Health health() const { return health_; }
  bool accept_pose() const { return accept_pose_; }
  bool attempt_global() const { return attempt_global_; }
  bool fallback_manual() const { return fallback_manual_; }
  int retry_iters() const { return config_.retry_iters; }
  int lost_frames_elapsed() const;
  int frames_until_attempt() const;
  const RecoveryConfig& config() const { return config_; }

 private:
  RecoveryConfig config_;
  Health health_ = Health::kHealthy;
  int frame_ = 0;
  int low_streak_ = 0;
  int ok_streak_ = 0;
  int lost_start_frame_ = -1;
  int last_attempt_frame_ = -1;
  bool fallback_reported_ = false;
  bool accept_pose_ = false;
  bool attempt_global_ = false;
  bool fallback_manual_ = false;
};

// Up to `max_points` positive prompt points sampled at local maxima of the mask
// distance transform (image pixel coordinates).
std::vector<PromptPoint> make_mask_prompt_points(const std::vector<uint8_t>& mask,
                                                 int width, int height, int max_points);

// Projects `center_obj` through `pose` (object->camera) and intrinsics.
// Returns false when behind the camera or outside the image.
bool project_center_prompt(const float pose[16], const std::array<float, 9>& k,
                           const float center_obj[3], int width, int height,
                           PromptPoint* point);

}  // namespace fp
```

- [ ] **Step 3: 写实现**

Create `deploy/cpp/src/track_recovery.cpp` with exactly:

```cpp
#include "track_recovery.h"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

namespace fp {
namespace {

bool fit_ok(float fit, bool pose_valid, float threshold) {
  return pose_valid && std::isfinite(fit) && fit >= threshold;
}

bool fit_lost(float fit, bool pose_valid, float threshold) {
  return !pose_valid || !std::isfinite(fit) || fit < threshold;
}

}  // namespace

const char* health_name(Health health) {
  switch (health) {
    case Health::kHealthy:
      return "HEALTHY";
    case Health::kSuspect:
      return "SUSPECT";
    case Health::kLost:
      return "LOST";
  }
  return "UNKNOWN";
}

TrackRecovery::TrackRecovery(const RecoveryConfig& config) : config_(config) {}

void TrackRecovery::reset_healthy() {
  health_ = Health::kHealthy;
  low_streak_ = 0;
  ok_streak_ = 0;
  lost_start_frame_ = -1;
  last_attempt_frame_ = -1;
  fallback_reported_ = false;
  accept_pose_ = false;
  attempt_global_ = false;
  fallback_manual_ = false;
}

void TrackRecovery::observe(float fit, bool pose_valid) {
  ++frame_;
  accept_pose_ = false;
  attempt_global_ = false;
  fallback_manual_ = false;
  const bool ok = fit_ok(fit, pose_valid, config_.s_ok);
  const bool lost = fit_lost(fit, pose_valid, config_.s_lost);

  if (health_ == Health::kHealthy) {
    if (ok) {
      accept_pose_ = true;
    } else {
      health_ = Health::kSuspect;
      ok_streak_ = 0;
      low_streak_ = lost ? 1 : 0;
      if (lost && low_streak_ >= config_.lost_frames) {
        health_ = Health::kLost;
        lost_start_frame_ = frame_;
        last_attempt_frame_ = frame_;
      }
    }
    return;
  }

  if (ok) {
    ++ok_streak_;
    low_streak_ = 0;
    if (ok_streak_ >= config_.recover_frames) {
      health_ = Health::kHealthy;
      accept_pose_ = true;
      ok_streak_ = 0;
      lost_start_frame_ = -1;
      last_attempt_frame_ = -1;
      fallback_reported_ = false;
    }
    return;
  }

  ok_streak_ = 0;
  low_streak_ = lost ? low_streak_ + 1 : 0;

  if (health_ == Health::kSuspect) {
    if (lost && low_streak_ >= config_.lost_frames) {
      health_ = Health::kLost;
      lost_start_frame_ = frame_;
      last_attempt_frame_ = frame_;
    }
    return;
  }

  const int elapsed = frame_ - lost_start_frame_;
  if (elapsed >= config_.lost_timeout_frames && !fallback_reported_) {
    fallback_reported_ = true;
    fallback_manual_ = true;
    return;
  }
  if (elapsed >= config_.reacquire_delay_frames &&
      frame_ - last_attempt_frame_ >= config_.reacquire_period_frames) {
    last_attempt_frame_ = frame_;
    attempt_global_ = true;
  }
}

int TrackRecovery::lost_frames_elapsed() const {
  if (health_ != Health::kLost) {
    return 0;
  }
  return frame_ - lost_start_frame_;
}

int TrackRecovery::frames_until_attempt() const {
  if (health_ != Health::kLost) {
    return 0;
  }
  const int elapsed = frame_ - lost_start_frame_;
  if (elapsed < config_.reacquire_delay_frames) {
    return config_.reacquire_delay_frames - elapsed;
  }
  return std::max(0, config_.reacquire_period_frames - (frame_ - last_attempt_frame_));
}

std::vector<PromptPoint> make_mask_prompt_points(const std::vector<uint8_t>& mask,
                                                 int width, int height, int max_points) {
  std::vector<PromptPoint> points;
  if (width <= 0 || height <= 0 || max_points <= 0 ||
      mask.size() != static_cast<std::size_t>(width) * height) {
    return points;
  }
  cv::Mat binary(height, width, CV_8UC1, const_cast<uint8_t*>(mask.data()));
  cv::Mat dist;
  cv::distanceTransform(binary, dist, cv::DIST_L2, 5);
  double max_val = 0.0;
  cv::minMaxLoc(dist, nullptr, &max_val);
  if (max_val <= 0.0) {
    return points;
  }
  const double min_sep = std::max(5.0, max_val * 0.3);
  for (int iter = 0; iter < max_points; ++iter) {
    double best = 0.0;
    cv::Point best_pt;
    cv::minMaxLoc(dist, nullptr, &best, nullptr, &best_pt);
    if (best <= 0.0) {
      break;
    }
    PromptPoint point;
    point.x = static_cast<float>(best_pt.x);
    point.y = static_cast<float>(best_pt.y);
    point.label = 1;
    points.push_back(point);
    cv::circle(dist, best_pt, static_cast<int>(std::lround(min_sep)), cv::Scalar(0), -1);
  }
  return points;
}

bool project_center_prompt(const float pose[16], const std::array<float, 9>& k,
                           const float center_obj[3], int width, int height,
                           PromptPoint* point) {
  if (point == nullptr) {
    return false;
  }
  float cam[3];
  for (int r = 0; r < 3; ++r) {
    cam[r] = pose[r * 4 + 0] * center_obj[0] + pose[r * 4 + 1] * center_obj[1] +
             pose[r * 4 + 2] * center_obj[2] + pose[r * 4 + 3];
  }
  if (cam[2] <= 1e-6f) {
    return false;
  }
  const float u = k[0] * cam[0] / cam[2] + k[2];
  const float v = k[4] * cam[1] / cam[2] + k[5];
  if (u < 0.0f || v < 0.0f || u >= static_cast<float>(width) ||
      v >= static_cast<float>(height)) {
    return false;
  }
  point->x = u;
  point->y = v;
  point->label = 1;
  return true;
}

}  // namespace fp
```

- [ ] **Step 4: 写单测二进制**

Create `deploy/cpp/tools/track_recovery_test.cpp` with exactly:

```cpp
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "track_recovery.h"

int main() {
  using fp::Health;
  bool ok = true;

  auto expect = [&ok](bool cond, const char* name) {
    std::printf("%s %s\n", cond ? "PASS" : "FAIL", name);
    if (!cond) ok = false;
  };

  {
    fp::RecoveryConfig cfg;
    cfg.lost_frames = 3;
    cfg.recover_frames = 2;
    fp::TrackRecovery tr(cfg);
    tr.observe(0.9f, true);
    expect(tr.accept_pose() && tr.health() == Health::kHealthy, "healthy accepts");
    tr.observe(0.9f, true);
    tr.observe(0.1f, true);
    expect(tr.health() == Health::kSuspect && !tr.accept_pose(), "enters suspect");
    tr.observe(0.1f, true);
    tr.observe(0.1f, true);
    expect(tr.health() == Health::kLost, "enters lost after 3 low fits");
    expect(tr.lost_frames_elapsed() == 0, "lost elapsed starts at zero");
    tr.observe(0.8f, true);
    expect(tr.health() == Health::kLost && !tr.accept_pose(), "one high fit is not enough");
    tr.observe(0.8f, true);
    expect(tr.health() == Health::kHealthy && tr.accept_pose(), "recovers after 2 high fits");
  }

  {
    fp::RecoveryConfig cfg;
    cfg.lost_frames = 1;
    cfg.reacquire_delay_frames = 2;
    cfg.reacquire_period_frames = 3;
    cfg.lost_timeout_frames = 100;
    fp::TrackRecovery tr(cfg);
    tr.observe(0.1f, true);
    expect(tr.health() == Health::kLost, "lost_frames=1 enters lost immediately");
    tr.observe(0.1f, true);
    expect(!tr.attempt_global(), "no attempt before delay");
    tr.observe(0.1f, true);
    expect(tr.attempt_global(), "attempt after delay");
    tr.observe(0.1f, true);
    expect(!tr.attempt_global(), "no attempt before period");
    tr.observe(0.1f, true);
    tr.observe(0.1f, true);
    expect(tr.attempt_global(), "attempt again after period");
  }

  {
    fp::RecoveryConfig cfg;
    cfg.lost_frames = 1;
    cfg.reacquire_delay_frames = 1000;
    cfg.lost_timeout_frames = 3;
    fp::TrackRecovery tr(cfg);
    tr.observe(0.1f, true);
    tr.observe(0.1f, true);
    tr.observe(0.1f, true);
    expect(!tr.fallback_manual(), "no fallback before timeout");
    tr.observe(0.1f, true);
    expect(tr.fallback_manual(), "fallback at timeout");
    tr.observe(0.1f, true);
    expect(!tr.fallback_manual(), "fallback reported once");
    tr.reset_healthy();
    tr.observe(0.9f, true);
    expect(tr.health() == Health::kHealthy, "reset after fallback");
  }

  {
    std::vector<std::uint8_t> mask(100 * 100, 0);
    for (int y = 30; y < 70; ++y) {
      for (int x = 30; x < 70; ++x) {
        mask[y * 100 + x] = 255;
      }
    }
    const auto points = fp::make_mask_prompt_points(mask, 100, 100, 5);
    expect(points.size() == 5, "mask prompt count");
    bool inside = true;
    for (const auto& p : points) {
      if (p.x < 30.0f || p.x >= 70.0f || p.y < 30.0f || p.y >= 70.0f) {
        inside = false;
      }
    }
    expect(inside, "mask prompts inside mask");
    if (!points.empty()) {
      expect(points[0].label == 1, "positive label");
    }
  }

  {
    const float pose[16] = {1, 0, 0, 0.1f, 0, 1, 0, 0.2f, 0, 0, 1, 0.8f, 0, 0, 0, 1};
    const std::array<float, 9> k = {500, 0, 320, 0, 500, 240, 0, 0, 1};
    const float center[3] = {0, 0, 0};
    fp::PromptPoint p;
    expect(fp::project_center_prompt(pose, k, center, 640, 480, &p), "center projects");
    expect(std::fabs(p.x - 382.5f) < 1e-3f && std::fabs(p.y - 365.0f) < 1e-3f,
           "center pixel");
    const float behind[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, -0.8f, 0, 0, 0, 1};
    expect(!fp::project_center_prompt(behind, k, center, 640, 480, &p),
           "behind camera rejected");
    const float outside[16] = {1, 0, 0, 5.0f, 0, 1, 0, 0.2f, 0, 0, 1, 0.8f, 0, 0, 0, 1};
    expect(!fp::project_center_prompt(outside, k, center, 640, 480, &p),
           "outside image rejected");
  }

  std::printf(ok ? "track_recovery_test=PASS\n" : "track_recovery_test=FAIL\n");
  return ok ? 0 : 1;
}
```

- [ ] **Step 5: CMake 接入**

`CMakeLists.txt` 的 `fp_realtime_core` 源列表加 `src/track_recovery.cpp`：

```cmake
add_library(fp_realtime_core STATIC
  src/sam2_seg.cpp
  src/realsense_camera.cpp
  src/fp_estimator.cpp
  src/pose_vis.cpp
  src/track_recovery.cpp)
```

在 `fp_realtime_demo` 目标之后追加：

```cmake
add_executable(track_recovery_test tools/track_recovery_test.cpp)
target_link_libraries(track_recovery_test PRIVATE fp_realtime_core)
set_target_properties(track_recovery_test PROPERTIES
  BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/third_party/build;${TENSORRT_ROOT}/lib;${CUDAToolkit_LIBRARY_DIR}")
```

- [ ] **Step 6: 构建并跑测试**

Run:
```bash
cd deploy/cpp/build && make -j$(nproc) track_recovery_test
python3 -m pytest deploy/cpp/scripts/test_track_recovery.py -v
```
Expected: `2 passed`；binary 输出 `track_recovery_test=PASS`。

- [ ] **Step 7: Commit**

```bash
git add deploy/cpp/src/track_recovery.h deploy/cpp/src/track_recovery.cpp \
        deploy/cpp/tools/track_recovery_test.cpp deploy/cpp/CMakeLists.txt \
        deploy/cpp/scripts/test_track_recovery.py
git commit -m "Add track recovery state machine and prompt helpers"
```

---

## Task 4: `FpEstimator` 封装 fit / set_pose / 重试迭代

**Files:**
- Modify: `deploy/cpp/src/fp_estimator.h`
- Modify: `deploy/cpp/src/fp_estimator.cpp`

- [ ] **Step 1: 修改头文件**

`fp_estimator.h` 的 `FpOptions` 末尾追加：

```cpp
  float mesh_unit_scale = 1.0f;  // 1.0 for meters, 0.001 for millimeters
  bool compute_track_fit = true;
```

`PoseResult` 改为：

```cpp
struct PoseResult {
  std::array<float, 16> pose{};
  float score = 0.0f;
  float fit = 0.0f;
};
```

方法区改为：

```cpp
  void prepare();
  PoseResult register_frame(const CameraFrame& frame, const std::vector<uint8_t>& mask);
  PoseResult track(const CameraFrame& frame, int n_refine = -1);
  void set_pose(const std::array<float, 16>& pose);
```

- [ ] **Step 2: 修改实现**

`fp_estimator.cpp` 构造函数中，在 `config.tensorrt_precision = options_.precision;` 之后追加：

```cpp
  config.compute_track_fit = options_.compute_track_fit ? 1 : 0;
```

`register_frame` 的返回值处改为：

```cpp
  PoseResult out;
  for (int i = 0; i < 16; ++i) out.pose[i] = result.pose_row_major[i];
  out.score = result.score;
  out.fit = result.fit;
  return out;
```

`track` 改为：

```cpp
PoseResult FpEstimator::track(const CameraFrame& frame, int n_refine) {
  fp_image_view_t view{};
  view.width = frame.width;
  view.height = frame.height;
  view.rgb_u8 = frame.rgb.data();
  view.depth_m = frame.depth.data();
  view.mask_u8 = nullptr;
  view.k_row_major = frame.k.data();

  fp_pose_result_t result{};
  char err[4096] = {0};
  if (fp_track_frame(handle_, &view, n_refine, &result, err, sizeof(err)) != 0) {
    throw_fp_error("fp_track_frame failed", err);
  }
  PoseResult out;
  for (int i = 0; i < 16; ++i) out.pose[i] = result.pose_row_major[i];
  out.score = result.score;
  out.fit = result.fit;
  return out;
}

void FpEstimator::set_pose(const std::array<float, 16>& pose) {
  char err[4096] = {0};
  if (fp_set_pose(handle_, pose.data(), err, sizeof(err)) != 0) {
    throw_fp_error("fp_set_pose failed", err);
  }
}
```

- [ ] **Step 3: 构建**

Run:
```bash
cd deploy/cpp/build && make -j$(nproc) fp_realtime_demo
```
Expected: 编译通过。

- [ ] **Step 4: Commit**

```bash
git add deploy/cpp/src/fp_estimator.h deploy/cpp/src/fp_estimator.cpp
git commit -m "Expose track fit and seed reset in FpEstimator"
```

---

## Task 5: 回放帧源 + demo headless/replay 冒烟测试

**Files:**
- Create: `deploy/cpp/src/scene_source.h`
- Create: `deploy/cpp/src/scene_source.cpp`
- Modify: `deploy/cpp/CMakeLists.txt`
- Modify: `deploy/cpp/tools/fp_realtime_demo.cpp`
- Test: `deploy/cpp/scripts/test_track_recovery.py`

- [ ] **Step 1: 写失败测试**

在 `test_track_recovery.py` 追加：

```python
def _make_replay_dir(name, num_frames, blank_range=None):
    out = os.path.join(DATA_DIR, name)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, 'rgb'))
    os.makedirs(os.path.join(out, 'depth'))
    names = sorted(os.listdir(os.path.join(SCENE_DIR, 'rgb')))[:num_frames]
    for name_ in names:
        shutil.copy2(os.path.join(SCENE_DIR, 'rgb', name_), os.path.join(out, 'rgb', name_))
        shutil.copy2(os.path.join(SCENE_DIR, 'depth', name_), os.path.join(out, 'depth', name_))
    shutil.copy2(os.path.join(SCENE_DIR, 'cam_K.txt'), os.path.join(out, 'cam_K.txt'))
    if blank_range:
        for i in range(blank_range[0], blank_range[1] + 1):
            name_ = names[i]
            rgb = cv2.imread(os.path.join(out, 'rgb', name_), cv2.IMREAD_UNCHANGED)
            cv2.imwrite(os.path.join(out, 'rgb', name_), np.zeros_like(rgb))
            depth = cv2.imread(os.path.join(out, 'depth', name_), cv2.IMREAD_UNCHANGED)
            cv2.imwrite(os.path.join(out, 'depth', name_), np.zeros_like(depth))
    return out


def _mask_box():
    names = sorted(os.listdir(os.path.join(SCENE_DIR, 'rgb')))
    mask = cv2.imread(os.path.join(SCENE_DIR, 'masks', names[0]), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.nonzero(mask)
    assert len(xs) > 0
    return f'{xs.min()},{ys.min()},{xs.max()},{ys.max()}'


def _run_demo(scene, extra=None):
    cmd = [
        DEMO_BIN,
        '--mesh', os.path.join(SCENE_DIR, 'mesh', 'textured_simple.obj'),
        '--refine', os.path.join(CODE_DIR, 'deploy', 'onnx', 'artifacts', 'refiner_net.onnx'),
        '--score', os.path.join(CODE_DIR, 'deploy', 'onnx', 'artifacts', 'score_net.onnx'),
        '--cache', CACHE_DIR,
        '--precision', 'fp16',
        '--replay', scene,
        '--headless',
        '--box', _mask_box(),
    ]
    if extra:
        cmd += extra
    return subprocess.run(cmd, capture_output=True, text=True, env=_env(), timeout=900)


def test_replay_smoke():
    scene = _make_replay_dir('recovery_smoke', 5)
    result = _run_demo(scene)
    assert result.returncode == 0, f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'
    lines = [line for line in result.stdout.splitlines() if line.startswith('replay ')]
    assert len(lines) >= 3, result.stdout
```

Run:
```bash
python3 -m pytest deploy/cpp/scripts/test_track_recovery.py::test_replay_smoke -v
```
Expected: FAIL，stderr 含 `unknown argument: --replay`。

- [ ] **Step 2: 写帧源头文件**

Create `deploy/cpp/src/scene_source.h` with exactly:

```cpp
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
```

- [ ] **Step 3: 写帧源实现**

Create `deploy/cpp/src/scene_source.cpp` with exactly:

```cpp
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
  if (!rgb.isContinuous()) rgb = rgb.clone();
  out->width = rgb.cols;
  out->height = rgb.rows;
  out->rgb.assign(rgb.data, rgb.data + rgb.total() * 3);

  const std::string name = fs::path(rgb_path).filename().string();
  const cv::Mat depth =
      cv::imread((fs::path(dir_) / "depth" / name).string(), cv::IMREAD_UNCHANGED);
  if (depth.empty()) throw std::runtime_error("cannot read depth for " + name);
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
    if (d < 0.001f) d = 0.0f;
  }
  out->k = k_;
  return true;
}

}  // namespace fp
```

- [ ] **Step 4: CMake 加入源文件**

`fp_realtime_core` 源列表增加 `src/scene_source.cpp`：

```cmake
add_library(fp_realtime_core STATIC
  src/sam2_seg.cpp
  src/realsense_camera.cpp
  src/fp_estimator.cpp
  src/pose_vis.cpp
  src/track_recovery.cpp
  src/scene_source.cpp)
```

- [ ] **Step 5: demo 增加回放/headless 骨架**

`fp_realtime_demo.cpp` 的 include 区追加：

```cpp
#include <memory>

#include "scene_source.h"
```

`Args` 增加：

```cpp
  std::string replay;
  int num_frames = 0;
  bool headless = false;
```

`parse_args` 增加：

```cpp
    else if (arg == "--replay") a.replay = next();
    else if (arg == "--num-frames") a.num_frames = std::stoi(next());
    else if (arg == "--headless") a.headless = true;
```

`parse_args` 校验追加：

```cpp
  if (a.headless && a.replay.empty()) {
    throw std::runtime_error("--headless requires --replay");
  }
```

`main` 中把：

```cpp
    fp::RsCamera camera(args.width, args.height, args.fps);
    std::printf("camera: %s\n", camera.device_name().c_str());
```

替换为：

```cpp
    std::unique_ptr<fp::RsCamera> camera;
    std::unique_ptr<fp::SceneSource> replay;
    int stream_width = args.width;
    int stream_height = args.height;
    if (!args.replay.empty()) {
      replay = std::make_unique<fp::SceneSource>(args.replay, args.num_frames);
      stream_width = replay->width();
      stream_height = replay->height();
      std::printf("replay: %s (%dx%d)\n", args.replay.c_str(), stream_width, stream_height);
    } else {
      camera = std::make_unique<fp::RsCamera>(args.width, args.height, args.fps);
      std::printf("camera: %s\n", camera->device_name().c_str());
    }
```

`fp_options.width/height` 改为 `stream_width` / `stream_height`。

窗口初始化改为：

```cpp
    const char* window = "FoundationPose D455F";
    if (!args.headless) {
      cv::namedWindow(window, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
      cv::resizeWindow(window, 1280, 960);
      cv::setMouseCallback(window, on_mouse, &app);
    }
    auto ui_show = [&](const cv::Mat& image) {
      if (!args.headless) cv::imshow(window, image);
    };
    auto ui_key = [&](int delay) -> int { return args.headless ? -1 : cv::waitKey(delay); };
    auto ui_alive = [&]() { return args.headless ? true : window_alive(window); };
```

主循环取帧改为：

```cpp
      fp::CameraFrame frame;
      bool got = false;
      if (camera) {
        got = camera->grab(&frame);
      } else {
        got = replay->grab(&frame);
        if (!got) break;
      }
      if (!got) {
        const int key = ui_key(1);
        if (key == 'q' || key == 'Q') break;
        if (!ui_alive()) break;
        continue;
      }
      const int frame_index = app.frame_counter++;
```

`App` 增加 `int frame_counter = 0;`。

把 select 分支的 `cv::imshow(window, bgr);` 改为 `ui_show(bgr);`，`cv::waitKey(1)` 改为 `ui_key(1)`，`window_alive(window)` 改为 `ui_alive()`；register 分支同理。删除原来重复的 `const char* window = ...`。

- [ ] **Step 6: 构建并跑冒烟测试**

Run:
```bash
cd deploy/cpp/build && make -j$(nproc) fp_realtime_demo
python3 -m pytest deploy/cpp/scripts/test_track_recovery.py -v
```
Expected: `3 passed`。

- [ ] **Step 7: Commit**

```bash
git add deploy/cpp/src/scene_source.h deploy/cpp/src/scene_source.cpp \
        deploy/cpp/CMakeLists.txt deploy/cpp/tools/fp_realtime_demo.cpp \
        deploy/cpp/scripts/test_track_recovery.py
git commit -m "Add replay frame source and headless demo mode"
```

---

## Task 6: demo 接入自愈状态机与全局重捕 + T2 短遮挡测试

**Files:**
- Modify: `deploy/cpp/tools/fp_realtime_demo.cpp`
- Modify: `deploy/cpp/src/pose_vis.h`
- Modify: `deploy/cpp/src/pose_vis.cpp`
- Test: `deploy/cpp/scripts/test_track_recovery.py`

- [ ] **Step 1: 写失败测试（T2 短遮挡）**

在 `test_track_recovery.py` 追加：

```python
def _parse_replay(stdout):
    frames = {}
    events = []
    for line in stdout.splitlines():
        if line.startswith('replay '):
            m = re.match(r'replay frame=(\d+) health=(\w+) fit=([-\d.]+) pose=(.*)', line)
            assert m, line
            frames[int(m.group(1))] = {
                'health': m.group(2),
                'fit': float(m.group(3)),
                'pose': [float(v) for v in m.group(4).split()],
            }
        elif line.startswith('recovery '):
            events.append(dict(tok.split('=', 1) for tok in line.split()[1:]))
    return frames, events


def _pose_metrics(a, b):
    ra = np.array(a[:9], dtype=np.float64).reshape(3, 3)
    rb = np.array(b[:9], dtype=np.float64).reshape(3, 3)
    ta = np.array(a[9:], dtype=np.float64)
    tb = np.array(b[9:], dtype=np.float64)
    dt = np.linalg.norm(ta - tb) * 1000.0
    r = ra @ rb.T
    dr = np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))
    return dt, dr


def test_short_occlusion_recovers():
    baseline_dir = _make_replay_dir('recovery_baseline', 30)
    occluded_dir = _make_replay_dir('recovery_occluded', 30, (10, 14))
    baseline = _run_demo(baseline_dir)
    occluded = _run_demo(occluded_dir)
    assert baseline.returncode == 0, baseline.stderr
    assert occluded.returncode == 0, occluded.stderr

    frames_b, _ = _parse_replay(baseline.stdout)
    frames_o, events = _parse_replay(occluded.stdout)
    assert frames_b and frames_o

    lost = [e for e in events if e['event'] == 'lost']
    recovered = [e for e in events if e['event'] == 'recovered']
    assert lost, occluded.stdout
    assert int(lost[0]['frame']) <= 13, occluded.stdout
    assert recovered, occluded.stdout
    assert 15 <= int(recovered[0]['frame']) <= 25, occluded.stdout

    last = max(frames_b)
    dt, dr = _pose_metrics(frames_o[last]['pose'], frames_b[last]['pose'])
    print(f'final pose diff: dt={dt:.2f} mm dr={dr:.2f} deg')
    assert dt <= 5.0
    assert dr <= 2.0
```

Run:
```bash
python3 -m pytest deploy/cpp/scripts/test_track_recovery.py::test_short_occlusion_recovers -v
```
Expected: FAIL（demo 没有 recovery 逻辑，且 `fit` 字段未显示）。

- [ ] **Step 2: pose_vis 支持颜色/坐标轴开关**

`pose_vis.h` 的声明改为：

```cpp
void draw_pose_overlay(cv::Mat& bgr, const float pose[16], const std::array<float, 9>& k,
                       const MeshBox& box, const std::string& hud,
                       const cv::Scalar& color = cv::Scalar(0, 255, 0),
                       bool draw_axes = true);
```

`pose_vis.cpp` 中：

- 签名同步改为带默认参数（实现不写默认值）：

```cpp
void draw_pose_overlay(cv::Mat& bgr, const float pose[16], const std::array<float, 9>& k,
                       const MeshBox& box, const std::string& hud,
                       const cv::Scalar& color, bool draw_axes) {
```

- OBB 边颜色 `cv::Scalar(0, 255, 0)` 改为 `color`。
- 从 `const float axis_len = ...` 到坐标轴循环结束（`for (int a = 0; a < 3; ++a) { ... }`）整体包进 `if (draw_axes) { ... }`。

- [ ] **Step 3: demo 增加恢复字段与 HUD**

`App` 增加：

```cpp
  int frame_counter = 0;
  fp::Health health = fp::Health::kHealthy;
  fp::TrackRecovery recovery;
  fp::PoseResult last_good;
  bool has_last_good = false;
  std::vector<fp::PromptPoint> mask_prompt_points;
  bool prompt_b_next = false;
  float current_fit = 0.0f;
```

include 区追加：

```cpp
#include "track_recovery.h"
```

`format_hud` 改为（health/fit/lost 信息）：

```cpp
std::string format_hud(const App& app, double fps_ema) {
  char hud[1024];
  const char* state = "SELECT_POINTS";
  if (app.state == State::kRegister) state = "REGISTER";
  else if (app.state == State::kTracking) state = "TRACKING";
  std::snprintf(hud, sizeof(hud),
                "state: %s\nhealth: %s\nfps: %.1f\ntrack: %.1f ms\nfit: %.3f\n"
                "enc: %.1f ms\ndec: %.1f ms\nregister: %.1f ms\nscore: %.3f\n"
                "t=(%.3f %.3f %.3f)\nlost: %d f  next: %d f\n%s",
                state, fp::health_name(app.health), fps_ema, app.track_ms, app.current_fit,
                app.encoder_ms, app.decoder_ms, app.register_ms, app.pose.score,
                app.pose.pose[3], app.pose.pose[7], app.pose.pose[11],
                app.recovery.lost_frames_elapsed(), app.recovery.frames_until_attempt(),
                app.status.c_str());
  return hud;
}
```

`Args` 增加：

```cpp
  bool track_fit = true;
  int retry_iters = 5;
  float s_ok = 0.6f;
  float s_lost = 0.3f;
  float s_reg = 5.0f;
  int lost_frames = 3;
  int recover_frames = 2;
  int reacquire_delay_frames = 45;
  int reacquire_period_frames = 60;
  int lost_timeout_frames = 300;
```

`parse_args` 增加：

```cpp
    else if (arg == "--no-track-fit") a.track_fit = false;
    else if (arg == "--retry-iters") a.retry_iters = std::stoi(next());
    else if (arg == "--s-ok") a.s_ok = std::stof(next());
    else if (arg == "--s-lost") a.s_lost = std::stof(next());
    else if (arg == "--s-reg") a.s_reg = std::stof(next());
    else if (arg == "--lost-frames") a.lost_frames = std::stoi(next());
    else if (arg == "--recover-frames") a.recover_frames = std::stoi(next());
    else if (arg == "--reacquire-delay-frames") a.reacquire_delay_frames = std::stoi(next());
    else if (arg == "--reacquire-period-frames") a.reacquire_period_frames = std::stoi(next());
    else if (arg == "--lost-timeout-frames") a.lost_timeout_frames = std::stoi(next());
```

`fp_options` 增加：

```cpp
    fp_options.compute_track_fit = args.track_fit;
```

在 `App app;` 之后初始化状态机：

```cpp
    fp::RecoveryConfig recovery_config;
    recovery_config.s_ok = args.s_ok;
    recovery_config.s_lost = args.s_lost;
    recovery_config.s_reg = args.s_reg;
    recovery_config.lost_frames = args.lost_frames;
    recovery_config.recover_frames = args.recover_frames;
    recovery_config.retry_iters = args.retry_iters;
    recovery_config.reacquire_delay_frames = args.reacquire_delay_frames;
    recovery_config.reacquire_period_frames = args.reacquire_period_frames;
    recovery_config.lost_timeout_frames = args.lost_timeout_frames;
    app.recovery = fp::TrackRecovery(recovery_config);
```

- [ ] **Step 4: 注册成功后保存 last_good 与 prompt 点**

在 register 分支的 `app.has_pose = true;` 之前追加：

```cpp
          app.has_last_good = true;
          app.last_good = app.pose;
          app.mask_prompt_points = fp::make_mask_prompt_points(
              mask, app.select_frame.width, app.select_frame.height, 5);
          app.health = fp::Health::kHealthy;
          app.recovery.reset_healthy();
```

- [ ] **Step 5: 增加全局重捕函数**

在匿名 namespace 内、`format_hud` 之前追加：

```cpp
bool attempt_reacquire(App* app, const fp::CameraFrame& frame, fp::FpEstimator* estimator,
                       fp::Sam2Seg* sam2, const fp::MeshBox& mesh_box) {
  std::vector<fp::PromptPoint> points;
  if (app->prompt_b_next) {
    fp::PromptPoint center;
    if (fp::project_center_prompt(app->last_good.pose.data(), frame.k, mesh_box.center,
                                  frame.width, frame.height, &center)) {
      points.push_back(center);
    }
  }
  app->prompt_b_next = !app->prompt_b_next;
  if (points.empty()) {
    points = app->mask_prompt_points;
  }
  if (points.empty()) {
    std::printf("recovery event=reacquire_skipped reason=no_prompt\n");
    return false;
  }

  try {
    sam2->set_image(frame.rgb.data(), frame.width, frame.height);
    std::array<float, 3> ious{};
    const std::vector<uint8_t> mask = sam2->segment(points, &ious);
    std::size_t pixels = 0;
    std::size_t valid_depth = 0;
    for (std::size_t i = 0; i < mask.size(); ++i) {
      if (mask[i] != 0) {
        ++pixels;
        if (frame.depth[i] > 0.0f) {
          ++valid_depth;
        }
      }
    }
    const double area = static_cast<double>(frame.width) * frame.height;
    const double depth_ratio =
        pixels > 0 ? static_cast<double>(valid_depth) / static_cast<double>(pixels) : 0.0;
    std::printf("recovery event=reacquire_mask pixels=%zu depth=%.3f\n", pixels, depth_ratio);
    if (pixels < static_cast<std::size_t>(kMinMaskPixels) || pixels > 0.4 * area ||
        depth_ratio < 0.6) {
      return false;
    }

    const fp::PoseResult pose = estimator->register_frame(frame, mask);
    ensure_finite_pose(pose, "reacquire register");
    const float z = pose.pose[11];
    bool pose_ok = pose.score >= app->recovery.config().s_reg && z >= 0.05f && z <= 5.0f;
    if (pose_ok && mesh_box.valid) {
      fp::PromptPoint center;
      pose_ok = fp::project_center_prompt(pose.pose.data(), frame.k, mesh_box.center,
                                          frame.width, frame.height, &center);
    }
    if (!pose_ok) {
      std::printf("recovery event=global_rejected score=%.4f z=%.3f\n", pose.score, z);
      return false;
    }

    app->pose = pose;
    app->has_pose = true;
    app->has_last_good = true;
    app->last_good = pose;
    app->mask_prompt_points =
        fp::make_mask_prompt_points(mask, frame.width, frame.height, 5);
    app->health = fp::Health::kHealthy;
    app->recovery.reset_healthy();
    std::printf("recovery event=global_accepted score=%.4f\n", pose.score);
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "reacquire failed: %s\n", e.what());
    return false;
  }
}
```

- [ ] **Step 6: 替换 TRACKING 主循环段**

把从 `cv::Mat bgr;`（tracking 分支的开头）到该分支结束的现有代码（原 `fp_realtime_demo.cpp` 跟踪段）整体替换为：

```cpp
      bool pose_valid = true;
      const bool retry = app.recovery.health() != fp::Health::kHealthy;
      try {
        if (retry && app.has_last_good) {
          estimator.set_pose(app.last_good.pose);
        }
        const double t0 = now_ms();
        app.pose = estimator.track(frame, retry ? app.recovery.retry_iters() : -1);
        app.track_ms = now_ms() - t0;
        ensure_finite_pose(app.pose, "track");
      } catch (const std::exception& e) {
        pose_valid = false;
        std::fprintf(stderr, "track failed (frame %d): %s\n", frame_index, e.what());
      }

      app.current_fit = pose_valid ? app.pose.fit : 0.0f;
      if (args.track_fit) {
        app.recovery.observe(app.current_fit, pose_valid);
        const fp::Health prev_health = app.health;
        app.health = app.recovery.health();
        if (app.recovery.accept_pose()) {
          app.has_pose = true;
          app.has_last_good = true;
          app.last_good = app.pose;
        }
        if (app.health != prev_health) {
          if (app.health == fp::Health::kSuspect) {
            std::printf("recovery frame=%d event=suspect fit=%.4f\n", frame_index,
                        app.current_fit);
          } else if (app.health == fp::Health::kLost) {
            std::printf("recovery frame=%d event=lost fit=%.4f\n", frame_index,
                        app.current_fit);
          } else if (app.health == fp::Health::kHealthy) {
            std::printf("recovery frame=%d event=recovered fit=%.4f\n", frame_index,
                        app.current_fit);
          }
        }
      } else if (pose_valid) {
        app.health = fp::Health::kHealthy;
        app.has_pose = true;
        app.has_last_good = true;
        app.last_good = app.pose;
      }

      if (app.recovery.attempt_global()) {
        std::printf("recovery frame=%d event=global_attempt fit=%.4f\n", frame_index,
                    app.current_fit);
        if (!args.headless) {
          cv::Mat bgr = frame_to_bgr(frame);
          cv::putText(bgr, "REACQUIRING...", cv::Point(10, 24), cv::FONT_HERSHEY_SIMPLEX,
                      0.8, cv::Scalar(0, 255, 255), 2);
          cv::imshow(window, bgr);
          cv::waitKey(1);
        }
        attempt_reacquire(&app, frame, &estimator, &sam2, mesh_box);
      }

      if (app.recovery.fallback_manual()) {
        std::printf("recovery frame=%d event=fallback_manual\n", frame_index);
        clear_selection(&app);
        app.status = "lost: click the object to re-register";
        app.state = State::kSelectPoints;
        continue;
      }

      cv::Mat bgr = frame_to_bgr(frame);
      const double display_now = now_ms();
      const double inst_fps = 1000.0 / std::max(1.0, display_now - last_display);
      last_display = display_now;
      fps_ema = fps_ema == 0.0 ? inst_fps : 0.9 * fps_ema + 0.1 * inst_fps;

      if (++tracked_frames % 30 == 0) {
        std::printf("track ms=%.1f fps=%.1f fit=%.3f\n", app.track_ms, fps_ema,
                    app.current_fit);
      }

      if (!args.replay.empty()) {
        const fp::PoseResult& shown = app.has_last_good ? app.last_good : app.pose;
        std::printf("replay frame=%d health=%s fit=%.4f pose=", frame_index,
                    fp::health_name(app.health), app.current_fit);
        for (int r = 0; r < 3; ++r) {
          for (int c = 0; c < 3; ++c) {
            std::printf("%.6f ", shown.pose[r * 4 + c]);
          }
        }
        std::printf("%.6f %.6f %.6f\n", shown.pose[3], shown.pose[7], shown.pose[11]);
        std::fflush(stdout);
      }

      const bool draw_good = app.health == fp::Health::kHealthy && app.has_pose;
      const float* draw_pose =
          draw_good || !app.has_last_good ? app.pose.pose.data() : app.last_good.pose.data();
      const cv::Scalar overlay_color =
          draw_good ? cv::Scalar(0, 255, 0) : cv::Scalar(160, 160, 160);
      fp::draw_pose_overlay(bgr, draw_pose, frame.k, mesh_box, format_hud(app, fps_ema),
                            overlay_color, draw_good);
      ui_show(bgr);
      const int key = ui_key(1);
      if (key == 'q' || key == 'Q') break;
      if (key == 'r' || key == 'R') {
        clear_selection(&app);
        app.state = State::kSelectPoints;
        app.status = "left-click + / right-click -";
      }
      if (!ui_alive()) break;
```

- [ ] **Step 7: 构建并跑 T2**

Run:
```bash
cd deploy/cpp/build && make -j$(nproc) fp_realtime_demo
python3 -m pytest deploy/cpp/scripts/test_track_recovery.py -v
```
Expected: `4 passed`；T2 输出 `final pose diff` 且 dt ≤5 mm、dr ≤2°。

若 T2 未恢复：先看 stdout 中 `recovery event=` 序列与 `replay ... fit=` 值，确认遮挡帧 fit 是否为 0、恢复帧 fit 是否 ≥0.6；若恢复延迟略超，仅调整测试窗口需先与用户确认，不要改 spec 阈值。

- [ ] **Step 8: Commit**

```bash
git add deploy/cpp/tools/fp_realtime_demo.cpp deploy/cpp/src/pose_vis.h \
        deploy/cpp/src/pose_vis.cpp deploy/cpp/scripts/test_track_recovery.py
git commit -m "Add occlusion recovery to the realtime demo"
```

---

## Task 7: T3 超时兜底测试

**Files:**
- Test: `deploy/cpp/scripts/test_track_recovery.py`

- [ ] **Step 1: 写测试**

在 `test_track_recovery.py` 追加：

```python
def test_long_occlusion_falls_back():
    scene = _make_replay_dir('recovery_long_occlusion', 50, (10, 49))
    result = _run_demo(scene, [
        '--reacquire-delay-frames', '5',
        '--reacquire-period-frames', '10',
        '--lost-timeout-frames', '20',
    ])
    assert result.returncode == 0, f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'
    _, events = _parse_replay(result.stdout)
    names = [event['event'] for event in events]
    assert 'global_attempt' in names, result.stdout
    assert 'fallback_manual' in names, result.stdout
    assert 'recovered' not in names, result.stdout
    assert 'global_accepted' not in names, result.stdout
```

- [ ] **Step 2: 运行**

Run:
```bash
python3 -m pytest deploy/cpp/scripts/test_track_recovery.py::test_long_occlusion_falls_back -v
```
Expected: PASS。若 `fallback_manual` 缺失，打印 stdout 检查 LOST 帧计数与 `--lost-timeout-frames` 语义（帧计数从进入 LOST 起算）。

- [ ] **Step 3: 全量测试**

Run:
```bash
python3 -m pytest deploy/cpp/scripts/test_track_recovery.py -v
```
Expected: `5 passed`。

- [ ] **Step 4: Commit**

```bash
git add deploy/cpp/scripts/test_track_recovery.py
git commit -m "Test long occlusion fallback to manual selection"
```

---

## Task 8: 文档、回归与实机验收清单

**Files:**
- Modify: `deploy/cpp/third_party/MODIFICATIONS.md`（若前序任务未覆盖）
- Test: 全量 `test_track_recovery.py`

- [ ] **Step 1: 确认补丁记录完整**

检查 `MODIFICATIONS.md` 含 fit（第 3 条）与 set_pose（第 4 条）两条记录；缺哪条就补上 Task 1/2 给出的对应文本。

- [ ] **Step 2: 全量构建**

Run:
```bash
cd deploy/cpp/third_party/build && make -j$(nproc)
cd deploy/cpp/build && make -j$(nproc)
```
Expected: 所有目标构建成功。

- [ ] **Step 3: 回归测试**

Run:
```bash
python3 -m pytest deploy/cpp/scripts/test_track_recovery.py -v
```
Expected: `5 passed`（T1 自测、状态机单测、回放冒烟、T2 短遮挡、T3 超时兜底）。

- [ ] **Step 4: 实机验收（手动，必须在有 D455F 的主机执行）**

```bash
./deploy/cpp/build/fp_realtime_demo --precision fp16
```
逐项确认并记录在 commit message/汇报中：

1. 正常跟踪 60 s：HUD `health` 始终 HEALTHY，0 次误入 LOST；HUD `fps` ≥28。
2. 手在物体前遮挡约 2 s：≤5 帧出现 `recovery ... event=lost`；移开后自动 `event=recovered`，无需按键。
3. 移走物体 >10 s：出现 `event=fallback_manual`，HUD 提示点击物体；按 Esc 可回到 LOST 继续自动尝试。
4. 遮挡后把物体换个位置：出现 `global_attempt`；成功则 `global_accepted` 并恢复，失败则安全走手动兜底，且不出现错误位姿被当作成功（无 `global_accepted`）。
5. 记录实测 fit 分布（可见段/遮挡段）与 HEALTHY 帧率；若默认阈值需要调整，更新 `RecoveryConfig` 默认值并在 commit message 写明依据。

- [ ] **Step 5: 最终提交**

若 Step 1 补了 `MODIFICATIONS.md`：

```bash
git add deploy/cpp/third_party/MODIFICATIONS.md
git commit -m "Document occlusion recovery library patches"
```

若无改动则跳过本步（不要 `git add -A`，避免把引擎缓存/产物提交进仓库）。

---

## 验收标准（对应 spec §10.4）

- T1：`fp_pipeline --recovery-selftest` 通过（`fit_visible ≥0.5`、`fit_blank ≤0.1`、set_pose 确定性 ΔR ≤1e-3 / Δt ≤1e-4）。
- T2：短遮挡 ≤13 帧检出、≤25 帧恢复、末帧位姿 vs 基线 ≤5 mm / 2°。
- T3：长遮挡触发 `global_attempt`、无错误接受、出现 `fallback_manual`。
- 实机：短遮挡全自动恢复；超时转手动；HEALTHY ≥28 FPS。

## 风险提示（实施时注意）

- fit 阈值依赖场景深度质量：若实测可见段 fit 偏低，先检查深度对齐/反光；调整默认值必须记录实测分布。
- 全局重捕同步阻塞约 0.7–2.1 s：LOST 期间可接受；若影响交互再评估线程化（本期不做）。
- `s_reg` 是 register 的 ScoreNet logit（batch=252 语义），不要与 fit 混用。
