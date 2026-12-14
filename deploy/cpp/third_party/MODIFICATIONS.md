# Local modifications

Upstream: https://github.com/nvidia-isaac/foundation-pose-inference-library
Source: `main` branch tarball downloaded 2026-12-12.
License: Apache-2.0 (see `LICENSE`).

Changes for this deployment (CUDA 12.6, TensorRT 10.10, GCC 11):

1. `src/c_api.cpp`: removed the C++20 `<format>` dependency (GCC 11's libstdc++
   does not provide it) and replaced the two `std::format` calls with a small
   `std::ostringstream` helper.
2. `tools/foundation_pose_cli.cpp`: tensor names changed to `A` / `B` /
   `score_logit` to match the ONNX models exported in `deploy/onnx/artifacts/`.
3. Added occlusion-recovery support: `Config::compute_track_fit` makes `trackFrame`
   report a render-depth inlier ratio (`PoseEstimate::fit`,
   `fp_pose_result_t::fit`) computed by `computePoseFitOnDevice` (kernel
   `poseFitKernel`); `selectBestPoseKernel` zeroes `fit` so register stays unaffected.
   This is a C ABI change: trailing fields were added to `fp_config_t`
   (`compute_track_fit`) and `fp_pose_result_t` (`fit`), so all callers must be
   rebuilt against the updated headers (no SONAME bump; the repo builds all
   consumers from source).
4. Added `fp_set_pose` / `FoundationPose::setPose` to reset the tracking seed
   (needed to freeze the last confident pose during occlusion). The input is
   validated as a finite 4x4 SE(3) matrix: bottom row `[0, 0, 0, 1]`,
   orthonormal rotation (`R^T R = I`) with determinant `+1` (tolerance `1e-3`);
   invalid input throws `FoundationPoseError`, which `fp_set_pose` reports as a
   non-zero return with an error message.

Build notes: upstream requires CMake >= 3.24 (CUDA C++20 dialect support); we
build with a user-installed CMake 4.5 (`~/.local/bin/cmake`) and
`-DCMAKE_CUDA_ARCHITECTURES=86 -DCUDAToolkit_ROOT=/usr/local/cuda-12.6
-DTENSORRT_ROOT=/home/pswaction/TensorRT-10.10.0.31`. Although upstream targets
CUDA 13 / driver 580, this revision builds and runs on CUDA 12.6 / TensorRT
10.10 with driver 570.
