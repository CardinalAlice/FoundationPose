# D455F + SAM2 + FoundationPose 全 TensorRT 实时 6D 位姿检测设计

- 日期：2026-12-13
- 状态：待实施
- 范围：新增一条主机原生 C++ 实时管线；不改动原有 Python FoundationPose 代码路径。

## 1. 目标

- 用 Intel RealSense D455F 实时采集 RGB-D，对 `obj/3DModel.obj` 单个物体输出 6D 位姿（object-to-camera 4×4）。
- mask 由 SAM2（`sam2.1_hiera_base_plus.pt`）生成，仅在初始化/重定位时使用。
- 所有神经网络均以 TensorRT 运行：FoundationPose 的 ScoreNet/RefineNet 由 `foundation_pose_nvidia` 库内部构建并执行 TRT 引擎；SAM2 encoder/decoder 导出 ONNX 后用 trtexec 构建 TRT 引擎。
- 整个流程用 C++ 实现（采集、预处理、推理、后处理、可视化）。
- 交付形态：带可视化的 demo 程序；实时窗口叠加 6D 包围盒、坐标轴、FPS、耗时。

## 2. 已确认的决策

| 决策点 | 选择 |
|---|---|
| SAM2 使用方式 | A：仅初始化/按 R 重定位时分割；跟踪帧不跑 SAM2 |
| 相机流 | 640×480@30，color RGB8 + depth Z16，深度对齐到彩色 |
| 运行环境 | 主机原生（非 Docker） |
| 输出/集成 | 仅 demo 可视化 + 控制台日志；不落盘、不做 ROS/网络接口 |
| SAM2 集成方式 | 方案一：encoder、decoder 拆分为两个静态 TRT 引擎 |

## 3. 总体架构与数据流

单进程、单线程主循环：

```
D455F ── RGB 640×480@30 + Depth(对齐) + K ──┐
                                            ▼
        ┌──────────── 每帧（TRACKING 态）─────────────┐
        │ fp_track_frame() → 位姿 → 画框/轴/HUD          │
        └──────────────────────────────────────────────┘

首次 / 按 R（SELECT_BOX 态）：
  冻结当前帧 → 鼠标画框 → SAM2 encoder(TRT) → SAM2 decoder(TRT, box)
             → 二值 mask → fp_register_frame() → TRACKING
```

- FoundationPose：调用 `deploy/cpp/third_party` 中 `foundation_pose_nvidia` 的 C ABI（`fp_create` / `fp_prepare` / `fp_register_frame` / `fp_track_frame` / `fp_destroy`）。该库内部按 ONNX 自动构建 TRT 引擎（缓存至 `engine_cache_dir`）、自带 CUDA 光栅化器。
- SAM2：新增两个静态形状 TRT 引擎，C++ 侧用现有 `fp::TrtRunner` 执行。
- 相机采集、SAM2、FP、UI 全部在 C++ 中完成。

## 4. 组件划分与接口

### 4.1 `RsCamera`（新增 `deploy/cpp/src/realsense_camera.{h,cpp}`）

职责：打开并配置 D455F，输出与 FP/SAM2 约定的帧数据。

- 流配置：color `RS2_FORMAT_RGB8` 640×480@30；depth `RS2_FORMAT_Z16` 640×480@30；`rs2::align(RS2_STREAM_COLOR)` 将深度对齐到彩色。
- 内参：从 color `video_stream_profile` 取 `fx, fy, ppx, ppy`，组装 3×3 行主序 float K。
- 帧获取：`poll_for_frames()` 优先，取最新帧并丢弃积压，限制端到端延迟。
- 输出结构：

```cpp
struct CameraFrame {
  int width, height;
  std::vector<uint8_t> rgb;    // HWC RGB, W*H*3
  std::vector<float> depth;    // H*W, 米；depth<1mm 置 0
  std::array<float, 9> K;      // 行主序
};
```

- 错误：设备不存在/流配置不支持时抛出异常，附带枚举到的可用 profile 提示。

### 4.2 `Sam2Seg`（新增 `deploy/cpp/src/sam2_seg.{h,cpp}`）

职责：加载 encoder/decoder 引擎，对给定帧做 mask 分割。

引擎张量约定（导出时固定）：

| 引擎 | 输入 | 输出 |
|---|---|---|
| encoder | `image` (1,3,1024,1024) float32 | `image_embed` (1,256,64,64)、`feat_s0` (1,32,256,256)、`feat_s1` (1,64,128,128) |
| decoder | `image_embed`、`feat_s0`、`feat_s1`、`box` (1,4) float32 | `masks` (1,3,256,256)、`iou` (1,3) |

- `image_pe` 由 decoder 导出封装内部通过 prompt encoder 生成，不是运行时输入。
- 前处理（与 SAM2 参考实现一致）：RGB uint8 → `/255` → 双线性拉伸 resize 到 1024×1024（该 SAM2 版本用 `torchvision.Resize((1024,1024))`，无 letterbox）→ 按通道 `(x-mean)/std`（mean=[0.485,0.456,0.406]，std=[0.229,0.224,0.225]）→ CHW。
- 坐标：鼠标框为原图像素 XYXY；按 `x*1024/640, y*1024/480` 变换后作为 box 输入。
- 后处理：在 3 个 mask 中取 `iou` 最大者；对 256×256 logits 双线性插值直接到原图 (640×480)，阈值 `>0`；输出 `uint8` mask（0/255）。与参考实现一致（单次 `F.interpolate(..., orig_hw, bilinear, align_corners=False)` 后阈值 0）。
- 同一帧内 embedding 缓存，重画框只需重跑 decoder。

### 4.3 `FpEstimator`（新增 `deploy/cpp/src/fp_estimator.{h,cpp}`）

职责：`fp_*` C ABI 的薄 RAII 封装。

- 创建参数：`cad_path=obj/3DModel.obj`，`mesh_unit_scale=1.0`（实测包围盒 0.312×0.541×0.333 m），`refine_model_path`、`score_model_path` 指向 `deploy/onnx/artifacts/{refiner_net,score_net}.onnx`，`engine_cache_dir` 指向缓存目录。
- 配置：`max_image_width/height=640/480`，`n_hypotheses=252`，`batch_size=63`，`n_refine_iters=5`，`n_track_iters=2`，`tensorrt_precision` 默认 TF32，可 CLI 切换 FP16/FP32。
- 启动时调用 `fp_prepare(n_hypotheses)` 预建 register 上下文，首帧不抖动。
- `register(rgb, depth, K, mask)`、`track(rgb, depth, K)` 输入为 CPU 指针，返回 4×4 行主序位姿与分数。

### 4.4 主程序 / UI（新增 `deploy/cpp/tools/fp_realtime_demo.cpp`）

- OpenCV 窗口：实时帧 + 投影 3D 包围盒（沿用 `fp_pipeline.cpp` 的 `MeshBox`/投影绘制逻辑）+ XYZ 轴 + HUD（FPS、状态、track/register 耗时、track 状态）。
- 鼠标回调画框；键盘：`R` 重选/重定位，`Esc` 取消选择，`Q` 退出。
- 状态机见第 6 节。

## 5. 模型准备管线

1. **SAM2 ONNX 导出**（`deploy/sam2/export_sam2_onnx.py`，使用 sam2 仓库自带 venv）：
   - 加载 `sam2.1_hiera_base_plus.pt` 与对应 Hydra 配置，构建 encoder/decoder 导出封装；
   - `torch.onnx.export`（`dynamo=False`, `opset=17`, 静态形状），输出 `sam2_encoder.onnx`、`sam2_decoder.onnx` 到 `deploy/onnx/artifacts/`；
   - 内置一致性检查：同一图像+框，比较 PyTorch 与 ONNXRuntime 的 mask IoU（要求 ≥0.99）与 iou 分数。
2. **SAM2 引擎构建**（`deploy/cpp/scripts/build_sam2_engines.sh`）：
   - `~/TensorRT-10.10.0.31/bin/trtexec --fp16 --onnx=... --saveEngine=deploy/cpp/engines/sam2_encoder_fp16.plan`（decoder 同理）；IO 保持 float32。
3. **FP 引擎**：`foundation_pose_nvidia` 首次运行时从 ONNX 构建并缓存到 `deploy/cpp/engine_cache/`；启动时 `fp_prepare` 预建。
4. 产物目录加入 `.gitignore`：`deploy/onnx/artifacts/sam2_*`、`deploy/cpp/engines/`、`deploy/cpp/engine_cache/`。

## 6. 交互状态机与错误处理

状态：`INIT → SELECT_BOX ⇄ REGISTER → TRACKING`。

- `INIT`：加载 SAM2 引擎、打开相机、创建 FP estimator 并 `fp_prepare`；失败则打印错误退出。
- `SELECT_BOX`：显示实时画面与提示“拖拽框选物体”；鼠标松开且框宽高均 ≥10px 才触发；随后冻结该帧进入 `REGISTER`。
- `REGISTER`：SAM2 encoder → decoder → mask → `fp_register_frame`；成功后进入 `TRACKING`。
- `TRACKING`：逐帧 `fp_track_frame` + 可视化；按 `R` 用当前帧回到 `SELECT_BOX`。
- 错误处理：
  - SAM2 mask 为空或面积 <100px：黄字提示，留在 `SELECT_BOX`；
  - register 失败：红字显示库返回的错误，回到 `SELECT_BOX`；
  - track 输出 NaN/非法位姿：停止跟踪，提示按 R 重定位；
  - 引擎/ONNX 文件缺失：启动报错并提示先执行导出与构建脚本；
  - 相机断开：退出并打印错误。
- 深度无效值（<1mm）置 0，符合 FP 约定；mask 非零即前景。

## 7. 性能预算（RTX 3070，640×480@30）

- TRACKING 每帧：`fp_track_frame`（2 次 refine 迭代：渲染 + TRT refiner）+ 可视化；目标稳定 30 FPS，HUD 显示实测 ms。若实测不足 30 FPS，优先将 `--track-iters` 降为 1（CLI 可调），不达标时在实施阶段记录真实数据再调整。
- REGISTER（仅画框/按 R 时）：SAM2 encoder 约 20–40ms + decoder <10ms + FP register（252 假设、5 次迭代）预计 0.5–2s；期间窗口显示 “Registering…”。
- 显存：FP score(252)+refiner 引擎约 2–3GB，SAM2 encoder FP16 约 80MB；8GB 显存足够。
- 采集循环使用最新帧策略，跟踪变慢时不累积延迟（掉帧而非延迟增长）。

## 8. 测试与验证

- **SAM2 parity**：`deploy/cpp/scripts/sam2_parity.py` 用 Python `SAM2ImagePredictor` 对同一帧/框生成 mask；C++ 主程序提供仅测 SAM2 的离线模式 `--offline <rgb.bin> --box x1,y1,x2,y2 --dump-mask out.png`（不打开相机、不跑 FP），输出同帧 mask；要求 IoU ≥0.99。
- **FP 回归**：沿用既有 `deploy/cpp/scripts/test_parity.py` 回放帧，确认 C ABI 路径位姿与之前一致。
- **实机验证**：启动→画框→分割→注册→跟踪→按 R 重定位→退出；边界：空 mask、极小框、物体移出视野、拔掉相机。
- **性能记录**：HUD 与控制台打印 register/track 分阶段耗时，验证 30 FPS 目标。
- 验收标准：
  1. 实机 640×480@30 下 TRACKING 稳定 30 FPS；
  2. 首次画框后 register 成功并能持续跟踪物体；
  3. SAM2 mask 与 Python 参考实现 IoU ≥0.99；
  4. 上述错误路径均有明确提示而不崩溃；
  5. 运行时无 PyTorch/ONNX Runtime 依赖，模型全部走 TRT 引擎。

## 9. 目录与构建

```
deploy/sam2/export_sam2_onnx.py            # 新增：SAM2 ONNX 导出 + 一致性检查
deploy/cpp/src/realsense_camera.{h,cpp}    # 新增：D455F 采集
deploy/cpp/src/sam2_seg.{h,cpp}            # 新增：SAM2 预处理/推理/后处理
deploy/cpp/src/fp_estimator.{h,cpp}        # 新增：FP C ABI 封装
deploy/cpp/tools/fp_realtime_demo.cpp      # 新增：主程序
deploy/cpp/scripts/build_sam2_engines.sh   # 新增：trtexec 构建脚本
deploy/cpp/scripts/sam2_parity.py          # 新增：parity 测试
deploy/onnx/artifacts/sam2_{encoder,decoder}.onnx   # 产物（gitignore）
deploy/cpp/engines/sam2_{encoder,decoder}_fp16.plan # 产物（gitignore）
deploy/cpp/engine_cache/                   # FP 引擎缓存（gitignore）
```

- CMake：新增可执行目标 `fp_realtime_demo`，链接 `fp_trt`（TrtRunner）、`foundation_pose_nvidia`、OpenCV、librealsense2、CUDA；RPATH 指向 TensorRT 10.10 与 CUDA 12.6 库目录。
- 依赖探测：`pkg-config realsense2` 或直接 `find_library(realsense2)`；主机已有 2.54/2.59。
- CLI 参数：`--mesh --refine --score --sam2-encoder --sam2-decoder --cache --width --height --fps --precision --n-hypotheses --batch-size --refine-iters --track-iters`。

## 10. 风险与缓解

| 风险 | 缓解 |
|---|---|
| SAM2 Hiera 的 window attention 含 `roll`/einsum/SDPA，ONNX 导出或 TRT parser 可能不支持 | 作为实施第一验证点：`dynamo=False, opset=17` 分解算子；必要时对 ONNX 图做手术（roll → pad/slice）或调整 opset；兜底方案二（encoder+decoder 合并单引擎） |
| torchvision Resize 与 OpenCV resize 的插值细节差异影响 mask | 二者均为双线性且为放大（antialias 无影响）；parity 测试量化，要求 IoU ≥0.99，不达标则调整插值实现 |
| FP register 在 3070 上耗时 0.5–2s | 仅初始化/按 R 时发生，属可接受的一次性开销；用 `fp_prepare` 预建上下文 |
| 引擎与硬件/TRT 版本绑定（sm_86、TRT 10.10） | 引擎在本机构建并缓存；文档注明换机需重建 |
| 显存不足（8GB） | score 以 batch_size=63 分块评估；SAM2 只在注册时短暂占用 |
| D455F 深度对齐质量/无效深度 | 深度 <1mm 置 0；注册时依赖 SAM2 mask 抑制背景 |

## 11. 明确不做（YAGNI）

- 不做自动重定位（基于分数阈值）；重定位由用户按 R 触发。
- 不做多物体、不做 ROS/落盘/网络输出接口。
- 不做 SAM2 video predictor / memory attention 视频传播。
- 不改动原 Python FoundationPose 管线与 `deploy/onnx` 的 ORT 后端。
