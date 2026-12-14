# 遮挡跟丢自愈（Occlusion Tracking Recovery）设计

- 日期：2026-12-14
- 状态：已确认待实施
- 范围：`deploy/cpp` 的 D455F 实时管线（`fp_realtime_demo`）及其依赖的 `foundation_pose_nvidia` 库；不改动 Python 管线与 `deploy/onnx` ORT 后端。

## 1. 背景与目标

当前 `fp_track_frame` 只做局部 refine，永远返回 `score=1`、跟丢时不报错，且每帧把结果写回内部种子（`third_party/src/foundation_pose.cpp:401-408`）。遮挡时位姿会静默漂移，现有 `fp_realtime_demo` 仅有非有限值检查，一失败就退回手动点选。

本设计新增遮挡跟丢自愈，目标：

- **场景 A（短暂遮挡）**：全自动恢复。对象重新出现后无需人工交互恢复跟踪。
- **场景 C（渐进漂移）**：全自动检测并在漂移早期重锚定，不污染跟踪状态。
- **场景 B（长期丢失、任意位置重现）**：半自动。自动尝试重捕；超时后转手动点选兜底。
- 正常跟踪保持 30 FPS 目标（RTX 3070，640×480）。

明确不做：外部检测器、多目标、后台线程、SAM2 video predictor、模型无关（model-free）模式。

## 2. 已确认的决策

| 决策点 | 选择 |
|---|---|
| 跟丢检测主判据 | 渲染深度一致性 fit（0–1）：track 内在 crop 内渲染 mesh xyz，统计与观测深度的内点比例（库内新增） |
| 冻结种子 | 新增 `fp_set_pose` 接口，SUSPECT/LOST 阶段每帧从最后可信位姿重新播种 |
| 场景 B 重捕 | SAM2 用保存的 prompt 点重新分割 → 全局 `register` → fit 复核门控；超时转手动 |
| 外部检测器 | 不做（YAGNI）；B 的任意位置重现不保证自动恢复 |
| 执行模型 | 同步阻塞，不做后台线程；重捕期间显示遮罩 |
| 计时单位 | 帧数（30 FPS 语义），保证离线回放可确定性测试 |

## 3. 总体架构与数据流

```
                      ┌──────────── HEALTHY ────────────┐
  register 成功 ─────► │ track(n_track_iters) + fit      │
                      │ fit ≥ s_ok → 更新 last_good      │
                      └───────┬─────────────────────────┘
                              │ fit < s_ok
                              ▼
                      ┌──────────── SUSPECT ────────────┐
                      │ set_pose(last_good)             │
                      │ track(retry_iters) + fit        │── fit ≥ s_ok ×M ───► HEALTHY
                      └───────┬─────────────────────────┘
                              │ fit < s_lost ×K
                              ▼
                      ┌──────────── LOST ───────────────┐
                      │ 每帧本地重试（同上）             │── fit ≥ s_ok ×M ───► HEALTHY
                      │ 每 N 帧全局重捕（场景 B）        │── register 接受 ───► HEALTHY
                      │ 超过 lost-timeout → SELECT_POINTS│
                      └─────────────────────────────────┘
```

- `last_good`：最后一次被置信度确认的位姿（object→camera 4×4）。
- `last_good_mask`：最近一次 register 使用的 mask，用于生成 prompt 点集 A。
- 所有计时（重捕延迟/周期、超时）用**帧计数**，HUD 同时显示折算秒数。

## 4. 库改动（third_party）

库为 Apache-2.0 vendored 代码，改动记入 `third_party/MODIFICATIONS.md`。

### 4.1 跟踪贴合度：`fp_config_t::compute_track_fit`

> 不使用 ScoreNet 做逐位姿打分：导出的 ScoreNet 在 `att_cross` 中对同一 batch 的所有候选位姿做注意力（`deploy/onnx/export_models.py:78`），batch=1 的分数与 register（batch=252）不是同一函数，无法共用阈值，单样本判别性也未经验证。

- `fp_config_t` 末尾追加 `int compute_track_fit;`（默认 0，保持现有行为）；`fp_default_config` 置 0。
- `fp_pose_result_t` 末尾追加 `float fit;`：开关开启时 track 填 `[0,1]` 内点比例；register 填 `0`（不使用）；`score` 语义不变（track 仍为 `1`）。
- `FoundationPose::trackFrame`：refine 循环结束后，若开关为 1：
  - 以最终位姿调用 `prepareNetworkInputs(poses, 1, width, height, intrinsics, 0.1f)`；
  - 新增 kernel `computePoseFitKernel` 读取 `workspace_->network_rendered` / `network_observed` 的 3–5 通道（相对平移按 `diameter/2` 归一化的 xyz，背景/无效为 0），在 `selectBestPoseOnDevice` 之后把结果写入 `workspace_->best_result` 的 `fit` 字段；
  - 计算定义：
    - `rendered_fg` = 渲染 xyz 非零的像素数；若 `<100` 或 `<1%` crop 像素，`fit=0`；
    - `inliers` = 渲染前景且观测有效、`||obs − rend||² ≤ 0.1²` 的像素数；
    - `fit = inliers / rendered_fg`。
  - 容差常量 `0.1`（归一化单位，约 5% 直径）。
- 开关为 0 时 `fit` 保持 0。
- `c_api.h` 文档更新：`fit` 字段与开关语义。

### 4.2 重置种子：`fp_set_pose`

```c
FP_API int fp_set_pose(fp_handle_t* handle,
                       const float* pose_row_major,   /* 4x4 object->camera，米 */
                       char* error_buffer, size_t error_buffer_size);
```

- C++ 侧 `FoundationPose::setPose(const float* pose_row_major)`。
- 校验数值有限；把外部位姿转换为内部"居中"表示：`t_c = t + R * mesh_.center`，旋转与底行不变；写入 `previous_centered_pose`，`has_previous_pose_ = true`，流同步后返回。
- 该接口不触发重建上下文，不改变当前 batch 状态。

## 5. App 状态机

新增 `deploy/cpp/src/track_recovery.{h,cpp}`（纯逻辑，无 I/O），由 `fp_realtime_demo.cpp` 驱动。

```cpp
enum class Health { kHealthy, kSuspect, kLost };
struct RecoveryConfig {
  float s_ok = 0.4f;              // fit 接受阈值（mustard0 + 实机 Pocky FP16 标定）
  float s_lost = 0.3f;            // fit 判定丢失阈值
  int lost_frames = 3;            // 连续低于 s_lost 帧数 → LOST
  int recover_frames = 2;         // 连续高于 s_ok 帧数 → HEALTHY
  int retry_iters = 5;            // SUSPECT/LOST 下 track 迭代数
  int reacquire_delay_frames = 45;   // LOST 后首次全局重捕延迟（≈1.5 s）
  int reacquire_period_frames = 60;  // 重捕周期（≈2 s）
  int lost_timeout_frames = 300;     // 转手动兜底（≈10 s）
};
```

转移规则：

- **HEALTHY**：`track(frame, n_track_iters)`，每帧计算 fit。
  - `fit ≥ s_ok`：接受位姿，更新 `last_good`。
  - `fit < s_ok`：进入 SUSPECT（不更新 `last_good`）。
- **SUSPECT**：先 `set_pose(last_good)` 再 `track(frame, retry_iters)`，每帧计算 fit。
  - 连续 `recover_frames` 帧 `fit ≥ s_ok`：接受位姿，更新 `last_good`，回 HEALTHY。
  - 连续 `lost_frames` 帧 `fit < s_lost`：进入 LOST，记录 `lost_start_frame`。
  - 区间内的 fit 视为"未确认"，继续冻结重试，不更新 `last_good`。
  - `recover_frames`/`lost_frames` 两个连续计数器在对应条件中断时立即清零（例如出现一帧 `fit ≥ s_ok` 则丢失计数清零）。
- **LOST**：同 SUSPECT 的本地冻结重试；本地 fit 达标同样可直接回 HEALTHY（场景 A）。
  - 自 `lost_start_frame` 起满 `reacquire_delay_frames` 后，每隔 `reacquire_period_frames` 触发一次全局重捕（6.1）。
  - 满 `lost_timeout_frames`：回 `kSelectPoints` 手动兜底，HUD 提示"丢失：请点击物体"；`health` 保持 LOST，按 Esc 可回到 LOST 继续自动尝试，新 register 成功后重置为 HEALTHY。
- 非有限位姿、`fp_track_frame` 异常：视为 `fit=0`，按上述路径处理，不退出程序。

## 6. 全局重捕与 prompt 管理

### 6.1 全局重捕流程（同步）

在一次重捕帧内顺序执行，期间显示 "REACQUIRING..." 遮罩：

1. 对当前帧跑 SAM2 `set_image`（约 70 ms）。
2. 按 A/B 交替选用一组 prompt，`segment()` 得到 mask（约 2 ms）。
3. mask 门控：像素数 ≥100（沿用 `kMinMaskPixels`）、≤ 40% 画面面积、mask 内深度有效率 ≥60%。
4. `register_frame(frame, mask)`（FP16 约 0.63 s）。
5. 接受条件：
   - 平移 z ∈ [0.05, 5.0] m、网格中心投影在画面内；
   - 用 `set_pose(register 位姿)` + `track(frame, n_refine=0)` 复核几何一致性，要求 `fit ≥ s_ok`（复用 track 的 fit 判据，跨场景可比）。
6. 接受 → 更新 `last_good`、HEALTHY、重新生成 prompt 集 A；拒绝 → 记录日志，保持 LOST，下周期换另一组 prompt。

每次重捕只试一组 prompt，避免多组 × register 的叠加延迟。不使用 register 的 ScoreNet 绝对分数做门控：实测 mustard0 上正确注册的最佳 score ≈ -12（FP16/TF32 一致），该 logit 绝对值随场景/候选集变化、跨场景不可比。

### 6.2 prompt 点集

- **A 组（主路径，静态重现）**：register 成功时对 mask 做距离变换，取最多 5 个内部局部峰值点作为正点（SAM2 `PromptPoint{label=1}`），图像坐标。
- **B 组（对象基本未动）**：重捕时把 `last_good` 下的 OBB 中心（`mesh_box.center`）投影到当前帧；出画或 z≤0 则跳过本次 B。
- A/B 在每次重捕间交替；B 不可用时只用 A。
- 已知边界：对象在丢失期间移动到远处时，两组 prompt 都可能落空，最终走超时手动兜底。

## 7. 判据、默认参数与标定

- 主判据：track 的渲染深度内点比例 `fit ∈ [0,1]`；辅助粗筛：单帧平移跳变 >0.1 m、旋转 >30°、投影中心出画 → 视为 `fit=0`。
- 默认值：`s_ok=0.4`、`s_lost=0.3`、`lost_frames=3`、`recover_frames=2`、`retry_iters=5`、`reacquire_delay_frames=45`、`reacquire_period_frames=60`、`lost_timeout_frames=300`。
- 全部可通过 CLI 覆盖：`--s-ok --s-lost --lost-frames --recover-frames --retry-iters --reacquire-delay-frames --reacquire-period-frames --lost-timeout-frames`。
- 标定门（实机）：录制 60 s 可见 + 手遮挡序列，统计 fit 分布；要求可见段 0 次误入 LOST、遮挡开始后 ≤5 帧检出。若默认值不满足，调整默认值并记录实测分布（fit 受位姿精度影响，每档精度分别标定，推荐 FP16）。
- 已完成的标定：
  - mustard0，FP16，30 帧回放：可见段 track fit min=0.549 / mean=0.584 / max=0.640；全零深度遮挡帧 fit=0；恢复后 fit 0.542–0.602。
  - D455F 实机 + Pocky 盒（`obj/box/box.ply`），FP16，5537 帧手动移动/遮挡：健康段采样 fit 中位 0.70（p90 0.95），快速移动时短暂下探至 0.42–0.50；lost 帧 fit ≈0–0.25；重捕 fit 复核接受 0.93、拒绝 0.00–0.25。`s_ok=0.5` 时 72 次 suspect 中 43 次为单帧回弹抖动；改为 `s_ok=0.4` 后仅剩 15 次真正下降（29 次 lost 由连续 `< s_lost=0.3` 驱动，不受影响）。

## 8. 性能与交互

- HEALTHY：track（2 iters）+ fit kernel（一次额外 render/crop + 160×160 统计，预计 ~1 ms）；若使帧率跌破 28 FPS，优先降低 `--track-iters` 并记录数据（不引入跳帧，保持每帧判据）。
- SUSPECT/LOST 本地重试：5 iters + fit，预计 ≤15 ms/帧，不阻塞 UI。
- 全局重捕：同步约 0.7–2.1 s/次（取决于精度），期间暂停取帧处理并显示遮罩；LOST 状态本就无位姿，可接受。
- HUD 新增：health 状态、实时 fit、LOST 计时（帧数/秒）、到下次重捕的帧数。
- LOST/SUSPECT 时以灰色绘制 `last_good` 的 OBB 作为"记忆位姿"，不画坐标轴；恢复后恢复正常配色。
- 按键：Q 退出；R 重选；Esc 在 SELECT_POINTS 且已有 last_good 时回到 LOST 继续自动尝试（沿用现有 Esc 语义）。

## 9. 错误处理

- track/register 异常、非有限值 → 进入 LOST 流程，不退出。
- SAM2 失败（encoder/decoder 异常）→ 放弃本次重捕，记日志，状态不变。
- register 低分/位姿不合理 → 拒绝，保持 LOST（防止错误位姿被当成本次自愈成功）。
- 手动兜底路径行为与现状一致；任何状态 Q 可退出。

## 10. 测试与验收

### 10.1 库级自测（`fp_pipeline --recovery-selftest`）

在现有 `fp_pipeline` 上新增自测标志，复用其场景/PNG 加载：

1. 第 0 帧 register → `pose0, score0`。
2. 开启 `compute_track_fit`，`set_pose(pose0)` 后在第 0 帧 track（0 次 refine）→ `fit_visible`；断言 `fit_visible ≥ 0.5`。
3. 把第 0 帧深度全置 0，再 `set_pose(pose0)` track（0 次 refine）→ `fit_blank`；断言 `fit_blank ≤ 0.1`。
4. 第 1 帧正常 track → `poseA`；再 `set_pose(pose0)` 后 track 第 1 帧 → `poseB`；断言 `poseA ≈ poseB`（ΔR ≤1e-3、Δt ≤1e-4 m），验证种子重置的确定性。
5. 失败返回非零并打印原因；成功打印 `selftest set_pose=OK fit_separation=OK fit_visible=<..> fit_blank=<..>`。

### 10.2 离线回放（`fp_realtime_demo --replay <scene_dir> [--headless]`）

新增回放模式，帧源格式与 `fp_pipeline --scene` 一致（`rgb/*.png` 按名排序 + `depth/<同名>`（uint16 mm 或 float32 m）+ `cam_K.txt`）；`--num-frames` 限制帧数；`--headless` 不开窗口、不装鼠标回调（供测试）；配合已有 `--box` 自动注册。回放模式**不跳过帧**：注册在取帧前完成（不消费新帧），每帧（含注册帧，注册成功后）都输出一条日志：

```
replay frame=<i> health=<HEALTHY|SUSPECT|LOST> fit=<f> pose=<R00..R22 tx ty tz>
recovery frame=<i> event=<suspect|lost|recovered|global_attempt|reacquire_mask|reacquire_skipped|global_rejected|global_accepted|fallback_manual> fit=<f> score=<s>
```

（`recovery` 行的 `score` 仅在与 register 相关的事件上有效，其余为 0；诊断事件可附加 `pixels=`/`depth=`/`z=`/`reason=` 等字段，解析按 `key=value` token 处理。）

测试脚本 `deploy/cpp/scripts/test_track_recovery.py`（沿用现有脚本的构建路径与环境变量约定）：

- **T1**：运行 `fp_pipeline --recovery-selftest`（FP16），断言退出码 0 与成功标记。
- **T2 短遮挡**：取 mustard0 前 30 帧生成回放目录，把第 10–14 帧 RGB/深度清零；运行 demo（`--box`、FP16、headless）解析日志。断言：≤第 13 帧出现 `lost`；第 15 帧后 ≤10 帧内出现 `recovered`；最终帧位姿与无遮挡基线差 ≤5 mm / 2°。
- **T3 超时兜底**：清零第 10–49 帧，`--reacquire-delay-frames 5 --reacquire-period-frames 10 --lost-timeout-frames 20`；断言出现 `global_attempt`（可含 `global_rejected`）、在丢失期间无 `recovered`/`global_accepted`，且出现 `fallback_manual`。

### 10.3 实机验收（手动）

- 手在物体前遮挡约 2 s：≤5 帧检出，移除手后自动恢复，全程无需操作。
- 移除物体超过超时：进入 LOST、周期重捕失败、超时后 HUD 提示手动点选。
- 对象被移动：自动重捕成功或安全兜底，不出现错误位姿被接受。
- 正常跟踪 60 s：0 次误入 LOST；HEALTHY 段 ≥28 FPS。

### 10.4 验收标准汇总

1. 库级自测通过（set_pose 确定性、可见/清零帧 fit 分离）。
2. T2/T3 回放测试通过。
3. 实机短遮挡自愈、超时兜底、无误接受。
4. 性能目标：HEALTHY ≥28 FPS；重捕为可接受的一次性停顿。

## 11. 目录与构建

```
deploy/cpp/third_party/include/foundation_pose_nvidia/c_api.h        # 改：compute_track_fit、fit 字段、fp_set_pose
deploy/cpp/third_party/include/foundation_pose_nvidia/cuda_pipeline.hpp  # 改：fit 字段与 kernel 声明
deploy/cpp/third_party/include/foundation_pose_nvidia/foundation_pose.hpp  # 改：setPose 声明
deploy/cpp/third_party/src/cuda_pipeline.cu                          # 改：computePoseFitKernel
deploy/cpp/third_party/src/foundation_pose.cpp                       # 改：track fit、setPose
deploy/cpp/third_party/src/c_api.cpp                                 # 改：fp_set_pose 包装
deploy/cpp/third_party/MODIFICATIONS.md                              # 改：记录本地补丁
deploy/cpp/src/fp_estimator.{h,cpp}                                  # 改：set_pose、track(n_refine)、compute_track_fit
deploy/cpp/src/track_recovery.{h,cpp}                                # 新增：状态机与 prompt 点生成
deploy/cpp/tools/fp_realtime_demo.cpp                                # 改：状态机接入、HUD、CLI、回放/headless
deploy/cpp/tools/fp_pipeline.cpp                                     # 改：--recovery-selftest
deploy/cpp/CMakeLists.txt                                            # 改：track_recovery.cpp 加入 fp_realtime_core
deploy/cpp/scripts/test_track_recovery.py                            # 新增：T1/T2/T3
```

- 构建与环境沿用现状（主机原生，TensorRT 10.10、CUDA 12.6、OpenCV 4.10、librealsense 2.54）。
- 新增 CLI：`--no-track-fit`（默认开启 fit；关闭后库返回 `fit=0`，自愈检测不可用，仅用于性能 A/B 对照与排障）、`--replay <dir>`、`--headless`、`--num-frames`、第 7 节阈值参数。

## 12. 风险与缓解

| 风险 | 缓解 |
|---|---|
| 深度噪声/反光/深色表面导致可见时 fit 偏低 → 误判丢失 | fit 只统计有效深度对；实机标定阈值；必要时调低 `s_ok/s_lost` 并记录分布 |
| 遮挡物与物体表面深度接近时 fit 仍偏高 | 结合辅助粗筛（位姿跳变、投影出画）；残余风险接受 |
| 每帧额外 render/crop 拖慢帧率 | 实测；必要时降低 `--track-iters`；保留 `--no-track-fit` 对照 |
| fit 阈值随精度/场景偏移 | 实机标定，每档精度分别记录（推荐 FP16） |
| 全局重捕阻塞 UI | 同步执行 + 遮罩；LOST 无位姿可接受；后续可再评估线程化（本期不做） |
| SAM2 prompt 陈旧导致重捕失败 | fit 复核门控防止误接受；超时手动兜底；A/B 交替提高命中率 |
| 帧计数计时与真实时间在掉帧时偏离 | 30 FPS 名义帧率；HUD 同时显示折算秒数；超时语义仍按处理帧推进，保证确定性 |

## 13. 明确不做（YAGNI）

- 不接外部检测器，不做任意位置的全自动重捕获。
- 不做多物体、不做后台/异步重捕线程。
- 不做 SAM2 video predictor / memory attention。
- 不做 fit 跳帧（保持每帧判据；若性能不达标先降 track 迭代数）。
- 不用 ScoreNet 做逐位姿置信度（att_cross 跨 batch，单样本分数不可比）。
- 不改动 Python FoundationPose 管线与 `deploy/onnx` ORT 后端。
