# CHOREO 项目进展与架构总结

> 当前状态说明（2026-06-16）：当前分支已经清理到最终当前范围。旧
> Registry runtime path 已移除；qpos clip 只作为离线导入源保留。
> 历史 `--motion-source registry` 参数也已删除。
> full-body diffusion retargeting、transition inpainting、registry A/B 报告和报告渲染
> 这些未来/展示用 prototype 代码已从 active code 中移除。当前状态以
> `Documentation.md` 和 `PROJECT_STRUCTURE.md` 为准。

## 项目目标

CHOREO 的目标是把 HumaSkill 从固定 qpos 片段执行流程，升级成一个面向多种运动源的运行时系统。它需要能够在 Unitree G1 上组合、跟踪、验证和报告机器人技能。当前设计采用保守的运行时契约：任何可执行动作在进入 GMT / MuJoCo 之前，都必须先转换成 tracker 兼容的 SkillMotion。

当前工作分支是 `20260613`。项目现在执行时只走 SkillMotion 路径；旧 registry 参数也已删除。

## 当前基线

原始框架已经具备 YAML 技能注册表、`assets/motions/` 下的 qpos 运动片段、序列执行脚本、transition 配置，以及基于 GMT 的 Unitree G1 底层 tracker。CHOREO 没有替换这条路径，而是在其上增加了结构化 SkillMotion motion library 和多种运动源 adapter。

GMT tracker 的运行时契约保持不变：

- 机器人：Unitree G1。
- DOF：`23`。
- DOF 顺序：`gmt_g1_23`。
- 运行控制频率：50 Hz。
- `qpos`：`(N, 30)` = root position `(3)` + root quaternion `xyzw` `(4)` + DOF positions `(23)`。
- `qvel`：`(N, 29)` = root linear velocity `(3)` + root angular velocity `(3)` + DOF velocities `(23)`。

## 已完成模块

CHOREO 已完成核心 runtime upgrade：

- SkillMotion schema、loader、saver、validation 和 library adapter。
- 通过 `QposClipAdapter` 完成 qpos clip 到 SkillMotion 的转换。
- 通过 `RLPolicyRolloutAdapter` 完成 RL rollout 到 SkillMotion 的转换。
- 通过 `DiffusionMotionAdapter` 完成 diffusion raw motion 的接入。
- 通过 `upper_body_wave_v1` 完成 HumanML3D 到 G1 的上半身 retargeting MVP。
- 在现有 GMT runner 外层增加 `TrackerSpec` 和 `GMTTrackerAdapter` wrapper。
- 通过 `--motion-source skillmotion` 增加 flag-gated SkillMotion runtime path。
- 增加 tracker-aware entry matching 和 transition planning。
- 增加 execution monitor 和 recovery manager，默认保持 log-only 行为，同时保留保守的 executable recovery 设计。
- 增加 LLM planner interface：默认 mock/dry-run，显式 `--planner real_llm --llm-live`
  时可用 API key 调真实 LLM。
- 增加 candidate Validation Gate 和 generated-config registration 接口。

## 多运动源支持

当前这些运动源最终都会汇入 SkillMotion：

- `qpos_clip`：来自 `assets/motions/` 的旧 GMT qpos 片段，由 `QposClipAdapter` 转换。
- `rl_rollout`：离线策略 rollout，例如 `rl_stabilize_stand`，由 `RLPolicyRolloutAdapter` 转换。
- `diffusion_generated`：由 `DiffusionMotionAdapter` 读取原始 diffusion 输出，
  先做格式检测和 parser 选择。当前支持 HumanML3D / MDM 22-joint 输出经
  `upper_body_wave_v1` 转成 G1，也支持带完整元数据的 G1 robot qpos 输出经
  `RobotMotionNormalizer` 直接标准化。
- synthetic HumanML3D fixture：只用于 adapter 和 retargeter 验证。
- 未来运动源：teleop demo、optimized motion、G1-retargeted LAFAN1 这类数据集，以及其他 adapter。

关键边界是：source adapter 必须诚实地产生 SkillMotion 数据。运行时不应该从不支持的源格式里推断或伪造 G1 qpos。

## SkillMotion 接口

一个 SkillMotion entry 是 `skillmotion_library/` 下的一个目录，包含：

- `metadata.yaml`
- `qpos.npy`
- `qvel.npy`
- `features.npz`
- `tracker_audit.json`
- 可选的 `local_body_pos.npy`

metadata 记录 identity、source provenance、role、entry/exit window、semantic notes、tracking metadata、recovery metadata、trajectory layout 和数组文件名。source 和 role 是分开的：一个 motion 可以来自 qpos clip、RL rollout 或 diffusion，同时它的 role 可以是 locomotion、stabilization、recovery、upper-body gesture、transition 或 full-body skill。

当前 library 包括旧 qpos 转换来的 `walk_forward`、`kick_leg`、`crouch_down`、`stand_up`、`stable_stand_bridge`；RL rollout entry `rl_stabilize_stand`；synthetic diffusion fixture `diffusion_wave_right_hand`；以及真实 MDM 上半身 demo `diffusion_mdm_wave_right_hand`。

## TrackerAdapter 接口

`configs/trackers/gmt_g1.yaml` 定义了 GMT G1 的 `TrackerSpec`，包括 tracker 类型、机器人、DOF、action dimension、PD gains、normalization、entry conditions、exit conditions 和 fallback metadata。`GMTTrackerAdapter` 包装 `GMTTrackingRunner`，并通过 canonical state/reference/action 边界暴露给 CHOREO，而不修改 GMT internals。

这个 wrapper 让底层 tracker 保持稳定，同时允许 CHOREO 把旧 registry clip 或 SkillMotion library entry 路由到同一个执行接口。

## Tracker-aware Motion Composition

CHOREO 通过以下模块组合技能：

- pose-search 或 static entry matching。
- 带 diagnostics 的 transition planning。
- 例如 `stable_stand_bridge` 的 bridge transition。
- 用于短 transition 的 Hermite interpolation。
- 根据当前 robot state 对 reference 重新 re-anchor。
- 给 tracker 连续性使用的 future-reference window。

transition 层会记录 contact compatibility、velocity continuity、root jump、phase compatibility、peak jerk 和 accumulated jerk 等 diagnostics。当前 A/B 输出显示，在 walk-kick-crouch-stand 测试序列上，旧 registry path 和 SkillMotion path 的结果逐段一致。

## Recovery-aware Execution

execution monitor 检查 fall detection、low success margin、excessive tilt、high tracking error 和 transition velocity warning。recovery manager 默认只写 log-only recommendations，所以已验证路径是保守的。

新的 recovery 设计只有在显式启用时才会尝试 executable recovery，并且必须通过所有安全 gate：事件类型、safe recovery SkillMotion metadata、当前 robot state 阈值和 attempt budget。推荐 recovery candidates 包括 `rl_stabilize_stand` 和 `stable_stand_bridge`，二者都指向 stand-ready safe state。这个逻辑和正常 skill tracking 分开，避免 recovery 静默改变已经验证的旧路径行为。

## Evaluation 和 Logs

evaluation 层写出每段的 `result.json`、`execution_log.json`、`run_summary.json`、`summary_metrics.json` 和 `recovery_events.json`。

旧 registry A/B 报告生成脚本和 contact-sheet 渲染脚本已从 active code 中移除。`outputs/` 下可以保留历史报告产物，但它们不再属于当前 runtime 或 validation surface。

## 真实 Diffusion 集成状态

diffusion 当前有两个必须区分的 entry：

- `skillmotion_library/diffusion_wave_right_hand/` 是 synthetic HumanML3D fixture。metadata 明确写了 `synthetic_fixture: true`，用途只是 retargeter validation。
- `skillmotion_library/diffusion_mdm_wave_right_hand/` 是真实 pretrained MDM 上半身右手挥手 demo。它来自 50-step MDM checkpoint，先生成 HumanML3D 22-joint positions，再通过 `upper_body_wave_v1` retarget 成 G1 SkillMotion。

真实 MDM entry 仍然是一个窄范围 demo。它只支持 upper-body：root、lower body、waist 和 left arm 固定在 `stable_stand_bridge` 的站立基准姿态上，只有 right shoulder pitch/roll/yaw 和 right elbow 由 diffusion 输出驱动。这不是 full-body diffusion-to-G1 支持。

不支持的 diffusion profile 仍会抛出 `DiffusionRetargetingNotImplemented`。在完整 HumanML3D/SMPL/AMASS/BVH 到 G1 retargeting 实现之前，这种 blocked 行为是正确的。

## 当前架构图

```mermaid
flowchart TD
    A["任务 / 序列层"] --> B["结构化技能规格"]
    B --> C["运动源选择"]

    C --> S1["qpos 片段源"]
    C --> S2["RL rollout 源"]
    C --> S3["真实 MDM diffusion 输出"]
    C --> S4["测试用 Synthetic HumanML3D Fixture"]
    C --> S5["未来 Teleop / 其他运动源"]

    S1 --> A1["QposClipAdapter"]
    S2 --> A2["RLPolicyRolloutAdapter"]
    S3 --> A3["DiffusionMotionAdapter"]
    S3 --> R1["HumanML3D Retargeter upper_body_wave_v1"]
    S4 --> A3
    S4 --> R1
    S5 --> A4["未来 SourceAdapters"]

    A1 --> SM["SkillMotion"]
    A2 --> SM
    A3 --> SM
    R1 --> SM
    A4 --> SM

    SM --> LIB["SkillMotion Library"]
    LIB --> EM["入口匹配"]
    EM --> TP["Tracker-aware Transition Planning"]
    TP --> TA["TrackerAdapter"]
    TA --> GMT["GMTTrackingRunner"]
    GMT --> MJ["MuJoCo 执行"]

    MJ --> MON["Execution Monitor"]
    MON --> REC["Recovery Manager"]
    REC --> RE["重新进入 / 恢复执行"]
    RE --> EM

    MJ --> LOG["日志与报告"]
    MON --> LOG
    REC --> LOG

```

## 架构层说明

### 1. Task / Sequence Layer

序列是 `configs/sequences/` 下的 YAML 文件。一个 sequence 命名一组 skills，`task_plan.skill_plan` 会把它加载成结构化计划。当前阶段使用预定义 YAML。未来语言 planner 也应该输出同样的 structured skill specification，而不是直接控制 tracker。

### 2. Motion Source Layer

motion 可以来自 qpos clips、离线 RL rollout、真实 MDM diffusion output、测试用 synthetic fixture，以及未来 teleop 或外部 dataset。除非某个源已经满足 tracker contract，否则它不能直接进入 GMT，必须先由 adapter 转换或 retarget。

### 3. SourceAdapter Layer

`QposClipAdapter` 转换已有 GMT qpos clips。`RLPolicyRolloutAdapter` 转换离线 policy recording。`DiffusionMotionAdapter` 读取 raw diffusion outputs，并且只对支持的 retarget profile 导出 SkillMotion。`HumanML3DToG1UpperBodyRetargeter` 实现当前的 `upper_body_wave_v1` 右臂 retargeting MVP。未来 adapter 应该沿用这个模式，避免侵入式重写 runtime。

### 4. SkillMotion Layer

SkillMotion 是标准化存储和 metadata 边界。它保存 qpos、qvel、features、可选 local body positions、tracker audit、provenance、role、entry/exit windows、tracking metadata 和 recovery metadata。这个层负责记录 source truth：真实 diffusion output、synthetic fixture、RL rollout 或 qpos clip。

### 5. Motion Library / Lookup Layer

`SkillMotionLibraryAdapter` 把 skill name 解析到 library entry，并把它暴露成 GMT-compatible motion object。当前 runtime 始终通过 SkillMotion adapter；`--motion-source registry` 已删除。

### 6. Tracker-aware Composition Layer

matcher 根据当前 robot state 选择 entry frame。transition planner 决定保留 configured transition、使用 bridge，还是使用 short interpolation。transition builder 生成 reference frames，并记录 contact、velocity、heading、root 和 joint continuity diagnostics。

### 7. Execution Layer

`GMTTrackingRunner` 负责 MuJoCo simulation、policy inference、PD target generation、observation construction、fall checks 和 segment metrics。`TrackerAdapter` 与 `GMTTrackerAdapter` 把 runner 包装成 CHOREO canonical 类型：`CanonicalRobotState`、`CanonicalReference` 和 canonical action。

### 8. Monitoring and Recovery Layer

`ExecutionMonitor` 把 metrics 和 final state 转成 structured events。`RecoveryManager` 默认把这些 events 转成 log-only recommendations；显式启用时，它可以产生 gated executable recovery decisions。recovery SkillMotion 必须通过 role gate 并声明 safe state，恢复后后续执行会从 recovered state 重新匹配。

### 9. Evaluation / Log Layer

validation 层运行 schema、features、planner、source selector、candidate、validation gate、tracker adapter、monitor 和 runtime 检查。每段执行日志和 summary 仍写入 `outputs/`；报告生成/渲染脚本不属于当前最终 active code。

## 验证结果

`Documentation.md` 和已有输出记录了以下验证结果：

- `scripts/validation/validate_choreo_suite.py`：通过。
- `scripts/run_harness_sequence.py`：默认 SkillMotion runtime 的所有测试段成功。
- `scripts/run_harness_sequence.py --motion-source skillmotion`：SkillMotion path 的所有测试段成功。
- `scripts/validation/validate_diffusion_adapter_smoke.py`：通过。
- `scripts/validation/validate_diffusion_retarget_upper_body.py`：通过。
- `scripts/validation/validate_skillmotion_schema.py`：通过。
- `scripts/validation/validate_skillmotion_features.py`：通过。
- 真实 MDM demo `demo_diffusion_mdm_wave_real` 在 `--motion-source skillmotion` 下运行：2 个 segment 成功，无 failed segment。
- `scripts/validation/validate_project_cleanup_scope.py`：通过，确认 future-only full-body/transition-inpainting prototype 和 deprecated report scripts 不在 active code 中。

已知 validation warning：`skill_003_crouch_down` 的 success margin 为 `0.2813`，低于保守 warning threshold `0.3000`。它仍高于 success criterion，并已记录为 known baseline warning。

## 已知限制

- Full-body HumanML3D/SMPL/AMASS/BVH 到 Unitree G1 的 retargeting 还没有实现。
- 当前 diffusion execution 只是一个真实 MDM upper-body right-hand wave demo，不是通用 text-to-G1 skill generation。
- 在 `upper_body_wave_v1` 中，lower body、waist、root 和 left arm 都固定在 stand-ready base pose。
- 真实 MDM repo、checkpoint、CLIP cache、venv、wheels 和 raw `results.npy` 都是本地外部资产，应继续保持 gitignored。
- 即使独立 runtime validation 已经证明 demo run 通过，SkillMotion playability metadata 仍可能显示 `not_run`。
- recovery execution 在主 harness config 中默认保持保守并关闭。

## 下一步

下一步技术工作应在不削弱现有兼容路径的基础上扩展能力：

- 在未来分支实现 full-body G1 retargeting route；只有当它能诚实导出有效 G1 SkillMotion 时再进入 active code。
- 给 G1-native dataset 增加新的 source adapter，例如 Unitree LAFAN1 retargeting，并明确 full-G1 到 `gmt_g1_23` 的 joint mapping。
- 改进 tracker audit 更新机制，让通过验证的 demo run 可以在合适时把 playability status 写回 SkillMotion metadata。
- unsupported diffusion profiles 必须继续 blocked，直到它们能诚实地产生 `gmt_g1_23` 顺序的 `(N,30)` qpos 和 `(N,29)` qvel。
