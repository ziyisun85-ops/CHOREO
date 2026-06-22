# CHOREO 项目架构分析

生成日期：2026-06-15  
分支：`20260613`  
仓库：`G:\Code\Python\HumaSkill`

## 1. 总体定位

CHOREO 当前已经从早期的固定 qpos clip 执行框架，整理成了一个以
`SkillMotion` 为中心的多源 humanoid skill runtime。它的核心思想是：

```text
任务 / 指令
-> 结构化技能计划
-> 多源动作统一导出为 SkillMotion
-> SkillMotion 查找与组合
-> TrackerAdapter / GMT / MuJoCo 执行
-> Monitor / Recovery / Report
```

因此，qpos clip、RL rollout、真实 MDM diffusion、LAFAN1 语义片段等来源
不应该直接进入低层 GMT，而是先被转换成统一的 SkillMotion 表示。

## 2. 当前核心架构层

### 2.1 任务规划层

对应目录：

- `task_plan/`
- `scripts/plan_choreo_task.py`
- `configs/final_planner_skills.yaml`

当前 planner 是 rule-based MVP，不是 LLM planner。它把有限任务名或简单指令
映射成 structured skill plan，例如：

```text
walk_and_wave
-> walk_forward
-> rl_stabilize_stand
-> diffusion_mdm_wave_right_hand
-> stand_ready
```

未来 LLM planner 应该只接入到这一层，输出结构化技能计划，不直接生成 qpos、
MuJoCo action、tracker command 或 recovery decision。

### 2.2 动作来源与适配层

对应目录：

- `middle_architecture/source_adapters/`
- `scripts/convert_qpos_clips_to_skillmotion.py`
- `scripts/rollout_rl_policy_to_skillmotion.py`
- `scripts/diffusion/generate_mdm_motion.py`
- `scripts/segment_motion_semantic.py`
- `scripts/promote_semantic_skills.py`

当前动作来源包括：

- qpos clips：旧 GMT/qpos 资产，离线转换为 SkillMotion。
- RL rollout：例如 `rl_stabilize_stand`，作为恢复/稳定动作来源。
- real MDM diffusion：当前只支持右手 wave 的 upper-body MVP。
- synthetic diffusion fixture：只用于验证 retargeter，不是实际生成动作。
- LAFAN1 semantic segments：作为语义检索/候选 skill 资产，其中通过验证的部分进入主 SkillMotion library。

### 2.3 SkillMotion 中间表示层

对应目录：

- `skillmotion_library/`
- `skillmotion_library_semantic/`
- `middle_architecture/skill_motion.py`
- `middle_architecture/feature_extraction.py`
- `middle_architecture/motion_resolver.py`

SkillMotion 是当前项目最重要的边界。每个可执行动作都应该有：

```text
metadata.yaml
qpos.npy        shape = (N, 30)
qvel.npy        shape = (N, 29)
features.npz
tracker_audit.json
local_body_pos.npy  optional
```

当前检查到：

- active SkillMotion entries：51
- final callable skills：51
- semantic retrieval entries：2407
- core source families：qpos_clip、rl_rollout、diffusion_generated、LAFAN1 semantic

### 2.4 组合与过渡层

对应模块：

- `middle_architecture/matcher.py`
- `middle_architecture/transition_planner.py`
- `middle_architecture/transition_builder.py`
- `middle_architecture/reference_ops.py`
- `configs/transitions.yaml`

这一层解决技能之间如何连接的问题，包括：

- entry frame matching
- static / pose-search matching
- stand bridge
- Hermite interpolation
- root / DOF reanchoring
- seam velocity、jerk、root jump 等 transition diagnostics

它的作用是避免把动作简单拼接，而是让 tracker 接收到更连续的 reference。

### 2.5 执行层

对应模块：

- `low_level_execution/tracker_adapter.py`
- `low_level_execution/gmt_tracking_runner.py`
- `configs/trackers/gmt_g1.yaml`

当前低层执行后端是 GMT + MuJoCo。`TrackerAdapter` 把 CHOREO 的 canonical
reference 隔离在 GMT internals 外面，因此项目可以在不重写 GMT 的情况下继续
扩展上层 runtime。

当前 tracker contract：

```text
robot = g1
dof = 23
dof_order = gmt_g1_23
control_frequency = 50 Hz
qpos = root_pos(3) + root_quat_xyzw(4) + dof_pos(23)
qvel = root_lin_vel(3) + root_ang_vel(3) + dof_vel(23)
```

### 2.6 监控、恢复与报告层

对应模块：

- `middle_architecture/execution_monitor.py`
- `middle_architecture/recovery_manager.py`
- `middle_architecture/evaluation.py`
- `scripts/generate_choreo_report.py`
- `outputs/choreo_report/`

Monitor 负责把 tracking result 变成结构化事件，例如 fall、low success margin、
tilt、tracking error、seam velocity warning。RecoveryManager 默认是 log-only，
只有显式打开 executable recovery 并且安全门通过时才会插入恢复动作。

报告层输出 segment table、transition table、summary、recovery events 和可视化
素材，用于论文和实验记录。

## 3. 架构主线

当前项目最清晰的科研叙述是：

```text
CHOREO decouples motion generation from robot execution by forcing every motion
source to pass through a validated SkillMotion representation before tracker
execution.
```

中文表述：

```text
CHOREO 将动作生成与机器人执行解耦：无论动作来自 qpos clip、RL、diffusion
还是外部数据集，都必须先变成带有 provenance、features、tracking metadata 和
qpos/qvel 合约的 SkillMotion，然后才能进入 tracker-aware composition 和 GMT 执行。
```

## 4. 当前能力边界

已经能说：

- 项目支持 SkillMotion-only runtime。
- qpos clip、RL rollout、real MDM upper-body diffusion 都已经能进入 SkillMotion。
- `walk_and_wave` rule-based demo 覆盖 qpos + RL + real MDM diffusion。
- 51 个 active SkillMotion entries 已经形成最终 callable/planner 配置。
- TrackerAdapter/GMT/MuJoCo 执行链路存在。
- Transition planning、monitor、recovery、reporting 已经形成工程闭环。

不能夸大：

- 当前 planner 不是通用自然语言 planner。
- 当前 diffusion 不是任意文本到 G1 全身动作。
- MDM 只完成了 right-hand wave upper-body retarget MVP。
- full-body HumanML3D/SMPL/BVH/AMASS 到 G1 qpos retargeting 还没有完成。
- synthetic fixture 只是验证，不是真实 diffusion motion。
- `--motion-source registry` 是 deprecated compatibility alias，不是旧 registry runtime。

## 5. 推荐论文图表达

架构图应该突出三个贡献点：

1. 多源动作统一到 SkillMotion，而不是直接进入 tracker。
2. Planner 只产生 skill-level plan，runtime 保持可验证。
3. 执行层通过 TrackerAdapter、TransitionPlanner、Monitor/Recovery 形成闭环。

生成的科研风架构图位于：

```text
outputs/choreo_report/visuals/choreo_research_architecture.png
```

