# HumaSkill 项目结构

> 当前主线动作统一由 `configs/skills.yaml` 定义：**主线动作 = TaskPlan 可规划动作**。
> 用 `python scripts/inventory_assets.py --actions-only` 查看实时数量和逐动作状态；
> 轨迹文件数、内部转场/恢复动作及待验证候选分别统计，不作为产品可规划动作数。
> 2026-09-24 G1 基线的恢复证据见 `outputs/restore_g1_20260924_20261016_v1/`；
> 后续工程接入以当前配置与 `agent.md` 为准，旧恢复快照不代表当前数量。

当前主数据流：

```text
用户任务 -> task_plan(action_id 序列) -> execution_runtime(asset_id 选择) -> Tracker
Qpos / RL / Diffusion -> source_adapter -> Skill -> assets/actions/skills/<asset_id>
```

`action_id` 是语义动作；`asset_id` 是一份不可变的具体动作资产。Planner 不读取数组或选择
`asset_id`，Runtime 不负责正式资产准入。

## task_plan

| 文件 | 职责 |
| --- | --- |
| `__init__.py` | 对外导出 `TaskPlanAgent` 与计划类型。 |
| `agent.py` | Task Plan 用户级入口，串联分解、检索和修复。 |
| `planner.py` | 调用 LLM、加载 Prompt、解析响应与处理 API 错误。 |
| `planner_interface.py` | LLM Planner 的输入输出接口类型。 |
| `plan_schema.py` | 校验 LLM 返回的结构化计划。 |
| `skill_plan.py` | 定义运行入口读取的 `SkillPlan`/步骤；步骤只携带 `action_id`。 |
| `skill_registry.py` | 读取唯一事实源 `configs/skills.yaml`，计算 Planner/Runtime 可用动作。 |
| `skill_retriever.py` | 只在 Planner 可见动作中做 exact/alias/semantic 检索。 |
| `decomposition_repair.py` | 修复复合动作、未知名称和格式错误。 |
| `prompts/skill_sequence_v1.txt` | 正式任务分解 Prompt。 |
| `validation/validate.py` | Task Plan 快速边界检查。 |

Task Plan 不生成 transition、不执行 recovery，也不输出 `asset_id`。

## source_adapter

| 文件或目录 | 职责 |
| --- | --- |
| `__init__.py` | 延迟导出 `SourceAdapterAgent` 与 `Skill`，避免循环依赖。 |
| `agent.py` | Source Adapter 统一入口，只按 `qpos`、`rl`、`diffusion` 分派。 |
| `base.py` | 三类 Adapter 的最小公共接口。 |
| `skill.py` | `Skill` 格式唯一读写、双 ID 生成、数组合同与 round-trip 校验。 |
| `feature_extraction.py` | 生成接触、heading、入口和出口等通用特征。 |
| `motion_profile.py` | 提取动作分类和 Runtime 匹配所需的运动画像。 |
| `semantic_enrichment.py` | 合并人工或模型生成的语义标注。 |
| `qpos/qpos_clip.py` | GMT PKL 等 qpos clip 转换；保持轨迹数值一致。 |
| `qpos/robot_qpos_clip.py` | NPY/NPZ/CSV 等机器人 qpos 入口。 |
| `qpos/robot_motion_normalizer.py` | 统一 G1 joint order、fps、qpos 与 qvel。 |
| `qpos/lafan1_csv_clip.py` | LAFAN1 G1 CSV 解析与转换。 |
| `qpos/openhe_g1_import.py` | OpenHE G1 候选导入。 |
| `qpos/g1_qpos_admission.py` | G1 qpos 结构和 Runtime 准入检查。 |
| `qpos/g1_qpos_auto_admission.py` | 基于运动画像生成待人工确认的准入建议。 |
| `qpos/g1_qpos_named_ingestion.py` | 带明确 action/asset 标识的 qpos 接入。 |
| `qpos/g1_qpos_promotion.py` | 已验证候选进入正式动作库。 |
| `qpos/openhe_g1_onboardbench.py` | OpenHE 批量研究基准，不是新的顶层入口。 |
| `rl/rl_policy_rollout.py` | 加载 RL policy、离线 rollout，并导出可跟踪 `Skill`。 |
| `diffusion/diffusion_motion.py` | Diffusion 生成/转换主流程。 |
| `diffusion/diffusion_formats.py` | 判断 human joints、robot qpos 或未知输出格式。 |
| `diffusion/diffusion_parsers.py` | 将模型文件解析成规范中间数组。 |
| `diffusion/diffusion_retarget_registry.py` | 选择支持的 retarget 实现。 |
| `diffusion/gmr_retarget.py` | GMR 全身 retarget 到 G1。 |
| `diffusion/humanml3d_retarget.py` | HumanML3D 已支持 profile 的 G1 retarget。 |
| `onboarding/` | inspect -> adapt -> pending -> validate -> promote 的内部步骤；报告写入位于 `reporting.py`。 |
| `validation_gate/` | 正式入库门；写 `validation_report.json` 并更新 `skills.yaml`。 |
| `generation/` | 缺失动作候选生成与 Tracker audit 的内部工具。 |
| `segmentation/` | 长轨迹分段研究工具。 |
| `validation/validate.py` | Qpos/RL/Diffusion 快速合同检查。 |

`onboarding/`、`generation/` 和各类 qpos admission 都是统一 Agent 下面的任务，不是新的 Agent。

## execution_runtime

| 文件或目录 | 职责 |
| --- | --- |
| `__init__.py` | 对外延迟导出 `HarnessOrchestrator` 与 `SkillResolver`。 |
| `orchestrator.py` | 按计划执行 stabilization、skill、bridge 与 recovery。 |
| `plan_compiler.py` | 将结构化计划编译为 Runtime bundle；执行语义从 Task Plan 移到此处。 |
| `plan_types.py` | 编译器纯数据类型；`plan_compiler.py` 保留兼容导出。 |
| `skill_resolver.py` | `action_id -> validated source -> asset_id`，支持多资产排序。 |
| `trajectory_generation.py` | 所有 segment 的统一轨迹准备；静态恒等、RL 在线生成。 |
| `matcher.py` | 根据当前 `RobotState` 选择资产和切入帧。 |
| `robot_state.py` | 定义 Runtime 机器人状态和 ReferenceFrames 合同。 |
| `canonical.py` | 规范化运动/状态的基础数值类型。 |
| `reference_ops.py` | reference 切片、重采样、reanchor 等纯操作。 |
| `gmt_motion_adapter.py` | 旧 GMT motion 文件与 Runtime reference 的兼容读取。 |
| `motion_timing.py` | duration、speed、offset 和循环播放变换。 |
| `monitor.py` | 生成跌倒、跟踪误差、接触和滑移事件。 |
| `recovery.py` | 根据事件选择恢复 `action_id`，再由 resolver 选资产。 |
| `metrics.py` | 跟踪与 transition 指标汇总。 |
| `bridge_retriever.py` | 查询显式 bridge 候选。 |
| `transition_candidate_pool.py` | Runtime transition 候选集合。 |
| `transition/planner.py` | 选择 direct、interpolation 或 explicit bridge。 |
| `transition/builder.py` | 只生成任务内临时 ReferenceFrames。 |
| `transition/registry.py` | 读取 `configs/transitions.yaml`。 |
| `transition/validation.py` | 检查 transition 连续性和入口合同。 |
| `tracker/adapter.py` | Runtime 与 Tracker 的调用/维度合同。 |
| `tracker/gmt_runner.py` | 加载 GMT checkpoint、G1 XML，并执行 MuJoCo 跟踪。 |
| `tracker/viewer.py` | reference 与实际执行的可视化。 |
| `validation/validate.py` | 聚合 resolver、transition、monitor、recovery 与 Tracker 验证。 |

RL policy 只在 segment 执行前生成 `Skill`，不进入 Tracker 的实时控制回路。

## 数字资产与配置

```text
assets/
├── actions/
│   ├── skills/<asset_id>/       # 正式 Skill；双 ID、数组、验证和 Tracker audit
│   ├── candidates/              # pending/generated/semantic/legacy 候选
│   ├── raw/                     # 原始 PKL/NPY/NPZ/CSV
│   └── models/{rl,diffusion}/   # 动作生成模型或外部模型说明
├── robots/g1/                   # G1 XML、mesh 和 Robot metadata
├── trackers/gmt_g1/             # GMT checkpoint 与 Tracker metadata
└── validation/validate.py       # 双 ID、引用、哈希和真实维度验证
```

| 配置 | 职责 |
| --- | --- |
| `configs/skills.yaml` | 唯一 action/source/asset/验证状态事实源。 |
| `configs/harness.yaml` | Runtime、monitor、recovery 与 stabilization 参数。 |
| `configs/transitions.yaml` | 显式 bridge 和 transition 参数。 |
| `configs/sources/*.yaml` | Qpos、RL、Diffusion 各来源的模型与环境参数。 |
| `configs/trackers/gmt_g1.yaml` | Robot 引用、observation、policy output、controlled joint 和 actuator 合同。 |
| `configs/sequences/*.yaml` | 示例或正式 `action_id` 序列。 |

## 正式 CLI 与验证

| 文件 | 职责 |
| --- | --- |
| `scripts/plan_choreo_task.py` | 用户文本 -> `action_id` 计划。 |
| `scripts/onboard_motion_assets.py` | 来源 + `action_id` -> pending/正式 `asset_id`。 |
| `scripts/run_harness_sequence.py` | 计划 -> asset 选择 -> reference -> Tracker。 |
| `scripts/rollout_rl_policy_to_skill.py` | RL rollout 导出任务内或 pending Skill。 |
| `scripts/convert_qpos_clips_to_skill.py` | 批量 Qpos 转换。 |
| `scripts/onboard_diffusion_model.py` | 创建/检查 Diffusion source config。 |
| `scripts/inventory_assets.py` | 输出动作、Robot、Tracker 与大文件清单。 |
| `scripts/view_skill.py` | 按 `asset_id` 查看正式动作，或查看原始 GMT 轨迹。 |
| `scripts/validate_project.py` | 只调度四个领域 validator；`--real` 启用真实模型检查。 |
| `scripts/validation/` | 小而独立的回归验证；聚合 validator 不复制其中逻辑。 |
| `scripts/tools/` | 下载、导入、benchmark、人工复查等非验收工具。 |
| `scripts/demo/` | 内部 Demo 渲染、矩阵生成和素材筛选工具；不属于公共 CLI。 |
| `archive/legacy_code_2026_07_18/` | 未被正式入口引用的历史实验代码，只用于复查。 |

## 本地资料与归档

| 路径 | 职责 |
| --- | --- |
| `docs/paper/` | Git 跟踪的论文成品。 |
| `docs/manifests/` | 本地媒体和参考资料的原路径、SHA256、用途与许可证状态。 |
| `fig1_assets/` | Figure 1 左栏素材：源数据骨架与同时刻 G1 关键帧的透明 SVG/PNG，`manifest.json` 记录来源与取帧；由 `scripts/demo/render_fig1_assets.py` 生成。 |
| `outputs/` | 新运行输出；仅精确白名单中的正式小型证据进入 Git。 |
| `external/` | Motion source 接入说明、manifest 和占位目录。 |
| `external_assets/` | 本地数据集、参考论文和 Demo 大型素材；整体忽略。 |
| `external_baselines/` | baseline 来源、环境记录、manifest 和自有补丁。 |
| `third_party/` | 配置引用的可重新获取外部 Runtime；整体忽略。 |
| `archive/` | 本地历史代码、媒体和日志；整体忽略。 |

旧的 `github_videos/`、`reference/` 和 `demo/demo_asset/` 不再作为有效
目录。历史视频位于 `archive/media/`，学术参考资料与 AAAI Demo 输入位于
`external_assets/`；受控清单位于 `docs/manifests/`。

常用验收：

```powershell
python scripts/validate_project.py
python scripts/validate_project.py --real
python scripts/validation/validate_task_plan_agent.py
python scripts/validation/validate_source_adapter_agent.py
python scripts/validation/validate_digital_assets.py --real
```
