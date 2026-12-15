# CHOREO 当前工程工作规则

更新：2026-10-31。用户要求恢复 2026-09-24 的 G1 主线，并归档 10 月 1 日之后的扩展。
这是当前工程维护，不是恢复旧 benchmark 的运行授权。

## 1. 当前主线

- 数据库以 G1 SkillMotion 为主：`assets/actions/skills/` 保存机器人 root、关节 qpos/qvel、
  语义、边界、特征与质量证据；`configs/skills.yaml` 负责动作到资产的映射。
- 正常链路：多源动作离线转换为 G1 Skill → TaskPlan → Runtime 资产解析 → 转场 →
  冻结 Tracker → Unitree G1 MuJoCo。人体轨迹不再是正常执行必须读取的主库。
- 以 9 月 24 日保存的哈希核验 116 个主线源码/配置文件；部署代码来自同日保存的发行包。
  当前 agent.md / AGENTS.md 的治理边界单独保留，不复活历史实验要求。
- 恢复证据、逐文件来源、命令和检查见 `outputs/restore_g1_20260924_20261016_v1/`。
  缺少日期哈希的辅助入口必须按其实际来源报告，不声称全仓逐字等于一个历史 Git 提交。
- 多 Tracker 配置、兼容性与准入遵循恢复后的真实代码/证据；GMT+SONIC 历史候选未晋级。
  不根据目录存在、接口可调用或完整时长自动开放路由，不以同维度代替本体/关节语义。
- 10 月 16 日按用户要求在该恢复基线上接入统一 Tracker 选择：GMT、SONIC、TWIST2、
  OpenTrack 可经正常任务入口显式选择；`trackers.default_tracker_id` 是配置默认值，
  代码不再要求注册表必须包含 GMT。单 Tracker 覆盖整个任务且不静默重试其他策略。
  当时 H-ACT、HoloMotion 仍列为 candidate，资源/原生适配缺口清楚报告，不自动开放。
  单策略接入不等于任意实时切换或全库动作质量通过；本次工程证据单独保存于
  `outputs/mainline_multitracker_20261016_v1/`，不改写恢复快照或旧实验哈希。
- 同日按用户“启用自主”要求，普通主线默认采用自主序列评分路由（sequence_risk_aware）。
  首个策略在初始化前由评分选择；显式 `--tracker <id>` 仍固定整段任务。
  后续跨策略边须有绑定资产指纹、主/次 checkpoint 与 profile 哈希的合格有向交接证据，
  再经过真实状态、预热及动作连续性检查；当前清单为空时选择可行的共同策略。
  不将历史清单强制套成新路径，不用执行失败后的换策略重试冒充自主选择。
  证据与工程检查另存 `outputs/autonomous_tracker_20261016_v1/`，模型保持冻结。
- 同日新增官方 MimicLite G1 v1.1 ROA student 的本地隔离 CPU 推理适配，沿用 G1 SkillMotion
  主库，通过具名关节映射、官方观测与 FK 转为 29 自由度参考；支持显式
  `--tracker mimiclite_g1`，并加入配置启用列表。权重与官方 policy.yaml 均固定哈希，
  上游源码及机器人模型固定版本，运行时离线且不启用虚拟吊带。
  `hold_arms_out` 单动作连同正常准备段完成 248 控制步，无跌倒或关节越界；
  本次工程检查不等于全库质量或跨策略交接准入。自主评分继续要求匹配验证证据，
  不将资源存在或该单次检查当作未见动作的准入；原兼容矩阵保持不变。
  证据另存 `outputs/mimiclite_integration_20261016_v1/`。
- 10 月 28 日按用户要求将 H-ACT、HoloMotion 加入自动 Tracker 候选。用户明确接受
  现有 0.3 m 候选阈值及五种子单动作结果作为此次自动评分准入；这不改变该阈值未经
  独立校准的事实。仅指纹与冻结权重匹配、五种子全部成功且满足当前运行时脚滑/限位门的
  资产写入独立证据覆盖文件，原兼容矩阵保持原样。路由继续使用单个共同 Tracker；
  有向交接清单仍为空，未凭单动作结果开放跨 Tracker 切换。多技能实际执行质量尚待验证。
- 10 月 29 日按用户要求将已有原生适配的 ProtoMotions GTP、Humanoid-GPT 加入
  主线启用列表，使九种固定 Tracker 均可通过正常入口显式选择。两者资源预检通过；
  自动路由仍要求当前资产的匹配验证证据，不因配置启用而开放无证据动作。
  有向交接清单保持为空；此次接入不代表多技能物理质量通过。

- 10 月 31 日按用户要求统一产品动作目录：`configs/skills.yaml` v3 的 task 动作在同一来源
  单动作及站姿衔接记录均通过时，同时进入主线与 TaskPlan；internal 仅作执行辅助。
  取消主线的独立 planner_visible 开关，待验证候选保留原验证状态。主线默认资产放在
  对应动作的 execution.default_asset_id，旧 100 动作 JSON 保留作历史输入，普通入口不再读取。
  规划提示、检索和数量展示共用完整目录；本次软件统一不新增物理质量或 Tracker 准入证据。
- 11 月 1 日按用户要求，普通主线仅允许参考与受控关节均为 29 DOF 的 G1 Tracker。
  `configs/harness.yaml` 将 TWIST2 设为配置默认值，自动候选排除 23 DOF GMT；
  显式选择也受同一维度约束。冻结 GMT profile、权重与历史结果保留作归档证据。
  旧 23 DOF 资产的 29 DOF 腕部为零补全，不能据此声称恢复腕部运动或获得
  29 DOF Tracker 的资产级兼容证据；无匹配证据时明确失败，不回退 GMT。

## 2. 实现与验证边界

- 2026-11-04按用户要求，主线和新实验的Tracker准入取消脚滑与关节越界比例硬门槛。
  指标仍记录并参与评分；执行完成、跌倒/异常终止、实验跟踪误差、资源和证据身份检查
  保留。既有冻结快照与结果不改写，更新证据使用新版本文件；不改变物理限位控制。

- 在 source_adapter、task_plan、execution_runtime 现有主线实现功能；先检查调用方与测试，
  保持非目标行为。不要为旧任务 ID、gold 或固定动作对新增主线特化。
- `gold_action_ids` 仅供 evaluator。方法与规划器只接收自然语言和正常 runtime 状态。
- 旧 130-task、400-task、Table 1、固定矩阵和旧 promotion 门均为历史合同。
  用户现将后续实验轨迹集合固定为 3,102 条，定义及清单见
  `experiments/TRAJECTORY_SCOPE_3102.md`；现存其他轨迹、模型和历史输入输出保留。
  后续衔接与多 Tracker 实验的序列集合按下条固定；其他任务设计、指标、失败口径、
  资源与验收标准仍须单独明确，不自动运行或续跑。
- 2026-10-31 按用户要求，将归档中的 400 条序列确定为 CHOREO 自行设计的固定多动作
  序列集，后续衔接实验与多 Tracker 实验均必须使用同一完整集合。序列由 100 种动作
  组合而成，2、3、5、8 动作各 100 条，总计 400 条；保留原任务 ID、prompt 与动作顺序：
  - `experiments/main_table/data/sequence_2_prompts.jsonl`
  - `experiments/main_table/data/sequence_3_prompts.jsonl`
  - `experiments/main_table/data/sequence_5_prompts.jsonl`
  - `experiments/main_table/data/sequence_8_prompts.jsonl`
  完整可读清单见 `experiments/main_table/data/archived_transition_action_sequences.md`，
  动作定义见同目录 `action_ontology.yaml`。两类实验及其比较方法共用这 400 条输入，
  不以旧 130 条或其他子集替代完整结果；资源缺失与失败保留在记录和完整分母中。
  `gold_action_ids` 仍只供 evaluator，方法与规划器只接收 prompt 和正常 runtime 状态。
  400 是语义序列任务数，3,102 是冻结轨迹资产数；序列使用的资产仍须符合上述轨迹集合，
  语义到资产的解析另行记录。这次固定仅复用序列设计，旧运行协议、阈值、结果和
  promotion 门继续归档；新实验运行参数与验收标准须另行明确。
- 历史实验、冻结输入、manifest/hash 和结果保持原样；历史脚本及记录中的命令不是授权。
  当前配置恢复后不修改旧 hash 来掩盖不匹配，也不重算历史结果冒充当前验证。
- 可以做必要的软件测试与只读轨迹核查。真实仿真须先明确具体输入、目的、范围与资源，
  走正常 Runtime，标记 engineering check / not a benchmark；默认 CPU、单 worker，
  OMP/MKL/OPENBLAS 线程各至多 4，先检查资源与已有作业。
- 模型、生成器、策略、控制器、Tracker 与 checkpoint 固定，test-time gradient updates=0。
  使用官方固定来源和隔离环境；资源缺失如实报告，不训练、微调或用假轨迹替代。
- 记录 commit、实际未提交改动、配置/输入/输出 hash、环境、命令、stdout/stderr 和 blocker。
  保留逐次 episode 成败、确定性 trial key、resume/sharding 和 worker-local logs；
  分开资源、运行时、语义和物理失败。新运行写新目录，不挑成功、不覆盖失败。
- 软件接口、真实执行与物理质量分别报告；无跌倒或完整时长不等于动作保真/正常使用通过。
  脚滑、限位和状态不连续等实际问题继续如实保留；恢复旧代码不宣称解决这些问题。

## 3. 数据、作业与清理

- 保全原始 G1 qpos/qvel/features、完整资产库、人体数据、审核记录、视频及历史失败。
- 恢复前源码与完整 G1 库的独立备份在
  `archive/post_20261001_before_g1_restore_20261016_v1/`，不得清理覆盖。
- 10 月新增人体/非 G1 扩展与产物归档到该目录的 moved/；保留审核网页和保存证据所需的
  兼容软链接。canonical_human 与 assets/motion_database 的兼容路径不是主线主库。
- 所有进行中的下载、扩库、转换、验证、准入和既有服务保持运行；不停止、重启或自动续跑。
  用户未另行要求前，不卸载旧环境、不删除 checkpoint、数据或归档，不发送外部消息。
- 不执行 git staging、commit、push、pull、reset、checkout 或破坏性工作树清理。

## 4. 真机边界与进度

- deploy/ 保留 9 月 24 日的 G1 GMT/SONIC 软件能力；软件验证不代表现场物理验收。
  没有新的明确真机请求、真实机型/固件/标定、控制权、逐关节边界、状态/命令超时、
  遥控停止与操作者核验，不发布电机命令。仿真通过不能替代真机准入。
- 每阶段结束更新 experiments/main_table/progress.md 与 progress.json，记录实际改动、
  新文件、命令、检查、产物、资源、阻塞和下一步；历史实验结论不改写。
- 原 10 月版本的完整治理文件与源码保存在恢复前源码归档中，仅供追溯。
