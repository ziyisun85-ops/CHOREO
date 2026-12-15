# 历史 agent.md 完整协议快照（已停用，仅供只读追溯）

归档日期：2026-10-11。以下保留清理前的完整原文，不是当前工程或新实验的授权。
原文中的“唯一协议”“允许新运行”“必须验收”等措辞仅属于历史上下文；
当前规则以仓库根目录 [agent.md](../../agent.md) 和用户最新指示为准。
原文 SHA256：`db59596bce94512d4e278eb6a28672daf29d945e7351043d48a692907df46d86`。

---

# CHOREO 实验协议

本文件是仓库中所有 CHOREO 动作执行、动作衔接、成功率评测、消融和论文结果实验的唯一协议来源。任何代理、脚本修改者或实验执行者在开始工作前都必须完整阅读并遵守本文件。

> 2026-09-24 用户要求“完善直到可以部署在真机上”。独立部署工程的范围见
> 第 11 节；它不是下面五个 benchmark 协议的变体，不改变任何冻结实验合同。

## 1. 合法协议与范围

允许新运行的协议仅有以下九个，且必须显式传入：

```text
final_93p8_v1
multi_tracker_v1
final_93p8_gmt_sonic_v1
final_93p8_transition_ablation_v1
final_93p8_scoring_validation_ablation_v1
canonical_human_cycle_v1
canonical_human_rescue_v1
non_g1_tracker_integration_v1
human_g1_admission_v1
```

`final_93p8_v1` 是唯一正式主线、论文数字和单 GMT 结果协议。
`multi_tracker_v1` 是经用户于 2026-08-27 明确授权的受限研发验证协议，
仅用于实现和验证多 Tracker 切换；它不得覆盖、合并或替代
`final_93p8_v1` 的 125/130 正式结果，也不得在未通过第 7 节验收前用于论文
数字或泛化结论。
`final_93p8_gmt_sonic_v1` 是经用户于 2026-09-05 明确授权的 GMT+SONIC
主线晋级候选协议。它复用 `final_93p8_v1` 的动作、衔接、初态和评价合同，
仅把 Tracker 执行改为第 7.2 节冻结的 GMT+SONIC 路由。它在完整验收通过前
不得替代 `final_93p8_v1`，也不得改写或覆盖后者的 125/130 正式结果。
`final_93p8_transition_ablation_v1` 是经用户于 2026-08-28 明确授权的
受限五方法衔接消融协议。经用户于 2026-08-29 扩展后，它只能用于新的、从零开始的
400-task 主线锚定比较，
不得覆盖、拼接、重算或替代任何历史 `transition_only`、`final_93p8_v1` 或
`multi_tracker_v1` 输出；在完成第 8 节的完整验收前不得用于论文数字。
`final_93p8_scoring_validation_ablation_v1` 是经用户于 2026-09-09 明确授权的
130-task Transition Scoring and Validation 组件消融协议。它只能按第 8.1 节运行
四个冻结变体，不能替代、拼接或覆盖 `final_93p8_v1` 的正式结果。
`canonical_human_cycle_v1` 是用户于 2026-10-04 要求的标准人体重定向后可用性
诊断，仅按第 12 节独立运行；它不是 Table 1、transition 或论文结果协议。
`canonical_human_rescue_v1` 是用户于 2026-10-06 明确要求对跌倒轨迹尝试其他
Tracker 或重定向方法的独立诊断，仅按第 13 节运行。
`non_g1_tracker_integration_v1` 是用户于 2026-10-09 明确要求接通其他本体
Tracker 的工程验证，仅按第 14 节运行，不替代任何正式结果。
`human_g1_admission_v1` 是用户于 2026-10-10 明确要求补齐“人体候选可执行 G1
Skill”链路的单候选工程诊断，仅按第 16.1 节运行；它不构成动作库、转场、正常使用或
论文结果准入。

禁止为新实验使用或自动解析为其他协议，包括但不限于：

```text
auto
transition_only
full_system
adaptive_v1（作为独立执行协议）
任何临时、兼容、公平、快速或调试协议
```

历史目录、历史清单和历史结果可以只读审计，但不得作为新实验的输入协议，不得续跑，不得与任一合法协议合并后报告。若其他文档、旧脚本默认值或历史命令与本文件冲突，以本文件为准。

## 2. `final_93p8_v1` 冻结正式执行合同

每一次正式实验必须同时满足以下全部条件：

- 方法：只允许 `choreo`。
- 协议参数：显式传入 `--protocol final_93p8_v1`；禁止依赖 `auto`。
- 任务清单：`experiments/transition/config/fair_transition_tasks_130.json`。
- 任务数及长度分布：130条；2动作20条、3动作26条、5动作36条、8动作48条。
- 设备：`cpu`。
- Worker：单 worker、严格串行；禁止并发方法、并发 shard 或并发 benchmark。
- Tracker：仅冻结的 `gmt_g1`；必须关闭 tracker-aware 路由，实际 tracker 路径不得出现其他 tracker。
- 跌倒判定：连续25帧。
- Executable recovery：关闭。
- 路由配置：`experiments/transition/config/final_93p8_v1.yaml` 中冻结的 `final_93p8_v1` 配置。
- 动作资产：只能使用该配置指定的 formal snapshot、固定 asset overrides 和 contextual fixed assets。
- Future reference end behavior：`wrap`。
- 测试时梯度更新：0。
- 在线 planner 调用：0；使用冻结 prompt plan。
- 随机种子、checkpoint、robot model、源代码和所有输入哈希必须落盘。

禁止在实验运行期间修改以下冻结输入：

```text
experiments/transition/config/final_93p8_v1.yaml
experiments/transition/config/fair_transition_tasks_130.json
experiments/transition/config/asset_quality_overrides_c3_b23_b24_dance_throw_original_c13_c14_c16_c19_c26_v6.json
experiments/main_table/config/skills_formal_snapshot.yaml
configs/trackers/gmt_g1.yaml
GMT checkpoint
Unitree G1 robot model
```

## 3. `final_93p8_v1` 正式运行方式

正式运行必须使用新输出目录，不得覆盖已有结果：

```bash
python experiments/transition/run.py \
  --methods choreo \
  --device cpu \
  --protocol final_93p8_v1 \
  --task-manifest experiments/transition/config/fair_transition_tasks_130.json \
  --output-dir <fresh-output-dir> \
  --no-resume
```

只有在输出目录、源代码、配置、任务、模型和资产哈希完全一致时才允许 `--resume`。正式运行必须挂在独立 tmux 会话中。开始前必须确认没有其他 CHOREO benchmark worker，并确认磁盘空间足够。

## 4. `final_93p8_v1` 预检和诊断

允许使用130条冻结任务的子集做预检或定位失败，但必须继续使用完整的 `final_93p8_v1` 合同，不得改变资产、跌倒帧数、tracker、recovery、route profile 或 reference behavior。

子集运行只能标记为 `smoke`、`preflight` 或 `diagnostic`，不得作为正式成功率、论文表格或协议对比结果。正式结果的分母必须始终是完整130条。

## 5. `final_93p8_v1` 强制验收

每次正式运行结束后必须执行：

```bash
python scripts/benchmarks/validate_final_transition_run.py \
  --output-dir <fresh-output-dir>
```

只有同时满足下列条件才可报告“测试完成/协议通过”：

- 130/130条记录，trial key唯一，长度分布正确。
- Manifest、raw JSONL、输入哈希和已有轨迹哈希全部通过。
- 0个 resource failure、runtime failure 和 scope exclusion。
- 每条记录均为 CPU、单 `gmt_g1`、25帧跌倒判定、关闭 recovery、关闭 tracker-aware。
- Overall SR 不低于93.8%。
- 8-Action SR 不低于45/48（93.75%）。

失败样本必须保留在原始记录和成功率分母中。不得删除失败、换分母、改为其他协议、放宽验收器或用历史成功记录补齐。

## 6. `final_93p8_v1` 结果命名和论文边界

所有结果必须明确标记：

```text
final_93p8_v1 / frozen 130-task development set / CPU / single GMT / no executable recovery
```

不得把该结果描述成：

- 五方法公平比较结果；
- 400条全量或未见集结果；
- 多 tracker 结果；
- 对其他协议的显著性结论。

如果需要改变任一冻结条件，必须先获得用户明确授权并修改本文件；在本文件更新前禁止启动实验。

## 7. `multi_tracker_v1` 受限研发验证合同

本协议的目标是验证真实的跨 Tracker 闭环交接，不是重测或替代正式主线。每次
运行必须满足：

- 方法仅 `choreo`，设备仅 `cpu`，单 worker 严格串行，测试时梯度更新为 0。
- 显式传入 `--protocol multi_tracker_v1 --tracker-aware`，使用冻结的自然语言
  prompt 计划；`gold_action_ids` 仍仅可在方法完成后由 evaluator 附加。
- 只能使用 `experiments/transition/config/tracker_aware_vchg_v1.yaml` 中显式启用
  的冻结 Tracker、官方仓库和已记录 SHA256 的 checkpoint。任何资源、checkpoint
  或原生维度预检失败都必须记录为 resource failure，不得退回成 GMT 成功。
- 配置中的 `candidate_tracker_ids` 只能用于受控的 pairwise optimization；它们不是
  integration 路由器的启用集合。候选 Tracker 只有在所有有向 pair 均实际完成、
  质量通过并写入新的精确 asset-pair allowlist 后，才可移入
  `enabled_tracker_ids`。
- pairwise diagnostic 如需替换 source 或 target 动作资产，只能选择
  `configs/skills.yaml` 中同一冻结 prompt-plan action 已声明的 asset ID；必须把
  注册表 SHA256、允许/实际资产、选择方式和包含资产键的 trial key 写入 manifest
  与 JSONL。不得按 task ID、gold、类别或语义猜测替换资产；这种诊断也不得修改
  `final_93p8_v1` 的冻结资产合同或绕过候选 Tracker 的完整有向 pair 质量门。
- 使用冻结 130-task manifest 或从该 manifest 显式列出的子集。子集结果必须标为
  `pairwise_preflight`、`smoke` 或 `diagnostic`，不得作为正式成功率。
- 交接仅能发生在路由器安全门允许的边界。每个尝试必须记录 source/target、实际
  延迟帧、warm-state 是否提交、canonical target/ramp、门禁原因、状态连续性、
  物理结果和 failure class。
- integration 中的跨 Tracker 路由必须是配置中按 **实际冻结 source/target asset ID**
  列出的有向 allowlist；运行时资产与路由规划资产不一致必须作为 runtime failure
  保留，不能使用 task ID、gold 或单纯类别匹配来放行交接。
- 先运行所有有向 Tracker pair 的受控 pairwise preflight；每个 pair 必须有实际
  `source→target` 路径、完整交接日志、物理完成且通过既有质量门（无跌倒、脚滑和
  joint-limit 指标合格），并且全批次为 0 个 resource/runtime failure，才可进入
  130-task integration validation。任何物理、质量、资源或运行时失败 trial 都必须
  保留并计入对应实验分母。
- 运行前后记录 git SHA、dirty state、环境解释器/依赖、配置与 checkpoint SHA256、
  命令、stdout、stderr、输出哈希；输出必须是新目录并支持 resume。

### 7.1 多 Tracker 相对单 GMT 的配对优势声明

`multi_tracker_v1` 的 pairwise 成功、局部切换成功，或少量任务的较高成功率，均不能
证明多 Tracker 优于单 Tracker。若要在冻结 130-task development set 上声明
“多 Tracker 普遍优于单 GMT”，必须先完成本节的可证伪配对比较；比较不得改变
`final_93p8_v1` 的正式结果或将该结论外推到未测试任务。

- 对照臂为只使用 `gmt_g1` 的 CHOREO；实验臂为严格 allowlist 的多 Tracker
  CHOREO。两臂必须对同一 130 条任务、同一冻结 prompt plan、任务级确定性种子、
  初态、`final_93p8_v1` 资产/速度/stable-exit/reference/transition 配置、跌倒
  判定和关闭 recovery 执行。唯一允许差异是实验臂的 Tracker 路由。GMT 对照只能
  作为该配对比较中的显式 `single_gmt_control` 子臂运行；它不构成可独立报告的
  `multi_tracker_v1` 执行，且其 `tracker_aware=false` 是为了确保实际路径只有 GMT。
- 两臂都必须完整保留 130 条 JSONL 记录，且均为 CPU、单 worker、0 test-time
  gradient；两臂和多 Tracker integration 都必须是 0 resource failure、0 runtime
  failure。控制臂的实际路径只能为 `gmt_g1`；实验臂的每个跨 Tracker 路由必须仍是
  已验证的精确 asset-pair allowlist。
- 实验臂必须有至少 3 个不同 Tracker 实际执行过 skill 段，至少 5 个实际跨 Tracker
  交接，并且每个序列长度（2/3/5/8）至少有一次实际跨 Tracker 交接。仅在配置中
  列出但从未执行的 profile 不计入该条件。
- 对每个配对任务，实验臂的 sequence success 不得低于 GMT 对照，且不得比对照
  多一次 fall；四个序列长度的 aggregate SR 均不得降低，并且每个长度至少存在一个
  实验臂严格改善的任务。全部 130 条至少需要 5 个严格改善、0 个回退。
- 以 sequence success 的逐任务差值为唯一主假设：必须同时满足单侧精确 McNemar
  `p < 0.05` 与任务簇 paired bootstrap 95% CI 下界 `> 0`。所有辅助指标（fall、
  switch、连续性）仅作描述，除非另行声明并做 Holm 校正。任何一个上述条件失败，
  输出必须明确标记为 `superiority_not_proven`，不得改写为正向结论。
- 满足本节只允许报告“在该冻结 130-task development set 上、相对单 GMT 的受限
  配对优势证据”。它不会把 `multi_tracker_v1` 变成正式/论文主线；仍需完整 pairwise、
  integration、配对验收全部通过，并经用户再次明确批准，才能修改正式协议边界。

`multi_tracker_v1` 的所有输出必须标记为：

```text
multi_tracker_v1 / experimental development validation / CPU / frozen trackers
```

只有在全部有向 pairwise preflight 和完整 130-task integration validation 都通过，
并经用户再次明确批准后，才可以讨论将其提升为新的正式或论文协议；在此之前，
`final_93p8_v1` 仍是唯一正式主线。

### 7.2 `final_93p8_gmt_sonic_v1` GMT+SONIC 主线晋级合同（2026-09-05）

本协议只验证把一个额外的冻结 SONIC Tracker 接入当前正式执行链。它不是
`multi_tracker_v1` 的“三个以上 Tracker 普遍优于单 GMT”声明，也不改变该声明的
第 7.1 节门槛。运行和结果必须同时满足：

- 方法仅 `choreo`，设备仅 `cpu`，单 worker、单 shard、严格串行；显式传入
  `--protocol final_93p8_gmt_sonic_v1 --tracker-aware`。
- 任务、prompt plan、种子、初态、动作资产、stable exit、matching、transition、
  future-reference、25 帧跌倒判定和关闭 executable recovery，全部复用
  `final_93p8_v1`。唯一允许差异是冻结的 Tracker 路由。
- Tracker 集合必须恰为 `gmt_g1` 与 `sonic_g1`。选择在每个完整序列开始执行前
  一次性规划，不能根据本次 rollout 的结果在线改写；运行中仅按该冻结计划和
  交接安全门执行。
- 跨 Tracker 交接只能使用
  `experiments/transition/config/final_93p8_gmt_sonic_v1.yaml` 中列出的精确
  source/target asset ID、方向和 Tracker 组合；每条 allowlist 记录必须引用已通过
  完整双向物理与质量验收的 pairwise artifact。评分较高但不在 allowlist 中的切换
  必须保留当前 Tracker，不能回退成另一个未记录的选择。
- Tracker 切换必须记录 source/target、warm-state 提交、实际延迟、ramp、门禁、
  canonical state 连续性和逐段质量；任何交接初始化、门禁、资源或运行时失败都
  必须 fail closed 并保留在原始分母中，不得记成 GMT 成功。
- 子集只允许标记为 `preflight`、`smoke` 或 `diagnostic`。它可验证真实
  GMT→SONIC 交接，但不能作为完整主线结果。

完整 130 条晋级验收必须执行：

```bash
python experiments/transition/run.py \
  --methods choreo \
  --device cpu \
  --protocol final_93p8_gmt_sonic_v1 \
  --tracker-aware \
  --task-manifest experiments/transition/config/fair_transition_tasks_130.json \
  --output-dir <fresh-output-dir> \
  --no-resume
python scripts/benchmarks/validate_final_gmt_sonic_run.py \
  --output-dir <fresh-output-dir>
```

只有同时满足以下条件，候选才可报告为“GMT+SONIC 主线验收通过”：

- 130/130 条唯一记录，长度分布为 20/26/36/48，0 resource failure、
  0 runtime failure、0 scope exclusion，全部输入和已有 trace SHA256 通过。
- 每条均为 CPU、25 帧跌倒判定、关闭 recovery、开启 Tracker-aware；实际 Tracker
  只能为 GMT 或 SONIC，二者都必须至少实际执行一个请求技能段。
- 至少一次真实、完成、warm-start 已提交且全路径质量通过的 GMT↔SONIC 交接；
  所有真实跨 Tracker 交接都必须命中精确 allowlist。
- Overall 至少 125/130；2/3/5/8-action 分别至少 20/20、26/26、32/36、47/48；
  跌倒不超过 5/130。该门槛表示相对当前正式单 GMT 聚合结果不退化，不表示统计
  显著优势。

通过前，输出必须标记为：

```text
final_93p8_gmt_sonic_v1 / mainline promotion candidate / frozen 130-task development set / CPU / frozen GMT+SONIC
```

通过后可以将该完整结果报告为 GMT+SONIC Tracker-aware 主线，但必须同时保留并
明确区分原 `final_93p8_v1 / single GMT / 125/130` 结果；不得声称三个以上 Tracker
的普遍优势，也不得外推到未测试任务。

## 8. `final_93p8_transition_ablation_v1` 受限主线锚定衔接消融合同

该协议用于隔离五种衔接方案。它不是 `final_93p8_v1` 的替代，也不是多
Tracker 实验。除任务规模和为覆盖新增任务所必需的已审计资产范围外，五种方法必须
逐项复用 `final_93p8_v1` 的冻结合同：formal snapshot、asset overrides、contextual
fixed assets、初始稳定化、matching、stable-exit、GMT future-reference `wrap` 及
资产级 `hold` 例外、初态、G1、GMT checkpoint、GPU 1、单 worker、25 帧跌倒和无
executable recovery。

- 方法必须恰为 `direct`、`fixed_hermite`、`fixed_stand_bridge`、
  `motion_matching`、`choreo`，并显式传入
  `--protocol final_93p8_transition_ablation_v1`。
- 任务清单只能为
  `experiments/transition/config/fair_transition_tasks_400.json`；它从当前冻结的
  2/3/5/8 动作 prompt bank 明确选择全部任务，长度分布为 100/100/100/100。它是
  新清单而非历史输出输入。新增任务使用此前 400-task 衔接比较的已审计 formal
  snapshot 优先级资产；经当前 snapshot 重算的 100 个动作选择必须与该历史资产
  清单一致，并继续叠加 `final_93p8_v1` 的固定 asset overrides 与 contextual
  fixed assets。子集仅可标为 smoke、preflight 或 diagnostic。
- 唯一允许的方法差异是 planner：Direct、固定 Hermite、固定 Stand Bridge、
  Motion Matching 以及 CHOREO 的 `final_93p8_v1` adaptive planner。不得更改
  资产、reference、entry matching、stable-exit 或任何控制器设置。
- 执行设备固定为 `cuda:1`，且必须单 worker 严格串行；禁止 Tracker-aware
  路由、在线 planner 调用和测试时更新。所有 2000 条记录，
  包括 physical、runtime、resource failure，均必须保留在各方法分母中。

新比较必须写入新目录：

```bash
python experiments/transition/run.py \
  --methods direct fixed_hermite fixed_stand_bridge motion_matching choreo \
  --device cuda:1 \
  --protocol final_93p8_transition_ablation_v1 \
  --task-manifest experiments/transition/config/fair_transition_tasks_400.json \
  --output-dir <fresh-output-dir> \
  --no-resume
python scripts/benchmarks/validate_mainline_transition_ablation_run.py \
  --output-dir <fresh-output-dir>
```

输出必须标记：

```text
final_93p8_transition_ablation_v1 / experimental 400-task mainline-anchored five-method transition ablation / GPU 1 / single GMT / no executable recovery
```

该消融不得替代或拼接 `final_93p8_v1` 的 125/130 正式结果。

### 8.1 `final_93p8_scoring_validation_ablation_v1` 受限组件消融合同

本协议只隔离 motion-continuity score、controller-compatibility score 和 bridge
validation。四个变体必须复用 `final_93p8_v1` 的 130 条冻结任务、prompt plan、
initial state、formal snapshot、asset overrides、contextual assets、stable exit、
reference、transition、Unitree G1、冻结 `gmt_g1` checkpoint、CPU、单 worker、单
shard、种子 `20260726`、25 个控制帧 persistent fall 和关闭 executable recovery。
测试时梯度更新与 online planner 调用均为 0；每个任务执行一次，所有失败均保留在
分母中。不得更改任何未被本节点名的参数。

四个配置必须从同一个 Full wrapper 继承，并由运行器校验配置链：

```text
experiments/main_table/config/transition_scoring_validation_ablation/full_choreo.yaml
experiments/main_table/config/transition_scoring_validation_ablation/wo_continuity.yaml
experiments/main_table/config/transition_scoring_validation_ablation/wo_compatibility.yaml
experiments/main_table/config/transition_scoring_validation_ablation/wo_bridge_validation.yaml
```

- Full CHOREO：三个组件全部开启；有效执行 YAML 必须逐字复用
  `experiments/transition/config/final_93p8_v1.yaml`。
- w/o Continuity：仅关闭 `TransitionPlanner` 的加权 motion-to-motion 边界与 bridge
  排序以及依赖该分数的 final-profile 风险阈值分支；保留硬 compatibility thresholds，
  以冻结窗口顺序中的第一个阈值兼容项作确定性选择，bridge 候选只按原 duration
  penalty 和冻结顺序排序。
- w/o Compatibility：仅关闭 `MotionMatcher` 当前 MuJoCo/GMT state 到目标 motion
  entry 的加权 pose-search score，使用其既有 `static` 路径选冻结 default entry；
  不关闭 `TransitionPlanner` 的硬阈值门。
- w/o Bridge Validation：完整 curated bridge 候选构造和 transition scoring 保持
  不变，仅绕过 `rejection_reason` 与 registry 的 `single_skill`/`stand_transition`
  准入过滤；未注册或不可加载的 motion 仍 fail closed。

运行器必须显式传入：

```bash
python experiments/transition/run.py \
  --methods choreo \
  --device cpu \
  --protocol final_93p8_scoring_validation_ablation_v1 \
  --ablation-config <one-of-the-four-configs-above> \
  --task-manifest experiments/transition/config/fair_transition_tasks_130.json \
  --output-dir <fresh-output-dir> \
  --no-resume
```

正式运行前，四个变体必须在同一个新 tmux session 中依次通过相同的一个 2-action
和一个 8-action smoke task。正式 130-task 运行也必须严格串行，禁止用四个并发
window 改变 CPU/GMT 执行负载。每个变体必须保存独立 JSONL、配置链、输入哈希、
初态哈希、命令、stdout、stderr 和失败记录；最终验收必须确认四臂 task/prompt/
asset/initial-state 一致，且每臂只改变声明的一个组件开关。Smoke 数据不得并入正式
结果或论文表格。

输出必须标记：

```text
final_93p8_scoring_validation_ablation_v1 / experimental 130-task component ablation / CPU / single GMT / no executable recovery
```

#### 8.1.1 CUDA 加速副本（2026-09-09 用户授权）

用户明确允许为缩短运行时间创建 CUDA 加速副本。该副本仍使用
`final_93p8_scoring_validation_ablation_v1` 的四个组件配置、130 条任务、seed、prompt
plan、initial state、motion assets、冻结 GMT checkpoint、fall 判定和指标实现，但必须：

- 显式传入 `--experimental-cuda-ablation --device cuda:N`；
- 在 raw record、manifest、命令和日志中保留真实 CUDA device；
- 写入新的时间戳目录，不与已有 CPU 记录合并；
- CUDA smoke 通过后才启动完整任务；允许四个配置各占一张独立 GPU 并行；
- 四个 CUDA worker 使用相同的 CPU thread cap；
- 标记为 accelerated experimental execution，不得冒充原 CPU canonical result。

已开始的 CPU 作业可以在 CUDA smoke 证明更快后停止，但其 raw、status、stdout 和
stderr 必须完整保留，不得删除或并入 CUDA 结果。

## 9. 三动作录制演示例外（2026-09-01）

经用户明确授权，可在不运行新 benchmark 的前提下，分别录制以下三个单动作的
真实 Unitree G1 MuJoCo / 冻结 GMT 执行视频：

```text
行走：rl_walk_forward
舞蹈：dance
格斗：fighting_ready_stance
```

- 每个动作必须独立初始化并独立录制，使用 `gmt_g1`，无 tracker-aware 路由、
  在线 planner 或测试时更新；允许使用空闲的 `cuda:6` 串行执行。
- 仅作为演示资产，不得写入任何 benchmark JSONL、成功率分母、论文表格或与
  `final_93p8_v1`、`multi_tracker_v1`、`final_93p8_transition_ablation_v1`
  拼接比较。
- 每个输出目录必须保存 MP4、执行摘要、资产解析和环境信息；失败也必须保留其
  诊断。不得改动冻结的正式配置、资产覆盖、tracker checkpoint 或机器人模型。
- 因仓库文件系统空间不足，录制输出可写入
  `${CHOREO_HOME}/choreo_transition_outputs/demos_20260901/`。

## 10. `single_action_three_trackers_v1` 冻结单动作 Tracker 诊断（2026-09-02）

经用户明确授权，可执行一次独立的、非 benchmark 的单一 SkillMotion 三 Tracker
可视化诊断。该诊断仅用于比较同一 canonical reference 在真实冻结 Tracker 中的
闭环执行；它不改变 `final_93p8_v1`、`multi_tracker_v1` 或任何论文/主线结果。

- 应使用独立 runner/config；若仓库文件系统无法再写入新文件，允许使用同一诊断输出
  目录下冻结、可审计的 runner/config（本次为
  `${CHOREO_HOME}/choreo_single_action_three_trackers_20260902/`）。运行前必须对
  每个候选 profile 实际核验官方运行环境、模型文件、checkpoint SHA256、原生接口和
  adapter 初始化；不得使用 mock、占位 checkpoint、回退 GMT 或预录视频。
- 三次运行固定同一 action_id、asset_id 和逐字节哈希相同的 canonical SkillMotion。
  动作只能由三者兼容交集、资产 admission 记录和预先声明的“可见全身幅度”规则选出，
  不得基于本次执行结果换动作。每次均显式指定一个 tracker_id，关闭 Adaptive Tracker
  Assignment、bridge、transition、recovery、warm start 和 test-time 更新。
- 使用同一保存的 canonical 初始状态、种子、零扰动、50 Hz 控制节拍、25 个连续控制帧
  的统一跌倒判定、同一 640x480/30 FPS/固定自由相机及同一 reference 起止时间。各
  Tracker 仅可经自己的官方 reference/observation adapter 接收该 canonical reference；
  checkpoint、policy、adapter 和 PD/profile 参数均不得修改。原生 profile 的模型
  表达差异（23/29 DOF）必须如实记录，不能用改写模型来伪造统一执行。
- 每个真实运行都必须保留完整轨迹、worker stdout/stderr 与视频。失败或跌倒时保留至
  同一 reference 终点的末态画面，不得裁剪失败前的过程或删除记录。统一成功/跌倒标签
  由保存轨迹上的 25-frame evaluator 给出，同时保留 Tracker 原生完成标签和错误信息。
- 输出必须含解析后的配置、环境/检查点清单、三个独立 H.264 视频、三列同步 H.264
  对比视频、CSV 指标和 Markdown 报告。由于 `/data` 与 `/data1` 空间不足，允许把
  视频输出写入 `${CHOREO_HOME}/choreo_single_action_three_trackers_20260902/`；代码和
  冻结配置仍写在本仓库。任何少于三者的资源/接口失败都必须如实报告，不得补造第三列。

该诊断的输出必须标记为：

```text
single_action_three_trackers_v1 / diagnostic only / frozen real trackers / not a benchmark result
```

## 11. 真机部署工程（2026-09-24 用户授权）

`real_robot_deploy_v1` 仅用于 `deploy/` 中的部署工程、冻结策略接口验证、CPU
推理延迟检查、独立 SDK2 通信验证和单机调试。用户本轮明确要求补齐真机部署。
允许这些非 benchmark 验证，不允许重新运行/修改既有论文结果、训练策略、
修改冻结 tracker profile 或把软件测试结果报告为真机动作成功率。

- 执行入口必须显式传入 `--protocol real_robot_deploy_v1`；模型、部署配置、
  参考、SDK revision、代码哈希、环境、状态/指令和失败原因保存在新目录。
- 使用离线编译的有限参考时间线；运行期间不调用 LLM、不生成动作、不进行梯度
  更新、不调用仿真 reset，不把参考根位置冒充实测根位置。动态根状态匹配不在本版范围。
- 真机发送前需要实际机型/固件、29 自由度串联 PR 映射、IMU 约定、逐关节安全
  边界、SDK 版本、启动/退出参数和现场遥控核验记录。模板中的未核验字段不能
  被自动补成“已核验”。配置不完整时禁止发布命令。
- 独立发送进程负责控制权检查、遥控停止、状态和指令超时、限位以及故障阻尼。
  策略失败不得回退到其他 tracker。实机运行需要现场操作者释放再按下启动组合键，
  持续保持使能键；软件停止不等于经过认证的物理急停。
- 多 tracker 执行包明确记录每段 tracker、实际资产和每条有向切换；现场调试和
  已验收运行分别标注。仿真准入不能用作真机准入记录。
- 无真机连接时仅运行软件检查，不得伪造序列号、标定、操作者记录或物理验收结论。
  本机/目标机时延验证和真机物理验收必须分开报告。

## 12. `canonical_human_cycle_v1` 标准人体重定向可用性诊断（2026-10-04）

用户明确要求验证数据库动作转成标准人体后，重新定向是否仍可正常使用。本协议只
运行独立的 G1-23 单动作 baseline/cycle 诊断，不改变第 2–10 节任何冻结输入、
正式分母或论文数字；输出始终标记 `diagnostic only / not a benchmark result`。

- 入口显式传入 `--protocol canonical_human_cycle_v1`，使用新目录及预先保存的
  asset manifest。先以固定 manifest 子集做 `smoke`；未运行资产不得计入成功率。
  任一 trial 的失败及错误都保留在 JSONL，不允许删除或换资产补成功。
  Smoke 后允许单 worker 串行运行固定 2,969-asset `full_library` manifest；允许复用
  逐字节哈希绑定、先前由独立 source-free GMR 进程生成并通过全量独立审计的离线
  qpos reference。`--resume` 只在所有输入 SHA256 不变时使用；完整分母为 5,938
  条 baseline/cycle trial，未完成时只能报告进度，不能报告全库通过率。
- Baseline 从原始 G1 Skill qpos 只读加载；cycle 由**另一个仅接收落盘人体 sidecar**
  的进程调用当前冻结 GMR SMPL-X→G1-23 IK 生成参考。它不得读取原始 qpos/qvel、
  未序列化缓存或未来执行结果。GMR 官方配置的两处 toe link 名称只沿用现有
  `run_headless_retarget.py` 对 G1-23 的确定性映射；SMPL-X 原生关节坐标的固定
  旋转转换必须记录，不得按 trial 结果调整。任何离线 IK/模型/时间布局失败为
  resource 或 runtime failure，不能退回原始 Skill。
- 两臂均使用同一个 G1 XML、冻结 `gmt_g1` checkpoint/profile、CPU、单 worker
  严格串行、相同 seed、同一个从原始 Skill 首帧建立的初态、50 Hz 控制、25 个连续
  控制帧跌倒判定、future reference `wrap`、无 recovery、无 tracker-aware 路由、
  零测试时梯度更新。运行前确认无其他 CHOREO benchmark worker 和充足磁盘空间；
  不得中断进行中的动作库任务。
- 保存每臂完整原始 trace、实际运行帧数、请求时长、fall、finite state、joint
  limits、root/关节/脚滑指标与 failure class。完整时长和动作/root/末端保真均须
  评估；来源缺可信接触证据时 contact 为 `not_evaluated`，不可宣称完整通过。
  Tracker 存活、IK 有限或无跌倒单独都不构成“正常使用”通过。单个无扰动 seed
  仅是 nominal smoke，不宣称稳定性概率或统计优势。
- 报告绑定原始 Skill、人体 content hash、重定向轨迹、G1 XML、GMR 配置/代码、
  GMT checkpoint/profile、环境、命令、stdout/stderr 和实际 seed。源文件和冻结
  配置执行前后校验 SHA256；禁止覆写原始 qpos/qvel/features 或任一历史结果。

### 12.1 全库并行执行补充（2026-10-04 用户明确授权）

用户要求当前全库验证改为多组并行。本补充仅适用于 `canonical_human_cycle_v1`
的独立诊断，对本节上文的“单 worker 严格串行”作以下明确例外；不放宽上述物理、
保真、接触和失败保留要求，也不改变其他协议。

- 先保存已有串行 worker 的全部 fsynced JSONL、trace、命令和日志，再结束该旧
  worker；它是独立历史诊断，不并入新并行结果，也不得删除其失败。
- 新全库诊断从零开始，固定原 2,969-asset manifest 和 seed；最多 8 个 CPU
  worker，按 manifest 下标取模静态分片。每个资产的 baseline/cycle 必须在同一
  worker 上串行执行，且该 worker 对资产严格串行；不同 worker 的资产集合不相交。
  每个 worker 的 `OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS`
  均限制为 4。不得同时运行其他 CHOREO benchmark worker。
- 正式并行前先做两个资产、两个 worker 的真实烟测，确认 trace、分片唯一性和
  冻结输入一致。正式输出使用新目录，保存逐 worker manifest、原始 JSONL、
  stdout/stderr、trace、资源占用和命令。`--resume` 只可在该 worker 的全部科学
  输入和线程配置 SHA256/值一致时使用；中途改变 worker 数必须开启新全库运行。
- 只有所有分片结束、每个预期 trial key 恰好出现一次、全部 5,938 条记录和
  trace/输入哈希独立通过后，才可合并并运行完整分析。失败仍计入固定分母；
  并行运行结果标记为 `parallel diagnostic only`，不与旧串行记录拼接为成功率，
  也不宣称任一轨迹正常使用通过，除非动作/root/末端/接触门禁均有真实证据。

## 13. `canonical_human_rescue_v1` 跌倒轨迹替代后端诊断（2026-10-06 用户授权）

- 仅选择第 12.1 节完整审计中 cycle 实际跌倒的 523 条资产。选择清单绑定原
  manifest、合并 JSONL、comparison 和 trace SHA256；不得按新 rollout 结果更换
  资产、删除失败或回填历史成功。两条固定清单资产的真实 smoke 先于完整运行。
- 显式传入 `--protocol canonical_human_rescue_v1`，新版本目录，CPU，最多八个
  不相交 manifest-index shard，各 worker 资产及候选方法严格串行；三项 CPU
  thread cap 均为 4。每个预先声明的方法都运行全部 523 条，不能成功后跳过其他
  方法。无其他 CHOREO benchmark worker；进行中的动作库任务保持运行。
- 第一阶段使用已审计 source-free 人体→GMR G1-23 reference，分别接冻结的
  SONIC、OpenTrack、TWIST2。checkpoint/profile/PD/官方源码和原生终止规则不改；
  逐方法资源、原生维度与真实初始化检查必须落盘。不可用后端记录 resource failure
  和 actual trials=0，不能回退成 GMT 成功。原生 29 DOF、50/100 Hz、终止规则
  和 reference 重采样的差异必须记录，不能冒充同本体同节拍的公平比较。
- 每个 trial 从相同原始 Skill 首帧（已声明的归一化除外）、零速度、同 seed 开始；
  G1-23→原生 G1-29 仅用已有按名字的固定映射（缺失 wrist 为零）。执行参考来源
  仍是独立重载的人体 sidecar 所生成的 GMR 文件；原始 qpos 仅用来建立初态及
  独立保真对照，不能替代执行参考。无在线路由、transition、warm-start、recovery
  或训练，测试时梯度更新为零。
- 第二阶段允许 GMR reference 的独立几何 ground-clearance 校准变体：新进程只
  读人体 sidecar 及其 hash-bound GMR reference/G1 模型，按全片最低实际 ground
  contact distance 计算一次非负常量 Z 平移（2 mm clearance），保留全部关节、
  heading、XY、时间与腾空的相对 root 高度变化。不得按执行结果逐条调参、逐帧
  压平脚或把未知接触改成 off。生成新 reference/report，使用冻结 GMT 和第 12 节
  执行合同复测；这是 GMR 几何校准变体，不能宣称是另一个独立官方 retargeter。
- 保留每次尝试完整可用 trace、native report、请求/实际时长、初态、输入与输出
  哈希、环境、命令及 worker stdout/stderr。独立 trace evaluator 用 0.20 m/120°、
  连续 0.5 s（50 Hz 25 帧，100 Hz 50 帧）判定 persistent fall；native early
  termination 单独保留并算失败，不能因不足连续帧判成成功。
- 完整合并须每个 asset/method/seed key 恰出现一次，核验 source/human/reference/
  模型/checkpoint/profile/代码/trace 哈希。root、joint、末端、脚滑、限位测量与
  source-contact 不可评估的限制单独报告。完整时长无跌倒仅标 nominal tracking
  completed；没有可信 contact 和完整动作保真不能 normal-use passed。
- 输出只标 `failed-asset rescue diagnostic / not a benchmark result`，不修改原始
  qpos/qvel/features、人类 sidecar、主库、冻结模型/配置或历史 5,938-trial 结果。
  历史跌倒记录只作为选择与对照证据，不拼成新的全库成功率。

### 13.1 人工审核片段复验（2026-10-08 用户明确授权）

用户要求将已审核动作仅保留需要的部分并重新校验。本补充仅允许
`sm_061559a81950` 的原时钟 `[0,4]` 秒片段，名称来自审核备注
“向前走3步，然后180度转身”；名称不是自动语义验证结果。它是独立派生动作，
不是第 13 节 523 条完整动作复测，不能把截短后结果写回完整动作成功率。

- 显式 `--protocol canonical_human_rescue_v1`、新目录、独立 manifest 和新人体
  asset_id/content hash；保留边界 4 秒样本（30 Hz 共 121 个姿态），不得按新
  执行结果再次改时段、减幅或减速。裁剪全部人体通道和接触区间，保持空间坐标、
  骨架与接触证据，重新计算派生速度/features；不复制原执行证明或旧质量指标。
- 重定向进程仅重新加载裁剪后的落盘人体，使用第 12–13 节冻结 GMR 配置与
  ground-clearance 算法。原始机器人 qpos 只用于同时间段 baseline、首帧零速度
  初始化和独立保真对照，不能补入 cycle 执行参考。
- CPU、单 worker、三项 CPU thread cap 均为 4、seed `20260726`、零扰动、零测试时
  更新、无 recovery/transition/warm-start。预先固定六个 trial：原参考 + GMT
  baseline，以及 GMR + GMT、SONIC、OpenTrack、TWIST2 和校准 GMR + GMT。
  每个方法均尝试，成功后不跳过其他方法；资源缺失保留失败和 actual trials=0。
- 沿用第 12–13 节原生模型、节拍、PD、终止和统一持续 0.5 秒跌倒判定，保留
  每次完整 trace/JSONL、命令、日志、模型/checkpoint/config/代码/输入哈希及
  初始化证据。完整时长、动作/root/末端保真、关节限位和接触证据分层报告。
  无可信接触仍为 partial/not_proven，不能仅靠截短后无跌倒称正常使用通过。
- 原始 qpos/qvel/features、完整人体 sidecar、主库、既有审核记录、冻结输入与
  所有历史失败均保留。新结果标为 `user-reviewed clip diagnostic / not a benchmark
  result`，不注册主库，不修改正式实验合同。

### 13.2 审核片段新增重定向方案（2026-10-08 用户明确授权）

用户要求“加入其他重定向方案试试”。仅扩展第 13.1 节同一个已落盘的
4 秒、121 帧人体 `ch_a01c86b21274675d`，不修改它或之前六次结果。

- 显式使用 `canonical_human_rescue_v1`，新输出目录，CPU、单 worker、三个
  thread cap=4、seed=20260726；保持四个 Tracker 的模型、checkpoint、PD、
  原生节拍/终止条件、共同初态、无切换/恢复/训练和统一跌倒评估不变。
- 执行前固定两个新参考：官方 Holosoma interaction-mesh/SQP 重定向，以及
  官方 GMR 原生 G1-29 模型/足尖配置（后者明确是 GMR 变体）。各接 GMT、
  SONIC、OpenTrack、TWIST2，共八个预声明 trial，全部保留。资源或离线
  求解失败单独记录，不能回填旧参考或声称实际执行。
- 下载的 Holosoma 固定官方 revision 和完整文件 SHA256；隔离环境。其输入
  仅为独立重载人体 FK，采用官方 SMPL-X 22 关节映射，公开 nominal 腿长比
  作一次全局尺度转换。使用目标模型已知平地作为独立目标场景，允许一次常量
  Z 放置使最低人体 foot joint 到零；该几何放置不证明源支撑面/接触。
  关闭来源未知的 foot-sticking/foot-lock，不调用接触推断，不改 unknown。
  其余官方代价、SQP 预算、非穿透和限位保留。GMR 使用原固定帧约定、1.66m
  高度参数及 20 次首帧 IK 初始化，完整 121 帧，无调参/减速/减幅。
- 保存原生 G1-29 求解输出。公共执行 reference 按准确模型关节名字转为
  G1-23，明确记录丢弃的六个 wrist 通道；原生 29-DOF Tracker 仍沿用现有
  23→29 零 wrist adapter。不得把该适配结果冒充直接原生 29-DOF 追踪。
- 原 qpos 仅用于既有共同初态及独立对照；重定向子进程禁止访问原始动作
  目录、旧 reference 或 rollout。新参考必须保留时间，检查有限性、四元数、
  限位及模型 FK；逐条保存 JSONL、trace、日志、环境、配置和输入输出 hash。
  仅在输入哈希一致时恢复已完成 trial；不重复运行以挑选成功。
- 同时报追踪相对新参考及原动作的 root/姿态/末端误差，避免因参考偏离原动作
  而获得虚假改善。缺源接触仍为 partial/not_proven；完整时长无跌倒仅能报告
  nominal completion。本轮标记 `reviewed clip alternative retargeting diagnostic /
  not a benchmark result`，不注册主库或重写历史分母。

### 13.3 开源重定向扩展（2026-10-08 用户明确授权）

用户要求调查其他开源重定向方法并纳入方案。允许维护独立候选清单、下载官方
固定 revision、安装隔离环境和接入 source-free 离线适配；不改变正式主线。
本次新增执行仍仅使用第 13.1 节同一人体 `ch_a01c86b21274675d`，原始 121 帧、
4 秒及未知接触保留。不得为引入新方法训练或微调模型。

- 预先固定两个候选：PyRoki 官方 humanoid example 10 和 ProtoMotions 3 的
  PyRoki G1 solver。后者是同算法族的官方配置变体，不能计成独立算法。
  各接 GMT、SONIC、OpenTrack、TWIST2，共八个预声明组合。离线检查失败的
  组合仍入 JSONL，actual physical trials=0，不进行无效参考的物理执行。
- 每个候选直接使用保存人体的 FK；原始 qpos、旧 reference/rollout 禁止进入
  重定向子进程。仅允许 nominal hip-knee-ankle 长度比的一次统一尺度转换，
  不使用 ProtoMotions 默认分部位/轴向缩放。位置保留世界路径，不减速/减幅。
  ProtoMotions 辅助点使用官方定义和显式 SMPL-X 原生 rest-frame 转换。
  未知接触的约束权重为零；不能把这个数值 mask 写成 off 标签。保留官方其余
  代价/求解预算，不按本次结果调参、截帧、clamp 或补入旧参考。
- 下载的源码、依赖 revision、URDF/XML、解释器及依赖环境固定并哈希绑定。
  按真实 URDF 关节名映射输出到 G1-23，保留原生自由度与被丢弃的 wrist。
  沿用既有限位、有限性、四元数、FK 和时钟门禁，不放宽门槛以求通过。
- 物理执行沿用第 13.2 节 CPU、单 worker、thread caps=4、seed=20260726、
  共同初态、冻结 checkpoint/PD/原生节拍和终止条件；无在线切换/恢复/训练。
  保存完整失败、trace、输入输出哈希、命令及日志，支持同输入恢复；不挑选成功。
  同时报新参考和原动作的追踪误差；源接触缺失保持 normal-use not_proven。
- 清单中 PHC/ASAP、SPIDER、UMR 等尚未具备兼容输入、冻结资源或完整接口的
  方法，须分别标明实际状态和具体阻塞，不能把目录/清单注册称作执行接入。
  UMR 缺兼容冻结 correspondence 时禁止自动触发其训练阶段。SPIDER 的
  dynamics-optimization 输出不得冒充现有四个冻结 Tracker 的执行证据。
- 本次输出标 `open retargeter reviewed-clip diagnostic / not a benchmark
  result`。原数据、人体、注册表、旧实验及论文数字保持不变。

## 14. 非 G1 Tracker 接入工程（2026-10-09 用户明确授权）

用户要求“将这几个 tracker 都接入到 choreo 主线链路”并进一步要求“把这个部分
解决接通”。允许补齐本体运行时、参考桥接和真实仿真验证，无需重复请求相同授权。
工程使用显式 `--protocol non_g1_tracker_integration_v1`，与原 G1 正式协议独立。

- 初始候选固定为 `sonic_a3`、`hact_h1`、`robojudo_h2h_h1`、`engineai_pm01`、
  `roboparty_origin`；使用官方固定 revision、公开冻结 checkpoint、准确原生模型、
  关节名和 PD/观测/历史/节拍配置。不得训练、改变权重或用其他策略替代所声明策略。
- 首先对资源审计已声明的原生完整动作运行闭环，建立各自基线；参考、checkpoint、
  模型及科学配置在运行前落盘。原生 GUI/键盘入口可用等价的有限时长无界面包装，
  不改变观测、策略、控制计算。保存完整 qpos/qvel/动作、真实时间和输入输出哈希。
- 参考桥接必须从落盘标准人体重新加载，不读取原始机器人 qpos 或旧 rollout 补动作。
  首个跨本体工程样例使用第 13.1 节已保存的 4 秒人体片段，保留其真实时钟、
  世界路径与未知接触。官方没有对应冻结重定向配置时须明确阻塞，不以同维度替换
  关节或凭空填写缺失状态。动作专用策略仅允许其声明的参考范围。
- CPU 单 worker 严格串行，三个 BLAS/OpenMP thread cap 均为 4，seed=20260726，
  无在线 LLM、策略切换、恢复、训练或测试时更新。所有现有动作库任务保持运行。
  不向真机发送命令。资源缺失记录 `resource_failure`、actual trials=0。
- 保存每次尝试，按本体/Tracker/参考 hash/seed/实现版本生成确定 trial key；只允许
  同输入哈希恢复。工程修复后的重跑写新版本目录，历史失败保留，不拼为成功率。
- 分别报告接口接通、完整时长、有限状态、原生终止、持续 0.5 秒跌倒、关节限位、
  root/关节/末端追踪指标与真实接触证据。缺接触/语义证据仍为 normal-use not_proven；
  native sample 跑通不能证明任意人体动作可执行，也不能证明跨 Tracker 交接通过。
- 通过的接口可供按本体显式选择的工程执行入口调用；不把非 G1 混入 G1 状态链，
  不改写 `final_93p8_v1`、现有 G1 enabled set、动作主库或任何原始 qpos/qvel/features。
  输出标记 `non-G1 tracker integration diagnostic / not a benchmark result`。

## 15. 人体主数据库与机器人归档（2026-10-09 用户授权）

用户明确要求“把人体数据作为主数据库，然后把单个机器人数据归档”。允许建立
标准人体主库、独立机器人归档快照、内容哈希绑定索引和人体读取入口；本节是数据
存储迁移授权，不授权任何新的重定向、闭环执行、训练或 benchmark 协议。

- 新主库由 `configs/motion_database.json` 选择，主键为人体 `ch_...` ID；保存
  人体真实时间、姿态、派生速度、骨架、接触/观测/补齐标记和原质量证据。
- 机器人 `qpos/qvel/features` 与已有验证报告单独归档，记录本体和人体关联。
  由机器人参考重建的人体明确标 `robot_derived`，不得冒充原始人体采集。
- 使用独立复制、完整文件 SHA256 与人体重载验证；不硬链接、不覆写、不删除源
  文件。旧路径保留为正式冻结实验与现有机器人运行时兼容入口，不再作为新人体
  数据库入口。任何未来更改冻结执行合同仍需遵守第 2–14 节。
- 原 `partial`、未知接触、人工审核范围及失败证据保持。历史机器人执行通过不能
  自动成为人体语义、跨本体或正常使用准入；片段审核不能自动批准整个父动作。
- 所有进行中的动作库与执行任务保持运行；迁移结果落盘清单、命令、环境、日志、
  验证报告并更新进度。新的机器人适配和物理验证仍按其对应显式协议独立进行。

## 16. 六类人体资源 Source Adapter 接入（2026-10-09 用户授权）

用户要求把单目视频、多人/移动镜头视频、BVH 动捕、SMPL 系列人体数据、文字生成
动作和单张图片的转换接到 Source Adapter 主入口。允许增加离线适配、官方冻结
推理后端、隔离环境、模型资源清单和转换验证；这不是新增机器人执行或 benchmark
协议，不改变第 2–15 节的冻结实验、机器人运行时或既有主库发行版。

- 新入口输出标准人体候选和来源证据。保留原文件、实际时间、人物 ID、体型/坐标
  约定、模型/代码 SHA256、命令及成功和失败记录；同输入可恢复，批处理可静态分片。
- 使用官方发布的固定源码和冻结 checkpoint；不训练或微调。缺资源明确记录
  resource_failure，不能用假动作或另一后端冒充运行成功。
- 视频重建、文字生成和图片姿态必须分别声明来源，推断姿态/接触不标为实测。
  单图仅产生一个零时长姿态；无实测世界定位时仅标 pose_only，不伪造运动或速度。
  多人轨迹不能串接成一个人；帧缺失与视频真实时钟必须保留和检查。
- 候选人体用现有独立重载和质量门验证；partial/rejected 和未知接触保持。离线
  转换不能自动批准机器人执行、语义或 normal-use；不自动改写不可变主库发行版。
- 现有 qpos/rl/diffusion/skill 分支保持兼容，所有进行中的任务保持运行；按阶段更新
  progress.md/progress.json，保留测试证据和具体尚未就绪的后端资源。

### 16.1 `human_g1_admission_v1` 人体候选到 G1 单动作准入（2026-10-10 用户授权）

本节是第 16 节的唯一受限例外：允许对一个**已保存、可独立重载的 real SMPL-X body22
人体候选**运行 source-free GMR → G1-23 reference → 冻结 GMT/Unitree G1 MuJoCo
单动作准入。入口必须显式传入 `--protocol human_g1_admission_v1`；准备 reference 不
运行 MuJoCo，任何 `--execute` 必须使用新输出目录。该诊断标记为
`human-to-G1 admission diagnostic / not a benchmark result`，不能与第 2–14 节结果合并。

- 只读取候选落盘人体 sidecar、其真实时间和固定 GMR SMPL-X→G1-23 配置；禁止打开
  原机器人 qpos/qvel、旧 rollout 或未序列化缓存作为参考或回退。候选必须保留 content
  hash、骨架 hash、GMR report/reference SHA256 及转换后的 xyzw qpos SHA256。
- 仅 G1、冻结 `gmt_g1` checkpoint/profile、CPU、单 worker、seed=20260726、50 Hz
  控制、连续 25 控制帧跌倒判定、无 recovery、无 tracker-aware 路由、零测试时梯度
  更新。单动作从新 reference 首帧初始化；它不验证 stand entry/exit 或任一转场。
- 每个实际尝试保留 admission report、原始 JSONL/trace、命令、stdout/stderr、环境、
  输入输出 SHA256、实际帧数、fall、finite state、关节限位、root/关节/脚滑指标与失败
  类别。资源缺失是 `resource_failure`、actual physical trials=0；失败不得删除或改
  用原动作补跑。仅输入哈希完全一致才可恢复。
- runtime-valid 只允许进入 pending/approved evidence；`--apply` 还必须有显式
  action_id、显示名、aliases、描述和审核说明。注册固定 `planner_visible=false`，因为
  stand entry/exit、转场、语义和可信接触尚未验证；不得自动改写不可变人体主库或把
  runtime completion 说成 normal-use。缺来源接触或端到端保真证据一律
  `normal_use=not_proven`。
