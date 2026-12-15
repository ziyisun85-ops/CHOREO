# CHOREO 正式主线：核心方法、技术审计与论文统一口径

> 用途：CVPR Introduction、Related Work、Method 写作的技术依据；不是论文正文，不包含实验设计、实验结果或 Baseline 比较。审计日期：2026-11-02。对象：当前工作区，而非仅 Git HEAD；HEAD 为 `bc1056e657d3f440ac19eedb706cba548cbbabb7`，工作区已有未提交修改。本文只进行静态阅读和数据结构核验，未运行模型、训练、仿真或真机程序。
>
> 依据优先级：用户指定边界 → [AGENTS.md](../../AGENTS.md) / [agent.md](../../agent.md) → 实际入口、有效配置及其调用链 → 其他设计说明。历史结果、旧协议、注释里的“validated”、孤立函数和论文草稿均不能单独证明当前能力。本文的“已实现”指存在可达实现，不等于本次验证了物理执行效果。

**主线裁决（2026-11-02）**：依照用户“围绕目标收敛主线、实验验证支路不影响正式方法”的要求，本文将现有实现收敛为一套正式方法。入口差异、历史特例和独立草稿不再作为研究方向选择题；真正影响正常执行的接口缺口单列为工程事项。以下裁决规定论文技术口径，本次不修改源码或配置，也不把文档裁决记作实现修复。

本文件保留 **42 组编号公式（F01–F42）**，并区分正式算法、直接服务于算法的工程机制和非主线实现。核心算法见 §5 的 F15–F23 与 §6 的 F24–F36；其余公式解释表示、语义落地、时间采样和执行条件。参数按配置项或有序权重向量计数，原生 Tracker 常量单列；资产特例不是全局方法超参数。

## 1. 研究问题与核心贡献定位

### 1.1 研究对象

CHOREO 面向**由自然语言指定的、多动作、连续状态的人形机器人执行**：将异构来源的离线动作组织成统一 G1 动作资产，在给定动作顺序下确定实际资产、入口相位与边界参考，并在冻结的 Tracker 集合中选择有适用证据的控制器执行。

核心难点有三个：语义动作与具体轨迹不是一一对应；两个单独可用的动作，其边界姿态、速度和接触状态未必兼容；同一轨迹对不同冻结 Tracker 的适用性不同。CHOREO 的组合层连接这三个问题。它不重新训练底层 Tracker，也没有在执行时对策略、语言模型或动作生成器进行梯度更新。

与三类常规任务的区别应表述为任务边界，而非未经验证的性能结论：

|任务视角|通常作为输入/输出的对象|CHOREO 在其外部承担的职责|
|---|---|---|
|动作跟踪|给定参考轨迹，输出控制动作|确定要跟踪的资产、相位、衔接参考和控制器|
|动作生成|语义或条件生成一段运动|将已有或离线生成的运动接入可调用资产与执行接口|
|长序列播放/拼接|给定片段顺序，连接参考帧|结合实际机器人边界状态、资产元信息与 Tracker 适用证据进行组合|

上述比较不是 Related Work 文献结论；本文未开展文献检索，不能据此写“首次”“优于所有已有方法”。

### 1.2 收敛后的研究主线

1. **统一动作资产接口**：SkillMotion 将来源、语义标识、具名关节轨迹、边界特征与追溯信息绑定，供组合层和不同 Tracker 使用。这是系统方法的基础；文件格式、哈希、目录组织本身不是独立算法创新。
2. **基于实际状态的边界匹配与自适应转场**：八项代价、窗口搜索、受限贪心桥接和分段插值共同定义参考构造方法。这是最明确、最集中的核心算法。
3. **基于资产证据的冻结 Tracker 评分与序列路由**：通过准入过滤、保守成功率、质量风险和切换约束选择控制器路径。多候选评分和受约束路径选择构成该模块的正式方法；路径可以零次切换。当前配置没有获准的跨 Tracker 有向边，解为全序列公共 Tracker，这属于统一算法在当前约束下的行为，不另立单 Tracker 研究支线。

自然语言结构化、词法检索、默认资产选择、失败记录、进程隔离和恢复调度是必要支撑。Method 固定围绕“统一资产与语义落地 → 状态驱动动作组合 → 证据驱动控制器路由”展开；具体文献的创新性判断另需文献依据，不改变这里已经确定的方法定义。

### 1.3 状态分类

|内容|本次可确认状态|允许的论文表述|
|---|---|---|
|SkillMotion、词法检索、资产解析、边界搜索、Hermite/五次插值|已实现|按下文精确定义描述|
|证据评分、序列动态规划、控制器切换门控|已实现|区分一般框架与当前有效约束|
|自动跨 Tracker 切换|框架已实现，当前有向准入集合为空|不能写成当前已开放能力|
|合成转场、初始化、恢复段的自动 Tracker 证据闭环|存在静态调用链冲突，见 §11|不能写成已经完整贯通|
|缺失动作生成、RL rollout、生成模型转换|存在扩展路径，非普通已知资产执行的核心贡献|说明其资产入口作用，不展开为新生成算法|
|独立 BridgeRetriever、编译器旧桥接搜索、历史转场 profile、旧单 GMT 合约|当前正式路径未使用或历史用途|不得混入主算法|
|没有现有实现依据的新算法主张|不属于本次收敛的正式方法|不因其他草稿或实验支路而加入 Method|

### 1.4 统一决策及实现责任

|问题|本次确定的主线口径|实际实现责任|
|---|---|---|
|任务规划以什么为准|TaskPlanAgent 指“LLM结构化规划与目录动作落地”这一层；以实际 CLI 使用的 Planner、Schema、Retriever 说明算法|同名 Python 类不是另一套正式方法；CLI/bundle 是任务传递入口|
|谁决定实际运动与转场|主线注册表与 Runtime 负责 asset_id 解析；TransitionPlanner 的 adaptive_v1 决定最终转场|编译器只负责计划降级、时长与相位提示，不另立转场优化器|
|多 Tracker 的正式方法|统一 utility + 受约束序列动态规划；控制器集合、证据身份和可用有向边是输入约束|保留当前实现的共同 Tracker 解与条件交接机制；不为了产生切换而放宽准入|
|辅助参考如何解释|插值、桥体、初始化与恢复都是 Runtime 执行片段，不是新的语言动作或新的 Tracker 选择算法|它们与主动作的证据绑定必须在接口层一致；现有缺口见 §11.2|
|历史特例如何处理|不定义核心公式、贡献或普适参数；未被正常路径使用的支路不展开|仍被读取的 asset 合约作为兼容配置说明，不能声称本次已删除或停用|
|可以声称什么保证|启发式边界适配、明示边值的参考插值、证据约束下的路径优化|不添加全身 C²、物理安全、接触可行或动作组合全局最优保证|

这套定义已完成方法层面的收敛。后文的实现差异用于定位工程责任，不再要求作者在多个并行研究方案之间作选择。

## 2. CHOREO 总体架构与端到端流程

```mermaid
flowchart LR
  S[多源离线动作] --> A[转换与资产准入]
  A --> L[SkillMotion 资产库]
  P[自然语言指令] --> T[结构化任务规划]
  T --> I[action_id 有序序列]
  I --> R[Runtime 解析 asset_id]
  L --> R
  R --> Q[资产证据评分与序列 Tracker 规划]
  R --> B[实际状态入口匹配与自适应转场]
  Q --> E[冻结 Tracker 执行]
  B --> E
  E --> X[实际机器人状态与诊断]
  X --> B
```

### 2.1 模块接口

|模块|实际输入|实际输出|关键关系|
|---|---|---|---|
|SourceAdapter|原始 qpos、记录的 RL rollout 或规范化人体/机器人运动及源配置|`Skill`/SkillMotion、特征、审计元信息|人体运动先重定向；机器人运动走规范化|
|RealLLMPlanner|自然语言、允许的动作目录、模型配置|结构化 `intent/canonical_skill/params/constraints/fallback` 序列|输出语义动作，不输出 qpos 或控制信号|
|SkillRetriever|结构化步骤、规划可见目录|匹配到的 action_id、分数、可用性|刻意不固定 asset_id|
|Runtime asset resolver|action_id、已指定资产、候选源、可选实际状态|具体 asset_id、来源与选择诊断|一个 action_id 可对应多个资产|
|MotionMatcher|机器人状态、所选资产、执行窗口和匹配合约|起止帧及分数|与转场规划器不是同一评分函数|
|TransitionPlanner/Builder|前后动作、实际状态、窗口和桥接候选|转场决策、选中帧、桥接列表、参考帧|规划决策与插值构造分离|
|Tracker router|动作资产指纹、准入记录、profile、序列边界摘要|Tracker 路径及每项风险分数|先于实际逐边界转场预规划|
|Tracker adapter/worker|规范参考、实际初始状态、冻结模型|执行结果、实际末状态、诊断|各 Tracker 保留自己的观察、频率和原生控制映射|
|Orchestrator/monitor/recovery|任务序列、上述接口返回值|有序片段执行、停止或恢复后的继续|不是在线语言模型重新规划|

源码入口：[CLI](../../scripts/plan_choreo_task.py#L254)、[TaskPlanAgent](../../task_plan/agent.py#L13)、[编译器](../../execution_runtime/plan_compiler.py#L937)、[Runtime](../../execution_runtime/orchestrator.py#L239)。

### 2.2 正式入口的职责分工

语言前端以 `scripts/plan_choreo_task.py` 的实际链路为依据：`RealLLMPlanner → PlanSchema → SkillRetriever → 计划编译器 → Runtime`，缺失动作的分解/生成是可选扩展。执行后端以 `scripts/run_harness_sequence.py → HarnessOrchestrator` 为规范入口；正常数据来源为 `configs/skills.yaml`、`assets/actions/skills/` 和 `configs/harness.yaml`。TaskPlanAgent 在论文中统一表示语言规划层，不要求某个同名 Python 类集中拥有全部实现。[执行入口及默认注册表](../../scripts/run_harness_sequence.py#L29)。

`TaskPlanAgent.plan()` 类的简化入口保留为实现事实，不构成另一套 Method。CLI 当前生成独立 bundle，部分注册表字段没有完整传递；这是前后端连接的工程缺口，不能通过选择另一套研究主线来回避，也不能在文档中当作已经修复。

编译器计算离线入口提示，但转场路由统一写为 `runtime_boundary_search`；最终选择由 Runtime 决定。Tracker 路径在执行初始化前规划，逐边界自适应转场在执行时读取实际状态：正式方法是这一分层顺序，不改写为尚未实现的联合优化器。

## 3. 统一动作表示及动作资产管理

### 3.1 SkillMotion 的正式数据对象

论文使用 **SkillMotion**，源码类名为 `source_adapter.skill.Skill`。对资产 \(a\)，定义：

\[
\mathcal M_a=(a,A(a),f,N,\mathbf Q,\mathbf V,\mathcal F,\mathcal B,\mathcal S,\mathcal R,\mathcal E),\quad
\mathbf Q_t=[p_t,r_t,\theta_t]\in\mathbb R^{7+d},\quad
\mathbf V_t=[v_t,\omega_t,\dot\theta_t]\in\mathbb R^{6+d}.
\tag{F01}
\]

\(a\) 为 asset_id；\(A(a)\) 为其语义 action_id；\(f>0\) 为 Hz；\(N\) 为帧数；\(p\in\mathbb R^3\) 为世界根位置（m），\(r\in S^3\) 为 `xyzw` 单位四元数；\(\theta\in\mathbb R^d\) 为具名关节角（rad）。\(v,\omega,\dot\theta\) 分别为根线速度、根角速度和关节速度。\(\mathcal F\) 为逐帧特征，\(\mathcal B\) 为边界，\(\mathcal S\) 为语义/来源，\(\mathcal R\) 为角色和 Tracker 提示，\(\mathcal E\) 为质量/审计信息。可选 `local_body_pos` 为 \(N\times B\times3\) 的局部身体点。

正常 G1 Runtime 要求参考和控制关节均为 29；存量资产可以保留 23 维原始数组。`g1_29` 顺序为：左腿六关节、右腿六关节、腰 yaw/roll/pitch、左肩 pitch/roll/yaw/肘/腕 roll/pitch/yaw、对应右臂七关节。[数据类](../../source_adapter/skill.py#L89)、[具名顺序](../../execution_runtime/g1_joints.py#L6)。

机器人状态接口的四元数为 `wxyz`，参考为 `xyzw`；实际运算前转换。23→29 按名称投影并将缺失腕关节置零，只产生表示兼容性；实现明确记录 `wrist_motion_recovered=False` 与未做物理验证。不得把零填充当作 29 自由度动作恢复或跟踪准入。[转换](../../source_adapter/g1_representation.py#L24)。

### 3.2 来源、保存、索引与加载

|来源|转换事实|边界|
|---|---|---|
|已有 G1 qpos|拼接/读取根和具名关节，计算速度，提取特征，保存资产|历史文件仅作离线转换输入，Runtime 不直接读 legacy motion 文件|
|RL policy rollout|读取实际记录的 qpos/qvel；可按源配置平滑；特殊 12 关节记录用已有基准姿态补齐|placeholder 明确不可作为真实可播放证据；不是新训练策略|
|生成的人体运动|canonical human motion → 已有 retargeter → G1 SkillMotion|重定向算法是现有转换依赖，不凭空归为 CHOREO 创新|
|生成的机器人运动|canonical robot motion → RobotMotionNormalizer|该 diffusion 分支仍显式指定 GMT-23，后续表示转换不等于 29 维物理验证|

依据：[qpos](../../source_adapter/qpos/qpos_clip.py#L37)、[RL](../../source_adapter/rl/rl_policy_rollout.py#L330)、[生成动作分流](../../source_adapter/diffusion/diffusion_motion.py#L534)。

主库 `assets/actions/skills/<asset_id>/` 保存 `metadata.yaml`、运动数组与审计信息；`configs/skills.yaml` v3 以 action_id 为键，包含 sources、default_asset_id、role、execution 和 alias_of。解析接口为 resolver，运行时装载经 `SkillLibraryAdapter.select(action_id, asset_id, root)` 与 `load_skill`，缓存以 root+asset 区分；action_id、asset_id、路径不能混用。

新资产默认 ID 的算法为：

\[
a=\texttt{sm\_}+\operatorname{hex}(\operatorname{SHA256}(
\text{original\_asset}\Vert\texttt{\textbackslash0}\Vert\text{name}\Vert\texttt{\textbackslash0}\Vert
\operatorname{str}(\operatorname{shape}(Q_{32}))\Vert\texttt{\textbackslash0}\Vert\operatorname{bytes}(Q_{32})))_{:12}.
\tag{F02}
\]

这是含来源和名称的短 ID，不是纯轨迹哈希，更不是运行时的 reference_fingerprint。保存会拒绝以同一 ID 改写不同运动数组/关键来源；元数据和审计更新仍可发生，不能称整个目录绝对不可变。[ID/保存](../../source_adapter/skill.py#L350)。

保存与装载统一至 30 Hz。当原频率与目标频率差大于 \(10^{-6}\) 时：

\[
N'=\max(1,\operatorname{round}((N-1)f'/f)+1),\quad
u_j=j(N-1)/(N'-1),\quad j=0,\ldots,N'-1.
\tag{F03}
\]

位置和关节角线性采样，旋转 SLERP；退化单帧单独处理。边界索引按频率比例缩放，完整末端保持完整。保存/装载的形状检查与物理准入是两层；数组维度正确不代表动作可执行。[规范化](../../source_adapter/skill.py#L363)、[装载](../../source_adapter/skill.py#L509)。

### 3.3 特征和边界窗口

qpos 路径使用 `_ReferenceSampler` 计算向前差分，最后速度重复，再对根线速度、根角速度和关节速度分别作长度 19 的等权零填充平滑：

\[
v_t^{raw}=f(p_{t+1}-p_t),\quad \dot\theta_t^{raw}=f(\theta_{t+1}-\theta_t),\quad
\omega_t^{raw}=f\operatorname{Log}(R_{t+1}R_t^{-1}),\quad
z_t=\tfrac1{19}\sum_{k=-9}^{9}z^{raw}_{t+k},\ z\in\{v,\omega,\dot\theta\}.
\tag{F04}
\]

越界速度按零处理；\(\operatorname{Log}\) 为旋转向量，至少需要两帧。RL 记录可以保留记录速度，故不能说所有资产速度都严格来自该式。[速度推导](../../execution_runtime/tracker/gmt_runner.py#L286)。Matcher 还有自己的局部差分，见 §4。根 heading 特征为：

\[
\psi(r)=\operatorname{atan2}(2(wz+xy),1-2(y^2+z^2)),\qquad v^h_t=R_z(-\psi_t)v_t.
\tag{F05}
\]

默认脚点索引为 6、14；每脚相对本片段最低局部高度 \(h_{t,b}=z_{t,b}-\min_t z_{t,b}\)，局部竖直速度 \(\nu_{t,b}=f(z_{t+1,b}-z_{t,b})\)。接触与置信度：

\[
c_{t,b}=\mathbb1[h_{t,b}\le0.05\land |\nu_{t,b}|\le0.30],\qquad
\gamma_{t,b}=\operatorname{clip}\left[\tfrac12(1-h_{t,b}/0.05)+\tfrac12(1-|\nu_{t,b}|/0.30),0,1\right].
\tag{F06}
\]

没有 local_body_pos 时两者均为零；这是运动学启发式，不是测得接触力，也不是世界地面碰撞判定。[特征提取](../../source_adapter/feature_extraction.py#L43)。

稳定帧条件：

\[
\sigma_t=\mathbb1[\|v_t\|_2\le0.25\land\|\dot\theta_t\|_2\le0.90].
\tag{F07}
\]

取满足条件的连续前缀/后缀；至少 5 帧才作为稳定 entry/exit 窗口，否则退回首/尾最多 10 帧并标 low confidence。窗口均是半开区间 \([l,u)\)。这是边界特征，不是全片段稳定性证明。[窗口](../../source_adapter/feature_extraction.py#L77)。

### 3.4 离线有效性筛选

准入检查依次包括 schema、必要特征/有限值、XML 关节限位、接触合理性、根高度、完整动作阶段、语义运动轮廓、参考运动学约束；配置可再调用物理跟踪检查。本文只解释筛选规则，不运行它们。`warning` 不等于拒绝；`tracker_audit` 字段存在也不等于有某个当前 Tracker 的准入记录。[gate](../../source_adapter/validation_gate/gate.py#L34)。

几何/运动学关键条件为四元数范数误差≤0.002、相邻根位移≤0.20 m、最大单关节步长≤0.45 rad、根速度≤4 m/s、角速度≤8 rad/s、关节速度≤12 rad/s、关节加速度≤300 rad/s²；限位容差 \(10^{-5}\) rad。普通动作最低根高度 0.20 m，低姿态关键词动作最低 −0.05 m，恢复类末尾最多 5 帧平均高度至少 0.55 m。默认执行区间须保留整个动作；离散动作至少 \(\max(12,\operatorname{round}(0.4f))\) 帧。接触切换超过 \(\max(20,\lfloor N/2\rfloor)\) 只产生 warning。[checks](../../source_adapter/validation_gate/checks.py#L147)、[阈值配置](../../configs/source_adapter_validation.yaml)。

语义筛选不是语言理解模型。按 action/name/labels/description 的小写关键词触发下列规则；所有适用规则同时满足，没有适用规则时只是“未发现矛盾”：

\[
\begin{array}{ll}
\text{forward locomotion}:&P_{90}(v_x^h)>0.03\ \lor\ \Delta p_x>0.08,\\
\text{backward locomotion}:&P_{10}(v_x^h)<-0.03\ \lor\ \Delta p_x<-0.08,\\
\text{left/right turn}:&\Delta\psi>10^\circ\ /\ \Delta\psi<-10^\circ,\\
\text{low pose}:&\operatorname{range}(p_z)>0.05\ \lor\ \max\operatorname{range}(\theta_{leg})>0.15,\\
\text{jump}:&\operatorname{range}(p_z)>0.05\ \lor\ \#\{t:\neg c_{t,L}\land\neg c_{t,R}\}\ge2,\\
\text{arm action/kick}:&\max\operatorname{range}(\theta_{arm/leg})>0.15,\\
\text{stand}:&\operatorname{mean}\|v_{xy}\|_2\le0.30\ \land\ |\Delta\psi|\le20^\circ.
\end{array}\tag{F08}
\]

触发词分别为 walk/run/step/locomotion 与 forward/backward；turn_left/left_turn、turn_right/right_turn；crouch/squat/sit/kneel；jump；wave/punch/clap/raise_arm、kick；stand_idle/stand_still/stable_stand 且无 walk/run/turn/kick。注意 \(\Delta p_x=p_{N-1,x}-p_{0,x}\) 是**世界 X 位移**，而速度百分位使用 heading X；代码未将位移旋转到初始 heading。[实际条件](../../source_adapter/validation_gate/checks.py#L297)、[位移定义](../../source_adapter/motion_profile.py#L333)。

部分 GMR 资产转换先规范化四元数和连续符号、按限位内缩 0.015 rad 截断关节；若最大加速度>180 rad/s²，最多两次对内部关节帧作 \((1/4,1/2,1/4)\) 平滑并再截断。随后时间拉伸：

\[
\eta=\min\{2,\max(1,V_{joint}^{max}/8,V_{root}^{max}/3,\Omega_{root}^{max}/5)\},\quad
N'=\operatorname{round}((N-1)\eta)+1.
\tag{F09}
\]

仅 \(\eta>1.001\) 时重采样，fps 不变。这是离线确定性 conditioning，不是执行时梯度优化，也不保证所有语义事件不受影响。[refinement](../../source_adapter/physical_refinement.py#L40)。

## 4. 任务规划与动作资产选择

### 4.1 LLM 输出及其边界

`RealLLMPlanner` 将可见目录和自然语言放入提示，调用外部冻结语言模型，解析 JSON 并验证 schema。每步包含 intent、canonical_skill，及可选 action_category、params、constraints、fallback。实际类不自动输入机器人传感状态；状态反馈主要在 Runtime 层。没有使用 evaluator 的 gold_action_ids。

当前默认模型标识为 `deepseek-v4-flash`；选择顺序为构造器参数 > `CHOREO_LLM_MODEL` > 本地凭据配置中的模型字段 > 代码默认。温度 0，初始最大输出 1024 tokens，最多 4 次，遇空/截断/解析失败时预算翻倍且最高 8192；timeout 60 s，cache 128。代码未绑定服务背后的不可变版本；本文固定采用“按配置调用、无本地训练更新”的实现口径，不把模型名称当作checkpoint哈希。[planner](../../task_plan/planner.py#L175)。

schema 允许 `fallback.on_failure`，但 `_normalize_plan_dict` 只重建 `on_missing`，前者可能被丢弃。constraints 的保留不等于全部被控制器强制执行。不得把这些字段写成已经实现的约束优化器。[normalization](../../task_plan/planner.py#L506)。

### 4.2 可见动作与词法匹配

runtime callable 要求至少一个 source 的 single_skill 状态 passed；planner eligible 还要求 purpose 非 internal、非 recovery_only，并且**同一个 source** 的 single_skill 与 stand_transition 都 passed。v3 的 planner 可见性由 role.purpose 推导。alias 的源继承 canonical action；default_asset_id 必须在 sources 中。[registry](../../task_plan/skill_registry.py#L55)。

Retriever 先精确匹配 canonical ID，再归一化别名；否则将 query=`intent+canonical_skill` 和候选=`action_id+description+aliases` 分词。只保留 `[a-z0-9]` token，小写，`_`、`-` 作为分隔：

\[
s_{sem}(i,\ell)=
\begin{cases}
1,&\text{canonical ID 精确匹配},\\
0.9,&\text{规范化 alias 匹配},\\
|T_i\cap T_\ell|/|T_i\cup T_\ell|,&\text{其他，且交集非空},\\
0,&\text{无可用匹配}.
\end{cases}\qquad \ell^*=\arg\max_\ell s_{sem}(i,\ell).
\tag{F10}
\]

任意正 Jaccard 分数均可接受，没有语义向量、交叉编码器或校准置信阈值；同分保留目录中先出现者。中文 intent 的可用性依赖 LLM 产出可匹配的 canonical ID。这里 \(\ell\) 表示候选 action_id，区别于具体资产 \(a\)。返回 `asset_id=None`，避免语言层绑定具体轨迹。[retriever](../../task_plan/skill_retriever.py#L84)。

CLI 的缺失动作分解最多 2 轮、每次最多 5 子步；相同规范化 intent 只尝试一次，拒绝空列表、过长列表或等价单步。只要替代子步中**有一个**可用就可能替换原步，仍可保留缺失子步。因此这不是“保证可执行”的任务修复器，也不是全局搜索。[repair](../../task_plan/decomposition_repair.py#L50)。

### 4.3 action_id 到 asset_id

候选先满足 single_skill passed、资源可读、schema/身份一致；别名例外按 alias 关系校验。默认 `strategy=priority`，若存在 `default_asset_id` 则转换为 fixed，缺失时失败而非静默选次优。上下文显式资产/manifest 固定项优先。生成源的 eligibility 另有条件，不能把 generatable 直接等同已存在运动。[resolver](../../execution_runtime/skill_resolver.py#L99)、[调用](../../execution_runtime/orchestrator.py#L2724)。

可选 state_match 使用候选**首帧**，不是后续入口窗口最优帧：

\[
C_{asset}(a,x)=\operatorname{MAE}(\theta_x,\theta_{a,0})+0.3d_{SO(3)}(r_x,r_{a,0})
+0.2\|v_x-v_{a,0}\|_2+0.8|p_{x,z}-p_{a,0,z}|,
\quad d_{SO(3)}(r,s)=2\arccos|\langle\bar r,\bar s\rangle|.
\tag{F11}
\]

缺失状态项省略；关节按名称对齐。若没有根速度向量但有 `root_lin_vel_norm`，F11 的速度项改为两个速度范数之差的绝对值。quality penalty 为 \(C_q=2\,tracking\_error\_mean+foot\_slip\_score\)，缺项为 0。不同候选的 min-max 归一化与 full 评分为：

\[
\mathcal N(z_a)=\begin{cases}(z_a-\min_bz_b)/(\max_bz_b-\min_bz_b),&\max z>\min z,\\0,&\text{否则},\end{cases}
\quad C_{full}=0.2C_{priority}+0.5\mathcal N(C_{asset})+0.3\mathcal N(C_q).
\tag{F12}
\]

priority 有差异时 \(C_{priority}=1-\mathcal N(priority)\)，全相等时为 0。排序分别为 priority：`(-priority, asset_id/config)`；state_match：`(C_asset,-priority,id)`；full：`(C_full,id)`。默认路径不启用 full，不能宣称 CHOREO 默认总是动态多指标选资产。[质量](../../execution_runtime/skill_resolver.py#L147)、[状态及排序](../../execution_runtime/skill_resolver.py#L255)。

### 4.4 入口匹配及覆盖顺序

Runtime 优先级：编译的 entry_frame_hint → 显式 source 区间 → Matcher；恢复要求 rematch 时才绕过前两者。Matcher 的 skill matching_mode 优先于全局 pose_search，强制第一帧时走 static。

普通 pose_search 在 default_start 至 `min(N−2, default_start+60)` 的**闭区间**搜索，因此最多 61 候选。asset runtime_contract 的 min/max offset 可覆盖默认窗口，甚至超过 60。分数为：

\[
C_{entry}(t)=w_q\operatorname{MAE}(\theta_x,\theta_t)+w_r d_{SO(3)}(r_x,r_t)
+w_v\|v_x-\tilde v_t\|_2+w_{dq}\operatorname{MAE}(\dot\theta_x,\tilde{\dot\theta}_t)+w_h|p_{x,z}-p_{t,z}|,
\quad(w_q,w_r,w_v,w_{dq},w_h)=(1,0.3,0.2,0,0.8).
\tag{F13}
\]

\(\tilde v\) 与 \(\tilde{\dot\theta}\) 是该模块的局部差分：内部 central、两端单边，不是 F04 的平滑角速度。分数没有按物理单位归一化。若 near-optimal margin \(\epsilon>0\)，选最早的 \(C(t)\le\min C+\epsilon\)；当前 \(\epsilon=0\)，最小值同分取最早帧。[matcher](../../execution_runtime/matcher.py#L93)。

运行时合约优先级为基础 asset 合约 → predecessor_overrides（初始用 `__initial__`）→ 初始动作的 successor override；score_weights 以子字典合并。当前注册表有 39 个 source 带 runtime_contract；将其归为资产适用条件或历史兼容配置，不作为正式算法的普适参数。§9.8 只保留消费规则与来源，不逐条展开历史动作对。[合约应用](../../execution_runtime/orchestrator.py#L1532)。

contact_align 在实时左右脚接触已知、资产存在正接触置信时，从资产头部窗口找接触模式相同且距离当前候选帧最近者，同距取较早帧；精确固定 min=max 时跳过。随后 TransitionPlanner 还会独立搜索 entry，因此 Matcher 的相位不是最终不可改的硬约束。[contact align](../../execution_runtime/orchestrator.py#L3123)。

### 4.5 辅助相位预处理（不另立转场算法）

CLI 编译器在源尾/目标头各 60 个参考帧等效窗口枚举帧对，按以下分数生成提示：

\[
C_{compile}=\operatorname{MAE}(\Delta\theta)+0.35\operatorname{MAE}(\Delta\dot\theta)+0.8|\Delta z|
+0.5|\operatorname{wrap}(\Delta\psi)|+1.25\mathbb1[m_{contact}^{src}\ne m_{contact}^{dst}]+0.5s_{feet}.
\tag{F14}
\]

\(s_{feet}\) 为两片段两脚局部 XY 相邻帧速度的最大值，缺 local_body_pos 时为 0。剩余目标帧<2 的候选被剪除；若有此类候选，剩余项先按相对原最佳入口的向前退让量、再按分数排序；否则按分数。该提示采用 yaw 差，与 §5 的 up-vector 角不同。

编译 preflight 使用接触一致、高度≤0.18 m、roll/pitch≤0.55 rad、slip≤0.20 m/s、yaw≤0.25 rad；它写诊断，当前 `runtime_boundary_search` 路由不会因该诊断失败自动变为 reject。`_search_temporal_bridge_candidate`、旧桥接复合代价及 TOP_K=12 不被当前路由调用，**不是正式转场算法**。[候选](../../execution_runtime/plan_compiler.py#L296)、[剪枝](../../execution_runtime/plan_compiler.py#L487)、[路由定值](../../execution_runtime/plan_compiler.py#L1224)。

## 5. 动作边界匹配与自适应转场

### 5.1 边界状态与八项距离

定义帧边界状态 \(b_{a,t}=(p,r,\theta,v,\omega,\dot\theta,c,\gamma)\)。\(E_a,X_a\) 分别为资产 entry/exit 窗口，使用 metadata 的半开区间；缺失时使用头/尾最多 60 帧。源与目标窗口内的相对水平位移为 \(\rho_{a,t}=p_{a,t,xy}-p_{a,l,xy}\)，\(l\) 为相应窗口起点；没有显式窗口时源默认锚点为末帧、目标为首帧。这仍在世界轴中，不是 heading 对齐位移。[边界](../../execution_runtime/transition/planner.py#L174)。

对于源帧 \(u\) 和目标帧 \(v\)，代价向量按固定顺序定义：

\[
\mathbf e(u,v)=\left[
\operatorname{MAE}(\Delta\theta),\operatorname{MAE}(\Delta\dot\theta),
\|\Delta\rho\|_2,|\Delta p_z|,
\arccos\operatorname{clip}((R_ue_z)^T(R_ve_z),-1,1),
\|\Delta v\|_2,\|\Delta\omega\|_2,
\mathbb1[\exists\text{ 双方已知脚接触不一致}]
\right].\tag{F15}
\]

有 confidence 字段时以 confidence>0 判为已知；整个 confidence 字段缺失时，已有 contact 值默认视为已知。未知脚不计错；所有脚未知时接触项为 0。姿态项是两根 up-vector 夹角，不是完整四元数距离；倾斜情况下也不能笼统称完全 yaw invariant。速度优先取 feature 中对应世界量，否则 qvel。

\[
C_{boundary}=\mathbf w^T\mathbf e,\quad
\mathbf w=(1,0.35,0.25,0.8,0.5,0.35,0.25,1.25),\quad
\boldsymbol\tau=(0.18,0.25,0.50,0.18,0.25,0.40,0.50,0).
\tag{F16}
\]

阈值单位依序为 rad、rad/s、m、m、rad、m/s、rad/s、无量纲。各项直接加权，**没有先除以阈值或标准差**；总成本是实现中的启发式混合量纲分数。先取最低成本帧对，再判断该帧对全部分量是否≤阈值：

\[
(u^*,v^*)=\arg\min_{u\in X_a,v\in E_b}C_{boundary}(u,v),\qquad
compatible=\bigwedge_{k=1}^{8}[e_k(u^*,v^*)\le\tau_k].
\tag{F17}
\]

不是“在所有可行帧对中取最优”：若最低总分不可行，即使另有可行帧对，也不会改取它。相同分数保留枚举先遇到者。[实现](../../execution_runtime/transition/planner.py#L186)。

在线边界使用当前实际状态替换源帧，源帧索引记 −1；根 XY 项置 0，因为后续会重锚。目标搜索 metadata entry window，并把 Matcher preferred entry 加入候选（若不在窗口）。其余项仍在重锚**之前**比较，世界速度并未先消除 yaw 差。上述原始相位、方向和实际状态的区别必须保留。[live search](../../execution_runtime/transition/planner.py#L296)。

### 5.2 桥接库与受限贪心选择

当前 active pool 的 action_id 为：`stable_stand_bridge`、`crouchwalk_bridge`、`rl_stabilize_stand`、`idle_stand_sway`、`at_ease_then_step_back`、`step_back_right_face_right_diagonal`、`fighting_ready_stance`、`jolt_then_stand_tall`。它是人工整理的已有动作集合，不是学习生成的桥接模型。

Runtime 再要求 action 已注册、存在同一 skill source 的 single_skill/stand_transition 均 passed，且实际 motion 可加载；排除当前源/目标及已用候选。pool 对象里的 quality_factor、预设 entry/exit 高度、support mode、起止帧等**没有进入当前 TransitionPlanner 评分**，真正窗口来自加载资产。不能引用另一 `BridgeRetriever` 的算法来解释这里。[候选池](../../execution_runtime/transition_candidate_pool.py#L53)、[过滤](../../execution_runtime/transition/planner.py#L390)。

该过滤器检查“某个 source 通过”，之后由 adapter 加载所选资产；没有在这里再次证明通过检查的 source 就是实际加载的 source。这一身份缺口应与 §6 的严格资产–Tracker 证据查询区分。

若直接边界 compatible，base planner 输出 24 帧 Hermite 转场。否则每轮对剩余桥接 \(h\) 分别匹配 current→h 和 h→target，并评分：

\[
C_{bridge}(h)=C_{in}(h)+C_{out}(h)+0.05\,N_h/f_h,
\quad valid(h)=compatible_{in}(h)\land[t^{entry}_h<t^{exit}_h].
\tag{F18}
\]

其中时间罚项使用**完整桥接资产时长**，不是选中窗口时长。按分数排序取首个 valid；如该桥出口对目标也 compatible 则结束，否则将桥作为新的源，继续最多 5 次，不回溯、不重用。接续下一桥时会更新上一桥出口；若更新导致上一桥窗口无有效顺序则中止。它是有限贪心链，不是 Dijkstra、最短路径或全局最优 motion graph。[route](../../execution_runtime/transition/planner.py#L434)。

### 5.3 adaptive_v1 的完整分支

记 base planner 结果 \(D\in\{H,B,R\}\) 分别为 Hermite、桥接、拒绝；\(C\) 是当前实际状态到目标的直接最低成本，\(e_q\) 为其关节姿态项：

\[
D_{adaptive}=\begin{cases}
H,&D=B\land C<0.70,\\
D,&D\ne R\text{ 且不满足上一项},\\
H,&D=R\land[C<0.60\lor(C<0.70\land e_q\ge0.40)],\\
S,&\text{其余情况}.
\end{cases}\tag{F19}
\]

\(S\) 表示加载 `stable_stand_bridge` 的末端最多 120 帧，前后各 24 帧五次位置/关节插值，端点加速度设零。此分支直接加载 stand，而非复用完整桥接候选准入过滤，诊断中的零成本也不是实际测得匹配成本。“safe stand”只是实现名称，不能当作安全性定理。资源缺失、生成失败或跟踪失败仍可终止执行。[adaptive](../../execution_runtime/transition/planner.py#L883)、[stand fallback](../../execution_runtime/transition/planner.py#L665)。

```text
输入：前动作 a、目标动作 b、实际状态 x、preferred entry
1. 在目标 entry window ∪ {preferred} 搜索 live 最低成本边界。
2. compatible → base = Hermite；否则执行最多五步贪心桥接。
3. 未完成桥接链 → base = reject。
4. 按 F19 改写 base；必要时构造 stand fallback。
5. 逐片段执行：前插值 → 桥体 → 下一插值；每段后读取真实末状态。
6. 用最新真实状态构造最后插值与目标参考；任何失败进入停止/恢复逻辑。
```

### 5.4 重锚与参考构造

设源实际 yaw 为 \(\psi_x\)，目标入口 yaw 为 \(\psi_0\)，\(\delta=\psi_x-\psi_0\)。目标单帧重锚保留目标高度，设置 XY 为实际 XY；整片段重锚为：

\[
r'_t=R_z(\delta)r_t,\qquad p'_t=R_z(\delta)(p_t-p_0)+p_x,\qquad \theta'_t=\theta_t.
\tag{F20}
\]

单帧与整片段版本的 Z 行为不同：整片段公式也平移 Z；桥体先构造以桥入口 Z 为高度的 anchor，从而保留桥的原始高度轮廓。根线/角速度随 yaw 旋转，关节不旋转。不能把所有调用都称“只改 XY”。[单帧/全片段](../../execution_runtime/reference_ops.py#L565)、[builder](../../execution_runtime/transition/builder.py#L119)。

默认 Hermite 令帧数 \(F=24\)，\(T=(F-1)/f\)，\(\xi=j/(F-1)\)，用于 \(y=p\) 或 \(y=\theta\)：

\[
y(\xi)=(2\xi^3-3\xi^2+1)y_0+(\xi^3-2\xi^2+\xi)T\lambda\dot y_0
+(-2\xi^3+3\xi^2)y_1+(\xi^3-\xi^2)T\lambda\dot y_1,\quad\lambda=1.
\tag{F21}
\]

端点速度来自实际状态与目标资产 qvel，缺失时才推导；这不是只给位置的 smoothstep 插值。几何跨度为 \(23/30\) s，而按帧计的片段时长为 \(24/30\) s，二者不要混用。[Hermite](../../execution_runtime/reference_ops.py#L239)。

旋转采用球面三次 Bézier。定义 \(SL(r,s,\alpha)\) 为短弧 SLERP，\(\operatorname{Exp}\) 输入旋转向量：

\[
r_c^0=\operatorname{Exp}(T\omega_0/3)r_0,\qquad r_c^1=\operatorname{Exp}(-T\omega_1/3)r_1,
\quad r(\xi)=\operatorname{DeCasteljau}_{SL}(r_0,r_c^0,r_c^1,r_1;\xi).
\tag{F22}
\]

即先对相邻四控制点作三次 SLERP，再两次，再一次；四元数符号保持连续，点积>0.9995 时使用归一化线性插值，范数保护 \(10^{-8}\)。不要写成四元数分量三次多项式。[SO(3) 插值](../../execution_runtime/reference_ops.py#L88)。

五次分支对位置/关节使用 \(y(t)=\sum_{k=0}^{5}c_kt^k\)，\(t\in[0,T]\)：

\[
\begin{aligned}
c_0&=y_0,&c_1&=\dot y_0,&c_2&=\ddot y_0/2,\\
P&=y_1-c_0-c_1T-c_2T^2,&V&=\dot y_1-c_1-2c_2T,&A&=\ddot y_1-2c_2,\\
c_3&=10P/T^3-4V/T^2+A/(2T),\\
c_4&=-15P/T^4+7V/T^3-A/T^2,\\
c_5&=6P/T^5-3V/T^4+A/(2T^3).
\end{aligned}\tag{F23}
\]

至少 3 帧；safe stand 分支 \(\ddot y_0=\ddot y_1=0\)。旋转仍用 F22（没有角速度时可退为以五次 smoothstep 为参数的 SLERP）。故“全身 SE(3) C² 转场”“动力学可行性保证”均超出代码事实；至少旋转并不是五次角加速度边值解。[quintic](../../execution_runtime/reference_ops.py#L328)。

### 5.5 执行与回退的算法边界

选中桥体切片为 `[entry, exit+1)`，每次插值从**最新实际状态**出发。planner 可能覆盖 Matcher 的 start_frame，而保留原 end_frame；短窗口由 Runtime guard 处理。姿态 compatible 的常规路径也插入 Hermite，不是直接无缝跳帧。

bridge preview 是给 Tracker 的未来参考上下文，不是 rollout 搜索或 MPC：全局开启、horizon=20 steps，仅实际源根速在 [0.2,0.5] m/s 时启用；source asset 的 exit_control 可覆盖并清除全局速度带，局部 state bands 内条件取 AND、各 band 取 OR。预览是否被使用还取决于具体 Tracker 的观察适配，不能对八个 Tracker 一概声称完全相同。[preview](../../execution_runtime/orchestrator.py#L640)。

## 6. 多 Tracker 评分与自主路由

### 6.1 候选集合、冻结接口与资源条件

正常候选为 `sonic_g1, twist2_g1, opentrack_g1, mimiclite_g1, hact_g1, holomotion_g1, protomotions_gtp_g1, humanoid_gpt_g1`。profile 必须 enabled、supported、满足正常 29 reference / 29 controlled joint 合约与类别约束，并通过资源预检查。`from_w1_g1` 为 candidate；GMT 为历史 23 维 profile，虽 priority=100 也不属于正常自动或显式选择集合。

策略输出维数不同于控制关节数：H-ACT 输出 21 维，经原生 actuator 映射控制 29 关节，不能据此排除；反过来 23 维轨迹填零不能证明物理兼容。控制器保留原生输入、历史和频率，CHOREO 不训练一个统一观察空间策略。[profile 验证](../../execution_runtime/tracker/adapter.py#L14)、[配置](../../configs/harness.yaml#L9)。

显式 `--tracker` 固定整任务使用指定可用 Tracker，自动选择模式被关闭，不隐式尝试其他控制器。默认 `twist2_g1` 是排序/初始化偏好，不是在 auto 模式下硬编码 TWIST2。

类别优先采用 segment metadata 的 semantic_category；否则对 action_id 小写做下表**按顺序的子串判断**，第一命中即返回。八个正常 profile 当前均声明支持 locomotion/expressive/dynamic/contact/recovery；unknown 须经专门放宽条件。此分类不是直接照搬 LLM 的 action_category，也不是训练出的动作分类器。

|优先顺序|触发条件|类别|
|---|---|---|
|1|dance、wave、clap、sway、gesture、arm、sit、ready、pose、posture|expressive|
|2|kick、jump、fall、fight、punch、crouch、squat、throw、catch、cartwheel|dynamic|
|3|walk、run、jog、turn、side_step、treadmill|locomotion|
|4|role.skill_type=recovery|recovery|
|5|role.skill_type=upper_body_gesture|expressive|
|6|role.skill_type 为 locomotion 或 stabilization|locomotion|
|7|以上均不成立|unknown|

例如名字含 ready 的动态姿态先命中 expressive；不能用语义直觉重排分支。[分类调用](../../execution_runtime/orchestrator.py#L2055)。

### 6.2 证据身份与 eligibility

原始规范参考指纹为：

\[
\phi(\mathcal M)=\operatorname{SHA256}(\operatorname{bytes}_{32}(p)\Vert
\operatorname{bytes}_{32}(r)\Vert\operatorname{bytes}_{32}(\theta)\Vert\operatorname{str}(\operatorname{float}(f))).
\tag{F24}
\]

它不包含 qvel、接触或其他 metadata。准入查询要求 asset_id 和 reference_fingerprint 相同，评分器再检查主 checkpoint SHA；运行资源预检查覆盖 profile 依赖、主/副 checkpoint、环境与版本。29 维表示变化会改变指纹，历史证据不能自动移植。[fingerprint](../../execution_runtime/tracker/registry.py#L967)、[查询](../../execution_runtime/tracker/registry.py#L165)。

当前 autonomous + require_asset_evidence 的条件为：

\[
eligible(a,k)=profileOK(k)\land resourceOK(k)\land categoryOK(a,k)
\land recordSource=asset\land status=passed\land n_{a,k}>0\land identityOK.
\tag{F25}
\]

单动作 overlay 覆盖基础矩阵同名记录；unknown 类别在有 overlay 或辅助参考等特定条件下允许扩大 profile 候选，但**仍不豁免 asset evidence**。`min_validation_trials=3` 是不确定性惩罚参数，不是必须≥3 次的硬准入门槛。[score](../../execution_runtime/tracker/registry.py#L536)、[overlay](../../execution_runtime/tracker/registry.py#L1086)。

`freeze_validation_db=true` 冻结基础矩阵快照；overlay 以 readonly 打开，但没有同样冻结快照，可能按 mtime 重读。readonly 不等于跨整个执行过程不可变；论文不能无条件声称所有证据全程固定。

当前 Runtime 自身的 quality_admitted 定义为：

\[
admit_{run}=completed\land\neg fell\land\neg earlyTerminated.
\tag{F26}
\]

2026-11-04按用户要求移除脚滑与关节越界比例的硬准入门槛，保留原始指标及utility惩罚；MAJE仍在utility中惩罚。`quality_admitted`保留字段名，按上述执行完成条件计算，不再表示脚滑/限位阈值通过。新实验沿用各自的执行成功判据，历史冻结结果不追溯改写。矩阵更新优先读取report.quality_admitted，其次admitted、completed；当前one_shot+冻结模式不进行这种写入。[运行准入](../../execution_runtime/tracker/registry.py#L149)。

基础矩阵的 status 记录最新一条准入结果，runs/completed/admitted/falls 累计；tracking/slip 数组只保留最近20个值，更新时均值基于此前保留值加当前值（因此最多21个），joint-limit ratio取最新report值。不能把所有质量字段都解释成全历史独立同分布样本均值。overlay按当前字段进入评分；本次未逐条核验其生产者，不能将其所有统计口径自动等同。[矩阵更新](../../execution_runtime/tracker/registry.py#L345)。

### 6.3 保守成功率、收缩与不确定性

每个资产–Tracker 记录包含 runs \(n\)、admitted_runs \(n_{adm}\)、completion_rate、fall_rate、tracking_error_mean、foot_slip_mean_mps、joint_limit_violation_frame_ratio。\(n_{adm}\) 是准入成功次数，不是把“播放完成”天然视为成功；缺 admitted_runs 时，非 failed 记录回退到 completed_runs，failed 回退 0。

以 \(z=1.645\) 计算 Wilson 下界；\(n=0\) 返回 0：

\[
L(n_{adm},n)=\max\!\left(0,\frac{\hat p+z^2/(2n)-z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}}{1+z^2/n}\right),\quad
\hat p=\operatorname{clip}(n_{adm},0,n)/n.
\tag{F27}
\]

先验先取同类别、否则全局；基础矩阵先验聚合按记录 runs 加权，并对当前活动资产集合与 checkpoint 过滤。无先验时 completion=0.5、fall=0.25、三个质量量分别为 0.20 rad、0.20 m/s、0.001。常规资产权重：

\[
\alpha=\frac{n}{n+5},\qquad \bar m=\alpha m+(1-\alpha)m_{prior}.
\tag{F28}
\]

`single_action_evidence_accepted=True` 时直接 \(\alpha=1\)；非资产先验 fallback 也令 \(\alpha=1\)，但默认 auto 会在 F25 将其排除。质量数值缺失/非有限时直接用先验；completion/fall 缺失按记录值 0 再混合，不能把所有字段缺失处理写成相同逻辑。

设 \(m_{miss}\) 为三个质量字段中值为 None 的个数/3，基础不确定性 \(u_0\) 对 asset/category/global/default 分别为 0/0.65/0.80/1：

\[
u=\min\left(1,\max\left[u_0,1-\alpha,\tfrac12\max(0,(3-n)/3),\tfrac12m_{miss}\right]\right).
\tag{F29}
\]

缺失数目的检测是 `is None`，而数值收缩还检查 finite；NaN 与 None 不完全等价。[实现](../../execution_runtime/tracker/registry.py#L612)。

### 6.4 统一 utility，而非每个 Tracker 一套公式

\[
\begin{aligned}
U(a,k)=&L+0.25\bar c-0.50\bar f
-0.10\min(1,\bar e/0.20)
-0.10\min(1,\bar s/0.20)\\
&-0.10\min(1,\bar j/0.001)-0.25u
-0.35\mathbb1[recordSource\ne asset],\\
\widetilde U(a,k)=&U(a,k)+0.01\mathbb1[k=recommended\_tracker(a)].
\end{aligned}\tag{F30}
\]

\(\bar c,\bar f\) 为 completion/fall；\(\bar e\) 为关节跟踪误差，\(\bar s\) 为脚滑速度，\(\bar j\) 为关节限位违规帧比例。比例缩放只做上截断，代码没有再下截断为 0。指标应为非负有效数据；分数不是概率。推荐加分在计划层发生；旧 `primary_tracker` 元信息不等于此字段。

所有候选使用同一公式，不同的是证据与适用条件。基础同分排序为 default 优先、profile priority 降序、ID；加推荐项后的排序以及最终 DP tie-break 不完全沿用 profile priority，不能把 priority 当作 utility 权重。[utility](../../execution_runtime/tracker/registry.py#L650)。

**评分量的单位需要特别统一。** 公共 worker 的 MAJE 使用关节索引 `[0:19,22:26]`，即 23 个非腕公共关节，而执行仍为 29 关节：

\[
e=\frac1{N_{exec}|\mathcal J|}\sum_{t=1}^{N_{exec}}\sum_{j\in\mathcal J}|\theta^{actual}_{t,j}-\theta^{ref}_{t,j}|,\quad |\mathcal J|=23;
\quad s_{slip}=\operatorname{mean}_{(t,b)\in\mathcal C}\frac{\|P^{foot}_{t+1,b,xy}-P^{foot}_{t,b,xy}\|_2}{\Delta t},
\quad j_{limit}=\#\{\text{违规帧}\}/N_{exec}.
\tag{F31}
\]

\(N_{exec}\) 为执行采样帧数，\(\mathcal J\) 为非腕公共关节集合，违规帧指任一受控关节超出XML限位超过 \(10^{-5}\) rad。\(\mathcal C\) 取脚在相邻两帧均接触，接触由世界脚高≤该脚全段最低值+0.03 m 推断；缺可用脚记录时 worker 的 slip 为 0。它不同于资产接触 F06，亦不同于 compiler 的脚速。本文统一采用上述消费端定义；未逐来源核验的历史记录不据此获得新的语义一致性结论，也不在本次重算。[worker](../../execution_runtime/tracker/worker.py#L240)。

### 6.5 序列边界代理与切换代价

预规划仅用相邻**完整主动作资产**的末/首帧，不是实际选中的转场边界。定义：

\[
\begin{aligned}
J&=\operatorname{MAE}(\Delta\theta)/\pi,\quad O=d_{SO(3)}(r_{end},r_{start})/\pi,\\
V&=0.4\min(1,\|\Delta v^h\|_2/2)+0.2\min(1,\|\Delta\omega^h\|_2/4)
+0.4\min(1,\operatorname{MAE}(\Delta\dot\theta)/4),\\
D_x&=0.5J+0.2O+0.3V.
\end{aligned}\tag{F32}
\]

速度用端点差分，根速度/角速度分别转换到各自 heading frame。接触代理 \(D_c\) 是所有名称含 `contact` 的 feature 端点布尔差的均值，当前也可能包含 contact confidence 字段，不能简化成仅左右接触旗标。高动态指类别 dynamic 或任一端根速>1 m/s、角速>4 rad/s；预规划 `has_bridge=False`、`pair_failure_rate=None`。[boundary](../../execution_runtime/orchestrator.py#L2200)。

同 Tracker 切换代价为 0；不同 Tracker 为：

\[
H(k,l)=0.05+0.05+0.20D_x(0.5\text{ if bridge else }1)+0.10D_c
+0.10p_{pair}+0.15\mathbb1[highDynamic]+0.05\max(u,\mathbb1[p_{pair}\text{ unknown}]).
\tag{F33}
\]

第二个 0.05 来自 `min_switch_gain`，实现为固定附加代价，不是单独的 utility 差硬门槛。pair failure 缺失时数值项取 0，同时不确定性罚项取至少 1。\(u\) 在此为**目标候选**的不确定性；状态、接触与 pair failure 数值还先截到非负。[handoff cost](../../execution_runtime/tracker/registry.py#L1141)。

### 6.6 动态规划与当前退化形式

候选路径 \(\mathbf k=(k_1,\ldots,k_m)\) 的目标是：

\[
\max_{\mathbf k}\sum_{i=1}^{m}\widetilde U(a_i,k_i)-\sum_{i=2}^{m}H_i(k_{i-1},k_i),\quad
k_i\in K_i,\quad\sum_{i=2}^{m}\mathbb1[k_i\ne k_{i-1}]\le3,
\tag{F34}
\]

并满足最小驻留步数和已验证有向边。DP 状态为 \((i,k,n_{sw},d_{dwell})\)：位置、当前 Tracker、已切换次数、驻留步数。递推：

\[
D_i(k,n_{sw},d_{dwell})=\widetilde U(a_i,k)+\max_{l,n'_{sw},d'_{dwell}:\ valid(l\to k)}
\{D_{i-1}(l,n'_{sw},d'_{dwell})-H_i(l,k)\}.
\tag{F35}
\]

保持 Tracker 时 \(n_{sw}\) 不变、\(d_{dwell}\) 增长；切换时 \(n_{sw}+1,d_{dwell}=1\)，前驻留需≥1（当前默认）。同分容差 \(10^{-12}\)，状态内优先字典序路径；终态按实际累计分、切换数、路径字典序排序。无可行路径显式失败。[DP](../../execution_runtime/tracker/registry.py#L1218)。

有向切换准入绑定源/目标 asset_id、指纹、两边主/副 checkpoint、profile 文件 SHA，以及带 SHA 的报告中 `quality_admitted`、`switch_completed`。当前集合为空，因此正式默认自动选择等价于：

\[
k^*=\arg\max_{k\in\bigcap_iK_i}\sum_i\widetilde U(a_i,k),\qquad
\mathbf k=(k^*,\ldots,k^*).
\tag{F36}
\]

没有全序列公共候选就失败，不能自主补出跨 Tracker 路由。最大切换 3 是框架上限，不代表当前允许发生 3 次切换。[有向边](../../execution_runtime/tracker/registry.py#L1167)、[空配置](../../configs/harness.yaml#L26)。

### 6.7 已实现的受约束交接机制

若将来存在获准边，交接还检查有限状态、根高度≥0.35 m、max(|roll|,|pitch|)≤0.60 rad、根角速度≤2.50 rad/s；有 joint margin 诊断时须≥0.03 rad；高动态且无桥接拒绝。对两控制器可比较的 29 维关节目标计算：

\[
\Delta a=\|a^{target}_{0}-a^{source}_{last}\|_\infty\le0.60\ {
m rad}.
\tag{F37}
\]

默认预热 3 步；未过门控可以额外预热 15 步后复查，预热不是推进机器人真实物理时间。max_ramp_steps=0 禁用自动扩展 ramp 的救援；在低动态/桥接/恢复等稳定条件下，缺可比 action 的分支可能放行，故不能写“所有交接均严格验证 F37”。[gate](../../execution_runtime/tracker/registry.py#L1508)。

有实际可用 native action 交接实现时，默认前三个控制步采用：

\[
z_j=\operatorname{clip}((j+1)/R_{ramp},0,1),\quad\beta_j=z_j^2(3-2z_j),\quad
a_j^{blend}=(1-\beta_j)a^{source}_{last}+\beta_j a_j^{target},\qquad R_{ramp}=3.
\tag{F38}
\]

这是目标位置混合，不是策略权重混合；source 端点保持固定。具体 adapter 的 prewarm/动作语义仍需满足接口。[worker blending](../../execution_runtime/tracker/worker.py#L73)。

## 7. 长序列执行机制

### 7.1 实际执行顺序

1. 读取 task/registry/harness；对可解析的请求主动作确定资产、原始指纹和 Tracker 路径，再初始化活动 Tracker。
2. 当前配置启用初始 stand-ready：blend_frames=30、hold_frames=15，但 `reset_to_stand_ready=true` 使其构造站姿自插值/保持，不能称为从任意初始状态连续转入站姿；reset 只属于初始化语义。
3. 对每个 ready/generated 动作解析实际资产。未就绪、剪枝项保留失败/语义影响信息，不当作成功动作。
4. 选择入口；需要转场时刷新实际状态，运行 §5，自适应结果可能再次改变目标入口。
5. 逐个执行转场片段、桥体和主动作，每段结束以 Tracker 实测状态更新 Runtime；不以参考末帧替代实际状态。
6. 监测失败或触发事件；允许且安全时插入恢复片段。恢复成功后重新匹配剩余动作；否则停止。`one_shot` 不把失败控制器换成另一个重试。

这是分层闭环执行，但不是每个控制周期调用 LLM，也不是联合求解语言、资产、转场和控制策略的优化问题。`run_task` 中资产预规划读取失败会跳过该条预规划，实际执行仍需面对该资源错误。[主循环](../../execution_runtime/orchestrator.py#L239)、[预规划](../../execution_runtime/orchestrator.py#L2376)。

### 7.2 时间参数、循环和插值

令源 fps 为 \(f_s\)，输出 fps 为 \(f_o\)，speed \(v_{play}>0\)（非正回退 1），start_offset 单位秒。起点及相位为：

\[
t_0=\operatorname{clip}(t_{match}+\operatorname{round}(offset\,f_s),0,N-1),\quad
\kappa=(f_s/f_o)v_{play},\quad u_j=j\kappa.
\tag{F39}
\]

输出帧数优先显式请求帧数，其次 round(duration×f_o)，否则按可用区间与 \(\kappa\) 推导。显式 duration 超过剩余参考时，loopable 且至少两帧才循环，否则截到能采样的最后帧；非循环最多 \(\lfloor(W-1)/\kappa\rfloor+1\) 帧。loopable 优先任务字段，未提供时只对 role.skill_type=locomotion 默认开启。[timing](../../execution_runtime/motion_timing.py#L154)、[调用](../../execution_runtime/orchestrator.py#L1639)。

循环周期为 \(W-1\)，整数圈数 \(n_j=\lfloor u_j/(W-1)\rfloor\)，余相位 \(\bar u_j=u_j\bmod(W-1)\)：

\[
p_{j,xy}=\operatorname{lerp}(p_{\lfloor\bar u_j\rfloor,xy},p_{\lceil\bar u_j\rceil,xy},\{\bar u_j\})
+n_j(p_{W-1,xy}-p_{0,xy}).
\tag{F40}
\]

其他位置/关节线性插值、旋转 SLERP。循环尾部最多 \(k=\min(8,\lfloor W/4\rfloor)\) 帧按 \((j+1)/(k+1)\) 向首帧淡入，最后权重小于 1，因此不保证严格周期连续。[采样](../../execution_runtime/motion_timing.py#L43)。

CLI 编译器对 duration 使用 ceil、源区间不足标 duration_unresolved，而 Runtime 使用上述 round/可循环规则；两者不是完全相同的时长求解器。编译 temporal tolerance 默认 0.3 s，exact 词触发 0.1 s，approx 词触发 0.6 s，transition budget 0.8 s；当前仅保留合约/诊断，不应把未调用的旧预算桥接搜索写成正式核心。[compiler timing](../../execution_runtime/plan_compiler.py#L141)。

### 7.3 监测与恢复

monitor 中阈值超限使用严格 `>`，低 success margin 使用 `<`。MAJE>0.20 rad、入口关节 MAE>0.30 rad、根高差>0.08 m、接触差>0.25、脚滑>0.20 m/s、根 seam 速度差>0.10 m/s 均可产生对应事件。接触差的在线定义为两脚不一致比例：

\[
e_{contact}^{entry}=\tfrac12\big(\mathbb1[c_L^{live}\ne c_L^{target}]+\mathbb1[c_R^{live}\ne c_R^{target}]\big),\qquad
e_{seam}=\|v_{root,last}^{transition}-v_{root,first}^{next}\|_2.
\tag{F41}
\]

入口接触诊断不按 confidence 加权；脚滑取 live 或 target 接触脚的水平速度最大值，缺诊断时退为根平面速度。seam 比较的是根平移有限差分，不是关节速度或策略动作跳变。tilt>1 rad 和 margin<0.30 m 为警告，当前不在默认恢复触发名单。[monitor](../../execution_runtime/monitor.py#L21)、[entry](../../execution_runtime/orchestrator.py#L3169)、[seam](../../execution_runtime/reference_ops.py#L507)。

恢复候选须为 stabilization/recovery、safe_reentry、有目标安全状态且非 placeholder；优先顺序为 rl_stabilize_stand、kick_recover_to_stand、stable_stand_bridge。一般恢复许可：

\[
allowRecovery=trigger\land roleOK\land \max(|roll|,|pitch|)\le0.6
\land p_z\ge0.35\land\|v\|_2\le1.5\land n_{segment}<1\land n_{sequence}<2.
\tag{F42}
\]

fall 且根高度<0.30 m 时尝试独立 get-up 类候选；默认没有配置该类候选，则 safe_stop。若有 get-up，则放宽高度/倾角但仍检查根速度。恢复成功把 previous_skill 清空并强制下一步 rematch；不会重做已失败的语义动作，所谓 runtime replan 不是再次让 LLM 规划。[recovery](../../execution_runtime/recovery.py#L36)。

配置注释说 executable=false，但有效值是 true；本文以有效值为准。外部 worker 的 fall 定义为任一帧根高<0.20 m 或 tilt>120°，与历史 GMT 的连续 5 帧检测不完全相同；不能把 harness 的 consecutive_frames=5 声称为八个 Tracker 的统一物理条件。[worker](../../execution_runtime/tracker/worker.py#L271)。

### 7.4 核心算法与工程机制的界线

|核心/直接影响方法|必要工程，通常不单列贡献|
|---|---|
|F15–F23 的边界搜索、桥接、参考构造|schema、文件缓存、worker RPC、输出记录、资源哈希|
|F25–F36 的证据准入与路径评分|模型环境隔离、资源存在性预检查|
|实际状态反馈驱动下一边界|初始化 reset、异常捕获、恢复次数预算|
|资产身份与运动表示之间的明确映射|CLI 参数、YAML bundle、日志和命令输出|

恢复与 monitor 应在 Runtime 一段中交代其限制，不把“有异常处理”包装成运动规划创新。

## 8. 统一数学符号表

|符号|含义、维度、单位/范围|
|---|---|
|\(i,m\)|任务动作索引、请求动作总数，正整数|
|\(a,A(a)\)|具体资产 ID、语义动作 ID，字符串；不是连续变量|
|\(N,f,d,B\)|源帧数、Hz、关节数、身体点数；正常 Runtime d=29|
|\(p,r,R,\theta\)|世界根位置 R³/m、xyzw 单位四元数 S³、SO(3) 旋转、Rᵈ/rad|
|\(v,\omega,\dot\theta\)|世界根速度 R³/m·s⁻¹、世界角速度 R³/rad·s⁻¹、关节速度 Rᵈ/rad·s⁻¹|
|\(x,b_{a,t}\)|实际机器人状态、资产边界状态；包括上述运动量及接触|
|\(\psi,v^h,\rho\)|yaw/rad、heading 局部速度、相对窗口起点 XY 位移/m|
|\(c,\gamma\)|每脚接触 {0,1}、置信度 [0,1]；未知接触不得自行赋真值|
|\(E_a,X_a\)|entry/exit 帧窗口，整数半开区间；不等同默认播放区间|
|\(\ell,T_i,T_\ell\)|候选语义action_id、F10的query/候选token集；T带下标时不是时间|
|\(\operatorname{MAE}(u,v)\)|向量逐分量绝对差的均值，不是 L2 范数|
|\(d_{SO(3)},\operatorname{Log},\operatorname{Exp}\)|完整旋转距离/rad、SO(3) 对数/指数；F15 姿态项另为 up-vector 夹角|
|\(C_{asset},C_{entry},C_{compile},C_{boundary},C_{bridge}\)|不同模块的非负启发式代价；不得合并为一个“匹配分数”|
|\(\mathbf e,\mathbf w,\boldsymbol\tau\)|八项边界误差、权重、逐项阈值；单位依 F16|
|\(F,T,\xi,t,\lambda\)|插值帧数、端点时间跨度/s、归一化时间 [0,1]、时间/s、Hermite tension|
|\(y,c_k,P,V,A,r_c^0,r_c^1\)|位置/关节插值向量R³或Rᵈ、五次系数及终端残差、两个旋转控制点；c_k单位为y的单位/sᵏ|
|\(\phi,K_i,k,l\)|参考内容指纹、步骤候选 Tracker 集、Tracker 标识|
|\(n,n_{adm},L,\alpha,u\)|证据次数、准入次数（0至n）、Wilson下界[0,1]、收缩权重[0,1]、不确定性[0,1]|
|\(\bar c,\bar f,\bar e,\bar s,\bar j\)|收缩后的完成率、跌倒率、关节误差/rad、脚滑/m·s⁻¹、违规帧比例|
|\(N_{exec},\mathcal J,\mathcal C,s_{slip},j_{limit}\)|执行帧数、非腕公共关节集合、相邻帧接触脚样本集、滑动速度/m·s⁻¹、违规帧比例[0,1]|
|\(U,\widetilde U,H,D_x,D_c\)|utility、含推荐项 utility、交接代价、状态与接触代理；启发式标量，不是概率|
|\(D_i(k,n_{sw},d_{dwell})\)|DP最优累计分；n_sw为切换次数0至3，d_dwell为正整数驻留段数|
|\(\Delta a,\beta,R_{ramp}\)|动作目标最大差/rad、ramp权重[0,1]、ramp控制步数；R不带下标时为旋转矩阵|
|\(f_s,f_o,\kappa,W\)|源/输出 Hz、每输出帧源相位增量、可用源帧数|
|\(\mathbb1,\operatorname{clip},\operatorname{wrap}\)|指示函数、区间截断、角度包装到 [−π,π)|

全文区分相位 \(\xi\)、准入次数 \(n_{adm}\)、切换次数 \(n_{sw}\) 和驻留长度 \(d_{dwell}\)。带语义下标的不同“score”“velocity”“contact”保留各自定义，不能在论文中合并为同一量。

## 9. 主线参数及直接相关工程常量

本节共191项，按**配置键/固定权重向量**统计参数条目；一个有明确顺序的向量计一项，不把向量每个元素重复计数。来源标记：H=`configs/harness.yaml`，R=`execution_runtime/tracker/registry.py`，M=`execution_runtime/matcher.py`，T=`execution_runtime/transition/planner.py`，V=`configs/source_adapter_validation.yaml`。表中“当前”指默认主线；明确的 CLI、构造器、任务和资产覆盖可改变它，不能从默认值推断所有历史命令。

### 9.1 表示、特征与离线准入

|编号|参数/固定规则|当前值、单位|生效范围与覆盖|依据|
|---|---|---|---|---|
|P001|Skill schema / asset schema|1 / skill_asset_v2|数据版本，非算法训练版本|[G:13](../../source_adapter/skill.py#L13)|
|P002|TARGET_SKILL_FPS|30 Hz|save/load 统一；源 fps 可不同|[G:20](../../source_adapter/skill.py#L20)|
|P003|fps 相等容差|1e-6 Hz|超过才重采样|[G:363](../../source_adapter/skill.py#L363)|
|P004|asset ID 摘要长度|12 hex 字符|SHA256 截断，sm_ 前缀|[G:350](../../source_adapter/skill.py#L350)|
|P005|正常关节维数|reference=29，controlled=29|不要求 policy output=29|[H:14](../../configs/harness.yaml#L14)|
|P006|派生速度平滑核|19帧等权、两端各补9个零|根线/根角/关节速度均平滑；不是仅根角|[sampler](../../execution_runtime/tracker/gmt_runner.py#L286)|
|P007|足点索引|(6,14)|FeatureExtractionConfig；与身体点语义须一致|[F:10](../../source_adapter/feature_extraction.py#L10)|
|P008|foot_height_margin|0.05 m|局部脚高相对片段最低点|[F:10](../../source_adapter/feature_extraction.py#L10)|
|P009|foot_vertical_velocity_threshold|0.30 m/s|逐脚竖直速度绝对值|[F:10](../../source_adapter/feature_extraction.py#L10)|
|P010|contact confidence 混合|(0.5,0.5)|高度、竖直速度，截至[0,1]|[F:65](../../source_adapter/feature_extraction.py#L65)|
|P011|stable_root_velocity_threshold|0.25 m/s|根线速度 L2|[F:10](../../source_adapter/feature_extraction.py#L10)|
|P012|stable_dof_velocity_threshold|0.90 rad/s|全部关节速度 L2，非均值|[F:10](../../source_adapter/feature_extraction.py#L10)|
|P013|min_stable_window_frames|5 帧|连续首/尾稳定窗|[F:10](../../source_adapter/feature_extraction.py#L10)|
|P014|fallback_window_frames|10 帧|实际 min(10,N)，低置信|[F:10](../../source_adapter/feature_extraction.py#L10)|
|P015|joint-limit tolerance|1e-5 rad|XML 限位检查容差|[C:169](../../source_adapter/validation_gate/checks.py#L169)|
|P016|contact switching warning|大于 max(20,N//2)|警告，非硬拒绝|[C:192](../../source_adapter/validation_gate/checks.py#L192)|
|P017|普通/低姿态最低根高|(0.20,-0.05) m|由关键词分流|[C:207](../../source_adapter/validation_gate/checks.py#L207)|
|P018|恢复终端高度|0.55 m|末尾 min(5,N) 帧均值|[C:207](../../source_adapter/validation_gate/checks.py#L207)|
|P019|恢复高度均值窗口|5 帧|与完整片段高度条件分开|[C:207](../../source_adapter/validation_gate/checks.py#L207)|
|P020|离散动作最短长度|max(12,round(0.4f)) 帧|非所有动作统一12帧|[C:252](../../source_adapter/validation_gate/checks.py#L252)|
|P021|min_directional_speed|0.03 m/s|P90/P10，按运动方向|[V:6](../../configs/source_adapter_validation.yaml#L6)|
|P022|min_directional_displacement|0.08 m|世界X位移，速度项另用heading X|[V:7](../../configs/source_adapter_validation.yaml#L7)|
|P023|min_turn_angle|10 deg|与内部 rad 转换区分|[V:8](../../configs/source_adapter_validation.yaml#L8)|
|P024|min_vertical_excursion|0.05 m|高度 range|[V:9](../../configs/source_adapter_validation.yaml#L9)|
|P025|min_limb_excursion|0.15 rad|指定肢体最大关节 range|[V:10](../../configs/source_adapter_validation.yaml#L10)|
|P026|stand_max_planar_speed|0.30 m/s|均值|[V:11](../../configs/source_adapter_validation.yaml#L11)|
|P027|stand_max_turn_angle|20 deg|总 yaw 变化绝对值|[V:12](../../configs/source_adapter_validation.yaml#L12)|
|P028|jump no-contact 长度|至少2帧|与高度条件为 OR|[C:297](../../source_adapter/validation_gate/checks.py#L297)|
|P029|quaternion_norm_tolerance|0.002|无量纲|[V:18](../../configs/source_adapter_validation.yaml#L18)|
|P030|max_root_step|0.20 m|相邻帧位移 L2|[V:19](../../configs/source_adapter_validation.yaml#L19)|
|P031|max_joint_step|0.45 rad|相邻帧最大关节绝对差|[V:20](../../configs/source_adapter_validation.yaml#L20)|
|P032|max_root_speed|4.0 m/s|参考差分峰值|[V:21](../../configs/source_adapter_validation.yaml#L21)|
|P033|max_root_angular_speed|8.0 rad/s|参考旋转向量峰值|[V:22](../../configs/source_adapter_validation.yaml#L22)|
|P034|max_joint_speed|12.0 rad/s|参考关节差分峰值|[V:23](../../configs/source_adapter_validation.yaml#L23)|
|P035|max_joint_acceleration|300 rad/s²|参考二阶差分峰值|[V:24](../../configs/source_adapter_validation.yaml#L24)|
|P036|refinement joint_limit_margin|0.015 rad|转换 conditioning，非实时控制 margin|[V:31](../../configs/source_adapter_validation.yaml#L31)|
|P037|acceleration_smoothing_trigger|180 rad/s²|超过才平滑|[V:32](../../configs/source_adapter_validation.yaml#L32)|
|P038|max_smoothing_passes|2|转换阶段|[V:33](../../configs/source_adapter_validation.yaml#L33)|
|P039|smoothing kernel|(0.25,0.50,0.25)|内部关节帧，随后再截限位|[A:40](../../source_adapter/physical_refinement.py#L40)|
|P040|refinement speed limits|(8 rad/s,3 m/s,5 rad/s)|依次关节、根线、根角|[V:34](../../configs/source_adapter_validation.yaml#L34)|
|P041|max_time_scale|2.0|时间拉伸上界|[V:37](../../configs/source_adapter_validation.yaml#L37)|
|P042|time-scale 生效阈值|大于1.001|否则不重采样|[A:40](../../source_adapter/physical_refinement.py#L40)|

### 9.2 规划、资产选择和入口匹配

|编号|参数/固定规则|当前值、单位|生效范围与覆盖|依据|
|---|---|---|---|---|
|P043|LLM model|deepseek-v4-flash|构造参数>环境>本地model字段>默认|[L:175](../../task_plan/planner.py#L175)|
|P044|LLM temperature|0|外部调用，不保证服务完全确定性|[L:333](../../task_plan/planner.py#L333)|
|P045|max_tokens / cap|(1024,8192)|每次可重试失败翻倍，至cap|[L:175](../../task_plan/planner.py#L175)|
|P046|max_attempts|4|LLM请求尝试上限|[L:175](../../task_plan/planner.py#L175)|
|P047|timeout|60 s|每请求超时|[L:175](../../task_plan/planner.py#L175)|
|P048|cache_size|128|规划响应缓存，不是动作候选Top-K|[L:175](../../task_plan/planner.py#L175)|
|P049|dry_run|false|当前 RealLLMPlanner 并无离线规则规划替代|[L:175](../../task_plan/planner.py#L175)|
|P050|retriever exact / alias score|(1.0,0.9)|优先精确ID再alias|[J:84](../../task_plan/skill_retriever.py#L84)|
|P051|Jaccard 接受阈值|严格大于0|无额外置信阈值|[J:84](../../task_plan/skill_retriever.py#L84)|
|P052|token alphabet|a-z、0-9|ASCII小写token，分隔下划线/连字符|[J:84](../../task_plan/skill_retriever.py#L84)|
|P053|decomposition max_passes|2|CLI缺失动作修复|[D:50](../../task_plan/decomposition_repair.py#L50)|
|P054|decomposition max_substeps|5|单次分解上限|[D:50](../../task_plan/decomposition_repair.py#L50)|
|P055|asset_selection.strategy|priority|有default_asset_id时转fixed；显式固定优先|[H:171](../../configs/harness.yaml#L171)|
|P056|asset state weights|(1,0.3,0.2,0.8)|关节、完整旋转、根速、根高；首帧|[S:255](../../execution_runtime/skill_resolver.py#L255)|
|P057|asset quality weights|(2,1)|tracking_error_mean、foot_slip_score|[S:147](../../execution_runtime/skill_resolver.py#L147)|
|P058|asset missing quality value|0|不等于已确认零误差|[S:147](../../execution_runtime/skill_resolver.py#L147)|
|P059|full asset weights|(0.2,0.5,0.3)|priority/state/quality归一化后；默认未启用full|[S:292](../../execution_runtime/skill_resolver.py#L292)|
|P060|matching.mode|pose_search|skill matching_mode 可覆盖，hint/显式范围可绕过|[H:157](../../configs/harness.yaml#L157)|
|P061|matching.search_window|60|闭区间最多61候选；asset offset覆盖|[H:161](../../configs/harness.yaml#L161)、[M:93](../../execution_runtime/matcher.py#L93)|
|P062|matching.near_optimal_score_margin|0.0|asset contract可覆盖；非负finite|[H:164](../../configs/harness.yaml#L164)|
|P063|matching.score_weights|(1,0.3,0.2,0,0.8)|dof_pos,root_quat,velocity,dof_velocity,height|[H:165](../../configs/harness.yaml#L165)、[M:237](../../execution_runtime/matcher.py#L237)|
|P064|live_state_before_transition|true|边界前刷新状态|[H:159](../../configs/harness.yaml#L159)|
|P065|contact_align|true|精确固定相位跳过；不保证最终planner保持相位|[H:160](../../configs/harness.yaml#L160)|
|P066|compiler source/target windows|(60,60)参考帧|按ceil(frame*source_fps/reference_fps)换算|[P:362](../../execution_runtime/plan_compiler.py#L362)|
|P067|compiler score weights|(1,0.35,0.8,0.5,1.25,0.5)|F14，非F16|[P:296](../../execution_runtime/plan_compiler.py#L296)|
|P068|compiler preflight thresholds|(0.18m,0.55rad,0.20m/s,0.25rad)|高度、tilt、slip、yaw，接触需一致；当前主要诊断|[P:712](../../execution_runtime/plan_compiler.py#L712)|
|P069|最少可执行参考|2 帧|末端候选不足2帧剪除；loader单帧可读不等于runner可执行|[P:487](../../execution_runtime/plan_compiler.py#L487)|
|P070|compiler temporal tolerances|(0.3,0.1,0.6) s|默认/exact/approx，显式temporal_contract覆盖|[P:141](../../execution_runtime/plan_compiler.py#L141)|
|P071|compiler transition_budget|0.8 s|当前无预算桥接优化调用|[P:163](../../execution_runtime/plan_compiler.py#L163)|
|P072|compiler temporal epsilon|1e-6 s|诊断分类，非新实验阈值|[P:44](../../execution_runtime/plan_compiler.py#L44)|

### 9.3 边界匹配、桥接与插值

|编号|参数/固定规则|当前值、单位|生效范围与覆盖|依据|
|---|---|---|---|---|
|P073|transition_planner.enabled|true|关闭时不等价自动采用其他新算法|[H:134](../../configs/harness.yaml#L134)|
|P074|transition_planner.profile|adaptive_v1|正式默认；历史profile不纳入|[H:136](../../configs/harness.yaml#L136)|
|P075|motion_continuity_score_enabled|true|当前使用加权最小值；未展开其他模式|[planner](../../execution_runtime/transition/planner.py#L35)|
|P076|bridge_validation_enabled|true|当前对候选执行注册表准入过滤|[planner](../../execution_runtime/transition/planner.py#L41)|
|P077|bridge_search_enabled|true|当前执行贪心桥接|[planner](../../execution_runtime/transition/planner.py#L45)|
|P078|runtime_adaptation_enabled|true|当前使用live state进入adaptive分支|[planner](../../execution_runtime/transition/planner.py#L46)|
|P079|force_first_entry_frame|false|不将所有动作硬固定首帧|[planner](../../execution_runtime/transition/planner.py#L44)|
|P080|pair_contracts|[]|当前无planner级动作对路由覆盖；不同于asset runtime_contract|[planner](../../execution_runtime/transition/planner.py#L61)|
|P081|rejected_transition_candidates|[]|当前无额外拒绝列表；pool自带rejection_reason仍过滤|[planner](../../execution_runtime/transition/planner.py#L47)|
|P082|边界窗口 fallback|60 帧|metadata窗口存在时优先|[T:217](../../execution_runtime/transition/planner.py#L217)|
|P083|boundary weights|(1,0.35,0.25,0.8,0.5,0.35,0.25,1.25)|F15项顺序；配置weights逐键覆盖|[T:120](../../execution_runtime/transition/planner.py#L120)|
|P084|compatibility thresholds|(0.18,0.25,0.50,0.18,0.25,0.40,0.50,0)|F16单位及顺序；H覆盖代码默认|[H:147](../../configs/harness.yaml#L147)、[T:103](../../execution_runtime/transition/planner.py#L103)|
|P085|interpolation_frames|24 帧|30Hz参考；等效跨度23/30s|[H:137](../../configs/harness.yaml#L137)|
|P086|max_inserted_transitions|5|实现还硬截到[0,5]|[H:138](../../configs/harness.yaml#L138)、[T:492](../../execution_runtime/transition/planner.py#L492)|
|P087|duration_penalty|0.05 每秒|用完整候选N/f|[H:139](../../configs/harness.yaml#L139)|
|P088|bridge_override_max_cost|0.70|base bridge且严格小于此值→Hermite|[H:141](../../configs/harness.yaml#L141)|
|P089|reject_hermite_max_cost|0.60|base reject且严格小于此值→Hermite|[H:142](../../configs/harness.yaml#L142)|
|P090|posture_hermite_max_cost|0.70|与下一姿态条件同时满足|[H:143](../../configs/harness.yaml#L143)|
|P091|posture_joint_pose_min|0.40 rad|关节MAE大于等于，不是小于等于|[H:144](../../configs/harness.yaml#L144)|
|P092|stand_bridge_skill|stable_stand_bridge|直接加载，非动态学习|[H:145](../../configs/harness.yaml#L145)|
|P093|stand_bridge_body_frames|120 帧|配置值先max(2,value)，受资产实际长度限制|[H:146](../../configs/harness.yaml#L146)、[T:665](../../execution_runtime/transition/planner.py#L665)|
|P094|stand_bridge_frame_policy|terminal_stable_tail|代码默认；末端切片不额外求最稳定帧|[T:684](../../execution_runtime/transition/planner.py#L684)|
|P095|桥体最短顺序|entry < exit|含首尾时至少2帧|[T:530](../../execution_runtime/transition/planner.py#L530)|
|P096|hermite_tension|1.0|正式planner产出的spec值|[T:581](../../execution_runtime/transition/planner.py#L581)|
|P097|quintic 最少帧数|3|位置与关节；stand fallback端点加速度零|[B:328](../../execution_runtime/reference_ops.py#L328)|
|P098|SLERP nlerp 阈值|dot > 0.9995|短弧符号处理后|[B:20](../../execution_runtime/reference_ops.py#L20)|
|P099|四元数范数保护|1e-8|reference_ops；边界planner归一化用1e-12|[B:20](../../execution_runtime/reference_ops.py#L20)、[T:134](../../execution_runtime/transition/planner.py#L134)|
|P100|preview_bridge_body|true|还需速度/局部bands门控、Tracker消费|[H:175](../../configs/harness.yaml#L175)|
|P101|preview_horizon_steps|20|未来观察上下文；非20步物理搜索|[H:177](../../configs/harness.yaml#L177)|
|P102|preview global root-speed band|[0.2,0.5] m/s|asset exit_control可清除并重设|[H:178](../../configs/harness.yaml#L178)、[O:648](../../execution_runtime/orchestrator.py#L648)|
|P103|source-aware future end behavior|auto|生成源hold，普通legacy源wrap；仅消费此字段的adapter有效|[H:66](../../configs/harness.yaml#L66)、[O:3881](../../execution_runtime/orchestrator.py#L3881)|

### 9.4 Tracker 证据评分与序列路径

|编号|参数/固定规则|当前值、单位|生效范围与覆盖|依据|
|---|---|---|---|---|
|P104|routing enabled / autonomous|true / true|覆盖R代码默认enabled=false|[H:18](../../configs/harness.yaml#L18)|
|P105|routing mode|sequence_risk_aware|覆盖代码默认asset_greedy|[H:21](../../configs/harness.yaml#L21)、[R:30](../../execution_runtime/tracker/registry.py#L30)|
|P106|default_tracker_id|twist2_g1|auto中偏好；显式--tracker才pin|[H:12](../../configs/harness.yaml#L12)|
|P107|require_asset_evidence|true|asset记录passed且n>0|[H:22](../../configs/harness.yaml#L22)、[R:603](../../execution_runtime/tracker/registry.py#L603)|
|P108|execution_protocol|one_shot|覆盖代码默认reset_and_retry；不静默重试|[H:24](../../configs/harness.yaml#L24)|
|P109|freeze_validation_db|true|基础矩阵快照；overlay行为见C09|[H:25](../../configs/harness.yaml#L25)|
|P110|require_validated_handoff_routes|true|当前空集合，异Tracker边不可行|[H:26](../../configs/harness.yaml#L26)|
|P111|validated_handoff_routes|[]|不是待自动填充的自由边|[H:27](../../configs/harness.yaml#L27)|
|P112|运行准入slip上界|0.20 m/s|quality_admitted的硬条件，缺值按0；无MAJE硬阈值|[registry](../../execution_runtime/tracker/registry.py#L149)|
|P113|运行准入joint-limit ratio上界|0.001|quality_admitted的硬条件，缺值按0|[registry](../../execution_runtime/tracker/registry.py#L149)|
|P114|require_quality_admission|true|TrackerRouter构造值，区分完成与准入|[registry](../../execution_runtime/tracker/registry.py#L991)|
|P115|矩阵质量历史保留长度|20个数值|更新均值含当前值时最多21；当前one_shot不写入|[matrix](../../execution_runtime/tracker/registry.py#L367)|
|P116|运行关节限位诊断容差|1e-5 rad|任一关节超限即计该帧违规|[metrics](../../execution_runtime/metrics.py#L111)|
|P117|success_lcb_z|1.645|Wilson下界|[R:35](../../execution_runtime/tracker/registry.py#L35)|
|P118|prior_strength|5.0|常规n/(n+5)，单动作accepted覆盖alpha=1|[R:36](../../execution_runtime/tracker/registry.py#L36)|
|P119|min_validation_trials|3|小样本不确定性，不是硬准入次数|[R:37](../../execution_runtime/tracker/registry.py#L37)|
|P120|min_switch_gain|0.05|作为H的附加固定成本|[R:38](../../execution_runtime/tracker/registry.py#L38)|
|P121|max_switches_per_sequence|3|仍受空有向边限制|[H:28](../../configs/harness.yaml#L28)|
|P122|preferred_tracker_bonus|0.01|只有recommended命中时加入|[R:40](../../execution_runtime/tracker/registry.py#L40)|
|P123|unseen_asset_penalty|0.35|默认auto下非asset候选已被排除|[R:41](../../execution_runtime/tracker/registry.py#L41)|
|P124|min_dwell_segments|1|至少1，按请求主动作段计|[R:42](../../execution_runtime/tracker/registry.py#L42)|
|P125|utility_weights|(1,0.25,0.50,0.10,0.10,0.10,0.25)|success/completion/fall/tracking/slip/joint_limit/uncertainty|[R:43](../../execution_runtime/tracker/registry.py#L43)|
|P126|metric_scales|(0.20rad,0.20m/s,0.001)|tracking/slip/joint_limit|[R:52](../../execution_runtime/tracker/registry.py#L52)|
|P127|handoff_weights|(0.05,0.20,0.10,0.10,0.15,0.05)|switch/state/contact/pair_failure/high_dynamic/uncertainty|[R:57](../../execution_runtime/tracker/registry.py#L57)|
|P128|prior completion / fall|(0.5,0.25)|无统计先验的默认值|[R:617](../../execution_runtime/tracker/registry.py#L617)|
|P129|prior quality defaults|(0.20rad,0.20m/s,0.001)|等于metric_scales|[R:631](../../execution_runtime/tracker/registry.py#L631)|
|P130|base_uncertainty|(0,0.65,0.80,1)|asset/category/global/default|[R:575](../../execution_runtime/tracker/registry.py#L575)|
|P131|小样本/缺失项不确定性系数|(0.5,0.5)|F29，缺失项分母3|[R:637](../../execution_runtime/tracker/registry.py#L637)|
|P132|metric 分母保护|1e-9|避免缩放除零|[R:654](../../execution_runtime/tracker/registry.py#L654)|
|P133|DP同分容差|1e-12|递推状态内比较；最终按累计分排序|[R:1332](../../execution_runtime/tracker/registry.py#L1332)|
|P134|state-distance weights|(0.5,0.2,0.3)|joint/orientation/velocity|[O:2200](../../execution_runtime/orchestrator.py#L2200)|
|P135|velocity-distance weights|(0.4,0.2,0.4)|root linear/root angular/joint|[O:2200](../../execution_runtime/orchestrator.py#L2200)|
|P136|velocity-distance scales|(2m/s,4rad/s,4rad/s)|分项min(1,.)|[O:2200](../../execution_runtime/orchestrator.py#L2200)|
|P137|高动态端点门槛|(1m/s,4rad/s)|或类别dynamic|[O:2200](../../execution_runtime/orchestrator.py#L2200)|
|P138|bridge state discount|0.5|H里的state项；预规划has_bridge=false|[R:1141](../../execution_runtime/tracker/registry.py#L1141)|
|P139|unknown pair failure uncertainty|1.0|数值pair failure本身缺省0|[R:1149](../../execution_runtime/tracker/registry.py#L1149)|
|P140|worker MAJE关节集合|索引0:19和22:26，共23|非腕公共关节；执行29维|[W:43](../../execution_runtime/tracker/worker.py#L43)|
|P141|worker foot contact height|0.03 m|每脚全段最低世界高度以上|[W:288](../../execution_runtime/tracker/worker.py#L288)|

### 9.5 控制器交接的条件机制

|编号|参数/固定规则|当前值、单位|生效范围与覆盖|依据|
|---|---|---|---|---|
|P142|handoff.enabled|true|覆盖R默认false；不绕过有向边准入|[H:30](../../configs/harness.yaml#L30)、[R:68](../../execution_runtime/tracker/registry.py#L68)|
|P143|prewarm_steps|3|adapter历史填充，不推进真实状态|[R:70](../../execution_runtime/tracker/registry.py#L70)|
|P144|warm_start_history_steps|3|切换后warm-start接口|[R:71](../../execution_runtime/tracker/registry.py#L71)|
|P145|same_tracker_warm_start|false|同Tracker不默认重新warm start|[R:72](../../execution_runtime/tracker/registry.py#L72)|
|P146|same_tracker_warm_start_history_steps|3|仅启用上一项时|[R:73](../../execution_runtime/tracker/registry.py#L73)|
|P147|max_delay_steps|15|额外预热复查；不是物理等待15步|[R:74](../../execution_runtime/tracker/registry.py#L74)|
|P148|ramp_steps|3 控制步|F38，受adapter能力约束|[R:75](../../execution_runtime/tracker/registry.py#L75)|
|P149|max_ramp_steps|0|自动延长ramp救援关闭|[R:76](../../execution_runtime/tracker/registry.py#L76)|
|P150|max_target_delta_per_step|None|无单独每步delta上限配置|[R:77](../../execution_runtime/tracker/registry.py#L77)|
|P151|ramp_schedule|smoothstep|另支持linear，当前不启用|[R:78](../../execution_runtime/tracker/registry.py#L78)|
|P152|handoff min_root_height|0.35 m|live gate|[R:80](../../execution_runtime/tracker/registry.py#L80)|
|P153|handoff max_root_tilt|0.60 rad|live gate|[R:81](../../execution_runtime/tracker/registry.py#L81)|
|P154|handoff max_root_angular_velocity|2.50 rad/s|L2|[R:82](../../execution_runtime/tracker/registry.py#L82)|
|P155|handoff max_action_disagreement|0.60 rad|29维关节目标L∞，有分支例外见§6.7|[R:83](../../execution_runtime/tracker/registry.py#L83)|
|P156|handoff min_joint_limit_margin|0.03 rad|有相应诊断时检查|[R:84](../../execution_runtime/tracker/registry.py#L84)|
|P157|runtime low_dynamic thresholds|(0.35m/s,1.0rad/s,1.0rad/s)|根线L2、根角L2、关节速度MAE|[O:2153](../../execution_runtime/orchestrator.py#L2153)|

### 9.6 时间、初始化与恢复执行

|编号|参数/固定规则|当前值、单位|生效范围与覆盖|依据|
|---|---|---|---|---|
|P158|runtime.stop_on_failure|true|物理/运行失败停止逻辑|[H:35](../../configs/harness.yaml#L35)|
|P159|runtime.keep_single_episode|true|配置意图；原生adapter状态注入不等于整个进程不reset|[H:36](../../configs/harness.yaml#L36)|
|P160|reference root mode|absolute_root|与重锚开启同时存在，不是保留原全局位置|[H:56](../../configs/harness.yaml#L56)|
|P161|reanchor_skill_clip / yaw_only|true / true|整体片段p也含Z平移，见F20|[H:59](../../configs/harness.yaml#L59)|
|P162|reference_fps|30 Hz|下游native adapter可重采样到50Hz|[H:72](../../configs/harness.yaml#L72)|
|P163|external fall height / tilt|(0.20 m,120 deg)|任一帧触发，无统一5帧条件|[W:271](../../execution_runtime/tracker/worker.py#L271)|
|P164|initial_stabilization.enabled|true|辅助参考证据问题见C08|[H:125](../../configs/harness.yaml#L125)|
|P165|initial stand_ready_skill|stable_stand_bridge|与adaptive stand名字相同，用途不同|[H:127](../../configs/harness.yaml#L127)|
|P166|initial blend / hold frames|(30,15)|reset=true时为站姿自插值/保持45帧|[H:128](../../configs/harness.yaml#L128)、[O:1702](../../execution_runtime/orchestrator.py#L1702)|
|P167|initial preserve_root_height|false|使用站姿目标高度|[H:130](../../configs/harness.yaml#L130)|
|P168|initial reset_to_stand_ready|true|不声称从任意状态连续进入|[H:131](../../configs/harness.yaml#L131)|
|P169|initial action_ramp_frames|30|metadata转入控制action ramp|[H:132](../../configs/harness.yaml#L132)|
|P170|循环尾部淡入长度|min(8,W//4)|权重(j+1)/(k+1)，末权重小于1|[Y:43](../../execution_runtime/motion_timing.py#L43)|
|P171|speed非正回退|1.0|正数由任务指定，非固定算法speed|[Y:154](../../execution_runtime/motion_timing.py#L154)|
|P172|loopable默认|仅locomotion为true|任务显式字段可覆盖|[O:1639](../../execution_runtime/orchestrator.py#L1639)|
|P173|low_success_margin|0.30 m|根高安全余量警告，不是成功概率|[H:85](../../configs/harness.yaml#L85)、[W:321](../../execution_runtime/tracker/worker.py#L321)|
|P174|max_seam_velocity|0.10 m/s|根平移速度差，非关节速度|[H:86](../../configs/harness.yaml#L86)|
|P175|max_abs_tilt|1.0 rad|monitor警告，与fall阈值不同|[H:87](../../configs/harness.yaml#L87)|
|P176|max_tracking_maje|0.20 rad|超过产生两个tracking事件名|[H:88](../../configs/harness.yaml#L88)|
|P177|max_target_entry_mismatch|0.30 rad|目标入口关节MAE|[H:89](../../configs/harness.yaml#L89)|
|P178|max_root_height_mismatch|0.08 m|实际与目标入口|[H:90](../../configs/harness.yaml#L90)|
|P179|max_foot_contact_mismatch|0.25|两脚平均不一致，实际取0/0.5/1|[H:91](../../configs/harness.yaml#L91)|
|P180|max_foot_slip_speed|0.20 m/s|在线入口诊断，与worker均值口径不同|[H:92](../../configs/harness.yaml#L92)|
|P181|recovery.executable|true|以有效值为准，邻近注释过时|[H:100](../../configs/harness.yaml#L100)|
|P182|recovery trigger_events|fall_detected、seam_velocity_exceeded、target_entry_mismatch、foot_contact_mismatch、foot_slip_exceeded、root_height_mismatch、tracking_error_exceeded|只有触发名单内事件进入默认可执行恢复|[harness](../../configs/harness.yaml#L101)|
|P183|recovery candidate roles|stabilization/recovery + safe_reentry|还需safe state、非placeholder|[H:109](../../configs/harness.yaml#L109)|
|P184|recovery preference|rl_stabilize_stand → kick_recover_to_stand → stable_stand_bridge|候选优先序，不是最小代价搜索|[H:114](../../configs/harness.yaml#L114)|
|P185|recovery max_roll_pitch|0.6 rad|最大绝对roll/pitch|[H:116](../../configs/harness.yaml#L116)|
|P186|recovery min_root_height|0.35 m|普通recovery|[H:117](../../configs/harness.yaml#L117)|
|P187|recovery max_root_lin_vel|1.5 m/s|L2|[H:118](../../configs/harness.yaml#L118)|
|P188|max_attempts_per_segment|1|已用次数严格小于限额才可尝试|[H:120](../../configs/harness.yaml#L120)|
|P189|max_attempts_per_sequence|2|整序列恢复预算|[H:121](../../configs/harness.yaml#L121)|
|P190|resume.rematch_next_skill|true|不是重试已失败语义动作|[H:123](../../configs/harness.yaml#L123)|
|P191|get-up down-height threshold|0.30 m|fall且低于此值；默认get-up列表空|[E:36](../../execution_runtime/recovery.py#L36)|

### 9.7 原生 Tracker 合约与不可混用的频率

下表来自当前八个有效 profile；全部 reference/control 维数为29、action type 为 joint_position_target。表中 action_scale 是 profile 声明值，不应替代原生推理代码中的完整映射；例如 SONIC 的逐关节目标缩放、H-ACT 的21→29映射和 TWIST2 的原生控制器缩放均在各自 worker 分支处理。PD、观察归一化和历史长度属于冻结依赖，不能合并成一套 CHOREO 自创控制律。

|Tracker / profile|观测维数|策略输出维数|控制/参考/仿真 Hz|priority|声明 action_scale|目标限位 margin/rad|
|---|---|---|---|---|---|---|
|[sonic_g1](../../configs/trackers/sonic_g1.yaml)|1762|29|50.0/50.0/500.0|25|1.0|0.0|
|[twist2_g1](../../configs/trackers/twist2_g1.yaml)|1432|29|100.0/50.0/1000.0|30|0.5|0.02|
|[opentrack_g1](../../configs/trackers/opentrack_g1.yaml)|162|29|50.0/50.0/500.0|20|1.0|0.02|
|[mimiclite_g1](../../configs/trackers/mimiclite_g1.yaml)|839|29|50.0/50.0/200.0|15|1.0|0.0|
|[hact_g1](../../configs/trackers/hact_g1.yaml)|1821|21|50.0/50.0/1000.0|20|0.25|0.0|
|[holomotion_g1](../../configs/trackers/holomotion_g1.yaml)|604|29|50.0/50.0/500.0|30|1.0|0.0|
|[protomotions_gtp_g1](../../configs/trackers/protomotions_gtp_g1.yaml)|auto|29|50.0/50.0/1000.0|10|1.0|0.12|
|[humanoid_gpt_g1](../../configs/trackers/humanoid_gpt_g1.yaml)|136|29|50.0/50.0/250.0|10|1.0|0.0|

外部参考先按端点跨度重采样至 profile.reference_frequency_hz（当前均50Hz），再用 gradient 计算根线/关节速度、旋转差分计算角速度；与资产F04的19帧平滑不同。运行参考为wxyz，具名关节映射保留。[转换实现](../../execution_runtime/tracker/external.py#L51)。SONIC 观测为encoder1762/decoder994，TWIST2为1432；ProtoMotions 的auto表示八输入形状由模型元数据确定，不能捏造一个总观测维数。

为使参考文档可独立查阅，下面保留 profile 中冻结的PD/归一化数值。数组按各profile.native_joint_names顺序（上述八项当前均是G1具名29序）解释；只报告配置事实，未加载模型核验实际增益。具体worker可能取原生配置或动态计算，须以对应分支为准；尤其SONIC还有显式原生增益计算，不能仅凭该表判定实际控制律。

SONIC 的实际worker另外使用 \(\omega_n=20\pi\ {\rm s}^{-1}\)、电机惯量字典5020=0.003609725、7520_14=0.010177520、7520_22=0.025101925、4010=0.00425，计算 \(K_p=I\omega_n^2,K_d=4I\omega_n\)，动作逐关节scale为 \(0.25\,effort/K_p\)，effort依上述四种电机为25/88/139/5 N·m。电机列表为两条腿各[7520_22,7520_22,7520_14,7520_22,5020,5020]，腰[7520_14,5020,5020]，每臂[5020×5,4010×2]。这是冻结Tracker适配常量，不是CHOREO路由的超参数；它解释了为何profile.action_scale=1不能直接写成实际关节目标倍率。[原生计算](../../execution_runtime/tracker/worker.py#L211)、[实际使用](../../execution_runtime/tracker/worker.py#L1362)。

**sonic_g1：**

```json
{"pd_gains":{"stiffness":[99.098428,99.098428,40.179238,99.098428,28.501246,28.501246,99.098428,99.098428,40.179238,99.098428,28.501246,28.501246,40.179238,28.501246,28.501246,14.250623,14.250623,14.250623,14.250623,14.250623,16.778327,16.778327,14.250623,14.250623,14.250623,14.250623,14.250623,16.778327,16.778327],"damping":[6.308802,6.308802,2.55789,6.308802,1.814446,1.814446,6.308802,6.308802,2.55789,6.308802,1.814446,1.814446,2.55789,1.814446,1.814446,0.907223,0.907223,0.907223,0.907223,0.907223,1.068142,1.068142,0.907223,0.907223,0.907223,0.907223,0.907223,1.068142,1.068142]},"normalization":{"ang_vel_scale":1.0,"dof_pos_scale":1.0,"dof_vel_scale":1.0}}
```

**twist2_g1：**

```json
{"pd_gains":{"stiffness":[100,100,100,150,40,40,100,100,100,150,40,40,150,150,150,40,40,40,40,4,4,4,40,40,40,40,4,4,4],"damping":[2,2,2,4,2,2,2,2,2,4,2,2,4,4,4,5,5,5,5,0.2,0.2,0.2,5,5,5,5,0.2,0.2,0.2]},"normalization":{"ang_vel_scale":0.25,"dof_pos_scale":1.0,"dof_vel_scale":0.05}}
```

**opentrack_g1：**

```json
{"pd_gains":{"stiffness":[100,100,100,200,80,20,100,100,100,200,80,20,300,300,300,90,60,20,60,20,20,20,90,60,20,60,20,20,20],"damping":[2,2,2,4,2,1,2,2,2,4,2,1,10,10,10,2,2,1,1,1,1,1,2,2,1,1,1,1,1]},"normalization":{"ang_vel_scale":0.25,"dof_pos_scale":1.0,"dof_vel_scale":0.05}}
```

**mimiclite_g1：**

```json
{"pd_gains":{"stiffness":[99.09842777666111,99.09842777666111,40.17923863450712,99.09842777666111,28.50124619574858,28.50124619574858,99.09842777666111,99.09842777666111,40.17923863450712,99.09842777666111,28.50124619574858,28.50124619574858,40.17923863450712,28.50124619574858,28.50124619574858,14.25062309787429,14.25062309787429,14.25062309787429,14.25062309787429,14.25062309787429,8.611032447370201,8.611032447370201,14.25062309787429,14.25062309787429,14.25062309787429,14.25062309787429,14.25062309787429,8.611032447370201,8.611032447370201],"damping":[6.308801853496639,6.308801853496639,2.557889775413375,6.308801853496639,1.814445686584846,1.814445686584846,6.308801853496639,6.308801853496639,2.557889775413375,6.308801853496639,1.814445686584846,1.814445686584846,2.557889775413375,1.814445686584846,1.814445686584846,0.907222843292423,0.907222843292423,0.907222843292423,0.907222843292423,0.907222843292423,0.548195351665136,0.548195351665136,0.907222843292423,0.907222843292423,0.907222843292423,0.907222843292423,0.907222843292423,0.548195351665136,0.548195351665136]},"normalization":{"ang_vel_scale":1.0,"dof_pos_scale":1.0,"dof_vel_scale":1.0}}
```

**hact_g1：**

```json
{"pd_gains":{"stiffness":[100,100,100,150,40,40,100,100,100,150,40,40,200,200,200,40,40,40,40,20,20,20,40,40,40,40,20,20,20],"damping":[5,5,5,5,2,2,5,5,5,5,2,2,6,6,6,2,2,2,2,2,2,2,2,2,2,2,2,2,2]},"normalization":{"ang_vel_scale":1.0,"dof_pos_scale":1.0,"dof_vel_scale":1.0}}
```

**holomotion_g1：**

```json
{"pd_gains":{"stiffness":[40.179238,99.098428,40.179238,99.098428,28.501246,28.501246,40.179238,99.098428,40.179238,99.098428,28.501246,28.501246,40.179238,28.501246,28.501246,14.250623,14.250623,14.250623,14.250623,14.250623,16.778327,16.778327,14.250623,14.250623,14.250623,14.250623,14.250623,16.778327,16.778327],"damping":[2.55789,6.308802,2.55789,6.308802,1.814446,1.814446,2.55789,6.308802,2.55789,6.308802,1.814446,1.814446,2.55789,1.814446,1.814446,0.907223,0.907223,0.907223,0.907223,0.907223,1.068142,1.068142,0.907223,0.907223,0.907223,0.907223,0.907223,1.068142,1.068142]},"normalization":{"ang_vel_scale":1.0,"dof_pos_scale":1.0,"dof_vel_scale":1.0}}
```

**protomotions_gtp_g1：**

```json
{"pd_gains":{"stiffness":[40.17923847137318,99.09842777666113,40.17923847137318,99.09842777666113,28.50124619574858,28.50124619574858,40.17923847137318,99.09842777666113,40.17923847137318,99.09842777666113,28.50124619574858,28.50124619574858,40.17923847137318,28.50124619574858,28.50124619574858,14.25062309787429,14.25062309787429,14.25062309787429,14.25062309787429,14.25062309787429,16.77832748089279,16.77832748089279,14.25062309787429,14.25062309787429,14.25062309787429,14.25062309787429,14.25062309787429,16.77832748089279,16.77832748089279],"damping":[2.5578897650279457,6.3088018534966395,2.5578897650279457,6.3088018534966395,1.814445686584846,1.814445686584846,2.5578897650279457,6.3088018534966395,2.5578897650279457,6.3088018534966395,1.814445686584846,1.814445686584846,2.5578897650279457,1.814445686584846,1.814445686584846,0.907222843292423,0.907222843292423,0.907222843292423,0.907222843292423,0.907222843292423,1.06814150219,1.06814150219,0.907222843292423,0.907222843292423,0.907222843292423,0.907222843292423,0.907222843292423,1.06814150219,1.06814150219]},"normalization":{"ang_vel_scale":1.0,"dof_pos_scale":1.0,"dof_vel_scale":1.0}}
```

**humanoid_gpt_g1：**

```json
{"pd_gains":{"stiffness":[40.179237,99.098427,40.179237,99.098427,28.501245,28.501245,40.179237,99.098427,40.179237,99.098427,28.501245,28.501245,40.179237,28.501245,28.501245,14.250623,14.250623,14.250623,14.250623,14.250623,16.778328,16.778328,14.250623,14.250623,14.250623,14.250623,14.250623,16.778328,16.778328],"damping":[2.55789,6.308802,2.55789,6.308802,1.814446,1.814446,2.55789,6.308802,2.55789,6.308802,1.814446,1.814446,2.55789,1.814446,1.814446,0.907223,0.907223,0.907223,0.907223,0.907223,1.068141,1.068141,0.907223,0.907223,0.907223,0.907223,0.907223,1.068141,1.068141]},"normalization":{"ang_vel_scale":1.0,"dof_pos_scale":1.0,"dof_vel_scale":1.0}}
```

参数覆盖总原则：构造器/命令行明确选择与任务字段先决定执行路径；harness覆盖代码默认；所选asset的运行合约再按上下文覆盖，编译hint还能绕过Matcher；Tracker原生profile决定下游控制频率。八个正常Tracker的原生频率按§9.7解释，不继承被排除的GMT参数。固定checkpoint网络权重、每帧动作数据和全部XML几何量不作为CHOREO可调超参数统计。


### 9.8 资产运行合约：兼容层的消费规则

当前注册表的39个source带有runtime_contract。本文只保留理解正式执行链必需的覆盖规则，不展开固定动作对、旧验证名称或逐资产数值。这些配置没有在本次文档收敛中被修改或停用；它们的实际影响仍须如实记录，但不改变F13、F15–F23的统一方法定义。

|字段类别|真实消费行为|在正式方法中的地位|依据|
|---|---|---|---|
|entry_matching|资产可限制入口offset并覆盖匹配权重；前驱/初始后继覆盖基础值|具体资产的入口适用条件；固定动作对配置不是普适算法|[匹配调用](../../execution_runtime/orchestrator.py#L1532)|
|entry_control|覆盖该段及转场的action ramp参数|控制适配，不是新的转场选择方法|[转场控制](../../execution_runtime/orchestrator.py#L3015)|
|reference_control|覆盖未来参考的hold/wrap行为|参考采样合约，适用性取决于adapter|[未来参考](../../execution_runtime/orchestrator.py#L3881)|
|exit_control|明确语义完成/稳定出口可截断尾部；可覆盖bridge preview及其状态带|资产出口条件与观察上下文|[语义出口](../../execution_runtime/orchestrator.py#L1597)、[preview](../../execution_runtime/orchestrator.py#L640)|
|validation_scope / evidence / rationale|记录来源说明，不直接形成匹配公式|追溯材料，不用于定义论文贡献|[注册表](../../configs/skills.yaml)|

资产具体数值仍以所选source的注册表记录为准；主线技术参考不把每个动作的帧索引升格为全局超参数。未接入正常路径的其他历史转场实现不在本文展开。

## 10. CVPR Method 的统一章节结构

Method收敛为三个连续章节。Introduction围绕“已有动作与已有控制器如何组成语言指定的连续执行”提出问题：语义动作需要落到轨迹，轨迹需要跨边界组合，组合参考需要适用的冻结控制器。

|正式章节|问题与必要性|核心内容|篇幅定位|
|---|---|---|---|
|Unified SkillMotion and Language Grounding|动作来源、语义粒度和执行接口不同|F01–F13：统一G1表示、action/asset身份、目录规划和资产解析；编译提示F14只作实现补充|方法基础；不把LLM、哈希、YAML或重定向依赖拆成独立贡献|
|State-Aware Adaptive Motion Composition|独立可用片段的边界未必兼容|F15–F23：实际状态、八项代价、贪心桥接、adaptive分支及插值构造|第一个核心算法；说明为何需要状态反馈，以及参考连续性的具体范围|
|Evidence-Guided Frozen Tracker Routing and Execution|不同资产适用的控制器不同，交接需要约束|F24–F36：身份、准入、保守效用与序列DP；F37–F38说明条件交接；最后一段交代状态更新与恢复|第二个核心算法；路径可以零次切换，当前配置为空有向边属于实例约束|

长序列执行作为第三节中的组合结果说明：Runtime消费路径与参考，实际末状态进入下一边界，失败按既有恢复或停止机制处理。编译器、worker、日志、证据文件及资产特例服务于这些职责，不另立论文方法章节。

Related Work按motion generation/retargeting、reference tracking、skill composition/controller selection组织；比较对象应围绕上述任务职责。具体文献归因与新颖性表述另需文献依据，不能由仓库支路数量推导。

**统一概括**：CHOREO将多源动作规范化为可追溯的SkillMotion，经语言到动作目录的映射形成任务序列；Runtime结合实际边界状态构造自适应转场，并依据资产级证据在冻结Tracker集合中选择满足序列约束的控制器路径，从而组织连续状态的多动作执行。

**固定的写作边界**：描述已有的启发式组合和受约束控制器路由；不添加端到端训练、全局最优动作图、任意过渡生成、物理安全保证或全身C²保证。没有已准入交接边时，写清采用共同Tracker解；不把“存在交接实现”写成“当前配置已开放任意交接”。

## 11. 主线裁决、实际工程缺口与代码依据

### 11.1 已完成的口径裁决及其依据

|编号|冲突/缺口|静态结论与论文处理|依据|
|---|---|---|---|
|C01|旧单 GMT 文档 vs 当前 29 关节多 Tracker 主线|以 agent.md 与 harness 为准；历史 GMT profile 不恢复为正常候选|[agent.md](../../agent.md)、[harness](../../configs/harness.yaml#L9)|
|C02|TaskPlanAgent 类 vs CLI 任务规划链|按§2.2固定语言前端与Runtime后端职责；同名类的简化实现不另立研究主线|[agent](../../task_plan/agent.py#L36)、[CLI](../../scripts/plan_choreo_task.py#L254)|
|C03|编译器和 Runtime 两套边界分数|F14 仍影响 entry hint；F15–F19 才是当前转场决策。旧编译桥接函数当前不可达|[编译路由](../../execution_runtime/plan_compiler.py#L1224)、[hint 优先](../../execution_runtime/orchestrator.py#L1490)|
|C04|普适算法 vs 39 个资产/动作对特殊合约|归入兼容配置；保留消费事实，排除固定动作对的贡献主张，不逐条展开历史支路|[合约读取](../../execution_runtime/orchestrator.py#L1532)、§9.8|
|C05|CLI bundle 的资产合约传递缺口|`_skills_yaml` 重建 source 并直接写 single_skill/stand_transition passed，不传原 source runtime_contract/default_asset_id；其 passed 不能当新的物理验证。动作 role 也被简化|[bundle 重建](../../execution_runtime/plan_compiler.py#L1678)|
|C06|评分归一化与单位|边界代价没有无量纲归一化；Tracker utility 有固定尺度；worker MAJE 仅非腕 23 关节。不同分数禁止互换|F13、F16、F30、F31|
|C07|自动序列规划 vs 跨 Tracker 切换能力|有 DP 与 live gate，但有向准入表为空，默认只能全序列公共 Tracker|[route config](../../configs/harness.yaml#L26)|
|C08|主资产证据 vs 初始化/转场/恢复参考身份|主动作可用 raw asset fingerprint；辅助段通常改用执行参考/复合指纹，合成插值还可能无 asset_id。require_asset_evidence 不豁免它们，因此即使主动作已获准，辅助段仍可能被 `planned_tracker_unavailable_or_ineligible` 拒绝。初始化 stabilization 也没有原主动作指纹豁免。这是静态可达冲突，本次未运行确认具体任务表现|[context](../../execution_runtime/orchestrator.py#L2121)、[合成指纹](../../execution_runtime/orchestrator.py#L3288)、[过滤](../../execution_runtime/tracker/registry.py#L603)、[执行拒绝](../../execution_runtime/tracker/registry.py#L1779)|
|C09|冻结证据声明 vs overlay 行为|基础矩阵 snapshot 冻结，readonly overlay 仍可能 mtime 重载；模型冻结与证据文件冻结是不同条件|[初始化](../../execution_runtime/tracker/registry.py#L1031)|
|C10|表示兼容 vs 物理兼容|腕补零仅表示转换；diffusion robot 分支仍23维；不能继承历史23维成功证据|[转换](../../source_adapter/g1_representation.py#L24)、[diffusion](../../source_adapter/diffusion/diffusion_motion.py#L564)|
|C11|“safe/C²/compatible” 名称 vs 实际保证|最低总成本后判可行；adaptive 可越过逐项 compatibility；stand fallback 绕过普通桥候选过滤；SO(3) 不是五次加速度匹配|F17、F19、F22–F23|
|C12|数据字段/注释 vs 实际消费|on_failure 规范化丢失；recovery 注释 false 而有效 true；profile 候选池 quality 与高度字段未被正式 planner 使用|[normalize](../../task_plan/planner.py#L506)、[config](../../configs/harness.yaml#L93)、[pool](../../execution_runtime/transition_candidate_pool.py#L16)|
|C13|预规划几何 vs 实际几何|Tracker DP 使用完整资产端点，未将动态合成桥/初始化/恢复纳入路径；资产变化时仅重查活动 Tracker，不重新全局求路由|[预规划](../../execution_runtime/orchestrator.py#L2376)、[实际绑定](../../execution_runtime/orchestrator.py#L2678)|
|C14|论文片段的层次选择 vs 当前实现|正式方法固定采用当前加权utility+DP；该独立草稿不再参与主线定义|[论文片段](tracker_assignment_revision.tex)、[评分](../../execution_runtime/tracker/registry.py#L650)|

### 11.2 原八类疑问的收敛结果

|原问题|已确定的结论|剩余工作的性质|
|---|---|---|
|Q1 正式入口|语言前端采用实际CLI的Planner/Schema/Retriever，执行由正常Runtime与主线注册表承担；bundle是传递形式|字段传递缺口是工程问题，不是两套方法待选|
|Q2 辅助参考|初始化、合成插值、桥体与恢复统一属于Runtime执行片段；不能把主动作准入等同所有辅助片段准入|现有身份/指纹不匹配须在实现中解决，当前不能宣称已经贯通|
|Q3 多Tracker能力|主线为多候选评分与受约束路径选择；已实现的交接机制仅在合法边上适用|当前零切换解有效；不需要新增无证据边来证明主线成立|
|Q4 资产特例|视为资产适用条件或历史兼容配置；不作为核心创新，不改变统一算法|未修改其代码消费行为；无须分析其他实验支路|
|Q5 评分定义|统一按当前worker与router的字段、单位、F26/F30/F31描述；明确29维控制与23个非腕关节MAJE的区别|记录生产者的语义一致性及overlay冻结属于证据接口问题，不另设评分算法|
|Q6 LLM与fallback|语言模型是固定配置调用的语义前端；Method只声明当前已消费的输出字段，缺失动作生成不列核心|外部模型不可变版本未在代码绑定是复现信息限制；on_failure丢失是传递缺口|
|Q7 数学保证|只使用已有公式支持的边界匹配、参考插值和可行Tracker路径优化表述|无需另行选择或宣称更强保证|
|Q8 未入库方案|不纳入本次正式方法；仅按现有实现和明确目标形成主线|不再等待未提供的设计，也不从其他支路猜测新算法|

因此，研究方法本身不再保留八项人工选择题。当前仍需保留以下三组**具体工程缺口**，本次仅在技术文档中定位，未修改源码：

1. **计划到Runtime的语义保持**：bundle重建sources时没有完整保留原runtime_contract/default_asset_id/role，且重建passed状态；LLM规范化还可能丢弃on_failure。不能把传递后的声明当作新的物理准入。这对应C05、C12。
2. **辅助执行片段的准入身份**：初始化、插值、桥体、恢复的asset_id和参考指纹与当前查询条件不总一致；普通桥接过滤还存在“通过检查的source”与“实际装载source”未再次绑定的问题。可能阻断正常自动执行，不能归入无关实验支路。这对应C08及§5.2。
3. **证据视图的一致性**：基础矩阵冻结与overlay重载行为不同；各生产者是否完全使用相同指标语义未在本次逐条核验。正式算法采用本文明示的消费口径，不把缺测值、旧维度或异构统计解释成额外能力。这对应C06、C09、C10。

这些缺口不需要另发明模块或更换主算法；它们涉及现有层之间的数据保持、准入绑定和证据视图。未进行物理执行验证、未确认外部模型的不可变服务版本，属于本次只读审计的验证边界，不作为“主线尚未收敛”的理由。

### 11.3 源码索引与审计可复核性

本文行号对应本次工作区文件；后续修改可能使行号漂移，应同时使用函数名与下列文件哈希定位。公式编号是本文的等价数学转写，不代表代码存在相同名字的优化器。参数统计不包括不可达旧算法、模型网络权重、每条轨迹数据值、历史实验门槛或任务长度。

|文件|SHA256（当前工作区文件内容）|
|---|---|
|[agent.md](../../agent.md)|`b0a04f869aa490e74c68f152a87d7af91a095d84c1c48a2b6e5f54ace2e55136`|
|[configs/harness.yaml](../../configs/harness.yaml)|`4038b1d91eedfcfd4a81db2eaf3f39b020247065bb68a2f8285526b7fec2634a`|
|[configs/skills.yaml](../../configs/skills.yaml)|`247ea591979d0c912212f863403d72cce69ed7b05980782acfa38f789037a86b`|
|[configs/source_adapter_validation.yaml](../../configs/source_adapter_validation.yaml)|`91a0628c0bbf73cb6348b1f51d296436968c52f7dc3d367b7c1cb94b92d960c8`|
|[source_adapter/skill.py](../../source_adapter/skill.py)|`c719a5a626186bf963bf9ace9090bce126d254a449b87e7365b75a217bce4642`|
|[source_adapter/feature_extraction.py](../../source_adapter/feature_extraction.py)|`93f50b5a2a7b73de52523c41105d6ac835c8abffd792fcded2bb98900cba96de`|
|[source_adapter/physical_refinement.py](../../source_adapter/physical_refinement.py)|`c7af7c8cb733f055d97fe65203b80f73aaa43134748f97c3fd60310bc70da912`|
|[source_adapter/validation_gate/checks.py](../../source_adapter/validation_gate/checks.py)|`734fd82299008542e82a8cd1b96bd543cbed3bc31d757cc01ce4e7f2312bc290`|
|[task_plan/agent.py](../../task_plan/agent.py)|`4981371452e1a21c793d9488d78a5f19f0cf77001797a594215956912919fd15`|
|[task_plan/planner.py](../../task_plan/planner.py)|`b6bc9ccd7773a3c02e0cfd2fb6eb3d381a9fbf3a89f88aae2f92a5b84effb14f`|
|[task_plan/skill_retriever.py](../../task_plan/skill_retriever.py)|`23890fb60a8ac47bce6713d78e1c980fbae8284dcd165648b530955989f6f950`|
|[task_plan/skill_registry.py](../../task_plan/skill_registry.py)|`1e441ddfe8f0d8e4ee73ea5023e6c48a51ebaf5f0af8ecb52723d2784f97cc20`|
|[scripts/plan_choreo_task.py](../../scripts/plan_choreo_task.py)|`557b32fd512912003bf39e2050916d280cc9242b882c6740189f697dc172a4e7`|
|[execution_runtime/plan_compiler.py](../../execution_runtime/plan_compiler.py)|`35d6ac99af3a64ba79db9c31d9b16b63742f71b00fff9b246c47d2a6f6419125`|
|[execution_runtime/skill_resolver.py](../../execution_runtime/skill_resolver.py)|`1434466a01d802dd9a0195af6f2e3db2323fd0ed9d4407ec4ec0254d0cdf061c`|
|[execution_runtime/matcher.py](../../execution_runtime/matcher.py)|`6d22911702f41addc9689773559a7db1587cab9a12f402ea1f705c3cf37aa91a`|
|[execution_runtime/transition/planner.py](../../execution_runtime/transition/planner.py)|`1b3d38704e7c3b5e3dd0e4f63b9dff31ff36608f8cb5aebb6d7b5bef966bf79e`|
|[execution_runtime/transition/builder.py](../../execution_runtime/transition/builder.py)|`4bedb04063c0a600fa71cf8452daa45e774aa841617082be09a2ef382e07dad7`|
|[execution_runtime/reference_ops.py](../../execution_runtime/reference_ops.py)|`e29674b4e3160272ad14fe04d7d4231a8172463596b1711f326b5634ad9abd58`|
|[execution_runtime/tracker/registry.py](../../execution_runtime/tracker/registry.py)|`e1f36e4f5edeab507773b66379afdf1d531c6aa3c98e345195f2f3b982a52b57`|
|[execution_runtime/tracker/worker.py](../../execution_runtime/tracker/worker.py)|`5cc5db815e0ee613a6926425cd0a439771a90e2122ea3e86e71e946dc483394c`|
|[execution_runtime/tracker/external.py](../../execution_runtime/tracker/external.py)|`f2932915d9a4fce2ba3db37c8ae0fac6fac4f6714a52606813792095c4ebd22c`|
|[execution_runtime/orchestrator.py](../../execution_runtime/orchestrator.py)|`f9d5567970e4ca44dd6374c36d5eab91d2edc28e9c30a13dc2b1e551ff181af1`|
|[execution_runtime/motion_timing.py](../../execution_runtime/motion_timing.py)|`b76a98a68373988e6feb6991f62f5c721ea4f60212ae9b36b60abd0adbea8143`|
|[execution_runtime/recovery.py](../../execution_runtime/recovery.py)|`5913766e9a1427520991fcea592ea6ccf4627f74d38bc727b06593d052294b5b`|
|[configs/trackers/sonic_g1.yaml](../../configs/trackers/sonic_g1.yaml)|`56f99db713f5c01ba4b18e5401e469f516aa3ac0111c874ac899012bcbe0c7b2`|
|[configs/trackers/twist2_g1.yaml](../../configs/trackers/twist2_g1.yaml)|`3a71e78e43f04e1a3797e9fef739965578147ada50f5ae03a1e2140b2c07563d`|
|[configs/trackers/opentrack_g1.yaml](../../configs/trackers/opentrack_g1.yaml)|`b21edf0ef729024f2fd72e5d349729c9622ddd2c8212ea1f23fb015cd5db9899`|
|[configs/trackers/mimiclite_g1.yaml](../../configs/trackers/mimiclite_g1.yaml)|`587159d6c11c26c3048b73558fc976e882c1c1a2763a6a3bdf1146344f7213de`|
|[configs/trackers/hact_g1.yaml](../../configs/trackers/hact_g1.yaml)|`457f0a2c42ff1f589381f1ea5c90afea7b55eef885a42379072a23855a1998af`|
|[configs/trackers/holomotion_g1.yaml](../../configs/trackers/holomotion_g1.yaml)|`c743b31687df8a1457a642f551a59df5cbf94066ac567d1cf3546f5cbcbaa105`|
|[configs/trackers/protomotions_gtp_g1.yaml](../../configs/trackers/protomotions_gtp_g1.yaml)|`4666b7b4a04cfed51402402fe058ceec11dbc3ed01d94a0653c5da9dadde5947`|
|[configs/trackers/humanoid_gpt_g1.yaml](../../configs/trackers/humanoid_gpt_g1.yaml)|`4fe3df74ba0a0121f12c320bdeb436bf6f5e14e1d2093b9856f2c00deab30831`|
|[source_adapter/motion_profile.py](../../source_adapter/motion_profile.py)|`58ec34910f3825c1b847eb88212eeb382e47941dff1808f522fab13fb7ad5f7b`|
|[execution_runtime/tracker/gmt_runner.py](../../execution_runtime/tracker/gmt_runner.py)|`73525577562de4ef85a2abb6e60181799cf951dd006db2ae1fe5c069720d60aa`|
|[execution_runtime/metrics.py](../../execution_runtime/metrics.py)|`84f26a514178a50e73ba83c8ec08e18a9cb1084a12b53de426e2db182b129a5c`|
|[scripts/run_harness_sequence.py](../../scripts/run_harness_sequence.py)|`cb90f0fc081a2a080458ccae4f9e703765d558e20039cc5d3acbd553e4d0ff87`|

本次只创建并修订本文，没有修改算法、配置、资产、实验大纲或进度文件；未启动训练、仿真、模型推理、Tracker或任何新实验，未停止后台任务，未进行Git staging/commit/pull/push。原八类问题已按目标与实际实现作出方法口径裁决；三组真实工程缺口保持明确记录，没有通过文档改写宣称其已解决。

读取与核验使用rg、nl/sed，以及只读YAML解析、正则检查和SHA256。没有导入项目Runtime或调用执行入口；验证记录见下行，静态核验不替代物理执行验证。

本轮收敛核验通过：42组公式内容保持不变，191项参数/工程常量编号连续，366处本地链接及行号有效，37个所列源码/配置文件SHA256未变。移除4项非主线入口/历史runner参数及逐动作特例展开；8类原疑问均已给出口径裁决。
