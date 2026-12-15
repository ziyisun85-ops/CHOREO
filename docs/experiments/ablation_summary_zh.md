# CHOREO 消融实验总汇总

> **2026-11-14 更新（重要）：** 本文第 A 节对应的 v4-provenance 运行
> （`mainline400_reuse_ablation_robustness_20261113_v3`，327 条可分配序列）
> 已被 v3-provenance 的最终运行 `mainline400_choreov3_ablation_robustness_20261113_v1`
> （399 条可分配序列，Full 96.04%，鲁棒性 0/0.3/0.6/0.9 m/s 全部新跑）取代。
> 最新汇总见
> [mainline400_choreov3_ablation_robustness_20261113_v1_ZH.md](mainline400_choreov3_ablation_robustness_20261113_v1_ZH.md)。
> 第 A 节的数字和结论请勿再直接引用；其余各节的历史汇总不受影响。

> 更新日期：2026-11-13。第 A 节为本次新跑的最终版实验；其余各节是对已有结果的只读汇总。
>
> 数字来源分三类：
> 1. 实验目录自带的汇总或验证文件；
> 2. 从原始 `episode.json` / `raw_trials.jsonl` 直接复算，表中标为“复算”；
> 3. 只在进度文件里有文字记录，原始输出不在本机，标为“仅进度记录”。
>
> 所有实验都是 MuJoCo 仿真中的 Unitree G1，没有真机结果。

---

## 0. 一览

| # | 实验 | 时间 | 规模 | 状态 | 能否引用 |
|---|---|---|---|---|---|
| 0 | **最终版：主线 400 序列 × 5 seed 的消融 + 鲁棒性**（见第 A 节） | 2026-11-13 | 新跑 14 组共 22,470 条，复用 7 组已有结果（含 Full CHOREO） | 已完成；独立核验全部通过，与 Part B B2 逐条复现 4,680/4,680 | **可以**，作为最终结果，需注明 A.7 的局限 |
| 1 | **Part B 过渡消融**：B1 机制消融、B2 扰动鲁棒性、B3 换 Tracker | 2026-11-10 | 18 组，16,540 条正式 episode | 已跑完；有统计报告，没有独立 validator | **可以**，是目前最主要的证据，需写明口径 |
| 2 | **打分与验证组件消融**：Continuity、Compatibility、Bridge Validation | 2026-09-09 | 4 组 × 130 任务 = 520 | 已跑完；validator 通过，但带有经授权的执行偏差 | **可以**，需注明是 CUDA 加速运行，不是标准 CPU 串行复现 |
| 3 | **Table 4 快速挑战集** | 2026-07-29 | 6 组 × 15 任务 = 90 | 已跑完；validator 通过 | 只能作描述，不能说显著 |
| 4 | Table 4 早期运行：3,200 条正式跑、n30 pilot、5×25+8×25 | 2026-07-29 及之前 | — | 3,200 条被判无效；其余输出不在本机 | 不能引用 |
| 5 | Experiment 4：机制臂 + Bridge Library 规模 | 2026-10-28 | 计划 8 组 × 800 = 6,400 | 跑到 531/6,400 后停止 | 不能引用 |
| 6 | Mainline 五方法 400 任务过渡消融 | 2026-08-29 | 5 方法 × 400 = 2,000 | 2,000 条记录**全部**是 `runtime_failure` | 无效，不能引用 |

**核心结论**（以第 A 节的最终版为准）

- **三个组件经 Holm 校正后显著**（主线 400 序列 × 5 seed，327 条可分配序列，1,635 对）：
  - 实时入口匹配（Compatibility）：−6.0pp [−8.6, −3.4]，影响最大；
  - 站姿桥接兜底：−5.4pp [−7.8, −3.2]，主要伤长序列；
  - 连续性打分（Continuity）：−2.1pp [−4.0, −0.1]，效应较小。
- **名义状态规划、桥接候选检索、自适应决策**没有测到总体效果。
- **鲁棒性**：0–0.9 m/s 的边界冲击下，CHOREO 在每个强度都显著优于固定站姿桥接（+6.8 ~ +8.9pp）和固定 Hermite（+14.5 ~ +17.6pp）。各方法随扰动的下降幅度没有显著差别；名义状态规划在任何强度下都和 CHOREO 无显著差别。
- **换 Tracker**（Part B B3）：在 HoloMotion 上插入站姿桥接，比直接切换高 13.56pp（p=7×10⁻⁶⁷）。
- **Contact 项从来没有被有效测试过**：在 Table 4 中，候选任务的激活数为 0/57。

---

## A. 最终版：主线 400 序列 × 5 seed 的消融与鲁棒性实验（2026-11-13，已完成）

这次实验把之前分散在不同任务集、不同 seed 数上的对比，统一到主线规定的 400 条序列和 5 个 seed 上，并且和主线结果用**完全相同的协议**。按要求，**Full CHOREO 不再重跑**，直接复用之前衔接实验（实验 3）和 Tracker 实验（实验 1）里的 CHOREO 结果；只新跑以前没有结果的组。

### A.1 共同设置（与复用结果完全一致）

| 项目 | 设置 |
|---|---|
| 任务 | 主线 400 条序列（`experiments/main_table/data/sequence_{2,3,5,8}_prompts.jsonl`，每个长度 100 条） |
| 种子 | 11、23、37、53、71 |
| Tracker | 主线冻结的 Tracker 分配（`outputs/outline_prepared_20261102_v4/assignments.json`，group 0，`sequence_risk_aware`）。400 条中 327 条有 Tracker（GMT 320、FRoM-W1 3、SONIC 2、MimicLite 1、HoloMotion 1），73 条没有可行 Tracker |
| 设备 | CPU，与复用结果一致。GPU 和 CPU 的浮点结果不完全一致，长时间闭环仿真后轨迹会分叉；新组如果用 GPU，和复用的 CPU 结果比较时会混入设备差异 |
| 冻结资源 | `outputs/outline_prepared_20261102_v4` 的 skills / transitions / tasks / harness，原样使用（不做挥手动作映射，与 Part B 一致；含挥手的 12 条序列本来就在 73 条无 Tracker 的序列里） |
| 单条 episode | 与 Part B 完全相同的进程和判定代码（`run_transition_ablation.py episode`，`--no-traces --compact`），超时 900 s |
| 成功判定 | outline 协议（见 1.1 A）：完整执行、无跌倒、跟踪误差 ≤ 0.3 m、所有边界过渡成功 |
| 代码 | 新组用的运行时代码与 Part B（11-10）完全相同：11-10 12:30 之后 `execution_runtime/`、`task_plan/`、`source_adapter/` 没有任何改动；运行器只多了一行“设备可由 job 指定，默认 CPU”。复用的 Full CHOREO 和 0 m/s 基线来自 11-02 的冻结运行，与 11-10 代码之间存在已知的代码版本差异（见 2.2 的说明） |
| 代码一致性保护 | 运行前对上述代码目录、运行器、GMT 权重和 G1 模型做 SHA256 快照；运行中如有改动，调度器自动停止派发 |
| 并行 | 110 个 CPU 进程；机器 1 分钟负载超过 188（共 192 线程）时暂缓派新任务，避免挤占其他用户 |
| 输出 | `${CHOREO_OUTPUTS}/mainline400_reuse_ablation_robustness_20261113_v3/` |
| 代码 | 调度：`scripts/tools/run_mainline400_ablation.py`；统计：`scripts/tools/analyze_mainline400_ablation.py` |

### A.2 实验一：消融（7 行，无扰动）

配对单位：327 条可分配序列 × 5 seed = **1,635** 个 (序列, seed)。同时按论文主表口径给出 SR/2000：73 条无 Tracker 的序列（365 条）计为失败。

| 行 | 改了什么 | 数据来源 |
|---|---|---|
| Full CHOREO | 不改 | **复用**：冻结主线 11-02（实验 1/3 的 CHOREO，1,443/1,635） |
| 名义状态规划（B1a） | `transition_planner.nominal_state_transition: true`：规划过渡时用上一段参考轨迹的名义终点，不用实测状态和接触 | **复用**：Part B 11-10 |
| 无桥接检索（B1b） | `transition_planner.bridge_search_enabled: false`：不检索候选桥接，不兼容时直接走站姿兜底 | **复用**：Part B 11-10 |
| 无自适应决策（B1c） | `transition_planner.adaptive_decision_enabled: false`：保留基础搜索决策，去掉自适应改写 | **复用**：Part B 11-10 |
| 无站姿兜底（B1d） | `transition_planner.stand_fallback_enabled: false`：原本走站姿桥接的边界全部改为强制 Hermite 插值 | **复用**：Part B 11-10 |
| w/o Compatibility | `matching.mode: static`：目标动作入口不再用实时状态做姿态搜索，固定从默认入口帧进入 | **新跑**（与 09-09 打分消融同一开关） |
| w/o Continuity | `transition_planner.ablation_component_switches.motion_continuity_score: false`：帧与桥接排序不用加权代价，按冻结顺序取第一个满足硬阈值的候选 | **新跑**（与 09-09 打分消融同一开关） |

09-09 的第三个组件 w/o Bridge Validation 没有跑：冻结桥接库里的 7 个候选全部已通过验证，关掉验证不会改变任何行为。

**统计方式**：每行对 Full 做配对比较（同一序列、同一 seed）：exact McNemar、按序列聚类并按长度分层的 bootstrap 95% CI、6 个对比的 Holm 校正；另给分长度成功率、跌倒率、边界成功率、过渡窗口跟踪误差。

### A.3 实验二：鲁棒性（4 种方法 × 4 个扰动强度）

**扰动**：每个动作边界前最后 1 s 内的随机时刻，给机器人一次水平速度冲击，方向随机，大小 0 / 0.3 / 0.6 / 0.9 m/s。随机数只由 (20261110, 序列 ID 和 seed, 边界序号) 决定，所以同一 (序列, seed) 在 4 种方法下受到**完全相同**的扰动（与 Part B B2 的扰动序列也相同）。

**任务范围**：分配给 GMT 的 **320 条序列 × 5 seed = 1,600** 个 (序列, seed)。原因：边界前定时冲击只在 GMT runner 里实现，外部 Tracker（FRoM-W1、SONIC 等）会静默忽略它；如果把那 7 条序列放进来，它们实际上没有受到扰动。0 m/s 一栏的复用结果也只取这 1,600 个键。

| 方法 | 过渡方式 | 入口匹配 | 0 m/s 来源 | 0.3 / 0.6 / 0.9 m/s |
|---|---|---|---|---|
| CHOREO | 完整规划器 | 实时姿态搜索 | 复用：冻结主线 CHOREO | 新跑 |
| CHOREO-名义状态（B1a） | 同上，但规划器看不到扰动后的实测状态 | 实时姿态搜索 | 复用：Part B B1a | 新跑 |
| 固定站姿桥接 | 每个边界固定插入 stable_stand_bridge | static | 复用：冻结主线实验 3 | 新跑 |
| 固定 Hermite | 每个边界固定 24 帧 Hermite 插值 | static | 复用：冻结主线实验 3 | 新跑 |

**统计方式**：每个强度下各方法对 CHOREO 做配对比较（McNemar + bootstrap CI），12 个对比做 Holm 校正；另给每种方法从 0 到 0.9 m/s 的成功率下降幅度，以及它比 CHOREO 多降了多少（配对 bootstrap CI）。

### A.4 运行与核验

- 新跑：消融 2 组 × 1,635 + 鲁棒性 12 组 × 1,600 = **22,470 条**；复用 7 组已有结果。
- 2026-11-13 14:57 启动，16:15 跑完，CPU 110 进程，用时 79 分钟。
- 之前的两次尝试保留原样、不计入结果：`..._20261112_v1`（CPU/GPU 测速和一次暴露挥手映射问题的冒烟测试）；`..._20261112_v2`（全部固定 GMT + GPU + 重跑 Full 的设计，在改为复用旧结果后停止，已有 3,268 条正式记录，0 个错误）。

独立核验（全部通过）：

| 检查项 | 结果 |
|---|---|
| 完整性 | 14 个新组的 (序列, seed) 集合与计划完全一致：消融每组 1,635、鲁棒性每组 1,600，0 条重复 |
| 运行错误 | 0 个 runtime error、0 个超时、0 个非零退出码、0 个资源阻塞 |
| 代码版本 | 22,470 条全部来自同一份代码快照；运行中受保护代码没有任何改动 |
| 设备与 Tracker | 全部为 CPU；每条记录的 Tracker 与冻结分配一致 |
| 开关生效 | w/o Compatibility 的 1,635 条有效配置都是 `matching.mode: static`；w/o Continuity 的 4,794 次过渡规划都带 `motion_continuity_score: False` |
| 扰动生效 | 鲁棒性每组记录到的冲击大小与设定一致；消融组 0 次冲击 |
| 复用结果未变 | 7 个复用组的逐条结果摘要与准备阶段记录完全一致 |
| **可复现性** | 新跑的鲁棒性组与 Part B B2（11-10，相同代码、相同扰动）在 4,680 个重叠的 (序列, seed) 上，成功与否、是否跌倒、观测帧数**逐条完全相同**（4,680/4,680） |

**说明**：两个固定基线在每个扰动强度下各有 15 条记录没有发生冲击。原因是这 5 条序列在第一个动作内就跌倒了，没有到达任何边界。这与无扰动时的情况一致：冻结运行里这 15 条同样失败。所以它们不影响对比。

### A.5 实验一结果：消融

配对单位：327 条可分配序列 × 5 seed = 1,635。Δpp 为该组减 Full，6 个对比做 Holm 校正。

| 组 | 来源 | L=2 | L=3 | L=5 | L=8 | SR（可执行） | SR/2000 | 跌倒率 | Δpp vs Full | 95% CI | gains/losses | McNemar p | Holm p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **Full CHOREO** | 复用：冻结主线 | 95.8 | 92.7 | 82.8 | 77.0 | **88.26%** (1,443) | 72.15% | 9.6% | — | — | — | — | — |
| 名义状态规划（B1a） | 复用：Part B | 94.3 | 92.7 | 90.0 | 69.8 | 88.26% (1,443) | 72.15% | 9.3% | 0.00 | [−2.81, +2.81] | 114/114 | 1.000 | 1.000 |
| 无桥接检索（B1b） | 复用：Part B | 95.2 | 89.9 | 82.0 | 82.3 | 88.07% (1,440) | 72.00% | 9.2% | −0.18 | [−2.39, +2.02] | 82/85 | 0.877 | 1.000 |
| 无自适应决策（B1c） | 复用：Part B | 95.8 | 91.0 | 82.2 | 75.1 | 87.28% (1,427) | 71.35% | 9.6% | −0.98 | [−2.51, +0.43] | 30/46 | 0.085 | 0.254 |
| **无站姿兜底（B1d）** | 复用：Part B | 94.7 | 90.3 | 75.2 | 63.3 | **82.87%** (1,355) | 67.75% | 13.9% | **−5.38** | [−7.83, −3.18] | 39/127 | 4.5×10⁻¹² | **2.7×10⁻¹¹** |
| **w/o Compatibility** | **新跑** | 89.5 | 85.7 | 79.5 | 69.5 | **82.26%** (1,345) | 67.25% | 14.1% | **−5.99** | [−8.62, −3.36] | 72/170 | 2.6×10⁻¹⁰ | **1.3×10⁻⁹** |
| **w/o Continuity** | **新跑** | 91.8 | 93.8 | 82.0 | 71.5 | **86.18%** (1,409) | 70.45% | 11.6% | **−2.08** | [−4.04, −0.12] | 55/89 | 0.006 | **0.023** |

SR/2000 按论文主表口径计算：73 条无 Tracker 的序列（365 条记录）计为失败。

**辅助指标**（只统计观测到的前缀）：

| 组 | 边界成功（/5,120） | 序列 MPJPE (m) | 过渡窗口 MPJPE (m) | 过渡窗口速度误差 (m/s) |
|---|---:|---:|---:|---:|
| Full CHOREO | 93.11% | 0.0394 | 0.0313 | 0.164 |
| 名义状态规划（B1a） | 93.22% | 0.0512 | 0.0440 | 0.148 |
| 无桥接检索（B1b） | 94.18% | 0.0403 | 0.0324 | 0.168 |
| 无自适应决策（B1c） | 92.97% | 0.0405 | 0.0319 | 0.166 |
| 无站姿兜底（B1d） | 89.57% | 0.0474 | 0.0364 | 0.229 |
| w/o Compatibility | 89.18% | 0.0464 | 0.0361 | 0.187 |
| w/o Continuity | 91.80% | 0.0405 | 0.0317 | 0.165 |

**分长度配对差**（新跑两组，Δpp [95% CI]）：

| 组 | L=2 | L=3 | L=5 | L=8 |
|---|---|---|---|---|
| w/o Compatibility | −6.3 [−11.6, −1.7] | −7.0 [−12.1, −2.6] | −3.3 [−8.3, +1.5] | −7.5 [−14.4, −0.7] |
| w/o Continuity | −4.0 [−7.6, −1.1] | +1.1 [−1.5, +4.4] | −0.8 [−4.5, +2.8] | −5.6 [−11.8, +0.7] |

**结论**

1. **三个组件经 Holm 校正后显著**：
   - 实时入口匹配（Compatibility）：−6.0pp，是影响最大的组件，且在每个长度上都下降；
   - 站姿兜底：−5.4pp，下降集中在长序列（L5 −7.5pp，L8 −13.8pp）；
   - 连续性打分（Continuity）：−2.1pp，Holm p=0.023，效应较小，CI 上界接近 0。
2. **另外三个机制没有测到总体效果**：名义状态规划、桥接候选检索、自适应决策。名义状态规划改变了 228 对结果（114 胜/114 负），但净效应为 0。
3. 与 09-09 的 130 任务打分消融相比：Compatibility 的结论一致；09-09 中 Continuity 只差 1 个任务、无法检出，这次在 1,635 对上检出了小但显著的效应。

### A.6 实验二结果：鲁棒性

配对单位：分配给 GMT 的 320 条序列 × 5 seed = 1,600。0 m/s 一栏为复用结果。

| 方法 | 0 m/s | 0.3 m/s | 0.6 m/s | 0.9 m/s | 跌倒率 0→0.9 | 下降 0→0.9 (pp) | 比 CHOREO 多降 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CHOREO** | **88.9%** | **85.2%** | **77.5%** | 60.7% | 9.8% → 38.2% | 28.2 [25.4, 31.0] | — |
| CHOREO-名义状态 | 88.9% | 83.7% | 76.8% | **61.8%** | 9.3% → 35.4% | 27.2 [24.0, 30.4] | −1.1 [−4.6, +2.6] |
| 固定站姿桥接 | 80.1% | 77.9% | 70.1% | 53.9% | 16.1% → 44.3% | 26.2 [23.3, 29.2] | −2.1 [−5.0, +1.1] |
| 固定 Hermite | 74.4% | 69.6% | 59.9% | 43.9% | 22.3% → 53.6% | 30.5 [26.6, 34.1] | +2.2 [−2.0, +6.1] |

**同强度下对 CHOREO 的配对比较**（12 个对比做 Holm 校正）：

| 方法 | 0 m/s | 0.3 m/s | 0.6 m/s | 0.9 m/s |
|---|---|---|---|---|
| CHOREO-名义状态 | 0.0 [−2.9, +2.9]，Holm p=1.00 | −1.6 [−4.3, +1.3]，0.59 | −0.7 [−3.6, +2.1]，1.00 | +1.1 [−1.7, +3.7]，1.00 |
| 固定站姿桥接 | **−8.9** [−11.8, −6.3]，4×10⁻²⁰ | **−7.4** [−10.0, −4.7]，3×10⁻¹¹ | **−7.4** [−10.2, −4.4]，4×10⁻⁹ | **−6.8** [−9.8, −3.9]，4×10⁻⁷ |
| 固定 Hermite | **−14.5** [−18.4, −10.8]，3×10⁻⁴⁰ | **−15.6** [−18.9, −12.1]，1×10⁻³⁷ | **−17.6** [−20.8, −14.5]，4×10⁻⁴⁰ | **−16.8** [−19.6, −13.7]，3×10⁻³⁵ |

**过渡窗口速度误差 (m/s)**：

| 方法 | 0 | 0.3 | 0.6 | 0.9 |
|---|---:|---:|---:|---:|
| CHOREO | 0.162 | 0.183 | 0.238 | 0.338 |
| CHOREO-名义状态 | 0.147 | 0.167 | 0.219 | 0.310 |
| 固定站姿桥接 | 0.182 | 0.204 | 0.260 | 0.373 |
| 固定 Hermite | 0.283 | 0.316 | 0.409 | 0.528 |

**结论**

1. **CHOREO 在每个扰动强度下都显著优于两个固定基线**：比固定站姿桥接高 6.8–8.9pp，比固定 Hermite 高 14.5–17.6pp，12 个对比中这 8 个经 Holm 校正后全部显著。
2. **四种方法随扰动增强的下降幅度没有显著差别**（都在 26–31pp，相对 CHOREO 的差都跨 0）。也就是说，CHOREO 的优势是在每个强度上都保持一个稳定的领先，而不是“越扰动领先越多”。
3. **名义状态规划在任何强度下都和 CHOREO 没有显著差别**。因此“用实测状态规划过渡能提高抗扰动能力”在这个实验里**没有得到支持**。
4. 和 Part B B2（5 动作、96 条序列）相比：这次覆盖 2/3/5/8 全部长度，样本量约为 3.3 倍；固定站姿桥接在 0.6 和 0.9 m/s 下的劣势，从 Part B 里的“边缘/不显著”变成了显著。

### A.7 局限

1. **复用结果的代码版本**：Full CHOREO 和两个固定基线的 0 m/s 结果来自 11-02 的冻结运行；B1a–B1d 和本次新跑的组用的是 11-10 的代码。11-10 代码在 Full 默认开关下没有重跑，所以各组对 Full 的差异中可能混有少量代码版本差异。参考：smoke 中 20 个相同键上，B1c 与冻结结果完全一致，B1a、B1b 各少 1 条。
2. **消融只覆盖 327 条可分配序列**：73 条没有可行 Tracker，所有组都无法执行。SR/2000 按论文主表口径把它们计为失败。
3. **鲁棒性只覆盖 320 条 GMT 序列**：边界冲击只在 GMT runner 里实现。
4. **扰动形式单一**：每个边界前只有一次水平速度冲击，没有测试持续推力、地面摩擦或模型参数扰动。
5. **成功阈值 0.3 m 没有经过独立校准**；全部是 MuJoCo 仿真，没有真机结果。

### A.8 结果文件

`${CHOREO_OUTPUTS}/mainline400_reuse_ablation_robustness_20261113_v3/results/`：
- `ablation_table.md`、`robustness_table.md`：两张主表；
- `summary.json`：全部计数、分长度结果、配对检验、置信区间、决策分布和辅助指标；
- `per_arm.csv`：每组一行的汇总。

复算命令：

```bash
${CHOREO_HOME}/jingwen/anaconda3/envs/choreo/bin/python scripts/tools/analyze_mainline400_ablation.py \
  --run-root ${CHOREO_OUTPUTS}/mainline400_reuse_ablation_robustness_20261113_v3
```

---

## 1. 通用口径

### 1.0 任务集：都来自同一个 400 条序列库

**序列库**

- 文件：`experiments/main_table/data/sequence_{2,3,5,8}_prompts.jsonl`，每个长度 100 条，共 400 条。
- 每条包含 `task_id`（例如 `sequence_2_000_v0`）、自然语言 prompt 和 `gold_action_ids`。
- 所有消融实验的 task ID 和 prompt 都来自这个库，没有用库外的任务。

**实际执行的动作序列**

- 实际执行的不是 gold 标签本身，而是冻结规划器把 prompt 解析成具体动作 ID 的结果。例如，gold 中的 `jog_forward` 对应执行时的 `0011_normal_jog3_stageii`，`horse_squat` 对应 `rl_horse_squat`。
- 1,800 个动作位置中，只有 586 个与 gold 字面相同，因为 gold 用的是抽象名称。
- 各实验执行的动作序列完全一致，已逐条核对：
  - Part B 与 Experiment 4 使用同一份 `tasks.json`；
  - 打分消融 130/130、Table 4 90/90、Mainline 2,000/2,000 的规划结果都与这份 `tasks.json` 相同。

**各实验用了哪些任务**

| 实验 | 用了 400 条中的哪些 | 选取方式 |
|---|---|---|
| 主表实验 1/3（含 72.15%） | 400 条 × 5 种子 | 全集 |
| Part B B1 | 327 条 | 冻结 Tracker 分配中有可行 Tracker 的任务 |
| Part B B2 | 100 条 5 动作（96 条可执行） | 全部 5 动作序列 |
| Part B B3 | 400 条（388 条可执行） | 全集 |
| 打分消融 | 130 条（20/26/36/48） | `fair_transition_tasks_130.json`：Table 3 v7 的失败任务 + 每个长度 16 个对照，**不是随机抽样** |
| Table 4 快速挑战集 | 15 条 8 动作 | 从 sequence_8_025 ~ 8_099 中按机制激活挑选 |
| Table 4 早期运行 | 400 / 30 / 50 条 | 依次为：全集；按长度分层的 30 条（8/8/7/7）；sequence_5_000 ~ 024 加 sequence_8_000 ~ 024 |
| Experiment 4 | 400 条（实际只跑到 531 条，覆盖 L2/L3/L5） | 全集 |
| Mainline 五方法 | 400 条 | `fair_transition_tasks_400.json`（`all_frozen_multiaction_tasks`） |

### 1.1 两套成功判定

仓库里有两套运行器，成功判定不同。**不同协议的数字不能直接比较。**

**A. outline 协议**

- 使用范围：Part B，以及主表实验 1/3（`outline_prepared_20261102_v4`）。
- 实现：`execution_runtime/validation/sequence_execution.py` 中的 `SequenceCapture.evaluate`。

一条序列成功，需要同时满足以下四条：

1. **完整执行**：实际执行的技能段在数量和顺序上都与请求动作一致，并且所有段都成功。
2. **没有跌倒**：从未出现“骨盆高度 < 0.2 m 或躯干倾角 > 120°”连续达到 5 个控制帧（50 Hz 下为 0.1 s）的情况；同时，任何段的失败原因都不包含 fall/fell。
3. **tracking_pass**：所有有效帧（技能段 + 过渡段）的跟踪误差最大值 ≤ 0.3 m。这个阈值没有经过独立校准。
4. **每个边界的 `transition_success` 都为真**。边界成功要求：
   - 有尝试，且没有被拒绝；
   - 进入了正确的目标动作；
   - 从边界开始到目标入口帧之间没有跌倒；
   - 入口帧误差 ≤ 0.3 m；
   - 中间插入的过渡段全部成功。

跟踪误差的定义：以根部为原点，计算各刚体的位置误差并取平均，即逐帧的 root-relative MPJPE。

**B. Table 3 / `final_93p8` 协议**

- 使用范围：打分消融、Table 4、Mainline 五方法消融。
- 实现：`experiments/transition/run.py`。

判定规则如下：

- **序列成功**同时要求：
  - 执行的技能数等于请求的动作数；
  - 每个动作都执行成功；
  - 每个边界的 `switch_success` 都为真。
- **`switch_success`**：`target_correct`（进入的是正确的目标动作）且 `transition_success`（过渡段成功）。
- **跌倒**：失败原因为 `fell`、`fall_detected` 或 `persistent_fall`。打分消融中，persistent fall 指连续 25 个控制帧，即 0.5 s。
- **Continue SR**：切换后目标动作继续执行且持续 ≥ 1.0 s 的边界比例。分母是全部计划边界。

### 1.2 分母与排除规则

- **Part B**
  - `status == blocked` 的 trial 不计入 SR 分母，但原始记录保留。这类 trial 是冻结 3102 资产范围内缺少动作资产造成的资源失败。
  - B1 会先按冻结的 Tracker 分配过滤任务：73 个任务没有可行 Tracker，因此被排除。所以 B1 每组的分母是 327 × 5 = **1,635**，而不是 plan.json 里名义上的 2,000。
- **主表的 72.15%**
  - 用的是全部 2,000 条，未分配 Tracker 的 365 条按失败计入。
  - 因此 B1 参照的 **88.26% = 1,443/1,635** 与主表的 **72.15% = 1,443/2,000** 是同一批成功数，只是分母不同，**不能放在一起比较**。
- **打分消融**
  - 130 个任务全部计入，没有任何排除：资源失败和运行时失败都是 0。
  - Switch SR 的分母是全部计划边界，共 552 个（20×1 + 26×2 + 36×4 + 48×7）。未到达的边界按失败计。
- **Table 4**
  - 资源类失败从 SR 分母中排除，包括缺少冻结轨迹、MemoryError、权限错误等。
  - Fall Rate 的分母是全部 episode。
  - False Acceptance 的分母是被规划器接受（插值或桥接）的边界数。

### 1.3 配对统计

适用于 Part B，以及本文对打分消融做的复算。

- **配对方式**：同一个 (task, seed) 在两组中都可执行时，组成一对。
- **Exact McNemar 双侧检验**：只看不一致的配对。
  - gains：变体成功、参照失败；
  - losses：参照成功、变体失败。
- **Bootstrap 95% CI**：
  - 2,000 次重抽样，seed 为 20261022；
  - 按序列长度分层，在每层内有放回地抽任务；
  - 同一任务的 5 个种子一起抽，即按任务聚类；
  - Δpp = 变体成功率 − 参照成功率。
- **多重比较**：`analyze_ablation_full.py` 没有做多重比较校正。本文检查过：按组内比较数做 Bonferroni 校正后，第 2、3 节列出的显著结论**都不变**。

### 1.4 过渡质量指标

适用于 Table 3、Table 4 和打分消融。

| 指标 | 定义 |
|---|---|
| Δq (rad) | 在每个边界上，对相邻执行段的每条接缝（源技能 → 桥接段 → 目标技能）计算实际 MuJoCo 关节位置跳变 mean\|q_right[0] − q_left[−1]\|，即 23 个关节的平均；取该边界内各接缝的最大值，再对所有已尝试边界求平均 |
| Δq̇ (rad/s) | 方法同上，对接缝两侧的有限差分关节速度计算跳变 |
| Root Position / Velocity Jump | 接缝两侧根部位置 / 速度的欧氏距离跳变，取最大值 |
| Contact Change Rate | 接缝两侧双脚接触状态的变化比例，取平均 |
| Mean Jerk (rad/s³) | 边界轨迹上关节位置三阶差分除以 dt³，取绝对值平均 |
| Foot Slip (m/s) | 脚在相邻两帧都处于接触时的水平移动速度，取平均 |
| False Acceptance | 被规划器接受（插值或桥接）但最终切换失败的边界数，除以被接受的边界数 |

Part B 的辅助指标由本文复算。

- 计算方式：先取每条 episode 的 `metrics.*`，再在可执行 episode 上求平均。
- 只统计已经观测到的前缀。
- 过渡窗口：从边界开始前 0.2 s，到进入目标动作后 0.2 s。
- 局限：早跌倒的 episode 只有很短的前缀，所以 MPJPE 类指标**只能作为辅助描述**。

---

## 2. Part B 过渡消融（2026-11-10，当前主要证据）

### 2.1 共同设置

| 项目 | 设置 |
|---|---|
| 冻结资源 | `outputs/outline_prepared_20261102_v4`（协议 `outline_20261102_v1`，commit `bc1056e`）。每组复制同一份 `skills.yaml`、`transitions.yaml`、`tasks.json`、`assets.json`，只在 `harness.yaml` 上叠加该组的覆盖项 |
| 任务 | 冻结 prompt bank 中的 400 个多动作任务，长度 2/3/5/8 各 100 个 |
| 种子 | 11、23、37、53、71，每个任务跑 5 次 |
| 运行方式 | 每个 trial 一个独立进程，使用 2026-11-10 的当前运行时代码；CPU，torch 单线程；每组 20 个 shard 并行；使用 `--no-traces --compact`，不保存逐帧轨迹 |
| 固定参数 | 初始速度扰动 0.03 m/s；成功阈值 0.3 m；边界半窗口 0.2 s |
| 候选桥接（7 个） | at_ease_then_step_back、crouchwalk_bridge、fighting_ready_stance、jolt_then_stand_tall、rl_stabilize_stand、stable_stand_bridge、step_back_right_face_right_diagonal |
| 时间线 | 10:06 准备；上午完成 smoke（每组 20 条，种子 11，单独存放，不计入正式结果）；12:35:44 开始正式运行，18:20:19 `ALL_DONE`；18:22 生成 `full_report.json` |
| 代码 | 运行：`scripts/tools/run_transition_ablation.py`；统计：`scripts/tools/analyze_ablation_full.py` |
| 运行质量 | 0 条 runtime error；blocked 只出现在 B2/B3，原因都是资源缺失 |

### 2.2 B1：机制消融（无扰动，按 Tracker 分配）

**目的**：在不加扰动、正常 Tracker 分配的条件下，每次关掉 CHOREO 过渡规划器（`adaptive_v1`）的一个机制，观察完整序列成功率的变化。

**设置**

- **Tracker**：按冻结分配（group 0，`sequence_risk_aware` 规则），每条序列固定一个 Tracker。
  - 可分配的 327 个任务中：GMT 320 个、FRoM-W1 3 个、SONIC 2 个、MimicLite 1 个、HoloMotion 1 个。
  - 也就是说，**B1 实际上约 98% 是 GMT**。
- **排除**：73 个任务没有可行 Tracker，被排除。按长度 L2/L3/L5/L8 分别为 5/9/20/39 个。
- **规模**：每组 327 × 5 = 1,635 条。
- **参照**：冻结运行 `outline_prepared_20261102_v4` 中 adaptive 方法（即 Full CHOREO）在相同 (task, seed) 上的记录。

**组别区别**

| 组 | 配置开关（`transition_planner.*`） | 实际改变了什么 |
|---|---|---|
| 参照：Full CHOREO | 冻结运行 | 实时状态规划 + 桥接候选检索 + 自适应决策 + stand bridge 兜底 |
| **B1a** 名义状态 | `nominal_state_transition: true` | 规划过渡时不使用实测的机器人状态和接触信息，改用上一段参考轨迹的名义终点；重新锚定也使用名义终点 |
| **B1b** 无桥接检索 | `bridge_search_enabled: false` | 不检索桥接候选。源/目标边界直接兼容时做 Hermite 插值，不兼容时直接退到 stand bridge 兜底 |
| **B1c** 无自适应决策 | `adaptive_decision_enabled: false` | 保留基础搜索给出的决策（桥接或插值），去掉自适应改写：不再把低风险桥接改成 Hermite（总代价 < 0.70），也不再把低代价的 reject 改成 Hermite（代价 < 0.60 或满足姿态规则）。只有 reject 仍会被兜底 |
| **B1d** 无 stand 兜底 | `stand_fallback_enabled: false` | 去掉站姿桥接兜底：所有原本要退到 stand bridge 的边界，都改为强制 Hermite 插值 |

**结果：成功率**

分母为可执行 episode；括号内为成功数/可执行数。各组的分长度数字均为复算。

| 组 | L=2 | L=3 | L=5 | L=8 | 总体 SR | 跌倒（率） |
|---|---:|---:|---:|---:|---:|---:|
| 参照 Full CHOREO | 95.79% (455/475) | 92.75% (422/455) | 82.75% (331/400) | 77.05% (235/305) | **88.26%** (1,443/1,635) | 157 (9.60%) |
| B1a 名义状态 | 94.32% (448/475) | 92.75% (422/455) | 90.00% (360/400) | 69.84% (213/305) | 88.26% (1,443/1,635) | 152 (9.30%) |
| B1b 无桥接检索 | 95.16% (452/475) | 89.89% (409/455) | 82.00% (328/400) | 82.30% (251/305) | 88.07% (1,440/1,635) | 150 (9.17%) |
| B1c 无自适应决策 | 95.79% (455/475) | 90.99% (414/455) | 82.25% (329/400) | 75.08% (229/305) | 87.28% (1,427/1,635) | 157 (9.60%) |
| B1d 无 stand 兜底 | 94.74% (450/475) | 90.33% (411/455) | 75.25% (301/400) | 63.28% (193/305) | **82.87%** (1,355/1,635) | 227 (13.88%) |

**结果：与参照的配对比较**

共 1,635 对；结果来自 `full_report.json`，已复算核对。

| 组 | gains / losses | 净变化 | Δpp | 95% CI | McNemar p |
|---|---:|---:|---:|---|---:|
| B1a | 114 / 114 | 0 | 0.00 | [−2.81, +2.81] | 1.000 |
| B1b | 82 / 85 | −3 | −0.18 | [−2.39, +2.02] | 0.877 |
| B1c | 30 / 46 | −16 | −0.98 | [−2.51, +0.43] | 0.085 |
| **B1d** | 39 / 127 | **−88** | **−5.38** | **[−7.83, −3.18]** | **4.5×10⁻¹²** |

**各组在边界上实际做了什么**

统计对象为已尝试的边界，来自 `full_report.json` 的 `switch_checks`；参照组为复算。

| 组 | 已尝试边界 | 桥接 | 插值 | 主要原因 |
|---|---:|---:|---:|---|
| 参照 Full | 4,879 | 3,494 | 1,385 | stand 兜底 3,494；reject→Hermite 920；边界直接兼容 403；低风险 Hermite 62 |
| B1a | 4,852 | 2,563 | 2,289 | stand 兜底 2,563；reject→Hermite 1,240；边界直接兼容 864；低风险 Hermite 185 |
| B1b | 4,917 | 4,532 | 385 | 所有桥接都是 stable_stand_bridge（4,532/4,532）；其余为直接兼容的插值 |
| B1c | 4,872 | 4,473 | 399 | stand 兜底 4,414；经由桥接库到达目标 59；边界直接兼容 399 |
| B1d | 4,696 | 0 | 4,696 | 因兜底关闭而强制 Hermite 3,344；reject→Hermite 897；边界直接兼容 396；低风险 Hermite 59 |

**辅助指标**

本表为复算，只统计观测到的前缀。

| 组 | 序列 MPJPE (m) | 过渡窗口 MPJPE (m) | 过渡窗口速度误差 (m/s) |
|---|---:|---:|---:|
| 参照 Full | 0.0394 | 0.0313 | 0.164 |
| B1a | 0.0512 | 0.0440 | 0.148 |
| B1b | 0.0403 | 0.0324 | 0.168 |
| B1c | 0.0405 | 0.0319 | 0.166 |
| B1d | 0.0474 | 0.0364 | 0.229 |

**解读**

1. **B1d 是唯一显著的消融。**
   - 总体下降 5.38pp，损失集中在长序列：L5 下降 7.5pp，L8 下降 13.8pp。
   - 跌倒次数从 157 增加到 227。
   - 在 Full CHOREO 中，72%（3,494/4,879）的已尝试边界最终走的是 stand 兜底，所以这是当前系统真正承重的机制。
2. **B1b（不检索桥接候选）总体只少了 3 条。**
   - 这一组所有桥接都退化成 stable_stand_bridge。
   - 按长度看，L3 下降 2.9pp，L8 上升 5.2pp，但没有做分长度检验。
   - 结论只能是：在当前候选库下，检索到的非站姿桥接对成功率没有净贡献。**不能据此说“桥接没用”**，因为兜底桥接仍然在起作用。
3. **B1c（去掉自适应改写）**下降 0.98pp，p=0.085，只是趋势，不显著。
4. **B1a（名义状态）的总成功数与参照完全相同（1,443）。**
   - 但有 228 对结果发生互换（114 胜 / 114 负）：L5 上升 7.25pp，L8 下降 7.21pp。
   - 序列 MPJPE 从 0.039 m 升到 0.051 m。
   - 它改变了哪些序列能成功，但没有净效应。

**注意：参照存在代码版本差异。**

- 参照是 11-02 冻结运行的记录，而 B1 四组用的是 11-10 的当前代码。
- 代码注释声称这些开关的默认值等价于生产规划器，但本轮**没有用同一份代码重跑 Full CHOREO**。
- smoke 在 20 个相同 key 上的对比：B1c 与冻结结果完全一致；B1a、B1b 各少 1 条；B1d 少 2 条。
- B1a/B1b 与参照几乎一致，侧面说明代码漂移不大，但这不是严格的对照。

### 2.3 B2：扰动鲁棒性（GMT，5 动作序列）

**目的**：在边界附近给机器人一个水平速度冲击，比较不同过渡方法的鲁棒性。

**设置**

- **Tracker**：全部固定为 GMT，不走分配。
- **任务**：只用 5 动作序列，100 个任务 × 5 种子 = 每组 500 条。
- **排除**：4 个任务（sequence_5_015、075、085、092_v0）因冻结资产缺失被 blocked，所以每组可执行 **480 条**，计划边界 1,920 个。
- **扰动**（`orchestrator._boundary_perturbation_spec`）：
  - 每个边界施加一次，类型为 `velocity`；
  - 时刻在边界前那段动作的最后 ≤ 1 s 内均匀随机；
  - 方向在水平面内均匀随机；
  - 大小为 **0.3 / 0.6 / 0.9 m/s** 三档。
- **配对**：随机数由 (20261110, crc32(序列ID|种子), 边界序号) 决定，与方法无关。因此四种方法在同一 trial 上受到**完全相同的扰动**，可以做配对比较。

**组别区别**

4 种方法 × 3 个强度 = 12 组。

| 方法 | 过渡方式 | 目标入口匹配 |
|---|---|---|
| choreo | 完整 CHOREO 规划器：实时状态 + 检索 + 自适应 + stand 兜底 | 正常（实时匹配） |
| B1a | 同 choreo，但用名义状态规划。扰动仍然作用在机器人上，只是规划器看不到 | 正常 |
| fixed_stand_bridge | 每个边界固定插入 stable_stand_bridge，取其最后 ≤ 120 帧 | **static** |
| fixed_hermite | 每个边界固定做 24 帧 Hermite 插值 | **static** |

两个固定基线同时改了过渡方式和入口匹配（static）。因此它们与 choreo 的差是**整套方法的差**，不是单一机制的差。

**结果**

SR 分母均为 480。Δ 为相对同强度下的 choreo，配对 480 对。

| 强度 | 方法 | SR | 跌倒（率） | Δpp vs choreo | 95% CI | McNemar p |
|---|---|---:|---:|---:|---|---:|
| 0.3 | **choreo** | **66.46%** (319) | 82 (17.08%) | — | — | — |
| 0.3 | B1a | 67.92% (326) | 87 (18.12%) | +1.46 | [−4.38, +7.29] | 0.555 |
| 0.3 | fixed_stand_bridge | 60.21% (289) | 112 (23.33%) | **−6.25** | [−11.25, −1.67] | **0.0021** |
| 0.3 | fixed_hermite | 56.46% (271) | 138 (28.75%) | **−10.00** | [−15.83, −4.38] | **3.5×10⁻⁶** |
| 0.6 | **choreo** | **57.71%** (277) | 131 (27.29%) | — | — | — |
| 0.6 | B1a | 57.92% (278) | 128 (26.67%) | +0.21 | [−5.21, +6.04] | 1.000 |
| 0.6 | fixed_stand_bridge | 53.13% (255) | 160 (33.33%) | −4.58 | [−9.79, +0.42] | 0.051 |
| 0.6 | fixed_hermite | 42.08% (202) | 232 (48.33%) | **−15.63** | [−21.04, −10.20] | **2.3×10⁻¹⁰** |
| 0.9 | **choreo** | 39.79% (191) | 240 (50.00%) | — | — | — |
| 0.9 | B1a | 42.71% (205) | 221 (46.04%) | +2.92 | [−2.92, +8.54] | 0.288 |
| 0.9 | fixed_stand_bridge | 37.71% (181) | 254 (52.92%) | −2.08 | [−6.67, +2.71] | 0.426 |
| 0.9 | fixed_hermite | 26.04% (125) | 319 (66.46%) | **−13.75** | [−18.96, −8.33] | **2.3×10⁻⁷** |

**辅助指标：过渡窗口速度误差 (m/s)**

本表为复算。

| 强度 | choreo | B1a | fixed_stand_bridge | fixed_hermite |
|---|---:|---:|---:|---:|
| 0.3 | 0.188 | 0.167 | 0.203 | 0.319 |
| 0.6 | 0.226 | 0.213 | 0.260 | 0.426 |
| 0.9 | 0.323 | 0.299 | 0.365 | 0.541 |

**解读**

1. **Fixed Hermite 在三个强度下都显著差于 CHOREO**，差距为 −10.0、−15.6、−13.8pp，p ≤ 3.5×10⁻⁶。它的跌倒率最高达到 66.5%。
2. **Fixed stand bridge 的劣势随扰动增强而缩小**：
   - 0.3 m/s：显著更差，p=0.002；
   - 0.6 m/s：处于显著性边缘，p=0.051；
   - 0.9 m/s：没有差别。
3. **B1a 在三个强度下都略高于 CHOREO**，但置信区间都跨过 0。因此，**“实时状态规划能提升抗扰动能力”目前没有证据支持**，但也不能说它更差。
4. CHOREO 本身随扰动增强，成功率从 66.5% 降到 39.8%，跌倒率从 17.1% 升到 50.0%。

### 2.4 B3：换 Tracker 验证桥接机制（HoloMotion）

**目的**：换一个 Tracker，检查“插入站姿桥接”这一机制的收益是否依赖 GMT。

**设置**

- **Tracker**：全部固定为 HoloMotion。
- **任务**：400 个任务 × 5 种子 = 每组 2,000 条。
- **排除**：12 个任务（L2/L3/L5/L8 分别为 1/1/4/6 个）因资产缺失被 blocked，每组可执行 **1,940 条**。

**组别区别**

- **direct**：不插入任何过渡段，直接切换到下一个动作。
- **fixed_stand_bridge**：每个边界插入 stable_stand_bridge。
- 两组都使用 static 入口匹配。
- **注意：B3 不包含 CHOREO 规划器本身。**它检验的是“桥接机制”，不是完整的 CHOREO。

**结果**

各长度数字为复算，分母为可执行 episode。

| 方法 | L=2 | L=3 | L=5 | L=8 | 总体 SR | 跌倒（率） |
|---|---:|---:|---:|---:|---:|---:|
| direct | 78.99% (391/495) | 77.58% (384/495) | 63.13% (303/480) | 57.02% (268/470) | 69.38% (1,346/1,940) | 590 (30.41%) |
| fixed_stand_bridge | 85.45% (423/495) | 84.65% (419/495) | 83.54% (401/480) | 77.87% (366/470) | **82.94%** (1,609/1,940) | 331 (17.06%) |
| 差值 | +6.46pp | +7.07pp | +20.42pp | +20.85pp | **+13.56pp** | −259 次 |

**配对检验**：274 胜 / 11 负，Δ=+13.56pp，95% CI [10.67, 16.81]，McNemar p=7.0×10⁻⁶⁷。

**辅助指标**（复算）：

| 指标 | direct | fixed_stand_bridge |
|---|---:|---:|
| 序列 MPJPE (m) | 0.0822 | 0.0553 |
| 过渡窗口 MPJPE (m) | 0.0674 | 0.0441 |
| 过渡窗口速度误差 (m/s) | 0.576 | 0.187 |

**解读**

- 站姿桥接把跌倒次数从 590 降到 331。
- 收益随序列变长而明显增大：L2 为 +6.5pp，L5/L8 约为 +20pp。
- 这说明“插入站姿桥接”的收益不是 GMT 特有的。

### 2.5 Part B 的局限

1. **没有独立 validator**，只有 `analyze_ablation_full.py` 生成的 `full_report.json`。本文复算了全部计数和 B1 的配对结果，与报告一致。
2. B1 的参照来自 11-02 的冻结运行，不是用同一份代码重跑的结果（见 2.2）。
3. 覆盖范围有限：
   - B1 只覆盖可分配 Tracker 的 327 个任务，约 98% 是 GMT；
   - B2 只有 L=5 + GMT；
   - B3 只有 HoloMotion，并且不包含 CHOREO。
4. 成功阈值 0.3 m 没有经过独立校准。
5. 正式运行没有保存逐帧轨迹（`--no-traces`），只保留了汇总指标和边界记录。

---

## 3. 打分与验证组件消融（2026-09-09）

**目的**：在冻结的 `final_93p8_v1` 主线协议上，分别关掉论文里的三个组件：motion-continuity score、controller-compatibility score、bridge validation。

**设置**（协议 `final_93p8_scoring_validation_ablation_v1`）

| 项目 | 设置 |
|---|---|
| 基础协议 | `experiments/transition/config/final_93p8_v1.yaml`。每组是一个 wrapper，运行器会拒绝开关差异之外的任何改动 |
| 任务 | `fair_transition_tasks_130.json`：从 400 条序列库中选出 130 个任务，L2/L3/L5/L8 分别为 20/26/36/48。来源是“Table 3 v7 的失败任务 + 每个长度 16 个对照”；按此推算，约 66 个是 v7 的失败任务。`final_93p8_v1` 协议只接受这个任务清单 |
| 种子 | 20260726，每个任务只跑 1 次 |
| 规划 | `TaskPlanAgent` + `FrozenOntologyPromptPlanner`；live planner 调用 0 次；gold 动作只在执行后用于评估 |
| Tracker | 冻结的 `gmt_g1`（checkpoint sha `bf965da7…`），关闭 tracker-aware 路由 |
| 其他 | 插值 24 帧；persistent fall 为 25 帧（0.5 s）；关闭可执行恢复；0 次测试时梯度更新；各组初始状态哈希一致 |

**组别区别**

| 组 | 开关 | 实际改变 |
|---|---|---|
| Full CHOREO | 全开 | — |
| w/o Continuity | `motion_continuity_score=false` | 规划器在帧和桥接排序、阈值改写中不再使用加权代价，即 `_components` / `_weights` / `_best_match` 与桥接的 entry+exit cost；硬阈值全部保留；改为按冻结窗口和候选顺序确定性地选择（桥接排序仍保留时长惩罚） |
| w/o Compatibility | `controller_compatibility_score=false` | `MotionMatcher` 不再用实时 MuJoCo/GMT 状态做入口姿态搜索（`_pose_search_select` / `_pose_score`），改用 static 路径和冻结的默认入口帧；**规划器的硬兼容阈值不变** |
| w/o Bridge Validation | `bridge_validation=false` | 候选列表、打分和生成不变，但跳过 `rejection_reason` 以及注册表的 single_skill / stand_transition 门；未注册或不可读的动作仍然直接失败 |

**执行情况**

- smoke 通过：使用 sequence_2_001_v0 和 sequence_8_000_v0 两个任务；其中 w/o Compatibility 在 8_000 上跌倒。
- CPU 串行正式跑在 full_choreo 第 17 条时被停止。这部分记录保留，但不计入结果。
- 改为经用户授权的 CUDA 运行：
  - 前 393 条在 cuda:7 上四组并行；
  - 剩余 127 条在 GPU 6/7 上 16 路按任务并行，时间为 20:38–20:49。
- validator 结论为 `passed_with_user_authorized_execution_deviation`：
  - 跨组的任务、prompt、资产、初始状态一致；
  - 0 个资源错误、0 个运行时错误、0 个 trace 哈希错误；
  - w/o Compatibility 有 1 条因早跌倒没有 trace，已保留为失败。

**结果**

括号内为成功数/总数。

| 组 | L=2 | L=3 | L=5 | L=8 | 总体 | Switch SR | 跌倒（率） | Continue SR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full CHOREO | 100% (20/20) | 96.2% (25/26) | 88.9% (32/36) | 95.8% (46/48) | 94.6% (123/130) | 97.1% (536/552) | 7 (5.4%) | 85.3% |
| w/o Continuity | 100% (20/20) | 92.3% (24/26) | 88.9% (32/36) | 95.8% (46/48) | 93.8% (122/130) | 96.7% (534/552) | 8 (6.2%) | 85.9% |
| **w/o Compatibility** | 95.0% (19/20) | 88.5% (23/26) | 86.1% (31/36) | **75.0% (36/48)** | **83.8% (109/130)** | **90.6% (500/552)** | **21 (16.2%)** | 88.4% |
| w/o Bridge Validation | 100% (20/20) | 96.2% (25/26) | 88.9% (32/36) | 95.8% (46/48) | 94.6% (123/130) | 97.5% (538/552) | 7 (5.4%) | 85.9% |

| 组 | Δq (rad) | Δq̇ (rad/s) | Mean Jerk (rad/s³) | Foot Slip (m/s) | Root Pos Jump (m) | Root Vel Jump (m/s) | Contact Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full CHOREO | 0.0162 | 1.118 | 312.9 | 0.0571 | 0.0086 | 0.218 | 0.0569 |
| w/o Continuity | 0.0177 | 1.325 | 326.6 | 0.0609 | 0.0103 | 0.257 | 0.0545 |
| w/o Compatibility | 0.0166 | 1.168 | 324.2 | 0.0558 | 0.0087 | 0.215 | 0.0690 |
| w/o Bridge Validation | 0.0161 | 1.124 | 312.6 | 0.0568 | 0.0085 | 0.220 | 0.0541 |

**配对比较**

由本文从 merged `raw_trials.jsonl` 复算，原始结果中没有这一项。共 130 对。

| 组 | gains / losses | 净变化 | McNemar p |
|---|---:|---:|---:|
| w/o Continuity | 3 / 4 | −1 | 1.000 |
| **w/o Compatibility** | 5 / 19 | **−14** | **0.0066** |
| w/o Bridge Validation | 1 / 1 | 0 | 1.000 |

**与历史 Full 的对比**

本轮 Full 为 123/130：

- 历史增量记录为 124/130；
- 最近一次 CPU 正式运行（`outputs_final_93p8_stable_exit_strategy_full130_cpu_20260826`）为 125/130，Switch SR 542/552，跌倒 5/130。

也就是说，**Full 本身在不同次运行之间会相差 1–2 个任务**，这和 Continuity、Bridge Validation 两组与 Full 的差距在同一量级。

与论文 Full 行的对比：

| 指标 | 本次 | 论文 |
|---|---:|---:|
| 2-Action SR | 100% | 100% |
| 3-Action SR | 96.2% | 100% |
| 5-Action SR | 88.9% | 91.7% |
| 8-Action SR | 95.8% | 93.8% |
| Switch SR | 97.1% | 96.7% |
| Fall Rate | 5.4% | 4.6% |
| Δq | 0.0162 | 0.017 |

**解读**

1. **Compatibility（实时入口匹配）是影响最大的组件。**
   - 8 动作成功率下降 20.8pp；
   - 跌倒次数从 7 增加到 21；
   - 配对检验 p=0.0066，做 Bonferroni 校正（×3）后仍然显著。
2. **Continuity 打分**只让少数平滑性指标略微变差（Δq̇ 从 1.12 到 1.33，root 速度跳变从 0.218 到 0.257），对成功率没有可检测的影响。
3. **Bridge Validation 在这 130 个任务上没有可测到的影响**。这只能说明这批任务中被它拒绝的候选很少，不能说明它没有用。
4. w/o Compatibility 的 Continue SR 反而更高，本文没有分析原因。

**局限**

- 单种子，只有 130 个任务。
- 这 130 个任务以旧版失败任务为主，主线协议又是围绕这个清单冻结的，所以 Full 的 94.6% **不能代表 400 条全集上的成功率**。组间差异只代表在这批任务上的情况。
- CUDA 加速、混合并行，不是标准的 CPU 串行复现。
- 原始结果中没有配对检验或置信区间，上面的 p 值是本文复算的。

---

## 4. Table 4 快速挑战集（2026-07-29）及早期运行

### 4.1 运行器与 8 个变体的定义

运行器是 `experiments/ablation/run.py`（小写目录），记录和输出在 `experiments/Ablation/`（大写目录）。所有变体共用同一个桥接库（`CURATED_BRIDGE_POOL`），并使用旧版**基于参考轨迹的 pair 规划**：每个 (from, to) 动作对只规划一次并缓存；只有拒绝后的回退会用到实时状态。

| 变体 | 开关 | 实际改变 |
|---|---|---|
| CHOREO Full | 全开 | — |
| w/o Boundary-Window Matching | `boundary_window=False` | 不再在入口/出口窗口内搜索，入口固定为 `default_start_frame`，出口固定为 `default_end_frame−1` |
| w/o Velocity Term | `velocity=False` | 代价中的 joint_velocity、root_linear_velocity、root_angular_velocity 三项置 0 |
| w/o Contact Term | `contact=False` | 代价中的 foot_contact 项置 0 |
| Interpolation Only（论文标签为 w/o Bridge Retrieval） | `adaptive_bridge=False` | 只尝试源/目标的直接边界配对；不兼容时直接 reject |
| w/o Bridge Validation | `bridge_validation=False` | 跳过拒绝名单和验证门：同一候选库中原本被拒绝或未通过验证的桥接，只要已注册且能加载，也可以使用 |
| w/o Safe Rejection | `safe_rejection=False` | 被拒绝的动作对改为 Hermite 回退（未在快速集中运行） |
| w/o Runtime Recovery | `runtime_recovery=False` | 关闭可执行恢复（未在快速集中运行） |

**Transition parity 模式（`--transition-parity`）**

为了和 Table 3 的 Transition v7 口径一致，**所有变体（包括 Full）**在规划器拒绝时都回退到 `match.start_frame` 处的 Hermite 插值，也就是安全拒绝被关闭。

因此：

- 这里的 “CHOREO Full” **不等于生产版 Full**；
- w/o Safe Rejection 在这个模式下与 Full 完全相同，所以没有单独跑。

### 4.2 快速挑战集的设置

| 项目 | 设置 |
|---|---|
| 任务 | 15 个 8 动作任务：sequence_8_025/026/029/037/038/044/049/058/059/060/069/070/076/088/089_v0 |
| 选题方式 | 从 sequence_8_025 ~ 8_099 中只看参考轨迹做预检，不使用 MuJoCo 结果；共 57 个资源完整的候选（rl_horse_squat、rl_walk_forward 缺少冻结轨迹，被排除），按机制激活平衡挑选 |
| 机制激活数（选中的 15 个任务） | Boundary window 15/15；velocity 15/15；bridge retrieval 14/15；bridge validation 15/15；**contact 0/15**（57 个候选中可激活的也是 0） |
| 探索性参数 | `velocity_scale=0.25`（速度代价权重 ×0.25）；`contact_scale=2.0`（接触代价权重 ×2）。所有组共用，所以 Full 用的也不是生产权重 |
| 其他固定条件 | 冻结 GMT；种子 20260726；参考轨迹 30 fps；控制 50 Hz；最多插入 5 个过渡段；可执行恢复开启；0 次梯度更新 |
| 运行 | Windows 机器（`G:\App\Miniconda`），cuda:0；17:53:44–18:15:05 JST；6 组 × 15 = 90 条；0 个资源或运行时失败；90 个 trace 哈希全部有效 |

**结果**

来自 `results/table4_ablation.md`；括号内为计数。

| 变体 | 8 动作 SR | Δq | Δq̇ | Mean Jerk | Foot Slip | 跌倒率 | False Acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|
| w/o Boundary-Window | 33.3% (5/15) | 0.1031 | 3.204 | 614.0 | 0.0903 | 66.7% (10/15) | 11.2% (9/80) |
| w/o Velocity | 40.0% (6/15) | 0.1040 | 3.228 | 633.3 | 0.0994 | 60.0% (9/15) | 10.1% (8/79) |
| w/o Contact | 33.3% (5/15) | 0.1034 | 3.210 | 613.3 | 0.0908 | 66.7% (10/15) | 11.2% (9/80) |
| Interpolation Only / w/o Bridge Retrieval | 40.0% (6/15) | 0.1030 | 3.196 | 610.7 | 0.0901 | 60.0% (9/15) | 10.0% (8/80) |
| w/o Bridge Validation | 26.7% (4/15) | 0.1019 | 3.166 | 580.3 | 0.0878 | 73.3% (11/15) | 12.7% (10/79) |
| CHOREO Full（parity 模式） | 33.3% (5/15) | 0.1034 | 3.210 | 613.3 | 0.0908 | 66.7% (10/15) | 11.2% (9/80) |

**与 Full 的配对比较**（`paired_success_changes.csv`）

- w/o Window 与 w/o Contact：15 个任务的结果与 Full 完全相同。
- w/o Velocity：Full 独有成功 1 个，消融独有成功 2 个，净 +1。
- w/o Bridge Retrieval：净 +1。
- w/o Bridge Validation：净 −1。

每组都有 2 次恢复尝试，且都成功。

**解读**

- 各组之间的差别都只是 1–2 个任务的翻转，**没有任何统计意义**。
- w/o Contact 与 Full 在所有指标上完全相同，因为接触项从来没有被激活。
- 这里的 Δq 约为 0.10 rad，比打分消融的 0.016 rad 大很多。这是挑战集难度高、参数是探索性的、并且使用 parity 回退共同造成的，**两个协议之间的 Δq 不可比**。
- 项目进度文件本身也写明：只能报告这个快速集，必须注明“contact 未激活、样本小”的局限，不能声称在广泛分布上显著。

### 4.3 早期运行

仅进度记录，原始输出目录都不在本机。

| 运行 | 规模 | 结论 |
|---|---|---|
| smoke v1 / v2 | v2 为 32/32 | v1 因为选到过期的临时桥接资产，出现 1 次运行时失败；修复后 v2 通过 |
| 3,200 条正式跑（`outputs_table4`） | 8 组 × 400 prompt | **无效**：Full 在兼容性拒绝后停止，而 Transition v7 会做 Hermite 回退，口径不一致；另有 323 次运行时失败 |
| Transition-parity pilot n30 | 8 组 × 30 任务（8/8/7/7）= 240 | 验证通过（16 个资源失败）；只能作为等价性检查：由于 parity 模式总是回退，无法区分 safe rejection 的效果 |
| 5×25 + 8×25 | 8 组 × 50 = 400 | 验证通过（97 个资源失败，0 个运行时失败）；**进度记录里没有留下任何 SR 数字**，输出目录也不在本机 |

---

## 5. Experiment 4：机制臂 + Bridge Library 规模（2026-10-28，未完成）

**设置**

- 400 个 prompt-only 多技能任务 × 种子 11、23 = 每组 800 条。
- 计划 8 组，共 6,400 条。
- 冻结 GMT，单 CPU worker。
- 运行器：`scripts/tools/run_transition_study.py`；commit `bc1056e`。

**组别区别**

| 组 | 区别 |
|---|---|
| full_choreo | 完整 CHOREO，7 个候选桥接；Library 100% 与它是同一组 |
| fixed_entry | 目标动作强制从第 0 帧进入，并关闭接触对齐 |
| no_bridge_search | 直接过渡不兼容时，固定使用 stable_stand_bridge，不做候选检索 |
| no_runtime_adaptation | 过渡规划用资产状态而不是实时状态，并关闭无效入口修复；目标入口匹配仍然开启；可执行恢复本来就关闭，所以这组不衡量恢复策略 |
| library_0 / 25 / 50 / 75 | 按固定顺序取候选桥接库的嵌套子集。实际大小为 0/2/4/5 个（共 7 个），实际比例为 0% / 28.6% / 57.1% / 71.4% |

**计划统计的指标**：SSR、跌倒率、边界成功率（按已尝试和按计划两种口径）、入口 MAJE / MPJPE、过渡 MPJPE 和速度误差、reject 率、桥接插入率、桥接检索成功率、检索耗时。

**实际情况**

- 只完成了 **531/6,400** 条，而且只有 full_choreo 一组有数据，其余 7 组都是 0 条。
- 2026-10-28 20:19，因为磁盘剩余空间不足 5 GiB 而被停止，状态为 `stopped_by_user`，`resume_authorized=false`。
- 这 531 条只覆盖短序列，**没有 L=8**：

| 长度 | 成功数/条数 | 成功率 |
|---|---:|---:|
| L2 | 159/200 | 79.5% |
| L3 | 156/200 | 78.0% |
| L5 | 87/131 | 66.4% |
| L8 | 0 条 | — |

full_choreo 的部分观测值：

- 成功 402/531（75.7%），跌倒 41 次（7.7%）；
- 边界成功率：按已尝试为 98.2%（共 1,085 个），按计划为 94.8%；
- 桥接插入率 70.8%；
- 检索成功 12/973（1.2%），检索耗时约 457 ms。

**结论**：不能引用。这只是一组的部分数据，而且样本偏向短序列。

Part B 的 B1 在思路上覆盖了其中两组：no_bridge_search 约等于 B1b，no_runtime_adaptation 与 B1a 相近，但不完全相同。fixed_entry 和 Library 规模两项至今没有有效结果；fixed_entry 与打分消融的 w/o Compatibility 比较接近。

---

## 6. Mainline 五方法 400 任务过渡消融（2026-08-29，无效）

**设置**

- 协议：`final_93p8_transition_ablation_v1`。
- 任务：`fair_transition_tasks_400.json`，L2/L3/L5/L8 各 100 个。
- 5 种方法：direct、fixed_hermite、fixed_stand_bridge、motion_matching、choreo。
- 唯一允许的差别是过渡规划器。
- 运行：cuda:1，串行，共 2,000 条。

**输出**：`${CHOREO_HOME}/choreo_transition_outputs/final_93p8_transition_ablation_v1_full400_gpu1_20260829/`

**状态**

- `raw_trials.jsonl` 有 2,000 行；`run_status.json` 仍是 `running`（最后更新于 2026-08-29 16:00）；没有 validator 结果。
- **本次审计发现：2,000 条记录全部是 `runtime_failure`。**
  - 报错为 `ValueError: '<trace 路径>' does not start with '${CHOREO_ROOT}'`；
  - 原因是输出目录放在仓库外，`relative_to(ROOT)` 失败；
  - 所有记录的已尝试边界都是 0，`executed_action_ids` 为空，`trace_path` 也为空；
  - 最后的 merge 步骤也因为同样的错误崩溃。
- 每种方法的 `traces/` 下各有 400 个 `.npz` 文件，平均每条耗时约 11 s。这说明仿真很可能实际执行了，但**记录层全部失败**。表面上的“成功率 0%”是记账错误造成的，不是物理结果。
- 要得到可用数据，需要修复路径处理后重跑，或者在严格审计的前提下从 trace 重新聚合。

---

## 7. 相关但不属于消融的对比实验

| 实验 | 内容 | 状态 / 结果 |
|---|---|---|
| 主表实验 3 过渡方法对比（`outputs/outline_prepared_20261102_v4`） | CHOREO 对比 direct、fixed_hermite、fixed_stand_bridge、motion_matching。分母为 2,000，按 Tracker 分配 | SSR：57.45% / 60.3% / 64.8% / 65.95% / **72.15%**；CHOREO 相对各基线 +14.7、+11.85、+7.35、+6.2pp，Holm p ≤ 0.0006；跌倒率：20.4% / 18.1% / 13.15% / 14.15% / **7.85%**。B1 的参照就来自其中的 CHOREO 组 |
| 2026-08-25 历史 400×5 对比（`experiments/transition/outputs_table3_full400x5_gmt_cpu_20260825/`） | 旧协议下的五方法对比 | 当前 validator 报告 `run.py` 输入哈希不匹配，不算当前代码的通过结果 |
| no-GMT 过渡研究（`outline_transition_nogmt_*`） | 在 8 个非 GMT Tracker 上比较过渡方法 | 未完成。截至 11-05：v2 为 8,589/10,000，v2_overflow 为 1,029/10,000，v3 为 2,660/37,540；没有结果表 |

---

## 8. 还没有有效结果的机制

| 机制 | 现状 |
|---|---|
| Contact 代价项 | 从未被激活：Table 4 中 0/57 |
| Safe rejection | 只在 Table 4 的 parity 模式下出现，无法识别其效果 |
| Runtime recovery | 有效的消融运行中都没有单独关闭过 |
| 目标入口固定为第 0 帧（fixed_entry） | Experiment 4 没跑到这一组；最接近的证据是打分消融的 w/o Compatibility |
| Bridge Library 规模（0/25/50/75%） | Experiment 4 没跑到这几组 |
| 非 GMT Tracker 上的完整 CHOREO 消融 | B3 只比较了 direct 和 fixed_stand_bridge |

---

## 9. 记录中的路径与状态不一致

1. **外部路径过期**：`experiments/main_table/progress.json` 里的外部输出路径写的是 `${CHOREO_HOME}/choreo_transition_outputs/...`，实际位置是 `${CHOREO_HOME}/choreo_transition_outputs/...`。`experiments/transition/README.md` 里的路径是对的。
2. **大小写目录混用**：
   - `README.md` 写的是 `experiments/ablation/progress.md`，实际文件在 `experiments/Ablation/progress.md`；
   - `experiments/Ablation/progress.md` 写运行器在 `experiments/Ablation/run.py`，实际在 `experiments/ablation/run.py`。
   - 大小写两个目录并存，源于原始运行环境（Windows）不区分大小写。
3. **Mainline 五方法消融状态未更新**：progress 中仍是 running；`experiments/transition/README.md` 只说“未验证”，没有提到 2,000 条全部是 `runtime_failure`。
4. **Experiment 4 状态未更新**：progress.json 中仍是 `formal_episode_execution_running`，实际 `FINAL_STATUS.json` 是 `stopped_by_user`。
5. **Part B 计划数与实际不符**：`plan.json` 写 B1 每组 2,000 条，实际是 1,635 条，因为不可分配的任务被过滤掉了。

---

## 10. 写论文时的引用建议

**可以写**（需注明口径）：

- 在可分配 Tracker 的任务上，去掉站姿桥接兜底后，序列成功率从 88.3% 降到 82.9%：−5.4pp，95% CI [−7.8, −3.2]，McNemar p < 10⁻¹¹，长序列下降最多。
- 在 HoloMotion 上，插入站姿桥接比直接切换高 13.6pp：CI [10.7, 16.8]；8 动作序列上高 20.9pp。
- 在 0.3–0.9 m/s 的边界速度扰动下，CHOREO 比固定 Hermite 插值高 10–16pp。
- 关闭实时入口匹配后，130 个任务中 8 动作成功率从 95.8% 降到 75.0%，跌倒从 7 次增加到 21 次（配对 p=0.0066）。需注明单种子、CUDA 加速运行。

**不能写**：

- 桥接候选检索、自适应决策、continuity 打分、bridge validation、实时状态规划“带来了提升”。现有数据只能说明没有测到差异。
- 关于 contact 项的任何结论。
- Experiment 4、Mainline 五方法、Table 4 早期运行的数字。
- 把 B1 的 88.26% 和主表的 72.15% 放在一起比较（分母不同）。
- Table 4 快速集里任何“谁比谁好”的说法。

---

## 11. 证据路径

| 实验 | 路径 |
|---|---|
| Part B 运行与报告 | `outputs/transition_ablation_20261110_v1/`（`plan.json`、`full_report.json`、`full_run.log`、`smoke_report.json`、`episodes/<组>/*/episode.json`） |
| Part B 代码 | `scripts/tools/run_transition_ablation.py`、`scripts/tools/analyze_ablation_full.py`；开关实现见 `execution_runtime/transition/planner.py`、`execution_runtime/orchestrator.py`、`execution_runtime/transition/baselines.py` |
| Part B 参照 | `outputs/outline_prepared_20261102_v4/`（`episodes/adaptive/`、`assignments.json`、`results/results_summary.md`） |
| 打分消融协议 | `experiments/main_table/transition_scoring_validation_ablation/PROTOCOL_AUDIT.md`、`experiments/main_table/config/transition_scoring_validation_ablation/*.yaml` |
| 打分消融结果 | `${CHOREO_HOME}/choreo_transition_outputs/transition_scoring_validation_ablation_cuda_20260909T200527+0800/full_parallel/merged/`（`summary.json`、`validation.json`、`ablation_table.md`、`paper_full_comparison.json`、`<组>/raw_trials.jsonl`） |
| Table 4 | `experiments/Ablation/progress.md`、`experiments/Ablation/progress.json`、`experiments/Ablation/outputs_table4_fast_challenge_n15_v1/`；运行器 `experiments/ablation/run.py` |
| Experiment 4 | `outputs/experiment4_transition_ablation_20261028/`（`README_FIRST.md`、`protocol.json`、`FINAL_STATUS.json`、`results/summary.csv`） |
| Mainline 五方法 | `${CHOREO_HOME}/choreo_transition_outputs/final_93p8_transition_ablation_v1_full400_gpu1_20260829/`（`raw_trials.jsonl`、`run_status.json`、`tmux_run.log`） |
| 进度记录 | `experiments/main_table/progress.md`、`experiments/main_table/progress.json`、`experiments/transition/README.md` |
