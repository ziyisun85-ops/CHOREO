# CHOREO v3 主线 400 序列 × 5 seed：消融与鲁棒性最终汇总

> 汇总日期：2026-11-14
> 运行：`mainline400_choreov3_ablation_robustness_20261113_v1`
> 执行：2026-11-13 18:50 – 22:59（CPU，110 进程）
> 结果：37,490 / 37,490 条正式 episode，0 runtime error、0 timeout、0 非零退出
> 数据：`${CHOREO_OUTPUTS}/mainline400_choreov3_ablation_robustness_20261113_v1/results/summary.json`

本文件是当前代码默认协议（`scripts/tools/run_mainline400_ablation.py` 的 `PROTOCOL`）的汇总。旧的
[ablation_summary_zh.md](ablation_summary_zh.md) 第 A 节对应的是更早的 v4-provenance 运行
（`mainline400_reuse_ablation_robustness_20261113_v3`，327 条可分配序列），两者不能混用；以本文件为准。

---

## 0. 结论先行

- **Full CHOREO**：可执行 1,995 条中成功 1,916 条，**96.04%**；按论文 2,000 分母为 **95.80%**；跌倒率 4.0%。
- **Holm 校正后仍显著的消融**：
  - 无站姿兜底（B1d）：**−5.71 pp** [−8.07, −3.66]，Holm p = 3.27×10⁻²²；
  - 名义状态规划（B1a）：**−5.36 pp** [−8.07, −2.86]，Holm p = 4.53×10⁻¹⁷；**但见 §3.1：这个总体效应几乎全部来自 SONIC，其他 Tracker ≈0，GMT 中性**；
  - 无实时入口匹配（w/o Compatibility）：**−4.06 pp** [−5.91, −2.36]，Holm p = 1.03×10⁻¹⁵；
  - 无连续性打分（w/o Continuity）：**−3.26 pp** [−5.06, −1.55]，Holm p = 3.02×10⁻¹⁰；
  - 无桥接检索（B1b）：**−3.06 pp** [−5.01, −1.30]，Holm p = 8.79×10⁻¹⁰；主要来自 8 动作序列（−7.6 pp）。
- **不显著**：无自适应决策（B1c）：−0.60 pp [−1.45, +0.15]，Holm p = 0.058。
- **鲁棒性**：0 → 0.9 m/s 边界速度冲击下，CHOREO 从 87.8% 降到 59.2%（−28.6 pp）。
  - CHOREO 在每个强度都显著高于固定站姿桥接（高 4.3–6.0 pp，Holm p ≤ 7.0×10⁻⁴）；
  - 显著高于固定 Hermite（高 12.8–15.1 pp，Holm p ≤ 8.6×10⁻²⁸）；
  - CHOREO-名义状态在 GMT 子集上与 CHOREO 无显著差别（+0.2 至 +2.5 pp，Holm p ≥ 0.248）；
  - 四种方法的下降幅度没有显著差别（drop 差值的 95% CI 全部包含 0）。

**最重要的口径提醒**：本运行的总体消融显示“名义状态规划显著更差（−5.36 pp）”，但鲁棒性实验的
GMT 子集显示“名义状态与 CHOREO 无显著差别”。两者任务范围不同（399 条全 Tracker vs. 319 条 GMT），
不能据此说“名义状态没有影响”；写作时应说明这是**全 Tracker 消融**与 **GMT-only 鲁棒性**的区别。

---

## 1. 为什么这一版取代旧的第 A 节

| 项目 | 旧第 A 节（`..._reuse_..._20261113_v3`） | 本文件（`..._choreov3_..._20261113_v1`） |
|---|---|---|
| Full 来源 | v4-provenance 冻结运行 | CHOREO v3 冻结运行（`outline_transition_nogmt_20261105_v3`） |
| Full 可执行数 | 1,635（327 条序列 × 5 seed） | 1,995（399 条序列 × 5 seed） |
| 无 Tracker 序列 | 73 条 | 1 条（`sequence_3_089_v0`） |
| Full SR（可执行） | 88.26% | **96.04%** |
| Full SR/2000 | 72.15% | **95.80%** |
| 鲁棒性 0 m/s | 复用旧结果 | **本次全部新跑**（4 方法 × 4 强度共用一套代码） |
| 名义状态（B1a） | 未测到显著差异 | **−5.36 pp，Holm 显著（几乎全部来自 SONIC；见 §3.1）** |
| 桥接检索（B1b） | 未测到显著差异 | **−3.06 pp，Holm 显著（主要 L=8）** |
| 自适应决策（B1c） | 未测到显著差异 | −0.60 pp，n.s. |
| 连续性（continuity） | −2.1 pp | **−3.26 pp，Holm 显著** |
| 入口匹配（compatibility） | −6.0 pp | **−4.06 pp，Holm 显著** |

旧第 A 节不是“错的”，而是**不同 provenance、不同任务范围、不同 Full 参照**下的结果；新运行的
Full 与论文 CHOREO v3 主表同一口径，且消融与鲁棒性共用同一份代码快照。论文中不要混用两套数字。

Full 差异的主要来源：v3 Full 的 1,995 条由 8 个非 GMT Tracker 承担（HoloMotion 475、SONIC 760、
MimicLite 690、HumanoidGPT 55、TWIST2 15），不含 GMT；v4 的 327 条则包含 GMT 等不同分配。
两边的任务范围、Tracker 组成和 Full 参照都不同，**96.04% 不能与 88.26% 或 72.15% 直接比较**。

---

## 2. 协议与范围

| 项目 | 设置 |
|---|---|
| 任务 | 主线 400 条序列（长度 2/3/5/8 各 100 条） |
| 种子 | 11、23、37、53、71 |
| 消融范围 | v3 可分配序列 399 条 × 5 seed = **1,995** 对；1 条无 Tracker 序列（`sequence_3_089_v0`，5 条记录）在 SR/2000 中计失败 |
| 鲁棒性范围 | v3 可执行且主线分配 GMT 的 319 条序列 × 5 seed = **1,595** 对 |
| Tracker | 消融按冻结分配；鲁棒性强制 `gmt_g1`（外部 Tracker 会静默忽略边界冲击） |
| 设备 | CPU；与复用/冻结结果一致，避免 GPU/CPU 浮点分叉 |
| 代码 | 全部 37,490 条同一 code digest `295195b9...`；运行中受保护文件 0 改动 |
| Full 参照 | 冻结 v3 的 CHOREO 行（2,000 条，可执行 1,995，成功 1,916） |
| Full 复核 | `Full_check` 100 条分层抽样，与冻结 v3 逐条一致（100/100） |
| 扰动 | 每个动作边界前最后 1 s 内随机时刻，水平速度冲击；方向随机；强度 0/0.3/0.6/0.9 m/s |
| 扰动随机性 | 只由 (20261110, 序列 ID 和 seed, 边界序号) 决定；同一 (序列, seed) 在四种方法下扰动完全相同 |
| 成功判定 | outline 协议：完整执行、无跌倒、跟踪误差 ≤ 0.3 m、所有边界过渡成功 |
| 测试时更新 | 0 |

---

## 3. 消融结果（无扰动）

配对单位：399 条序列 × 5 seed = 1,995。Δpp 为该组减 Full；6 个对比做 Holm 校正。

| 组 | 来源 | L=2 | L=3 | L=5 | L=8 | SR（可执行） | SR/2000 | 跌倒率 | Δpp vs Full | 95% CI | McNemar p | Holm p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Full CHOREO | 冻结 v3 | 100.0 | 97.8 | 96.4 | 89.0 | **96.04%** (1,916/1,995) | 95.80% | 4.0% | — | — | — | — |
| 无名义状态规划（B1a） | 本次新跑 | 94.0 | 89.4 | 92.6 | 85.8 | **90.68%** (1,809/1,995) | 90.45% | 9.2% | −5.36 | [−8.07, −2.86] | 9.07×10⁻¹⁸ | 4.53×10⁻¹⁷ |
| 无桥接检索（B1b） | 本次新跑 | 98.0 | 94.8 | 96.8 | 81.4 | **92.98%** (1,855/1,995) | 92.75% | 6.9% | −3.06 | [−5.01, −1.30] | 4.39×10⁻¹⁰ | 8.79×10⁻¹⁰ |
| 无自适应决策（B1c） | 本次新跑 | 99.4 | 96.6 | 96.0 | 88.8 | **95.44%** (1,904/1,995) | 95.20% | 4.6% | −0.60 | [−1.45, +0.15] | 0.058 | 0.058 |
| 无站姿兜底（B1d） | 本次新跑 | 95.2 | 90.0 | 91.0 | 84.2 | **90.33%** (1,802/1,995) | 90.10% | 9.6% | −5.71 | [−8.07, −3.66] | 5.45×10⁻²³ | 3.27×10⁻²² |
| 无实时入口匹配（w/o Compatibility） | 本次新跑 | 94.6 | 96.6 | 92.2 | 83.6 | **91.98%** (1,835/1,995) | 91.75% | 7.5% | −4.06 | [−5.91, −2.36] | 2.58×10⁻¹⁶ | 1.03×10⁻¹⁵ |
| 无连续性打分（w/o Continuity） | 本次新跑 | 95.8 | 96.8 | 94.2 | 83.4 | **92.78%** (1,851/1,995) | 92.55% | 6.7% | −3.26 | [−5.06, −1.55] | 1.01×10⁻¹⁰ | 3.02×10⁻¹⁰ |

**按长度看**（Δpp vs Full，未校正）：

| 组 | L=2 | L=3 | L=5 | L=8 |
|---|---:|---:|---:|---:|
| 无名义状态规划（B1a） | −6.0 | −8.5 | −3.8 | −3.2 |
| 无桥接检索（B1b） | −2.0 | −3.0 | +0.4 | **−7.6** |
| 无自适应决策（B1c） | −0.6 | −1.2 | −0.4 | −0.2 |
| 无站姿兜底（B1d） | −4.8 | −7.9 | −5.4 | −4.8 |
| 无实时入口匹配 | −5.4 | −1.2 | −4.2 | −5.4 |
| 无连续性打分 | −4.2 | −1.0 | −2.2 | −5.6 |

读法：B1b 的总体损失主要来自 8 动作序列（−7.6 pp），5 动作上反而略正（+0.4，n.s.）；
B1a 在 2/3 动作上损失最大；B1d 的影响最广；入口匹配与连续性都在 8 动作上损失最大。

### 3.1 按 Tracker 拆解：B1a 的总体损失几乎全部来自 SONIC

把 B1a 与 Full 按冻结分配的 Tracker 拆开（同序列、同 seed 配对）：

| Tracker | n | Full SR | B1a SR | Δpp | Full-only | B1a-only | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|
| SONIC | 760 | 96.3% | 82.6% | **−13.7** | 112 | 8 | 1.36×10⁻²⁴ |
| MimicLite | 690 | 97.5% | 97.1% | −0.4 | 9 | 6 | 0.607 |
| HoloMotion | 475 | 92.8% | 92.8% | 0.0 | 15 | 15 | 1.000 |
| HumanoidGPT | 55 | 100.0% | 100.0% | 0.0 | 0 | 0 | 1.000 |
| TWIST2 | 15 | 100.0% | 100.0% | 0.0 | 0 | 0 | 1.000 |

加权回总体正好是 **−5.36 pp**：−13.7 × 760/1995 + −0.4 × 690/1995 ≈ −5.36。
也就是说，**“去掉名义状态规划会显著变差”不是所有 Tracker 的普遍规律，而是 SONIC 特有的效应**；
MimicLite 只有 −0.4 pp，HoloMotion 完全打平（15 胜 15 负），HumanoidGPT 和 TWIST2 都是 100%。

这对解释鲁棒性结果很关键：鲁棒性实验强制使用 **GMT**，而 GMT 不在上表中（v3 没有 GMT 候选）。
GMT 在 0 m/s 的 B1a 对 Full 是 **+0.19 pp（n.s.）**，本来就没有 SONIC 那种惩罚；所以
“GMT 上 B1a 略高”并不与“全 Tracker 上 B1a 显著更差”矛盾——后者是 Tracker 组成造成的，
不是状态感知的普遍价值。

**写作建议**：不要写“去掉状态感知会提高鲁棒性”，也不要写“状态感知普遍重要”。更准确的说法是：
“状态感知对 SONIC 至关重要；在 MimicLite/HoloMotion/HumanoidGPT/TWIST2 上没有测到差异；
在 GMT 的扰动子集上，名义状态变体与完整模型在统计上不可区分（0.6–0.9 m/s 点估计略高，
但 Holm p ≥ 0.248）。” 如果论文要保留 B1a 消融，必须同时报告这张按 Tracker 拆解的表，
否则 −5.36 pp 会被误读为普遍效应。

---

## 4. 鲁棒性结果（GMT-only，1,595 对）

| 方法 | 0 m/s | 0.3 m/s | 0.6 m/s | 0.9 m/s | 跌倒率 0→0.9 | 下降 0→0.9 (pp) | 比 CHOREO 多降 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CHOREO | 87.8% (1,400/1,595) | 82.6% (1,318/1,595) | 74.5% (1,189/1,595) | 59.2% (944/1,595) | 10.9% → 39.7% | 28.6 [+25.52, +31.41] | — |
| CHOREO-名义状态（B1a） | 88.0% (1,403/1,595) | 83.8% (1,337/1,595) | 76.9% (1,226/1,595) | 61.6% (983/1,595) | 10.4% → 35.7% | 26.3 [+23.07, +29.66] | −2.3 [−5.89, +1.69] |
| 固定站姿桥接 | 81.8% (1,304/1,595) | 78.1% (1,246/1,595) | 70.3% (1,121/1,595) | 54.0% (862/1,595) | 14.4% → 44.1% | 27.7 [+24.70, +30.85] | −0.9 [−4.08, +2.45] |
| 固定 Hermite | 73.9% (1,179/1,595) | 69.8% (1,114/1,595) | 60.0% (957/1,595) | 44.1% (703/1,595) | 23.5% → 53.5% | 29.8 [+26.27, +33.23] | +1.3 [−2.63, +5.20] |

**每个强度下对 CHOREO 的配对比较**（12 个对比做 Holm 校正）：

| 对比（同强度 vs CHOREO） | Δpp | 95% CI | gains/losses | McNemar p | Holm p |
|---|---:|---|---:|---:|---:|
| CHOREO-名义状态 @ 0.0 m/s | +0.19 | [−2.57, +3.26] | 122/119 | 0.898 | 0.898 |
| 固定站姿桥接 @ 0.0 m/s | −6.02 | [−8.90, −3.07] | 65/161 | 1.40×10⁻¹⁰ | 1.12×10⁻⁹ |
| 固定 Hermite @ 0.0 m/s | −13.86 | [−17.49, −10.22] | 45/266 | 2.53×10⁻³⁹ | 3.04×10⁻³⁸ |
| CHOREO-名义状态 @ 0.3 m/s | +1.19 | [−1.50, +4.08] | 162/143 | 0.303 | 0.605 |
| 固定站姿桥接 @ 0.3 m/s | −4.51 | [−7.21, −1.94] | 91/163 | 7.35×10⁻⁶ | 5.15×10⁻⁵ |
| 固定 Hermite @ 0.3 m/s | −12.79 | [−16.11, −9.53] | 75/279 | 9.54×10⁻²⁹ | 8.58×10⁻²⁸ |
| CHOREO-名义状态 @ 0.6 m/s | +2.32 | [−0.69, +5.33] | 215/178 | 0.069 | 0.248 |
| 固定站姿桥接 @ 0.6 m/s | −4.26 | [−7.08, −1.63] | 122/190 | 1.41×10⁻⁴ | 7.04×10⁻⁴ |
| 固定 Hermite @ 0.6 m/s | −14.55 | [−17.68, −11.60] | 92/324 | 2.22×10⁻³¹ | 2.22×10⁻³⁰ |
| CHOREO-名义状态 @ 0.9 m/s | +2.45 | [−0.44, +5.20] | 227/188 | 0.062 | 0.248 |
| 固定站姿桥接 @ 0.9 m/s | −5.14 | [−8.09, −2.45] | 148/230 | 2.90×10⁻⁵ | 1.74×10⁻⁴ |
| 固定 Hermite @ 0.9 m/s | −15.11 | [−18.06, −12.23] | 102/343 | 1.53×10⁻³¹ | 1.68×10⁻³⁰ |

**读法**：

- CHOREO 相对固定站姿桥接的优势在每个强度都显著（4.3–6.0 pp），相对固定 Hermite 的优势更大（12.8–15.1 pp）。
- CHOREO-名义状态在 GMT 子集上略高（+0.2 至 +2.5 pp），但四个强度都不显著；不能写成“名义状态更好”。
- 下降幅度：CHOREO −28.6 pp、B1a −26.3 pp、固定站姿 −27.7 pp、固定 Hermite −29.8 pp；任何方法与 CHOREO 的
  “多降/少降”95% CI 都包含 0，说明**斜率没有显著差别**，差别主要是整体水平。
- 固定基线的 0 m/s 也比 CHOREO 低 6.0 / 13.9 pp；说明优势不只来自扰动，也来自无扰动时的过渡质量。

---

## 5. 统计口径

- 成功判定：完整执行、无跌倒、序列跟踪误差 ≤ 0.3 m、所有边界过渡成功。
- 配对比较：同序列、同 seed；exact McNemar；bootstrap 95% CI 按序列聚类、按长度分层，2,000 次重采样，seed 20261022。
- 消融：6 个对比（每个消融组 vs Full）做 Holm 校正；Full 不参与校正。
- 鲁棒性：每个强度下 3 个方法 vs CHOREO，共 12 个对比做 Holm 校正；下降幅度另做配对 bootstrap。
- 分长度检验：未做多重校正，仅用于描述性拆解（图中星号是未校正 McNemar）。
- 缺失/失败：所有组 0 runtime error、0 timeout；1 条无 Tracker 序列的 5 条记录在 SR/2000 中计失败，但不进入配对分母。

---

## 6. 局限与写作注意事项

1. **仿真，不是真机**：Unitree G1 + MuJoCo，CPU；结论限于该仿真栈。
2. **鲁棒性只覆盖 GMT**：边界前定时冲击只在 GMT runner 实现；FRoM-W1、SONIC、MimicLite、HoloMotion 等会静默忽略冲击。不要把 319 条 GMT 子集的鲁棒性结论外推到所有 Tracker。
3. **单次水平冲击**：每个边界一次、方向随机、作用在最后 1 s；不是持续推力、地形或接触扰动。
4. **Full 是复用的**：Full 行来自冻结 v3，不是本次重跑；`Full_check` 100/100 逐条一致，但没有重跑全部 1,995 条。
5. **口径不同不能混比**：新 Full 96.04%（可执行） / 95.80%（SR/2000）与旧第 A 节 88.26% / 72.15%、主表 72.15% 不能直接放在一句话里比较；必须说明分母和 provenance。
6. **名义状态的结果是 Tracker 特异的**：全 Tracker 的 −5.36 pp 几乎全部来自 SONIC（−13.7 pp，p=1.36×10⁻²⁴）；MimicLite −0.4 pp，HoloMotion 0.0，HumanoidGPT/TWIST2 0.0。GMT 在鲁棒性 0 m/s 为 +0.19 pp（n.s.），0.9 m/s 为 +2.45 pp（n.s.）。写作时不要把它写成“状态感知普遍重要”或“去掉状态感知提高鲁棒性”，必须按 Tracker 分开陈述。
7. **未测机制**：Contact 代价项、safe rejection、runtime recovery、bridge library 规模、fixed_entry 等不在本运行中；不要从本运行推断这些机制的效果。
8. **未校正的分长度星号**：Fig. 2 的星号是未校正 McNemar，只用于看模式；总体结论以 Fig. 1b 的 Holm 校正为准。

---

## 7. 论文图（English captions）

文件（PDF 矢量 + 600 dpi PNG，统一 7.2 in 宽）：

- `docs/paper/figures/fig1_ablation_overall.pdf`
- `docs/paper/figures/fig2_ablation_by_length.pdf`
- `docs/paper/figures/fig3_robustness.pdf`

图内只保留面板标号、轴标签、图例和数据标注；样本量、CI 构造、显著性规则等统计口径全部放在
下面的 caption 中，不再放进图片。方法名在图中统一写作 “Full model”，caption 里说明它就是
完整 CHOREO。

同样三张图在运行目录的 `results/figures/` 下也有一份拷贝，便于随结果归档。

**Fig. 1.** Ablation of CHOREO's transition planner on the 399 assignable v3 sequences
(5 seeds; n = 1,995 executable trials). (a) Overall success rate; (b) paired change
from the full model (CHOREO). Error bars: 95% Wilson CI (a) and paired bootstrap CI
clustered by sequence (b). Stars: Holm-corrected exact McNemar (*** p < 0.001;
n.s., not significant). Filled markers in (b): Holm p < 0.05; open markers: n.s.
The aggregate B1a effect is concentrated in SONIC; see §3.1 for the per-tracker
breakdown.

**Fig. 2.** Ablation effect by sequence length. Cell values are paired changes
vs. the full model (CHOREO) in percentage points. Stars: uncorrected exact McNemar
(* p < 0.05, ** p < 0.01, *** p < 0.001); overall contrasts in Fig. 1b are
Holm-corrected.

**Fig. 3.** Robustness to a horizontal velocity impulse applied once in the last
second before each action boundary (GMT-assigned sequences; 319 sequences x 5 seeds;
n = 1,595 executable trials). (a) Success rate; (b) paired difference from the full
model (CHOREO). Shaded bands: 95% Wilson CI (a); error bars: paired bootstrap CI
clustered by sequence (b). Filled markers in (b): Holm p < 0.05; open: n.s. Marker
shapes and colours follow panel (a).

**字体说明**：机器上没有微软 Comic Sans MS 的授权字体文件；图为 Comic Sans 的开源等价字体
**Comic Neue**（OFL）。如需完全一致的 Comic Sans MS，把 `comic.ttf` / `comicbd.ttf` 放进
`results/fonts/`，运行绘图脚本时加 `--font-family "Comic Sans MS"` 即可重出。

---

## 8. 复现命令

```bash
# 1) 汇总（读 episodes/，写 results/）
${CHOREO_HOME}/jingwen/anaconda3/envs/choreo/bin/python \
  scripts/tools/analyze_mainline400_ablation.py \
  --run-root ${CHOREO_OUTPUTS}/mainline400_choreov3_ablation_robustness_20261113_v1

# 2) 出图（读 results/summary.json，写 docs/paper/figures/）
${CONDA_ROOT}/bin/python \
  scripts/tools/plot_mainline400_ablation.py \
  --run-root ${CHOREO_OUTPUTS}/mainline400_choreov3_ablation_robustness_20261113_v1 \
  --out-dir docs/paper/figures

# 3) Excel 汇总表（5 个 sheet：metadata / ablation_overall / ablation_by_length /
#    robustness_curves / robustness_contrasts）
${CONDA_ROOT}/bin/python \
  scripts/tools/export_mainline400_tables.py \
  --run-root ${CHOREO_OUTPUTS}/mainline400_choreov3_ablation_robustness_20261113_v1
```

原始输出：

- `results/summary.json`：完整统计（含所有 paired 细节、CI、by-length）
- `results/ablation_table.md`、`results/robustness_table.md`：本文件表 3/4 的机器生成版本
- `results/paper_tables.xlsx`：可直接取数的 5-sheet 汇总工作簿
- `results/per_arm.csv`：每组一行，便于二次绘图
- `results/figures/`：三张论文图的 PDF/PNG 拷贝
- `episodes/<arm>/<sequence>/seed_<seed>/episode.json`：逐条原始记录
