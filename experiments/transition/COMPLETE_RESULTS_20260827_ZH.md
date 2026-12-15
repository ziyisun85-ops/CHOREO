# CHOREO 衔接实验完整结果（最终口径）

更新时间：2026-08-27。

## 1. 当前唯一正式结果

正式结果目录：

```text
experiments/transition/outputs_final_93p8_stable_exit_strategy_full130_cpu_20260826
```

验收状态：`passed`；记录完整性：`passed`；性能门禁：`passed`。

### 1.1 成功率与稳定性

| 指标 | 成功数/分母 | 结果 |
|---|---:|---:|
| 2-Action SR | 20/20 | 100.00% |
| 3-Action SR | 26/26 | 100.00% |
| 5-Action SR | 32/36 | 88.89% |
| 8-Action SR | 47/48 | 97.92% |
| Overall SR | 125/130 | 96.15% |
| Switch SR | 542/552 | 98.19% |
| Continue SR | 484/552 | 87.68% |
| Fall Rate | 5/130 | 3.85% |

### 1.2 实际执行接缝指标

| 指标 | 结果 |
|---|---:|
| Joint Position Jump / Delta q | 0.016131 rad |
| Joint Velocity Jump / Delta qdot | 1.118543 rad/s |
| Root Position Jump | 0.008557 m |
| Root Velocity Jump | 0.219224 m/s |
| Contact Change Rate | 0.051661 |
| Mean Jerk | 316.054482 rad/s^3 |
| Foot Slip | 0.056656 m/s |

这些指标来自真实 MuJoCo 相邻执行状态。Jerk 与 Foot Slip 使用衔接段及前后各 0.5 秒上下文，不是只计算名义参考轨迹。

### 1.3 失败与错误类型

| 类型 | 数量 |
|---|---:|
| 成功 | 125 |
| Physical Failure | 5 |
| Resource Failure | 0 |
| Runtime Failure | 0 |
| Scope Exclusion | 0 |

五条失败任务全部属于物理跌倒：

- `sequence_5_007_v0`
- `sequence_5_031_v0`
- `sequence_5_078_v0`
- `sequence_5_096_v0`
- `sequence_8_009_v0`

失败没有从分母中删除，也没有用历史成功 trial 替换。

### 1.4 Tracker 实际使用

- 实际 tracker：只有 `gmt_g1`。
- Tracker segment：1939；成功 1934；segment success rate 99.742%。
- Same-tracker boundaries：552；成功 542。
- Cross-tracker boundaries：0。
- 平均 tracker 切换次数：0。
- Safety-gate rejection：0；delayed switch：0；fallback：0。

结果目录中的 tracker summary 保留了 registry 内部默认标签 `reset_and_retry`，但本次只有一个 tracker、fallback count 为 0、tracker-aware 关闭、executable recovery 关闭；没有发生恢复快照后换 tracker 重试。

## 2. 唯一正式 protocol

唯一允许用于新实验和论文正式数字的 protocol 是：

```text
final_93p8_v1
```

| 合同项 | 冻结值 |
|---|---|
| 方法 | 仅 `choreo` |
| 任务清单 | `experiments/transition/config/fair_transition_tasks_130.json` |
| 任务分布 | 2动作20、3动作26、5动作36、8动作48，共130 |
| 设备 | CPU |
| Worker | 单 worker、串行 |
| Tracker | 仅冻结 `gmt_g1` |
| Tracker-aware | 关闭 |
| Persistent fall | 连续25帧 |
| Executable recovery | 关闭 |
| Future reference end behavior | `wrap` |
| Prompt planner | `frozen_ontology_prompt_v1` |
| 在线 planner 调用 | 0 |
| 测试时梯度更新 | 0 |
| Seed | 20260726 |
| Overall SR 门禁 | >= 93.8% |
| 8-Action SR 门禁 | >= 45/48（93.75%） |

实际正式命令：

```bash
${CHOREO_HOME}/jingwen/anaconda3/envs/choreo/bin/python \
  experiments/transition/run.py \
  --methods choreo \
  --device cpu \
  --protocol final_93p8_v1 \
  --task-manifest experiments/transition/config/fair_transition_tasks_130.json \
  --output-dir experiments/transition/outputs_final_93p8_stable_exit_strategy_full130_cpu_20260826 \
  --no-resume
```

## 3. 完整性与复现证据

- 记录：130/130；trial key 唯一。
- 轨迹：130 个 trace SHA256 全部通过。
- Raw JSONL SHA256：`0f53a16dfbb19596b425e024b7b2fcc45d98de557ea45653ceaf1683129cd8cb`。
- GMT checkpoint SHA256：`bf965da77571a5bb0dbb291b349b387a258c1b34cb86173cc7502f9ec2015755`。
- Unitree G1 XML SHA256：`7013cd256c89796b2844613d24dda2a13410df7cd32ddd4d59b1741f85094304`。
- 运行时所有输入哈希详见 `run_manifest.json`。
- 验收器：`scripts/benchmarks/validate_final_transition_run.py`。

### 3.1 相对直接主线基线

直接主线基线：123/130（94.62%）；最终结果：125/130（96.15%）。

- 恢复 `sequence_5_071_v0`。
- 恢复 `sequence_8_038_v0`。
- 新增回退：0。
- 路由错配：0。
- Resource/runtime failure：0。

## 4. 历史五方法完整比较（只读，不是当前正式 protocol）

已有一次 400 个任务 x 5 种方法的历史完整运行，共 2000 条。每种方法在 2/3/5/8 动作上各 100 条，CPU、单 GMT、相同冻结动作资产。

| 方法 | 2动作 | 3动作 | 5动作 | 8动作 | 总体 | Switch SR | Continue SR | 跌倒率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | 91% | 86% | 70% | 42% | 289/400（72.25%） | 80.93% | 73.29% | 27.75% |
| Fixed Hermite | 88% | 88% | 75% | 46% | 297/400（74.25%） | 82.71% | 76.50% | 25.75% |
| Fixed Stand Bridge | 90% | 89% | 81% | 56% | 316/400（79.00%） | 83.14% | 79.79% | 21.00% |
| Motion Matching | 98% | 92% | 79% | 60% | 329/400（82.25%） | 88.14% | 76.64% | 17.75% |
| CHOREO | 95% | 90% | 78% | 57% | 320/400（80.00%） | 84.64% | 74.71% | 20.00% |

| 方法 | Delta q | Delta qdot | Root Pos | Root Vel | Contact | Jerk | Foot Slip |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct | 0.043121 | 2.210219 | 0.012466 | 0.296442 | 0.152913 | 819.757 | 0.092499 |
| Fixed Hermite | 0.015805 | 0.846147 | 0.008790 | 0.143801 | 0.096287 | 485.991 | 0.070201 |
| Fixed Stand Bridge | 0.015585 | 1.395576 | 0.007926 | 0.252987 | 0.065399 | 242.727 | 0.032501 |
| Motion Matching | 0.015488 | 0.749041 | 0.008226 | 0.127566 | 0.075162 | 443.733 | 0.068135 |
| CHOREO | 0.016451 | 1.323771 | 0.008023 | 0.226169 | 0.081224 | 317.082 | 0.055875 |

该历史运行使用 `transition_only`、连续5帧跌倒规则；根据当前 `agent.md`，它只能作为历史只读对比，不能作为新实验或最终 protocol。2000 条记录完整、1976 个轨迹哈希通过，另24条在生成可执行轨迹前已物理跌倒；但当前工作区 `experiments/transition/run.py` 已在该运行之后修改，所以输入代码哈希校验失败。不能把这张表描述成当前代码完整复现通过。

历史原始记录 SHA256：`082cebc02755197f0970e94b009dc589a12c1a0cbf1ab9311548b5156487d48a`。

## 5. 结论边界

- 可正式报告：`final_93p8_v1 / frozen 130-task development set / CPU / single GMT / no executable recovery` 下的 125/130（96.15%）。
- 不可把 96.15% 描述成多 tracker 成功率。
- 历史五方法表可用于审计和解释，但当前唯一 protocol 不允许据此启动新运行，且其代码输入哈希已失配。
- 当前没有经过 protocol 授权和完整动作 rollout 的多 tracker 成功率。
