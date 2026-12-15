# 衔接实验最新结果索引

状态核对：2026-10-10。下文按已落盘验收报告区分正式结果、晋级失败和历史诊断。

## 当前主线完整结果

- 协议：`final_93p8_v1`
- 执行：Unitree G1 MuJoCo，CPU，单一冻结 `gmt_g1`
- 控制：初始动作 c13/c16/crouch 可在站稳后 reset 一次；同 tracker 的动作和衔接段内保持控制状态连续；跟踪受限且低脚滑的高风险资产保留完整稳定尾段
- 恢复：关闭 executable recovery
- 跌倒判定：连续 25 个控制帧
- 范围：冻结的 130 个 prompt-only 开发集任务，从零执行，未合并旧 trial
- 验收：记录完整性 `passed`，性能门禁 `passed`

| 指标 | 成功数/分母 | 结果 |
|---|---:|---:|
| 2-Action SR | 20/20 | 100.0% |
| 3-Action SR | 26/26 | 100.0% |
| 5-Action SR | 32/36 | 88.9% |
| 8-Action SR | 47/48 | 97.9% |
| Overall SR | 125/130 | 96.2% |
| Switch SR | 542/552 | 98.2% |
| Continue SR | 484/552 | 87.7% |
| Fall Rate | 5/130 | 3.8% |

性能门禁为 Overall SR >= 93.8%，且 8-Action SR >= 45/48（93.75%）。
本次两项都通过；资源失败、scope exclusion、runtime failure 均为 0，130 个 trace
均通过 SHA256 校验。

完整结果目录：

`outputs_final_93p8_stable_exit_strategy_full130_cpu_20260826/`

关键文件：

- `raw_trials.jsonl`：130 条唯一原始 trial，SHA256
  `0f53a16dfbb19596b425e024b7b2fcc45d98de557ea45653ceaf1683129cd8cb`
- `run_manifest.json`：实际命令、代码/配置/模型/机器人资产哈希和执行协议
- `results/final_transition_validation.json`：完整性与性能双门验收
- `results/final_transition_results_zh.md`：最终结果表

## GMT+SONIC 主线晋级候选

- 新协议：`final_93p8_gmt_sonic_v1`。
- 当前状态：真实单任务 preflight 和完整 130 条均已运行。完整性通过，但
  **122/130**、3 动作 **25/26**、8 动作 **45/48**、跌倒 **8/130**，未达到晋级门槛；
  因此仍不是新的论文主线结果。
- 冻结条件：继续使用 `final_93p8_v1` 的任务、资产、衔接、初态、25 帧跌倒
  和关闭 recovery 合同；唯一差异是执行前一次性规划的 GMT+SONIC 路由。
- 安全边界：只允许 pairwise 已验收的精确资产方向
  `sm_79b964d7da9a/GMT -> sm_abe41a77c6d2/SONIC`；其他评分得到的跨 Tracker
  选择保留当前 Tracker。
- 实测 preflight：`sequence_2_002_v0` 2/2 动作成功，GMT 与 SONIC 各执行一个
  请求技能段，1 次真实 GMT→SONIC handoff，warm-start 和全路径质量门通过，
  0 fall/resource/runtime/scope/route/quality failure。
- 全量实测：130 条唯一记录与 trace 哈希通过，0 resource/runtime/scope failure；
  只有 1 次真实、质量准入的 GMT→SONIC 切换。完整性通过不等于性能晋级通过。
- 晋级门：完整 130 条至少 125/130，并分别达到 20/20、26/26、32/36、47/48，
  跌倒不超过 5，且至少一次实际 SONIC 技能与质量通过的跨 Tracker 交接。

配置、验收器和 preflight 证据：

- `config/final_93p8_gmt_sonic_v1.yaml`
- `../../scripts/benchmarks/validate_final_gmt_sonic_run.py`
- `outputs/final_93p8_gmt_sonic_v1_preflight_v2_20260905/`
- `outputs/final_93p8_gmt_sonic_v1_full130_cpu_20260905/results/final_gmt_sonic_validation.json`

该候选证明了一次受控跨 Tracker 交接，但本次完整运行未证明相对单 GMT 的聚合非退化，
更不构成多 Tracker 普遍优势的统计结论。原单 GMT 125/130 结果保持不变。

## 未完成任务

- `sequence_5_007_v0`
- `sequence_5_031_v0`
- `sequence_5_078_v0`
- `sequence_5_096_v0`
- `sequence_8_009_v0`

这五条都是 `physical_failure`，不是资源或运行时错误。

## 与旧数字的关系

- 历史 93.8% 是旧增量审计的 45/48，不是本次从零全量。
- 2026-08-23 的 126/130（96.9%）来自当时代码；它仍是历史有效证据，但不能代替当前代码复测。
- 2026-08-25 主线基线是 123/130（94.6%），其中 8 动作 46/48（95.8%）。
- 当前正式冻结运行的从零结果是 125/130（96.2%），其中 8 动作 47/48（97.9%）；相对基线恢复 `sequence_5_071_v0` 和 `sequence_8_038_v0`，没有新增失败。
- 逐段 reset 的回归基线是 76/130；只取消 reset 的中间版本是 120/130，二者均未通过最终门禁。
- CUDA 快速诊断是 70/130，因设备不符合冻结 CPU 协议，不可用于论文主结果。

## 论文与多 tracker 口径

这组数字可作为“单 GMT 最终衔接开发集结果”使用，并应同时披露 130 条范围、CPU、
25 帧跌倒规则和关闭 recovery。它不是五方法公平对比，也不是多 tracker 闭环结果；
多 tracker 仍需单独的冻结协议和完整实测，不能把这里的 97.9% 标成多 tracker 收益。
