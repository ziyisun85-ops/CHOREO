# CHOREO 当前衔接结果

唯一当前正式结果为 `final_93p8_v1` 的 CPU、单 `gmt_g1`、冻结130条开发集运行：

| 指标 | 结果 |
|---|---:|
| 2-Action SR | 20/20（100.00%） |
| 3-Action SR | 26/26（100.00%） |
| 5-Action SR | 32/36（88.89%） |
| 8-Action SR | 47/48（97.92%） |
| Overall SR | 125/130（96.15%） |
| Switch SR | 542/552（98.19%） |
| Continue SR | 484/552（87.68%） |
| Fall Rate | 5/130（3.85%） |

完整指标、失败样本、protocol、哈希、相对基线审计和历史五方法表统一见：

```text
experiments/transition/COMPLETE_RESULTS_20260827_ZH.md
```

正式结果目录：

```text
experiments/transition/outputs_final_93p8_stable_exit_strategy_full130_cpu_20260826
```

这不是多 tracker 结果；历史 `transition_only` 五方法运行也不是当前允许的新实验 protocol。

## GMT+SONIC 晋级候选

`final_93p8_gmt_sonic_v1` 的 130 条完整运行通过记录与哈希完整性验证，但仅成功
122/130，跌倒 8/130，未达到 125/130、跌倒不超过 5 的晋级门槛。它实际完成一次
质量准入的 GMT→SONIC 交接，不能替代上方单 GMT 正式结果，也不能证明多 Tracker
普遍优于单 GMT。详见
[`final_gmt_sonic_validation.json`](outputs/final_93p8_gmt_sonic_v1_full130_cpu_20260905/results/final_gmt_sonic_validation.json)。
