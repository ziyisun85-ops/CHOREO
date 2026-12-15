# Table 3 代码—方案一致性审计

## 审计结论

当前实现真实对应“同一自然语言多动作 prompt、冻结规划与 Tracker、仅比较衔接
策略”的实验设计。运行记录来自 Unitree G1 MuJoCo 实际状态，不是参考轨迹动画；
CHOREO 的动作资产优化不会泄漏给四个 baseline。

## 可核查路径

1. **Prompt-only 规划**：`experiments/transition/run.py` 在调用方法前从
   `runtime_task` 删除 `gold_action_ids`，方法执行完成后才由 evaluator 写回记录。
2. **冻结模型**：raw JSONL 固定记录 `live_planner_calls=0`、
   `test_time_gradient_updates=0` 和所选 GMT Tracker；没有测试时更新。
3. **五种衔接真实分流**：Direct、Fixed Hermite、Fixed Stand Bridge、Motion
   Matching 和 CHOREO 在同一个 `MethodRunner` 中只替换边界处理逻辑，机器人、
   初态、动作序列、seed 和控制步长保持一致。
4. **动作库公平性**：`MethodRunner` 只有在 `method == "choreo"` 时调用
   `apply_asset_overrides`；视频脚本同样只向 CHOREO 传入 override。baseline 始终
   使用冻结的 formal snapshot。
5. **自适应稳定出口**：`asset_stable_exit_frames` 从已通过门禁的 tracker audit
   读取稳定尾段；runtime 只给出候选末帧上限，orchestrator 仍从机器人实时状态做
   entry matching，避免把离线起点强塞给机器人。
6. **边界连续性**：`actual_seam_metrics` 使用相邻执行 segment 的 MuJoCo 状态计算
   Δq、Δqdot、root 和 contact。名义参考轨迹差值单独保存在
   `reference_seam_diagnostics`，不会把 tracker drift 冒充为 transition 跳变。
7. **实际稳定性**：jerk、脚滑和跌倒来自执行 trace。视频脚本强制
   `HUMASKILL_RECORD=1`，逐方法读取真实 execution MP4。
8. **视频可播放性**：任一方法没有可解码帧时生成直接失败；兼容版固定输出
   H.264 Constrained Baseline、yuv420p、1280×720、30 FPS、faststart，并在写入
   manifest 前做整段 ffmpeg 解码。
9. **五方法实际映射**：Direct 是 2 帧 linear；Fixed Hermite 是 24 帧 Hermite；
   Motion Matching 使用 pose-search 入口加同一 24 帧 Hermite；Fixed Stand Bridge
   固定插入 `rl_stabilize_stand`；CHOREO 执行五动作检索、稳定出口、实际状态
   rematch/contact alignment，并在检索拒绝后做风险门控 fallback。这些不是仅修改
   method label 的同一条路线。
10. **最终多目标门**：`risk_gated_mid_stable_exit_direct07_c2` 保留总代价 `<0.60`
    的低风险 Hermite；对 `0.60–0.70` 区间，只有 joint-pose gap `>=0.40 rad` 才
    从 stand bridge 改为 Hermite。门只读取冻结动作对几何代价，不读取 action ID、
    task ID、gold 或 trial outcome。130 条同设备闭环 A/B 为 119 对 118，恢复
    `sequence_8_031_v0`、零回退；所有 10 个新增 route 变化均由 trace 验证为
    `bridge -> interpolation`。
11. **有限未来预览门**：`risk_gated_mid_stable_exit_direct07_preview20_band_c2`
    只在实时 source root speed 位于 0.2--0.5 m/s 时，将最多 20 个控制步（0.4 秒）
    的 bridge body reference 提供给冻结 GMT 的既有 future-reference observation。
    它不修改 checkpoint、policy action、参考轨迹或路线，也不读取 action/task ID。
    39 条失败/高跳变/低风险压力集从 28/39 提升到 30/39、零回退；完整 130 条从
    119/130 提升到 121/130，恢复 `sequence_8_013_v0`、`sequence_8_036_v0`，七项
    executed-state 指标全部改善。固定 2/3-step action ramp、无限制预览、0.2 秒
    预览和 0.2--0.8 m/s 扩展带均因真实回退或恢复不足而保留为拒绝对照。
12. **资产级进入控制契约**：动作 registry 的具体 source 可声明
    `runtime_contract.entry_control.action_ramp_steps`。运行时只对进入该已验证资产的
    transition reference 切换做短时冻结 GMT command blend；不改 checkpoint、动作
    语义、参考轨迹或 evaluator。g14 的三步契约在两个原失败 8-action 序列上均恢复
    8/8 完成，并在其余完成的暴露控制上保持成功。b23 则使用单动作 tracking/slip
    更优的已注册资产，恢复唯一失败且保留唯一控制。审计增量结果为 124/130。

## 声明边界

130 条失败/控制样本是开发门禁，只能报告配对恢复和回退，不能用于 held-out
显著性结论。论文级“显著优于”必须在冻结候选后用剩余 prompt 重跑五种方法，并按
`METRICS.md` 的配对检验、bootstrap 置信区间与 Holm 校正报告；代码不会篡改或筛掉
失败 trial 来满足显著性。

当前开发结果的 2/3/5/8-action SR 为 100/100/91.7/93.8%，在 8-action SR、
Switch SR、Continue SR 和 Fall Rate 上相对四个
baseline 均显著更好，但 `delta-qdot` 和 root-velocity 仍显著差于纯 Hermite 与
Motion Matching。因此不能把“目标是所有参数显著更优”写成已经达成的实验结论。
