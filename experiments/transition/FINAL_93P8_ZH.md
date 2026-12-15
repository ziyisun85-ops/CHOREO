# 最终衔接版本：final_93p8_v1

> 本文保留 2026-08 的候选开发过程。第「2026-08-22 条件化主路门禁」以下的
> “当前”“下一步”均是当时记录，不是 2026-10 的工作队列。当前正式结果为
> 125/130；GMT+SONIC 完整候选为 122/130、晋级失败。新运行只按仓库根目录
> `agent.md` 的现行合同执行。

## 定位

`final_93p8_v1` 固化的是旧开发实验中达到 45/48 八动作成功、即 93.75% 的
完整 CHOREO 方案。它用于最终系统执行和从零复测，不用于宣称五种方法只比较路由的
公平消融。

## 2026-08-26 当前主线验收

当前代码已完成新的 CPU 单 GMT 从零 130 条执行：125/130（96.2%），其中 2 动作
20/20、3 动作 26/26、5 动作 32/36、8 动作 47/48（97.9%）。记录完整性和性能门禁
均通过，130 个 trace 哈希全部有效；完整结果与表位于
`outputs_final_93p8_stable_exit_strategy_full130_cpu_20260826/`。

多 tracker 路由接入后暴露的主回归是同一 GMT 在每个 segment 前被重置，导致
`last_action`、PD target、历史观测和接触状态被清空。当前主路只在真实 tracker
切换或失败重试时重置；同 tracker 序列持续执行。另有 14 条覆盖门禁支持对以 c13、
c16 或 crouch 开始的任务在初始站稳后做一次动作级 controller reset，其他初始动作
不重置。该结果仍是单 GMT 开发集结果，不是多 tracker 成功率。

## 固化内容

- 路由：先按冻结动作对几何搜索；总代价低于 0.70 的冗余 bridge 改为 Hermite；
  reject 在总代价低于 0.60，或总代价低于 0.70 且关节姿态差不小于 0.40 rad 时，
  改为 Hermite；其余使用 `stable_stand_bridge` 的前 120 帧和两侧 24 帧五次插值。
- 预览：只有实时 source root speed 位于 0.2--0.5 m/s 时，向冻结 GMT 提供最多
  20 个控制步、即 0.4 秒的 bridge-body future reference。
- 稳定退出：仅当资产存在完整单动作 tracker 证据、被判为高风险、稳定窗口可信、
  核心动作至少执行 80 帧且稳定窗口至少 24 帧时才启用。若证据显示跟踪误差高但
  脚滑仍低，则保留完整稳定窗口以耗散余速；若脚滑已经越阈值，则仍在稳定窗口
  首帧后退出，避免额外尾段继续累积地面滑移。
- 速度：高风险速度只用于稳定退出资格证据，不重采样正式动作。历史运行保留原始
  动作速度；把 `0.8` 同时应用为执行速度会改变动力学并造成系统性跌倒。
- 资产：使用冻结 formal registry 加当前配置指定的 v6 资产覆盖表，不使用后来发生变化的
  `production_assets.json` 选择。
- 匹配：全局默认使用完整五项权重和精确最优帧，不再全局套用 `0.002` 近优阈值。
  只有实际选中的冻结资产可以通过 `runtime_contract.entry_matching` 覆盖搜索窗口、
  权重或近优余量；运行日志同时写入精确最优帧、最终帧、分数和触发依据。
- 条件化入口：`c5` 对 `g15→c5` 使用动作对入口第 5 帧，其他前驱仍做状态搜索；
  `b5` 限制在起始 5 帧内；`g14` 在自身资产内不使用不稳定的关节速度项。
- 入口控制：registry 资产的 `entry_control` 同时应用于 transition 和真正的 skill
  segment。`c5`、`b5`、`g14` 使用 3 个控制步的 GMT command blend。
- 动作对安全桥：`g15→c5` 使用 `stable_stand_bridge`，把高动态踢腿退出速度耗散后
  再进入 walk-to-run。焦点测试中该边界延迟约为 5.54 秒，属于明确的稳定性换延迟。
- 来源预览：只对白名单中的 `c9` 启用其已审计的 bridge future preview；其余资产
  exit contract 在这个冻结协议中仍关闭。
- Tracker：只使用冻结的 `gmt_g1`，不进行测试时更新。
- 恢复：关闭 executable recovery。
- 跌倒：连续 25 个异常控制帧才判定 persistent fall。这个规则是旧 93.8% 结果的
  一部分，不能与 5 帧公平协议混报。

## 代码入口

- 冻结配置：`experiments/transition/config/final_93p8_v1.yaml`
- 路由实现：`execution_runtime/transition/planner.py` 中的
  `TransitionPlanner._plan_final_93p8`
- runner 配置、资产证据速度和稳定退出：`experiments/transition/run.py`
- bridge 预览和资产入口控制：`execution_runtime/orchestrator.py`

## 2026-08-22 条件化主路门禁

旧的全局近优版本在 pressure-39 中恢复了 27 条破损 fresh 失败，但让 5 条历史成功
八动作样本回退，因此没有晋级。逐段反事实测试排除了“全局开近优”“全局关节速度
权重开/关”这两种单一规则，最终改为上述资产/动作对契约。

同一冻结配置下的合并焦点门禁完成 8/8：相对历史参考为 7/8，净恢复
`sequence_8_026_v0`，零历史回退、零路由错配、零资源/运行时失败；相对破损 fresh
基线恢复 8/8。当时 pressure-39 尚在运行，不能据此宣称 fresh-130 完成；
后来的完整 130 条正式验收已经独立完成，见本文开头。

严格质量审计没有让该候选直接晋级：在历史与候选都成功的 7 条焦点任务上，候选
的平均 jerk、滑脚和切换延迟分别高约 16.4%、16.6% 和 3.7%。它虽然净恢复一条
任务并消除一次跌倒，但“成功率恢复”不等于“所有接缝质量均改善”。因此已停止
pressure 后自动启动 fresh-130 的等待流水线；保留 pressure 结果作为覆盖证据，
下一步先复测少数动作对的历史稳定进入相位。

这些相位已经从历史成功段的 `reference_frames.npz` 直接恢复：把首个关节参考帧
与同一冻结资产的全部 `qpos[:, 7:]` 逐帧比较，五处最近帧的平均绝对误差均为
0。对应的 predecessor-specific 历史进入帧为 `g15→c5:15`、`squat_back→c5:40`、
`a14→g14:41`、`raise_and_spread_both_arms→b5:4`、`b9→g18:43`。它们只作为下一轮
局部候选，不会被扩展成全局固定入口。

`sequence_8_090_v0` 还存在一个独立质量来源：当前 c9 资产白名单在源 root speed
约 1.26 m/s 时强制启用 future preview，而历史全局 preview 只允许 0.2--0.5 m/s。
该边界相对历史增加约 386.7 rad/s³ jerk 和 0.0613 m/s 滑脚。当时拟定的下一候选会把 c9
恢复到历史速度带规则，并用 `b9→g18` 第 43 帧承担稳定进入；两项必须联合闭环通过。

```text
focused gate: experiments/transition/outputs_final_93p8_contract_probe8_v8_20260822/
historical audit: experiments/transition/outputs_final_93p8_contract_probe8_v8_20260822/reproduction_audit_vs_historical.json
broken-fresh audit: experiments/transition/outputs_final_93p8_contract_probe8_v8_20260822/candidate_audit_vs_broken_fresh.json
historical pressure: experiments/transition/outputs_final_93p8_contract_pressure39_20260822/
quality audit: experiments/transition/outputs_final_93p8_contract_probe8_v8_20260822/quality_audit_vs_historical.json
phase evidence: experiments/transition/results/final_93p8_historical_entry_phase_audit_20260822.json
```

pressure 集还暴露了一个历史上本来就失败的 `sequence_5_078_v0`，因此它不是本轮
修复造成的回退。当时的 CHOREO 在 `lean_forward→g20` 进入第 41 帧，入口高度误差约
0.2059 m、脚滑约 1.1657 m/s，随后跌倒。相同 `gmt_g1` 和相同动作资产下，已有一条
完整成功的短衔接正例：`lean_forward→g20` 进入第 26 帧，`g20→fighting_ready`
进入第 28 帧，两段延迟均为 0.78 s。两帧都已逐帧核对为资产内唯一零误差匹配。

这只是当时提出的 predecessor-specific 候选，未写入正式契约。当时计划先通过
单条闭环，再与原 8 条合并成 9 条成功率/质量门禁；正例证据不能代替复测结果。

```text
evidence: experiments/transition/results/sequence_5_078_motion_matching_phase_audit_20260822.json
verifier: scripts/benchmarks/verify_sequence_5_078_motion_matching_phase_audit.py
single probe: experiments/transition/config/final_93p8_sequence_5_078_phase_probe1.json
joint focus: experiments/transition/config/final_93p8_quality_probe9.json
```

## 从零复测命令

```bash
python experiments/transition/run.py \
  --device cpu \
  --methods choreo \
  --protocol final_93p8_v1 \
  --task-manifest experiments/transition/config/fair_transition_tasks_130.json \
  --output-dir <fresh-output-dir> \
  --no-resume
```

这是一次全新 130 条执行。不得从
`outputs_final_v5_contract_incremental130_v1/raw_trials.jsonl` 复制或合并记录。

## 冒烟验证

`sequence_8_032_v0` 已从零执行并完成 8/8 动作：

- `sequence_success=true`
- `fall=false`
- 8 个资产与旧记录完全一致
- 7 条 transition segment 路由与旧记录完全一致
- 稳定退出决策与旧记录完全一致
- g14 的 3 步入口渐变在运行日志中实际触发
- 20 步预览在 0.357 m/s 的 bridge 入口实际开启，在 0.033 m/s 时保持关闭

冒烟输出位于
`experiments/transition/outputs_final_93p8_v1_smoke_20260820/`。
