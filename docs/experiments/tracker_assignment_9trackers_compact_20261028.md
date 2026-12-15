# 实验 2：九 Tracker 紧凑配对实验（2026-10-28）

本版回应缩减试次的要求。数据来自当前 `configs/production_assets.json` 中可规划且有来源的 G1 SkillMotion。按固定 SHA256 排序选出 40 个动作，再确定性生成长度 2、3、5、8 各 20 条序列；80 条任务及自然语言描述冻结在 `configs/studies/tracker_assignment_compact_tasks_20261028.json`。不继承归档的 400 条任务。此结果的适用范围为这 40 个动作与 80 条序列，不能外推为全库性能。

## 试次和方法

| 部分 | 规模 |
|---|---:|
| 独立离线验证 | 40 技能 × 9 Tracker × 2 独立组 × 3 次 = 2,160 |
| 正式序列测试 | 80 序列 × 3 测试种子 × 11 方法 = 2,640 |
| 合计 | 4,800 次唯一试次 |

正式两张表均使用相同 11 行：Fixed GMT、SONIC、MimicLite、TWIST2、OpenTrack、FRoM-W1 (H-ACT)、HoloMotion、ProtoMotions GTP、Humanoid-GPT、Random Assignment、CHOREO Assignment。每行 240 次序列测试，每种长度 60 次。所有行使用相同任务与种子；固定组的不兼容、Reject、跌倒及提前终止都保留失败试次。固定组的“哪个 Tracker 更好”可直接在正式测试上比较；CHOREO 的技能选择只由独立验证组决定，不从正式测试结果挑选。

验证两组各 3 次，分别构造分配并在另一组上比较 `success_then_tracking` 与 `runtime_utility`；选中的规则及分配在正式序列前冻结。正式指标为 SSR@2/3/5/8、root-relative MPJPE、速度误差、跌倒率和两组分配一致率。省略 V5/V10/V20 敏感性及 Oracle，因此少量验证的分配结果可能不稳定；置信区间和未完成/基础设施故障须单独报告，不得写成全库或大样本结论。

本版配置为 `configs/studies/tracker_assignment_9trackers_compact_20261028.yaml`，冻结输入在 `outputs/assignment_nine_compact_20261028_v1`，八个 CPU 分片在 `outputs/assignment_nine_compact_20261028_parallel_v1`。按旧试次体积估计整个实验新增约 5–10 GiB，协调器要求启动时至少 20 GiB 可用，运行时保留 10 GiB。实际用量以逐试次记录为准。所有模型和 checkpoint 冻结；只用 CPU 并行，不占用现有 GPU 作业。

独立验证允许候选 Tracker 收集工程证据。正式多技能测试仍受候选准入、统一跟踪阈值/跌倒/轨迹对齐和实际有向交接证据约束；未通过时如实记录阻塞，不能通过修改标签或借用正式测试集结果绕过。
