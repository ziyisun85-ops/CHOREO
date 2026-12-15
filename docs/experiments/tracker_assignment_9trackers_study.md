# 实验 2：九种 Tracker 的正式多技能对照

本版使用 `configs/studies/tracker_assignment_9trackers.yaml`，冻结输入位于
`outputs/assignment_nine_20261028_v2`，8 个验证分片准备于
`outputs/assignment_nine_20261028_parallel_v2`。沿用原实验的 400 条固定
SkillMotion 序列、长度 2/3/5/8、每序列 5 个测试种子、独立验证组及全部指标。
不使用旧稿公式（11）；技能级选择规则仍由独立验证集冻结。

## 两张正式结果表的共同方法行

| 方法行 | Tracker 集合与选择 |
|---|---|
| Fixed GMT | 全序列 GMT |
| Fixed SONIC | 全序列 SONIC |
| Fixed MimicLite | 全序列 MimicLite |
| Fixed TWIST2 | 全序列 TWIST2 |
| Fixed OpenTrack | 全序列 OpenTrack |
| Fixed FRoM-W1 (H-ACT) | 全序列官方 H-ACT 跟踪组件 |
| Fixed HoloMotion | 全序列 HoloMotion |
| Fixed ProtoMotions GTP | 全序列 ProtoMotions GTP |
| Fixed Humanoid-GPT | 全序列 Humanoid-GPT |
| Random Assignment | 只从该技能经独立验证的九种候选中随机选择 |
| CHOREO Assignment | 按独立验证集冻结的规则和实际可执行交接选择 |

表 1 为以上 11 行在 L=2/3/5/8 下的序列成功率。表 2 为**相同的 11 行**的
root-relative MPJPE、速度误差和跌倒率。每行 2,000 个配对测试试次，基础对照
共 22,000 次。两表同时保留 Reject、提前终止与跌倒，固定组遇到不兼容资产也保留
失败试次，不能删序列。所有组使用相同计划、初态/扰动、种子及过渡机制。

116 个技能 × 9 种 Tracker × 5 组 × 20 次 = 104,400 个独立离线验证试次。
V3/V5/V10/V20 用同一 20 次数据的预定前缀；不在同一实验中把已有测试种子
11/23/37/53/71 的九 Tracker 结果用于选择。完成后先冻结一个全局选择规则及
各预算/验证组的技能映射，再启动正式序列。敏感性序列测试 40,000 次，其中
基础 CHOREO V3/G0 的 2,000 次复用，总唯一正式测试试次 60,000 次，
全实验预计唯一试次 164,400 次。

本实验将 `hact_g1` 视为与 FRoM-W1 的 H-ACT 跟踪组件相关的历史候选配置，
不当作第十种独立 Tracker。FRoM-W1 标签也不代表调用其语言模型/动作生成器。

模型与 checkpoint 保持冻结，测试时无梯度更新。九种原生后端的 G1 机器人模型和
关节映射不完全相同；评价统一使用已定义的 23 个具名身体部位与相同成功/跌倒口径。
候选状态本身不等于正式序列准入。当前 FRoM-W1 与 HoloMotion 的候选证据、跟踪阈值与跌倒规则、
轨迹对齐、九 Tracker 的有向交接及 live 连续性都要在正式序列前核验。

## 资源和当前准入

2026-10-28 在当前 CHOREO 盘实测可用约 8.3 GiB。随机抽取旧离线验证的
500 个试次，证据体积均值约 0.416 MiB；104,400 个九 Tracker 验证试次
预计约 42 GiB，60,000 个长度 2–8 的序列试次按 4 倍单技能体积估算约 98 GiB。
合计约 140 GiB，尚需给其他作业和峰值留余量，所以配置把启动门槛设为
180 GiB。本估算是资源规划，不是结果，长度和记录体积的实际分布可能改变需求。
并行协调器首次启动要求当前盘至少 180 GiB 可用；每个工作进程运行时要求至少
10 GiB 可用，低于余量时监督器暂停并记录原因，容量恢复后可按试次键继续。
截至 2026-10-28，本机约 8 GiB 可用，首次启动检查记录在
`outputs/assignment_nine_20261028_parallel_v2/control/blocked.json`，试次完成数为 0。

代码自动生成 `fixed:<tracker>` 九行加 Random/CHOREO，两张正式结果表由同一
`manifest.methods` 生成，因此 Tracker 行严格一致。验证/测试使用确定性 trial key、
独立分片日志和可恢复的每试次 JSONL。跨 Tracker 有向交接必须是实际受支持且有证据
的路径；无法实现的目标分配保存 Reject，不能悄悄改用其他 Tracker。
