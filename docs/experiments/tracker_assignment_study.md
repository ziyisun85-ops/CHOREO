# 实验 2：技能级自适应 Tracker 选择

2026-10-24 修订。研究问题：面对不同 SkillMotion，自适应选择是否比固定或随机选择更有效、更稳定？
本实验评估当前实际实现，不复现旧稿公式（11）。仓库 `docs/paper/AAAI2027_CHEROE.pdf`
第5页实际包含该旧公式；公开项目页PDF和arXiv版本与本地稿不同。旧稿作为历史材料保留，
当前方法说明与伪代码以本文件和 `docs/paper/tracker_assignment_revision.tex` 为准。

## 六个正式对照组

Fixed GMT、Fixed SONIC、Fixed FRoM-W1（官方H-ACT G1跟踪组件）、Fixed HoloMotion、
Random Assignment、CHOREO Assignment。前四组固定整个任务的Tracker；后两组按资产分配，
重复出现的同一SkillMotion使用同一冻结分配。随机种子独立于物理/验证种子。

400条固定序列，L=2/3/5/8各100条，每条5个配对种子，每组2000次，六组12000次。
最新清单保留原100动作并加入16条已登记动作，共116条。所有组共享计划、资产、过渡算法、
准备段、控制步长、初始条件生成规则和随机种子。原生Tracker/模型、checkpoint、观测及其
G1关节映射固定，不训练、不做测试时梯度更新。各原生后端有不同关节/观测维度，使用同一
G1具名参考接口及共同身体部位评价；原生模型和资源差异须作为实验范围报告，不能宣称
所有后端的原生XML、质量分布或观测结构完全相同。

## 候选选择规则与独立比较

可选规则实现在 `execution_runtime/tracker/assignment.py`，不只存在于实验脚本中。

**success_then_tracking：** 对同一资产先取兼容且有执行成功证据、误差可测的候选集；
按以下元组从小到大排列，首项为选择结果：

```text
(-success_count / validation_count, MPJPE_m, velocity_error_mps, tracker_id)
```

成功率严格优先，不使用“接近”的可调窗口。只有相同成功率才比较MPJPE，再比较速度误差；
最后以Tracker ID确定性破平。这是分层比较，不把m与m/s相加，正的单位换算不改变次序。

**runtime_utility：** 比较现有 `TrackerRegistry.score_candidates` 的实际utility。
使用冻结的默认/覆盖参数，逐资产记录，关闭跨技能先验和序列级优化以比较技能级选择；
不把它称作旧公式（11）。成功Wilson下界、完成率、跌倒、MAJE、脚滑、限位、不确定性
及其权重/尺度均写入manifest。对candidate的临时支持标记只用于纯数学utility计算，
该分析注册表不进入Factory或Runtime，不能产生物理准入。

两种规则与Random使用完全相同的候选池。候选必须有至少一次完整、无共同跌倒、
E_max≤候选阈值的成功验证。按2026-11-04用户要求，主线与新实验不再以脚滑或关节
越界比例作为额外准入门槛；这些指标仍记录并参与runtime utility惩罚。历史冻结实验
保留原规则与结果，新实验须另建快照。成功率仍以所有计划验证为分母，不只计算
通过的试次。有一次通过不保证稳定，稳定性和 held-out 成功率单独评价。
无候选时保存None并统计拒绝，不能删掉困难资产或序列。两组都拒绝不能算“选择一致”。

每个SkillMotion–Tracker组合使用5个独立验证组，每组20次。V3/5/10取组内预先固定
前缀，V20取全组，共46400次离线验证。物理种子不与最终测试种子重叠；每次任务以同一
站姿参考初始化，在准备段结束、首个技能开始前施加该seed固定的二维速度增量，各分量
均匀采样于[-0.03,0.03]m/s。增量及实际执行轨迹保存；仅改变随机数种子而不改变物理状态
不构成独立扰动。所有组都遵守相同规则。

规则比较采用5个循环held-out折：在组g的V3前缀上选Tracker，使用组(g+1)mod5的20次
真实独立单技能验证结果评价该分配；不读取最终多技能测试结果。先最大化held-out单技能
成功率，再最小化MPJPE、速度误差，完全同分时按配置中预注册的规则顺序选择简单规则。
结果写 `rule_comparison.json`，然后冻结该规则作为所有V3/5/10/20正式测试的CHOREO方法。
这不是多技能SSR，也不增加或伪造物理Rollout；它是利用已执行且独立的held-out结果比较
单技能分配。两规则的完整验证结果和十对分配一致率都报告，不预设哪一种更优。

## 物理验证与准入

candidate状态可以经显式 `FixedTrackerValidationAdapter` 进入正常Harness进行有界的
SkillMotion–Tracker离线验证：固定一个Tracker，不换策略、不重试、不更新正式兼容矩阵、
不把全局profile升为supported。每次试次都重置共同参考状态；独立策略进程和冻结权重可
在试次之间复用以减少重复加载，缓存/物理状态在试次开始重置。首次初始化费用计入实际
验证成本，后续为摊销成本。并发只有一个episode，OMP/MKL/OPENBLAS及ORT推理线程各1。

正式序列执行仍保留主线资产指纹/checkpoint和有向交接准入、实时预热、连续性检查；
没有物理准入不能开放candidate，没有交接证据不能换策略，不能退回共同Tracker冒充原
分配。任务拒绝计失败，不归类成资源故障。采集独立验证证据与正式测试准入是两个阶段。

## 指标和记录

SSR/FR使用全部计划分母，Reject、提前结束、超时都保留。MPJPE使用23个共同具名G1
articulated body origins相对Root的位置，Root不纳入J，不做yaw对齐。E_max是逐帧平均
部位误差的最大值。速度误差使用相邻控制帧差分，完整序列包含segment边界。正式评价
包含准备段和转场；用于技能选择的误差只用技能段。失败的可观察前缀参与误差统计，
无轨迹的数量单列，不能补零。初始0.3m为预注册候选阈值，正式测试前须审阅独立验证证据。

所有后端共同的观测跌倒分类：任一控制帧Root低于0.20m，或torso_link倾角超过120度，
或共同具名身体部位与地面发生非足部接触。足部允许left/right_ankle_roll_link，额外
原生手指/手腕不属于共同23部位集合。接触由实际执行qpos在各原生XML上FK/碰撞重建，
不使用假轨迹或参考轨迹充当执行。各后端原生提前停止及其失败原因另存；该分类不声称
重写所有原生控制器的实时终止逻辑。保存root高度、躯干倾角和非法接触逐帧通道供复查。

保留SSR、MPJPE、Velocity Error、Fall Rate及Assignment Stability。五组分配报告全部
十对一致率；分配为None的资产在分母中，不能把两次拒绝算成稳定选择。验证成本为实际
墙钟秒数，不称作GPU时间。敏感性共40000次测试，其中V3/G0复用基础CHOREO的2000次，
所以基础与敏感性为50000个唯一测试Rollout，加46400次验证合计96400次。Oracle可选，
当前不计算，Gap留空。

## 当前入口和输出

```bash
python scripts/tools/run_assignment_study.py prepare --output-dir outputs/assignment_adaptive_NEW
python scripts/tools/run_assignment_study.py calibrate --output-dir outputs/assignment_adaptive_NEW
# 完成独立验证、物理/交接准入和阈值/时间对齐审阅后：
python scripts/tools/run_assignment_study.py test --output-dir outputs/assignment_adaptive_NEW
python scripts/tools/run_assignment_study.py sensitivity --output-dir outputs/assignment_adaptive_NEW
python scripts/tools/run_assignment_study.py aggregate --output-dir outputs/assignment_adaptive_NEW
```

calibrate执行独立验证，然后比较并冻结规则/分配和汇总；不会自动绕过正式测试准入。
原子episode.json、worker-local raw.jsonl及status.json支持完整试次resume、确定性key和
顺序sharding。中断脏目录和资源/运行时错误保留并停止，不覆盖或静默重跑失败。
checkpoint、实际资产数组、注册表、配置、源码快照、Git SHA/工作树变化、环境及命令日志
随运行保存。原生worker可从冻结源码快照启动，避免长任务期间的新开发改变后续原生推理。
全部本实验文件位于当前CHOREO真实目录，旧冻结数据不改写，不停止扩库或其他作业。
