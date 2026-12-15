# Table 5：异构来源接入（扩展样本）

本表在 `adapter` 分支上扩大测试规模，并把运行开始时动作库中的全部 2,969 个 Skill 都重新送入 adapter。动作库绝大多数原始 AMASS/LAFAN 文件当前不在本地，因此重转化以每个 Skill 已保存的标准 qpos 为可审计输入：重新规范化四元数、计算 qvel 与特征、保存为新 Skill，并完成 round-trip 检查；不把缺失的原始数据伪报成重新 retarget。

导入成功要求 schema、有限数值、23 个关节均不越限和保存/加载 round-trip 全部通过。执行成功要求冻结 GMT Tracker 与 Unitree G1 MuJoCo 完整执行、无跌倒且通过 admission。qpos 的 256 个执行样本已在运行前固化到资产 ID 清单，动作库增长不会重新洗牌；RL 和 diffusion 各运行 50 例，并分别预先随机选 5 例落盘目标动作视频。

| 来源 | 导入样本 | 导入成功率 | 执行样本 | 执行成功率 | 随机视频 | 平均转换耗时 | 目标 | 结果 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 动作库 qpos 重转化 | 2,969 | 2,969/2,969（100.0%） | 256 | 253/256（98.8%） | — | 14.384 ms | ≥90% | 通过 |
| RL policy | 50 | 50/50（100.0%） | 50 | 50/50（100.0%） | 5/5，内容唯一 5 | 3,760.761 ms | ≥80% | 通过 |
| MDM diffusion | 50 | 50/50（100.0%） | 50 | 50/50（100.0%） | 5/5，内容唯一 5 | 2,979.115 ms | ≥80% | 通过 |

总计 3,069 个结果齐全，三类来源均超过目标阈值。2,969 个库内动作全部重新转化成功；固定随机执行样本中的 3 个失败保留在分母和逐样本结果中。RL/diffusion 的 100 个生成样本全部导入并执行成功。

## 抽搐与限位优化

复查确认原参考 qpos 没有直接越限，但存在三类会在视频里表现为抽搐的问题：有限动作的未来观测错误回绕到首帧；从稳定站立直接进入生成动作时参考与 policy target 跳变；扩散末端缓停在拼接点把速度突然清零。修复后：

- 有限轨迹末端保持最后姿态且速度归零，不再向 policy 暴露首帧；生成动作进入前增加 18 帧 C2 五次过渡。
- RL 使用 4 Hz 四阶 Butterworth 零相位低通；diffusion 使用 torso-local 坐标对齐、2 Hz 四阶低通，并以匹配进入位置/速度/加速度、以零速度/零加速度结束的五次 Hermite 曲线缓停。
- 所有生成参考轨迹按 G1 XML 限位保留 0.05 rad 安全边界；GMT policy target 另以 RL 4 rad/s、diffusion 3 rad/s 限速，实际最大单控制步分别为 0.0800 rad 和 0.0600 rad。
- 100 个生成样本参考越限值为 0，真实跟踪越限帧为 0，硬限位投影 substep 为 0，最小参考硬限位余量为 0.10896 rad。

| 来源 | 最大帧间步长 | 最大速度 | 最大加速度 | 最大 jerk | 配置阈值 | 结果 |
|---|---:|---:|---:|---:|---|---|
| RL policy | 0.11021 rad | 3.30630 rad/s | 51.3621 rad/s² | 984.511 rad/s³ | 0.12 / 3.6 / 60 / 1200 | 通过 |
| MDM diffusion | 0.11641 rad | 3.49220 rad/s | 29.5260 rad/s² | 387.096 rad/s³ | 0.13 / 3.9 / 45 / 650 | 通过 |

## 实现与审计

- `LibraryQposReimportAdapter` 从库内标准 qpos 重新构建 30 维 qpos、29 维 qvel、运动特征及 `skill://` 来源关系，同时保留动作语义与角色元数据。
- RL 使用 Unitree RL Gym 官方 G1 velocity TorchScript policy 在 MuJoCo 中真实 rollout。
- diffusion 原始输入来自 MDM 官方 HumanML3D 50-step checkpoint 的真实采样，并要求 seed、prompt、model 与 `synthetic_fixture: false` provenance 全部匹配；优化复测复用冻结 raw，只重跑 adapter、GMT/MuJoCo 与视频，不把重复采样耗时伪算成转换。
- 录像器按 `skill_*` 执行记录选择目标动作视频，不再按目录名猜测，从而排除误拷贝 `stable_stand_bridge` 片段的可能。
- 录像器按 50 Hz 控制周期写 50 fps MP4，不再把 50 Hz 帧误标为 30 fps；汇总器把“5 个视频均成功写入、可解码、帧率正确且 SHA256 两两不同”列为 RL/diffusion 通过条件。
- 轨迹质量字段缺失不再默认成 0，而是硬失败；验证器覆盖末端不回绕、平滑降 jerk、限位留边、50 fps 编码、重复视频及超质量阈值反例。

## 随机落盘视频

固定随机种子在执行前选中了以下 case，10 个 MP4 均可解码且内容哈希唯一：

- RL：`rl_velocity_3012`、`rl_velocity_3018`、`rl_velocity_3029`、`rl_velocity_3035`、`rl_velocity_3045`（各 149 帧，50 fps）。
- diffusion：`mdm_right_arm_1022`、`mdm_right_arm_1034`、`mdm_right_arm_1039`、`mdm_right_arm_1047`、`mdm_right_arm_1050`（各 199 帧，50 fps）。
- 本地目录：`outputs/source_adapter_benchmark/table5_adapter_extended/videos/`。
- 每个视频的相对路径、字节数、帧数和完整 SHA256 见机器可读结果快照。

## 固定来源与可复现信息

- 动作库 inventory SHA256：`20e85bad1462ca6a2cb0a6de3345bb110ec872aeb4c59592bdd2b526022a4b8a`
- qpos 固定执行样本：`configs/benchmarks/table5_qpos_execution_sample_20260812.txt`（256 个唯一资产 ID）。
- Unitree RL Gym commit：`276801e46c5d433564f24658bac64f254b7d2d4b`
- Unitree policy SHA256：`cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d`
- MDM commit：`ef8edce6a53c6ab19e53b4d4dcf15bc0bc60a778`
- MDM checkpoint SHA256：`0fbdc8547c8f262b8838645586790b55f983d90db3bb7ed58e4b5d49429587ca`
- OpenAI CLIP weight SHA256：`40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af`
- 生成模型记录 seed、采样设备、joint-position recovery 方法和 `synthetic_fixture: false`。
- 机器可读结果：`experiments/main_table/results/table5_source_adapter_20260812.json`
- 完整逐样本本地证据：`outputs/source_adapter_benchmark/table5_adapter_extended/`

## 复现命令

```bash
HUMASKILL_MDM_ROOT="$PWD/external/motion_sources/diffusion_models/mdm" \
HUMASKILL_MDM_PYTHON="$PWD/external/motion_sources/diffusion_models/mdm/venv/bin/python" \
HUMASKILL_UNITREE_RL_ROOT="/path/to/unitree_rl_gym" \
python scripts/benchmarks/run_table5_source_adapter.py
```

只重转已验证的冻结 MDM raw 时使用：

```bash
python scripts/benchmarks/run_table5_source_adapter.py \
  --source diffusion --force --reuse-raw
```

`--reuse-raw` 会逐条验证真实生成标志、model、seed、prompt 和有限 motion，任一不匹配即失败。脚本支持 `--source`、可重复的 `--case-id`、`--force` 和安全 resume。完整结果集合、来源阈值、轨迹质量、预先选定的视频数量、帧率以及内容唯一性全部通过时，进程才以 0 退出。
