# Figure 1 左栏素材

由 `scripts/demo/render_fig1_assets.py` 生成：`python scripts/demo/render_fig1_assets.py --out-dir fig1_assets`（commit `bc1056e657d3`，生成时工作区有未提交改动）。逐项来源、哈希与相机参数见 `manifest.json`。

只回放已存帧做运动学渲染，未运行策略、仿真、重定向或生成模型。右侧 Long-Horizon Skill Composition 转场图沿用现版，未重新生成。

统一样式：所有图同一画布尺寸、同一比例（1000 px/m）、地面锚点在同一像素；正交投影，俯角 12°，相机位于主体朝向右前方 30°。骨架 #1E60B4（远端按深度提亮），叠画按时间由浅到深（不透明度 0.25→1.00），轨迹 #E8833A 同样由浅到深；地面为同一投影下半径 0.6 m 的浅灰圆盘加接触阴影。PNG 为透明背景、600 dpi，由同名 SVG 光栅化。SVG 中地面、骨架、轨迹为矢量，G1 为嵌入的高分辨率渲染（每个关键帧一个可单独隐藏的 `<image>` 图层）。G1 用默认 29 自由度 Tracker 的机器人模型 `third_party/TWIST2/assets/g1/g1_sim2sim_29dof.xml` 渲染，网格与 `assets/robots/g1` 逐字节相同；23 自由度资产的腕关节按主线表示取 0。

| 行 | 文件（.svg / .png） | 内容 | 源文件 | asset_id（action_id） | 取帧位置 |
|---|---|---|---|---|---|
| 1 | `row1_motion_dataset_skeleton` | AMASS SMPL-X 身体 22 关节骨架（父子关系取自模型 kintree_table） | `external/motion_sources/retargeters/omniretargeting/tests/resources/amass/140_02_stageii.npz` (`aa9fbdf6d25e`) | `omni_amass_140_02_upright_shift`（`omni_amass_140_02_upright_shift`） | AMASS 帧 696（5.800 s）= G1 帧 24 |
| 1 | `row1_motion_dataset_g1` | 重定向后的 G1 关键帧 | `external/motion_sources/retargeters/omniretargeting/tests/resources/amass/140_02_stageii.npz` (`aa9fbdf6d25e`) | `omni_amass_140_02_upright_shift`（`omni_amass_140_02_upright_shift`） | G1 帧 24（0.800 s）= AMASS 帧 696 |
| 2 | `row2_rl_rollout_skeleton` | RL rollout 记录状态的 G1 运动学骨架（MuJoCo 刚体树） | `outputs/g1_dance_pipeline_mainline_20261023_v1/dynamic_assets/policy_episode_raw.npz` (`1ea06db819e0`) | `sm_f2d704a26ff6`（`g1_dance_pipeline_key3_dance_102`） | G1 帧 157（5.233 s）= 录制步 262.10（50 Hz） |
| 2 | `row2_rl_rollout_g1` | RL rollout 记录到的 G1 动作 | `outputs/g1_dance_pipeline_mainline_20261023_v1/dynamic_assets/policy_episode_raw.npz` (`1ea06db819e0`) | `sm_f2d704a26ff6`（`g1_dance_pipeline_key3_dance_102`） | G1 帧 157（5.233 s）= 录制步 262.10（50 Hz） |
| 3 | `row3_generative_skeleton_overlay` | T2M-GPT 输出 4 个关键帧骨架由浅到深叠画，细线为右手腕轨迹 | `outputs/t2mgpt_g1_mainline_20261023_v1/generated/results.npy` (`7e723c070a65`) | `sm_ebd5090bad43`（`t2mgpt_wave_right_hand_g1`） | 原始帧 20/26/32/38（1.000/1.300/1.600/1.900 s）= G1 帧 30/39/48/57 |
| 3 | `row3_generative_g1_overlay` | 对应 G1 关键帧由浅到深叠画 | `outputs/t2mgpt_g1_mainline_20261023_v1/generated/results.npy` (`7e723c070a65`) | `sm_ebd5090bad43`（`t2mgpt_wave_right_hand_g1`） | G1 帧 30/39/48/57（1.000/1.300/1.600/1.900 s）= 原始帧 20/26/32/38 |
| 3 | `row3_generative_g1_k1_frame030` | 对应 G1 关键帧 1（单帧） | `outputs/t2mgpt_g1_mainline_20261023_v1/generated/results.npy` (`7e723c070a65`) | `sm_ebd5090bad43`（`t2mgpt_wave_right_hand_g1`） | G1 帧 30（1.000 s）= 原始帧 20 |
| 3 | `row3_generative_g1_k2_frame039` | 对应 G1 关键帧 2（单帧） | `outputs/t2mgpt_g1_mainline_20261023_v1/generated/results.npy` (`7e723c070a65`) | `sm_ebd5090bad43`（`t2mgpt_wave_right_hand_g1`） | G1 帧 39（1.300 s）= 原始帧 26 |
| 3 | `row3_generative_g1_k3_frame048` | 对应 G1 关键帧 3（单帧） | `outputs/t2mgpt_g1_mainline_20261023_v1/generated/results.npy` (`7e723c070a65`) | `sm_ebd5090bad43`（`t2mgpt_wave_right_hand_g1`） | G1 帧 48（1.600 s）= 原始帧 32 |
| 3 | `row3_generative_g1_k4_frame057` | 对应 G1 关键帧 4（单帧） | `outputs/t2mgpt_g1_mainline_20261023_v1/generated/results.npy` (`7e723c070a65`) | `sm_ebd5090bad43`（`t2mgpt_wave_right_hand_g1`） | G1 帧 57（1.900 s）= 原始帧 38 |

## 对应关系与核验

- 第一行：G1 frame k = AMASS frame 600 + 4k (integer resample 120->30 fps)。AMASS 原片与 OmniRetargeting 实际输入的裁剪片段在所取帧上逐值相同；骨架用 `assets/robots/SMPLX_NEUTRAL_2020.npz` 与前 10 个 betas 做前向运动学（与重定向器一致）。骨架髋部朝向与 G1 根朝向相差 -0.33°。
- 第二行：G1 frame k = recording step k*399/239 (linspace resample 50->30 fps)；G1 帧 [157] 对应录制步 [262.1046]，与最近录制步的关节最大差 [0.0047] rad。左图是同一记录状态的 G1 刚体树骨架（附头部与足部网格中心）。
- 第三行：生成文件 SHA256 与资产记录的 `generated_output_sha256` 一致（True）；提示词“a person raises their right hand and waves above their head”。G1 frame k = raw frame f * 125/83, rounded to the stored frame，取帧偏差 [-4.0, -5.2, -6.4, -7.6] ms；关键帧都在 GMR 前 30 帧站姿混合窗口之后。显示变换：humanml3d[x,y,z] -> [x,-z,y], then rotate z by entry_blend.applied_yaw_rad (-1.349423)；骨架朝向与 G1 相差 0.1°。
- 三个资产均在 3,102 条冻结实验轨迹清单内：`omni_amass_140_02_upright_shift`=True，`sm_f2d704a26ff6`=True，`sm_ebd5090bad43`=True。
- `configs/skills.yaml` 登记的验证：`omni_amass_140_02_upright_shift` 单动作 passed、站姿衔接 passed；`sm_f2d704a26ff6` 单动作 passed、站姿衔接 passed；`sm_ebd5090bad43` 单动作 passed、站姿衔接 passed（报告文件均存在，路径见 manifest）。三者资产目录内都没有 `validation_report.json`，`assets/validation/validate.py` 会把这类资产列为缺项。
