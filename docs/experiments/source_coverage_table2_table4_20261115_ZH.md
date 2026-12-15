# Table 2 / Table 4 动作来源覆盖核查（Motion / RL Rollout / Generate）

> 核查日期：2026-11-15
> 性质：**只读复核**。未重跑仿真，未修改任何 episode、assignment、资产或结果文件；全部数字由已有
> `raw_formal_episodes.jsonl` 与冻结 `assets.json` / `metadata.yaml` 逐条复算。
> 统计脚本：`scripts/tools/analyze_source_coverage.py`；热力图脚本：`scripts/tools/plot_cross_source_heatmap.py`
> 统计输出：`${CHOREO_OUTPUTS}/source_coverage_20261115_v1/`
> （`summary.json`、逐 trial 的 `episodes.csv`、逐动作配对的 `cross_source_pairs.csv`、`tables.md`）
> 附录图：`docs/paper/figures/figA_cross_source_heatmap.pdf`（及 600 dpi PNG）

> **口径决定（2026-11-15）**：不补跑固定 Tracker；论文只在附录说明 CHOREO 完成了跨来源动作的连续执行。
> 附录定稿文本见 §6.1，它只对 CHOREO 行作陈述。

本文回答“长序列实验是否真的用到了不同来源的动作”这一问题，按三个子问题组织：
各类来源实际出现多少次（§3）、多少条序列同时用了两类或三类来源（§4）、这些混合来源序列的成功率和
主要失败位置（§5）。

“两个结果表”指：

- **Table 2**：Evidence-guided tracker assignment vs. eight fixed trackers（8 个固定 Tracker 行 + CHOREO 行）；
- **Table 4**：过渡方法对比（Direct / Fixed Hermite / Fixed Stand Bridge / Motion Matching / CHOREO）。
  Table 2 图注中的 “The CHOREO row equals that of Tab. 4” 即指这张表；两表 CHOREO 行是同一批 2,000 条 episode。

---

## 0. 结论先行

1. **两张表的指令集都包含三类来源。** 两表共用同一套 400 条指令（L=2/3/5/8 各 100 条）× 5 seed。
   1,800 个动作槽中 Motion 1,686（93.67%）、RL Rollout 102（5.67%）、Generate 12（0.67%）；
   **103/400 条指令（25.75%）混合了至少两类来源，其中 3 条同时包含三类。**
2. **实际执行层面需要区分行：**
   - **Table 4 全部 5 行**和 **Table 2 的 CHOREO 行**：三类来源都被实际执行（每行 Generate 段 57–59 个、RL 段 458–489 个）。
   - **Table 2 的 8 个固定 Tracker 行只执行了 Motion + RL。** 它们来自 `outline_prepared_20261102_v4`，该运行的冻结资产
     范围里没有 Generate 资产；含 `diffusion_wave_right_hand` 的 12 条指令 × 5 seed = **60 条 trial 在执行前被 block**
     （`action_has_no_asset_in_frozen_3102_scope`），并按失败计入每行 2,000 的分母。
   - 所以准确的说法是：**两张表的测试指令都覆盖三类来源；Table 4 每一行与 Table 2 的 CHOREO 行实际执行了三类来源；
     Table 2 的 8 个固定 Tracker 行只执行了 Motion 与 RL 两类。**
3. **CHOREO 在异源部分没有出现失败。** 实际执行的 487 个 RL 段、57 个 Generate 段全部成功；到达的
   **766 个跨来源边界全部过渡成功**（Motion→RL 322、RL→Motion 340、Motion→Gen 52、Gen→Motion 52），另有 5 个
   RL→RL 边界（两个不同 RL 策略之间）也全部成功；Motion→Motion 边界为 98.95%（5,909/5,972）。这些跨来源边界来自
   149 种不同的动作配对，7 个 RL/Generate 动作与 70 个不同的 Motion 动作衔接（§4.3，3×3 热力图见 §5.2）。
4. **混合来源序列成功率接近纯 Motion 序列。** CHOREO 混合来源 484/515 = **93.98%**（剔除 5 条执行前
   assignment reject 后 484/510 = 94.90%），纯 Motion 1,432/1,485 = **96.43%**；L=8 时混合来源反而更高
   （92.68% vs. 86.44%）。
5. **混合来源序列的失败全部落在 Motion 部分。** CHOREO 在混合来源指令上共 31 次失败：5 次是同一条指令
   （`sequence_3_089_v0`）在执行前被 assignment reject；其余 26 次中 18 次在 Motion→Motion 边界（stand bridge 13、
   seam 5）、8 次在 Motion 技能内部（转身踢、跑动接蹲/跳等动态动作）。**RL/Generate 技能内、跨来源边界、紧跟
   RL/Generate 的技能内均为 0 次；26 次中有 16 次发生在序列还没执行到任何 RL/Generate 动作之前。**
6. **覆盖是真实的，但很薄。** Generate 只有 1 个动作（TEXEDO 生成的右手挥手），12 条指令、60 条 trial；
   RL 的 6 个动作来自 2 个上游策略，其中 `rl_horse_squat` 一个动作就占 54/102 个 RL 槽。
   这些结果足以说明“异源动作在长序列里被真实执行、且不是失败来源”，但不足以支撑“对多种生成器/策略普遍有效”。

---

## 1. 两张表对应的运行与数据

| 表 / 行 | 运行目录 | 记录 | 冻结资产范围 | 含 Generate 资产 |
|---|---|---:|---|---|
| Table 2：8 个固定 Tracker 行 | `${CHOREO_OUTPUTS}/outline_prepared_20261102_v4`（`phase=fixed`） | 8 × 2,000 | `assets.json` 102 个动作：Motion 95、RL 7、Generate 0 | **否** |
| Table 2：CHOREO 行 = Table 4：CHOREO 行 | `${CHOREO_OUTPUTS}/outline_transition_nogmt_20261105_v3`（`choreo`） | 2,000 | `assets.json` 103 个动作：Motion 95、RL 7、Generate 1 | 是 |
| Table 4：4 个基线行 | `${CHOREO_OUTPUTS}/transition_nogmt_study_20261105_v3/views/v3_table` | 4 × 2,000 | 与 v3 相同（见下） | 是 |

- Table 4 基线是拼接视图：v2 6,375 条 + v3 2,600 条 + v2_overflow 1,025 条（`view_origin.json`）。v2 与 v3 的
  `assets.json`（sha256 `3e287359…`）和 `tasks.json`（sha256 `3593dd39…`）逐字节相同，因此资产与指令范围一致。
- v4 的 `tasks.json` 与 v3 只差 12 条：这 12 条指令的 `missing_actions` 为 `['diffusion_wave_right_hand']`。
- 复核：逐条重算的成功数与论文数字完全一致——SONIC 1,669、MimicLite 1,064、TWIST2 397、OpenTrack 127、
  FRoM-W1 1,045、HoloMotion 1,697、ProtoMotions GTP 739、Humanoid-GPT 1,092（各 /2,000）；Table 4 的 Direct 1,661、
  Fixed Hermite 1,734、Fixed Stand Bridge 1,861、Motion Matching 1,742、CHOREO 1,916。

---

## 2. 来源定义与冻结资产

来源取自每个资产 `metadata.yaml` 的 `source.type`，并与资产所在目录（`assets/motion|rl|generate/`）交叉校验，两者全部一致：

| 来源 | `source.type` | v3 资产数（角色） | Adapter 与上游 |
|---|---|---|---|
| Motion | `teleop_demo` / `qpos_clip` | 95（序列 89、序列+bridge 4、仅 bridge 2） | `GMRRetargetAdapter` 64；`Lafan1CsvClipAdapter`（LAFAN1）22；`QposClipAdapter` 9 |
| RL Rollout | `rl_rollout` | 7（序列 6、仅 bridge 1） | `RLPolicyRolloutAdapter`：`rl_horse_squat` ← RoboJuDo/ASAP `horse_squat.onnx`；`rl_walk_forward`、`rl_turn_left_45/90`、`rl_turn_right_45/180` ← 同一个 unitree_rl_gym G1 速度策略 `motion.pt`（sha256 `cf668f75…`，不同速度指令）；`rl_stabilize_stand`（仅 bridge）← GMT stand rollout |
| Generate | `text_motion_generated` | 1（序列） | `DiffusionMotionAdapter+RobotMotionNormalizer` ← TEXEDO，prompt “a person waves with the right hand”，seed 44 |

400 条指令实际用到 100 个原子动作：Motion 93、RL 6、Generate 1。v4 的冻结范围比 v3 少了唯一的 Generate 资产。

---

## 3. 问题一：各类来源实际出现了多少次

### 3.1 指令层（两张表共用）

| L | 指令数 | 动作槽 | Motion | RL | Generate |
|---|---:|---:|---:|---:|---:|
| 2 | 100 | 200 | 187 | 12 | 1 |
| 3 | 100 | 300 | 282 | 17 | 1 |
| 5 | 100 | 500 | 465 | 31 | 4 |
| 8 | 100 | 800 | 752 | 42 | 6 |
| All | 400 | 1,800 | 1,686 (93.67%) | 102 (5.67%) | 12 (0.67%) |

乘以 5 个 seed 后，每一行计划执行 Motion 8,430、RL 510、Generate 60 个动作槽。

### 3.2 执行层：每一行实际执行的技能段（成功段数 / 执行段数）

序列在第一次失败处终止，所以失败越多的行执行到的段越少。

**Table 2**

| 行 | Motion | RL | Generate | Bridge 段（来源） |
|---|---:|---:|---:|---|
| SONIC | 7,237/7,421 | 457/457 | 0（60 槽被 block） | Motion 3,136 |
| MimicLite | 5,652/6,157 | 378/378 | 0（60 槽被 block） | Motion 2,581 |
| TWIST2 | 2,921/3,733 | 205/257 | 0（60 槽被 block） | Motion 1,120 |
| OpenTrack | 1,746/3,200 | 224/224 | 0（60 槽被 block） | Motion 889 |
| FRoM-W1 | 6,775/7,088 | 434/434 | 0（60 槽被 block） | Motion 3,769 |
| HoloMotion | 7,397/7,469 | 469/469 | 0（60 槽被 block） | Motion 3,112 |
| ProtoMotions GTP | 4,488/5,311 | 331/332 | 0（60 槽被 block） | Motion 2,220 |
| Humanoid-GPT | 5,394/6,162 | 369/369 | 0（60 槽被 block） | Motion 2,445 |
| **CHOREO** | 8,115/8,131 | **487/487** | **57/57** | Motion 3,499 |

**Table 4**

| 行 | Motion | RL | Generate | Bridge 段（来源） |
|---|---:|---:|---:|---|
| Direct | 7,463/7,785 | 457/458 | 59/59 | — |
| Fixed Hermite | 7,630/7,868 | 465/465 | 59/59 | — |
| Fixed Stand Bridge | 7,983/8,049 | 489/489 | 59/59 | Motion 6,655 |
| Motion Matching | 7,686/7,758 | 472/473 | 59/59 | Motion 4,576、RL 1,881 |
| **CHOREO** | 8,115/8,131 | **487/487** | **57/57** | Motion 3,499 |

- 除 TWIST2（RL 205/257，失败全部在 `rl_horse_squat`，76/128）外，其余各行 RL 段至多失败 1 个（最低 331/332）；所有执行到的 Generate 段都成功。
- CHOREO 的 3,499 个 bridge 段全部是 `stable_stand_bridge`（Motion）。也就是说，CHOREO 行中的异源性来自
  **计划动作本身**，而不是插入的 bridge。Motion Matching 则使用了 1,881 次 RL bridge `rl_stabilize_stand`。

### 3.3 CHOREO 中各来源由哪些 Tracker 执行

CHOREO 每条指令分配一个 Tracker，执行中不切换。实际执行的技能段：

| Tracker | Motion | RL | Generate |
|---|---:|---:|---:|
| SONIC | 3,367 | 138 | 0 |
| MimicLite | 2,293 | 196 | 0 |
| HoloMotion | 2,271 | 148 | 57 |
| Humanoid-GPT | 160 | 5 | 0 |
| TWIST2 | 40 | 0 | 0 |

RL 段由 4 个不同 Tracker 执行；Generate 段只由 HoloMotion 执行（12 条 wave 指令都被分配给 HoloMotion）。

### 3.4 CHOREO 中每个非 Motion 动作的使用情况

| 动作 | 来源 / 上游 | 指令数 | Trial | 执行段（成功） | 含该动作的 trial 成功 |
|---|---|---:|---:|---:|---:|
| `rl_horse_squat` | RL / RoboJuDo-ASAP | 54 | 270 | 253 (253) | 248 (91.85%) |
| `rl_turn_right_180` | RL / unitree_rl_gym | 11 | 55 | 50 (50) | 50 (90.91%) |
| `rl_turn_left_45` | RL / unitree_rl_gym | 10 | 50 | 49 (49) | 44 (88.00%) |
| `rl_turn_right_45` | RL / unitree_rl_gym | 10 | 50 | 50 (50) | 50 (100.00%) |
| `rl_walk_forward` | RL / unitree_rl_gym | 10 | 50 | 50 (50) | 50 (100.00%) |
| `rl_turn_left_90` | RL / unitree_rl_gym | 7 | 35 | 35 (35) | 35 (100.00%) |
| `diffusion_wave_right_hand` | Generate / TEXEDO | 12 | 60 | 57 (57) | 57 (95.00%) |

“执行段”少于 trial 数，是因为该 trial 在执行到这个动作之前已失败或被 block；这些 trial 的失败位置见 §5.4。

---

## 4. 问题二：多少条序列同时使用了两类或三类来源

### 4.1 指令层（两张表共用，单位：条指令；trial 数 = ×5）

| L | 仅 Motion | Motion+RL | Motion+Gen | Motion+RL+Gen | 混合合计（≥2 类） |
|---|---:|---:|---:|---:|---:|
| 2 | 87 | 12 | 1 | 0 | 13 |
| 3 | 83 | 16 | 1 | 0 | 17 |
| 5 | 68 | 28 | 3 | 1 | 32 |
| 8 | 59 | 35 | 4 | 2 | 41 |
| All | 297 | 91 | 9 | 3 | **103（25.75%）** |

- 每一行有 515 条混合来源 trial，其中 15 条同时含三类来源。
- 不存在只含 RL 或只含 Generate 的指令；混合比例随 L 增加（13% → 41%）。

含 Generate 的 12 条指令（M=Motion，R=RL，**G**=Generate；★ 为三类来源）：

| 指令 | L | 来源序列 | Generate 位置 |
|---|---:|---|---:|
| `sequence_2_094_v0` | 2 | G M | 1 |
| `sequence_3_092_v0` | 3 | M G M | 2 |
| `sequence_5_015_v0` | 5 | M M G M M | 3 |
| `sequence_5_075_v0` | 5 | M M G M M | 3 |
| `sequence_5_085_v0` ★ | 5 | M M G M R | 3 |
| `sequence_5_092_v0` | 5 | M M M M G | 5 |
| `sequence_8_012_v0` ★ | 8 | M M R M G M M M | 5 |
| `sequence_8_040_v0` ★ | 8 | M M M R M M G M | 7 |
| `sequence_8_066_v0` | 8 | M G M M M M M M | 2 |
| `sequence_8_069_v0` | 8 | M G M M M M M M | 2 |
| `sequence_8_074_v0` | 8 | M M M M M G M M | 6 |
| `sequence_8_093_v0` | 8 | M M M M M G M M | 6 |

### 4.2 执行层：实际执行到不同来源的 trial

- **CHOREO**：Motion+RL 437、Motion+Gen 42、三类 15 条 trial 实际执行到了两类或三类来源的技能段（共 494，其中 484 条完成整条指令）；
  另有 16 条混合 trial 在执行到非 Motion 动作之前失败，5 条执行前被 block。
- **Table 2 固定 Tracker**：实际执行到 Motion+RL 的 trial 数为 SONIC 422、MimicLite 352、TWIST2 254、
  OpenTrack 214、FRoM-W1 400、HoloMotion 429、ProtoMotions GTP 310、Humanoid-GPT 346；**没有任何 trial 执行到 Generate**。

### 4.3 跨来源衔接的具体动作（CHOREO）

400 条指令里共有 161 个跨来源的指令边界（Motion→RL 68、RL→Motion 71、Motion→Gen 11、Gen→Motion 11），
对应 149 种不同的动作配对；乘以 5 个 seed 后计划 805 个，实际到达 766 个，全部过渡成功。7 个非 Motion 动作的衔接情况：

| 非 Motion 动作 | 来源 / 上游 | 指令数 | 执行段（成功） | Motion→该动作（成功/到达） | 该动作→Motion（成功/到达） | 不同的前驱 / 后继 Motion 动作 |
|---|---|---:|---:|---:|---:|---:|
| `rl_horse_squat` | RL / ASAP | 54 | 253 (253) | 143/143 | 121/121 | 28 / 25 |
| `rl_turn_right_180` | RL / unitree_rl_gym | 11 | 50 (50) | 45/45 | 45/45 | 10 / 9 |
| `rl_walk_forward` | RL / unitree_rl_gym | 10 | 50 (50) | 40/40 | 45/45 | 7 / 8 |
| `rl_turn_right_45` | RL / unitree_rl_gym | 10 | 50 (50) | 30/30 | 50/50 | 6 / 9 |
| `rl_turn_left_45` | RL / unitree_rl_gym | 10 | 49 (49) | 44/44 | 44/44 | 7 / 8 |
| `rl_turn_left_90` | RL / unitree_rl_gym | 7 | 35 (35) | 20/20 | 35/35 | 4 / 7 |
| `diffusion_wave_right_hand` | Generate / TEXEDO | 12 | 57 (57) | 52/52 | 52/52 | 11 / 10 |
| 合计 | | | 544 (544) | 374/374 | 392/392 | 70 个不同 Motion 动作 |

- “Motion→该动作”少于“该动作→Motion”或反之，是因为该动作有时位于指令首位（没有前驱）或末位（没有后继）。
- 另有 1 个 RL→RL 指令边界：`sequence_3_031_v0` 中 `rl_walk_forward`（unitree_rl_gym）→ `rl_horse_squat`（ASAP），5/5 成功；
  它两侧都是 RL，不计入上表与跨来源合计。

每个非 Motion 动作前后衔接的 Motion 动作如下。名称省略了 `_stageii` 后缀和 `-` 分隔符；括号内是该配对出现的指令数（大于 1 时才标注）；
完整 `action_id` 与指令 ID 见 `cross_source_pairs.csv`。

<details><summary><code>rl_horse_squat</code>：28 个前驱、25 个后继 Motion 动作</summary>

- 前驱（Motion → `rl_horse_squat`）：a6_lift_box (2)、c7_run_backwards (2)、raise_right_hand_fast (2)、0028_jumping1、a4_look、a5_pick_up_box、b13_walk_turn_right_45、b20_walk_with_box、b21_put_down_box_to_walk、b5_walk_backwards、c11_run_turn_left_90、c14_run_turn_right_90、c16_run_turn_right_135、c19_run_to_hop_to_walk、c26_run_to_crouch、c5_walk_to_run、dance、dance_waltz、g10_roundhouse_leading_left、g17_push_kick_left、g18_push_kick_right、g4_spinning_back_kick、kick_walk、put_down_raised_hands、raise_both_arms、step_forward_then_torso_twist、turn_left_110、turn_right_90
- 后继（`rl_horse_squat` → Motion）：raise_arms_forward_arc (2)、0023_throwing_hard2、a4_look、b7_walk_backwards_turn_forwards、b9_walk_turn_left_90、c11_run_turn_left_90、c15_run_turn_right_45、c22_run_with_box、c7_run_backwards、c9_run_backwards_turn_run_forward、d3_conversation_gestures、dance_waltz、e2_turn_around_left、g12_cresent_left、g14_roundhouse_body_left、g15_roundhouse_body_right、g4_spinning_back_kick、kick_walk、lean_forward_arms_open、raise_arms_then_lean_forward、raise_right_hand_fast、step_back_right_face_right_diagonal、step_forward_then_torso_twist、throwcatch_3、turn_right_90

</details>

<details><summary><code>rl_turn_right_180</code>：10 个前驱、9 个后继 Motion 动作</summary>

- 前驱（Motion → `rl_turn_right_180`）：0012_sitting2、50020_shake_arms、a5_pick_up_box、at_ease_then_step_back、c19_run_to_hop_to_walk、c21_run_to_pick_up_box、c22_run_with_box、g14_roundhouse_body_left、g4_spinning_back_kick、spread_both_arms
- 后继（`rl_turn_right_180` → Motion）：crouch_down (2)、b21_put_down_box_to_walk、d3_conversation_gestures、g10_roundhouse_leading_left、g2_sidekick_leading_left、jolt_then_stand_tall、raise_arms_then_lean_forward、raise_both_arms、stand_up

</details>

<details><summary><code>rl_walk_forward</code>：7 个前驱、8 个后继 Motion 动作</summary>

- 前驱（Motion → `rl_walk_forward`）：stand_up (2)、0012_sitting2、a2_sway、c19_run_to_hop_to_walk、g14_roundhouse_body_left、g5_back_kick、throwcatch_3
- 后继（`rl_walk_forward` → Motion）：c26_run_to_crouch (2)、0023_throwing_hard2、g18_push_kick_right、general_a3_swing_arms_while_stand、hands_rest_forward、hold_arms_out、raise_right_hand_fast、stand_idle

</details>

<details><summary><code>rl_turn_right_45</code>：6 个前驱、9 个后继 Motion 动作</summary>

- 前驱（Motion → `rl_turn_right_45`）：a6_lift_box、at_ease_then_step_back、general_a3_swing_arms_while_stand、stand_idle、stand_ready、stand_up
- 后继（`rl_turn_right_45` → Motion）：raise_and_spread_both_arms (2)、0012_sitting2、0023_throwing_hard2、50020_shake_arms、a2_sway、g12_cresent_left、jolt_then_stand_tall、raise_arms_forward_arc、stand_up

</details>

<details><summary><code>rl_turn_left_45</code>：7 个前驱、8 个后继 Motion 动作</summary>

- 前驱（Motion → `rl_turn_left_45`）：c20_run_to_jump_to_walk (2)、put_down_raised_hands (2)、at_ease_then_step_back、b19_walk_to_pick_up_box、b21_put_down_box_to_walk、d3_conversation_gestures、step_forward_then_torso_twist
- 后继（`rl_turn_left_45` → Motion）：kick_leg (2)、c19_run_to_hop_to_walk、c20_run_to_jump_to_walk、g14_roundhouse_body_left、g4_spinning_back_kick、raise_right_hand_fast、stand_idle、stand_up

</details>

<details><summary><code>rl_turn_left_90</code>：4 个前驱、7 个后继 Motion 动作</summary>

- 前驱（Motion → `rl_turn_left_90`）：0021_catching_and_throwing、a4_look、a5_pick_up_box、hold_arms_out
- 后继（`rl_turn_left_90` → Motion）：at_ease_then_step_back、c26_run_to_crouch、crouch_down、kick_walk、raise_arms_forward_arc、stand_idle、stand_up

</details>

<details><summary><code>diffusion_wave_right_hand</code>：11 个前驱、10 个后继 Motion 动作</summary>

- 前驱（Motion → `diffusion_wave_right_hand`）：0012_sitting2、0023_throwing_hard2、0028_jumping1、a5_pick_up_box、b11_walk_turn_left_135、b19_walk_to_pick_up_box、b7_walk_backwards_turn_forwards、c5_walk_to_run、dance_waltz、stand_idle、step_back_right_face_right_diagonal
- 后继（`diffusion_wave_right_hand` → Motion）：a6_lift_box (2)、b17_walk_to_hop_to_walk1、c4_run_to_walk1、crouch_down、dance、g14_roundhouse_body_left、squat_back、step_forward_once、throwcatch_3、turn_right_90

</details>

---

## 5. 问题三：混合来源序列的成功率和主要失败位置

### 5.1 按来源组合的成功率（成功 / trial，%）

**Table 2**

| 行 | 仅 Motion | Motion+RL | Motion+Gen | Motion+RL+Gen | 混合合计 | All |
|---|---:|---:|---:|---:|---:|---:|
| SONIC | 1,276/1,485 (85.93) | 393/455 (86.37) | 0/45 (0.00)† | 0/15 (0.00)† | 393/515 (76.31) | 1,669/2,000 (83.45) |
| MimicLite | 842/1,485 (56.70) | 222/455 (48.79) | 0/45 (0.00)† | 0/15 (0.00)† | 222/515 (43.11) | 1,064/2,000 (53.20) |
| TWIST2 | 330/1,485 (22.22) | 67/455 (14.73) | 0/45 (0.00)† | 0/15 (0.00)† | 67/515 (13.01) | 397/2,000 (19.85) |
| OpenTrack | 76/1,485 (5.12) | 51/455 (11.21) | 0/45 (0.00)† | 0/15 (0.00)† | 51/515 (9.90) | 127/2,000 (6.35) |
| FRoM-W1 | 814/1,485 (54.81) | 231/455 (50.77) | 0/45 (0.00)† | 0/15 (0.00)† | 231/515 (44.85) | 1,045/2,000 (52.25) |
| HoloMotion | 1,292/1,485 (87.00) | 405/455 (89.01) | 0/45 (0.00)† | 0/15 (0.00)† | 405/515 (78.64) | 1,697/2,000 (84.85) |
| ProtoMotions GTP | 585/1,485 (39.39) | 154/455 (33.85) | 0/45 (0.00)† | 0/15 (0.00)† | 154/515 (29.90) | 739/2,000 (36.95) |
| Humanoid-GPT | 859/1,485 (57.85) | 233/455 (51.21) | 0/45 (0.00)† | 0/15 (0.00)† | 233/515 (45.24) | 1,092/2,000 (54.60) |
| **CHOREO** | 1,432/1,485 (96.43) | 427/455 (93.85) | 42/45 (93.33) | 15/15 (100.00) | **484/515 (93.98)** | 1,916/2,000 (95.80) |

† 执行前被 block（无 Generate 资产），不是执行失败。

**Table 4**

| 行 | 仅 Motion | Motion+RL | Motion+Gen | Motion+RL+Gen | 混合合计 | All |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 1,231/1,485 (82.90) | 383/455 (84.18) | 32/45 (71.11) | 15/15 (100.00) | 430/515 (83.50) | 1,661/2,000 (83.05) |
| Fixed Hermite | 1,285/1,485 (86.53) | 397/455 (87.25) | 37/45 (82.22) | 15/15 (100.00) | 449/515 (87.18) | 1,734/2,000 (86.70) |
| Fixed Stand Bridge | 1,374/1,485 (92.53) | 433/455 (95.16) | 39/45 (86.67) | 15/15 (100.00) | 487/515 (94.56) | 1,861/2,000 (93.05) |
| Motion Matching | 1,293/1,485 (87.07) | 390/455 (85.71) | 44/45 (97.78) | 15/15 (100.00) | 449/515 (87.18) | 1,742/2,000 (87.10) |
| **CHOREO** | 1,432/1,485 (96.43) | 427/455 (93.85) | 42/45 (93.33) | 15/15 (100.00) | **484/515 (93.98)** | 1,916/2,000 (95.80) |

**CHOREO 按长度**

| L | 仅 Motion | 混合来源 | 混合来源（剔除执行前 block） |
|---|---:|---:|---:|
| 2 | 435/435 (100.00) | 65/65 (100.00) | 65/65 (100.00) |
| 3 | 412/415 (99.28) | 77/85 (90.59) | 77/80 (96.25) |
| 5 | 330/340 (97.06) | 152/160 (95.00) | 152/160 (95.00) |
| 8 | 255/295 (86.44) | 190/205 (92.68) | 190/205 (92.68) |
| All | 1,432/1,485 (96.43) | 484/515 (93.98) | 484/510 (94.90) |

L=3 混合来源的 8 次失败中，5 次是 `sequence_3_089_v0` 的执行前 assignment reject，另 3 次是 `sequence_3_015_v0`
在第一个 Motion→Motion 边界跌倒。

### 5.2 跨来源边界的过渡结果（成功 / 到达）

**Table 2**

“跨来源合计”只含两侧来源不同的边界（前四列）；RL→RL 单列，它两侧都是 RL（`sequence_3_031_v0` 中
`rl_walk_forward` → `rl_horse_squat`，两个不同 RL 策略之间），不计入跨来源。

| 行 | Motion→RL | RL→Motion | Motion→Gen | Gen→Motion | 跨来源合计 | RL→RL | Motion→Motion |
|---|---:|---:|---:|---:|---:|---:|---:|
| SONIC | 287/287 | 322/322 | 0/0 | 0/0 | 609/609 (100.00) | 5/5 | 5,324/5,411 (98.39) |
| MimicLite | 208/218 | 287/287 | 0/0 | 0/0 | 495/505 (98.02) | 5/5 | 4,094/4,365 (93.79) |
| TWIST2 | 91/114 | 137/186 | 0/0 | 0/0 | 228/300 (76.00) | 1/5 | 1,821/2,409 (75.59) |
| OpenTrack | 54/71 | 184/199 | 0/0 | 0/0 | 238/270 (88.15) | 5/5 | 1,224/1,545 (79.22) |
| FRoM-W1 | 264/268 | 330/330 | 0/0 | 0/0 | 594/598 (99.33) | 5/5 | 4,983/5,120 (97.32) |
| HoloMotion | 299/299 | 326/326 | 0/0 | 0/0 | 625/625 (100.00) | 5/5 | 5,368/5,539 (96.91) |
| ProtoMotions GTP | 162/169 | 254/256 | 0/0 | 0/0 | 416/425 (97.88) | 5/5 | 3,281/3,613 (90.81) |
| Humanoid-GPT | 199/199 | 284/284 | 0/0 | 0/0 | 483/483 (100.00) | 5/5 | 4,103/4,179 (98.18) |
| **CHOREO** | 322/322 | 340/340 | 52/52 | 52/52 | **766/766 (100.00)** | 5/5 | 5,909/5,972 (98.95) |

**Table 4**

| 行 | Motion→RL | RL→Motion | Motion→Gen | Gen→Motion | 跨来源合计 | RL→RL | Motion→Motion |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct | 293/293 | 327/327 | 54/54 | 54/54 | 728/728 (100.00) | 5/5 | 5,541/5,574 (99.41) |
| Fixed Hermite | 300/301 | 329/329 | 54/54 | 54/54 | 737/738 (99.86) | 5/5 | 5,605/5,677 (98.73) |
| Fixed Stand Bridge | 324/324 | 342/342 | 54/54 | 54/54 | 774/774 (100.00) | 5/5 | 5,821/5,891 (98.81) |
| Motion Matching | 308/309 | 330/332 | 54/54 | 54/54 | 746/749 (99.60) | 5/5 | 5,524/5,715 (96.66) |
| **CHOREO** | 322/322 | 340/340 | 52/52 | 52/52 | **766/766 (100.00)** | 5/5 | 5,909/5,972 (98.95) |

各行跨来源边界的成功率都不低于同一行的 Motion→Motion 边界。

**3×3 来源转移热力图（CHOREO 行）**：`docs/paper/figures/figA_cross_source_heatmap.pdf`（另有 600 dpi PNG）。
行为前一个动作的来源，列为后一个动作的来源；格子颜色与上方数字是实际执行的转移数（到达的边界数，颜色为对数刻度），
下方数字是过渡成功率；“—” 表示没有任何指令包含该来源组合。非对角线 4 格即上表 CHOREO 行的跨来源边界（共 766 个），
对角线为同来源转移；合计 6,743 次转移、6,680 次成功（99.07%）。

### 5.3 混合来源 trial 的首个失败位置

定义（按 episode 中第一个 `success=False` 的 segment 判定）：

- **执行前 block**：`status=blocked`。Table 2 固定 Tracker 行的 60 条是无 Generate 资产；CHOREO 与 Table 4 各行的 5 条是
  `sequence_3_089_v0` 的 assignment reject（Table 4 基线沿用 CHOREO 的 Tracker 分配）；
- **RL/Gen 技能内**：失败段是 RL 或 Generate 技能段；
- **涉及 RL/Gen 的边界**：失败段是两侧至少一侧为 RL 或 Generate 动作的过渡段（seam / bridge / post），含跨来源边界与 RL→RL 边界
  （后者只在 TWIST2 出现 4 次）；
- **紧跟 RL/Gen 的 Motion 技能**：失败段是 Motion 技能，且前一个动作是 RL 或 Generate；
- **Motion→Motion 边界**、**Motion 技能（前一动作为 Motion 或序列开头）**：其余位置；
- **序列级**：所有段都成功，但 e_max > 0.3 m，或触发序列级（5 帧）跌倒判定。

Direct 没有过渡段，边界附近的跌倒记在下一个技能段内。

**Table 2**

| 行 | 失败 | 执行前 block | RL/Gen 技能内 | 涉及 RL/Gen 的边界 | 紧跟 RL/Gen 的 Motion 技能 | Motion→Motion 边界 | Motion 技能 | 序列级 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SONIC | 122 | 60 | 0 | 0 | 11 | 13 | 38 | 0 |
| MimicLite | 293 | 60 | 0 | 10 | 44 | 57 | 93 | 29 |
| TWIST2 | 448 | 60 | 52 | 76 | 20 | 89 | 145 | 6 |
| OpenTrack | 464 | 60 | 0 | 28 | 104 | 55 | 215 | 2 |
| FRoM-W1 | 284 | 60 | 0 | 4 | 20 | 40 | 54 | 106 |
| HoloMotion | 110 | 60 | 0 | 0 | 5 | 21 | 24 | 0 |
| ProtoMotions GTP | 361 | 60 | 1 | 9 | 54 | 56 | 174 | 7 |
| Humanoid-GPT | 282 | 60 | 0 | 0 | 48 | 5 | 169 | 0 |
| **CHOREO** | **31** | 5 | **0** | **0** | **0** | 18 | 8 | 0 |

**Table 4**

| 行 | 失败 | 执行前 block | RL/Gen 技能内 | 涉及 RL/Gen 的边界 | 紧跟 RL/Gen 的 Motion 技能 | Motion→Motion 边界 | Motion 技能 | 序列级 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | 85 | 5 | 1 | 0 | 11 | 0 | 65 | 3 |
| Fixed Hermite | 66 | 5 | 0 | 1 | 5 | 5 | 50 | 0 |
| Fixed Stand Bridge | 28 | 5 | 0 | 0 | 5 | 13 | 5 | 0 |
| Motion Matching | 66 | 5 | 1 | 3 | 3 | 26 | 27 | 1 |
| **CHOREO** | **31** | 5 | **0** | **0** | **0** | 18 | 8 | 0 |

### 5.4 CHOREO 混合来源失败逐条（31 次，10 条指令）

失败原因全部为 `fall_detected`（assignment reject 除外）。B*k* 表示第 *k* 与 *k*+1 个动作之间的边界，S*k* 表示第 *k* 个技能。

| 指令 | L | Tracker | 非 Motion 动作位置 | 失败 seed 数 | 首个失败位置 |
|---|---:|---|---|---:|---|
| `sequence_3_089_v0` | 3 | — | R@1 `rl_horse_squat` | 5 | 执行前 assignment reject（`no_common_tracker_with_independent_validation_evidence`） |
| `sequence_8_058_v0` | 8 | HoloMotion | R@7 `rl_turn_right_180` | 5 | B1 `squat_back` → `g3_sidekick_leading_right`（seam 3、stand bridge 2） |
| `sequence_8_045_v0` | 8 | SONIC | R@4 `rl_turn_left_45`、R@8 `rl_horse_squat` | 5 | B6 `squat_back` → `raise_right_hand_fast`（stand bridge） |
| `sequence_3_015_v0` | 3 | MimicLite | R@3 `rl_horse_squat` | 3 | B1 `c13_run_turn_left_135` → `c19_run_to_hop_to_walk`（stand bridge） |
| `sequence_8_093_v0` | 8 | HoloMotion | G@6 `diffusion_wave_right_hand` | 3 | B1 `c10_run_backwards_stop_run_forward` → `c19_run_to_hop_to_walk`（bridge 2、seam 1） |
| `sequence_5_018_v0` | 5 | HoloMotion | R@1 `rl_horse_squat` | 3 | S4 `g4_spinning_back_kick` ×2；B4 `g4_spinning_back_kick` → `squat_back`（seam）×1 |
| `sequence_5_042_v0` | 5 | HoloMotion | R@4 `rl_horse_squat` | 2 | S2 `g20_reverse_spin_crescent_right` |
| `sequence_8_043_v0` | 8 | SONIC | R@3 `rl_horse_squat` | 2 | S2 `c26_run_to_crouch` |
| `sequence_5_077_v0` | 5 | MimicLite | R@1 `rl_horse_squat` | 2 | S4 `c11_run_turn_left_90` ×1；B4 `c11_run_turn_left_90` → `fighting_ready_stance`（stand bridge）×1 |
| `sequence_5_063_v0` | 5 | MimicLite | R@4 `rl_turn_left_45` | 1 | S3 `c20_run_to_jump_to_walk` |

主要失败位置：

1. **`squat_back` 之后的边界**：2 条指令共 10 次（B1 of `8_058`、B6 of `8_045`）。`squat_back` 是 v3 唯一改过入口合约的资产，
   但该改动只在它作为首个动作时生效，对应 `8_058`。
2. **跑动类动作之后的 stand bridge / seam**：2 条指令共 6 次（`3_015`、`8_093`），都发生在第一个边界，
   此时还没执行到 RL/Generate 动作。
3. **动态 Motion 技能内部**：转身踢、反向旋踢、跑接蹲、跑接跳、跑动转身，共 8 次（另有 2 次在这些动作之后的边界）。

26 次执行中失败里，16 次发生在序列还没执行到任何 RL/Generate 动作之前；其余 10 次（`5_018`、`5_077`、`8_045`）
发生在 RL 段已成功完成、并又执行了至少一个 Motion 动作之后，失败点仍在 Motion 技能或 Motion→Motion 边界上。

### 5.5 Table 2 固定 Tracker 行的补充观察

- **Generate 的 60 条 block 会压低每个固定 Tracker 行 3.0 pp**，而 CHOREO 在这 60 条上成功 57 条。去掉这 12 条指令，
  在共同的 388 条指令（1,940 trial）上：CHOREO 1,859/1,940 = 95.82%；HoloMotion 87.47%、SONIC 86.03%、
  Humanoid-GPT 56.29%、MimicLite 54.85%、FRoM-W1 53.87%、ProtoMotions GTP 38.09%、TWIST2 20.46%、OpenTrack 6.55%。
  CHOREO 相对最强固定 Tracker（HoloMotion）的差距从 2,000 分母下的 +10.95 pp 变为 +8.35 pp。
- 固定 Tracker 在“紧跟 RL 的 Motion 技能”上有失败（OpenTrack 104、ProtoMotions GTP 54、Humanoid-GPT 48、MimicLite 44、
  SONIC 11）；CHOREO 在该位置为 0。其中 MimicLite 41/44、Humanoid-GPT 43/48、ProtoMotions GTP 36/54、SONIC 11/11
  是 RL 之后接的踢腿类动作（如 `g12_crescent_left`、`g14_roundhouse_body_left`），OpenTrack 只有 34/104 是踢腿。
  本核查不足以把这些失败归因到来源本身：同一 Tracker 在纯 Motion 指令中的技能内失败也以踢腿为主
  （MimicLite 337/368、Humanoid-GPT 432/551、SONIC 135/135）。

---

## 6. 附录文本与写作边界

### 6.1 附录定稿文本（English，可直接粘贴）

```latex
\paragraph{Cross-source continuous execution.}
The long-horizon instructions used in Tab.~2 and Tab.~4 draw on all three asset
sources. Of their 1,800 action slots, 1,686 are Motion assets, 102 are RL Rollout
assets (six actions from two policies), and 12 use a single Generate asset.
103 of the 400 instructions (25.8\%) combine at least two sources: 91 combine
Motion with RL Rollout, 9 combine Motion with Generate, and 3 combine all three.
Tab.~\ref{tab:cross_source} groups CHOREO's 2,000 trials by the sources in their
instructions. CHOREO completes 484 of the 515 mixed-source trials (94.0\%),
including all 15 trials of the three-source instructions. All 487 RL Rollout
segments and all 57 Generate segments executed by CHOREO succeed.
Fig.~\ref{fig:cross_source} shows every source-to-source transition it executes:
all 766 boundaries reached between actions of different sources transition
successfully (Motion$\to$RL Rollout 322, RL Rollout$\to$Motion 340,
Motion$\to$Generate 52, Generate$\to$Motion 52), as do the 5 boundaries that join
rollouts of two different RL policies. These cross-source boundaries span 149
distinct action pairs, in which the six RL Rollout actions and the Generate action
are joined to 70 different Motion actions. Of the 31 failed mixed-source trials,
5 belong to one instruction rejected before execution because no tracker had
independent validation evidence; the other 26 are falls inside Motion skills or
at Motion-to-Motion boundaries. No failure occurs inside an RL Rollout or
Generate segment or at a boundary involving one.

\begin{table}[h]
\centering
\small
\caption{CHOREO trials grouped by the asset sources in the instruction (five seeds
per instruction). A trial succeeds only if every action is completed; the five
rejected trials count as failures.}
\label{tab:cross_source}
\begin{tabular}{lrrrr}
\toprule
Sources in instruction & Instr. & Trials & Successes & SSR (\%) \\
\midrule
Motion only                     & 297 & 1,485 & 1,432 & 96.43 \\
Motion + RL Rollout             &  91 &   455 &   427 & 93.85 \\
Motion + Generate               &   9 &    45 &    42 & 93.33 \\
Motion + RL Rollout + Generate  &   3 &    15 &    15 & 100.00 \\
\midrule
Any mixed                       & 103 &   515 &   484 & 93.98 \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[h]
\centering
\includegraphics[width=\columnwidth]{figures/figA_cross_source_heatmap.pdf}
\caption{Source-to-source transitions executed by CHOREO on the long-horizon
benchmark (400 instructions, five seeds). Rows: source of the preceding action;
columns: source of the next action. Cell colour (log scale) and the upper number
give the transitions executed, i.e.\ boundaries reached; the lower number gives
the share that transitioned successfully. A dash marks source pairs that no
instruction contains. The RL Rollout$\to$RL Rollout cell joins rollouts of two
different policies.}
\label{fig:cross_source}
\end{figure}
```

数字出处：来源构成见 §3.1、§4.1；成功率见 §5.1；段与边界见 §3.2、§5.2；动作配对见 §4.3；失败位置见 §5.3、§5.4。
“six actions from two policies” 指 ASAP horse squat 与 unitree_rl_gym G1 速度策略（§2）。

### 6.2 写作边界

1. **附录只对 CHOREO 行作陈述。** 正文和附录都不要写“Table 2 所有行都执行了三类来源”：8 个固定 Tracker 行没有 Generate 资产，
   含它的 60 条 trial 在执行前被 block（§0、§5.5）。另外，Table 2 的 CHOREO 行（v3）与固定行（v4）不是同一次运行，
   `squat_back` 入口合约也不同；详见
   `${CHOREO_OUTPUTS}/analysis_outline_20261110/analysis_outline_20261110.md` 第 I1、I2 节。
2. **异源复用在主文中能讲多重**：可以讲“异源资产在长序列中被真实、大量执行，且不是失败来源”——证据是 25.75% 的指令混合来源、
   CHOREO 下 RL/Generate 段零失败、766 个跨来源边界零失败、混合序列失败全部在 Motion 部分。**不宜讲**“对多种生成器/策略
   普遍有效”：Generate 只有 1 个生成器的 1 个动作（60 trial），RL 只有 2 个上游策略且一半槽位是 `rl_horse_squat`。
   如果主文要把异源复用作为核心卖点，下一步应提高长序列指令中 Generate / RL 动作的数量与种类，而不是先扩大 Motion 库规模。
3. **混合与纯 Motion 的成功率差是描述性的**：同一指令的 5 个 seed 不独立，本文未做显著性检验；差距由 10 条指令驱动，
   其失败点都在 Motion 部分。
4. **其他实验**：消融与鲁棒性（`mainline400_choreov3_ablation_robustness_20261113_v1`）使用同一 400 条指令和 v3 资产，
   指令层来源构成与 §3.1、§4.1 相同；本文没有统计它们的执行层来源。

---

## 7. 复现

```bash
OUT=${CHOREO_OUTPUTS}/source_coverage_20261115_v1
${CONDA_ROOT}/bin/python scripts/tools/analyze_source_coverage.py \
  --assets ${CHOREO_OUTPUTS}/outline_transition_nogmt_20261105_v3/assets.json \
  --run table2_fixed=${CHOREO_OUTPUTS}/outline_prepared_20261102_v4/results/raw_formal_episodes.jsonl@fixed \
  --scope-assets table2_fixed=${CHOREO_OUTPUTS}/outline_prepared_20261102_v4/assets.json \
  --run table4=${CHOREO_OUTPUTS}/transition_nogmt_study_20261105_v3/views/v3_table/results/raw_formal_episodes.jsonl \
  --out-dir "$OUT"
python3 "$OUT/format_tables.py" "$OUT" > "$OUT/tables.md"
${CONDA_ROOT}/bin/python scripts/tools/plot_cross_source_heatmap.py \
  --summary "$OUT/summary.json" --group 'table4|choreo' --out-dir docs/paper/figures
```

- 约 35 s（CPU，单进程；v4 原始日志 3.0 GB）。`--assets` 用 v3 的 `assets.json` 定义每个 `action_id` 的来源；
  `--scope-assets` 用 v4 自己的 `assets.json` 统计其范围外（被 block）的动作槽。
- `summary.json`：每个 `run|method` 的全部计数；`episodes.csv`：每条 trial 一行（来源组合、实际执行来源、首个失败位置）；
  `cross_source_pairs.csv`：每个跨来源动作配对一行（计划 / 到达 / 成功次数与指令 ID）。
- 热力图字体沿用 fig1–fig3 的 Comic Neue（`--font-dir` / `--font-family` 可改），尺寸 3.5 × 2.55 in，适合单栏 `\columnwidth`。
- v4 固定阶段还包含 `fixed:gmt_g1`（不在 Table 2 中），统计输出里保留但本文未使用。
