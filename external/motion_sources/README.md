# CHOREO External Motion Source Discovery

Discovery pass on branch `20260613`, 2026-06-13. **Asset discovery + compatibility
audit only** — no large checkpoints were downloaded or committed. The structured
record is in [`sources_manifest.yaml`](sources_manifest.yaml); this file is the
prose summary.

## CHOREO target embodiment (what a source must reach)

From `configs/trackers/gmt_g1.yaml` and the GMT contract:

- Robot: **Unitree G1**, **23 DOF**, joint order `gmt_g1_23`, MuJoCo, 50 Hz control.
- SkillMotion storage: `qpos = (N, 30)` = root_pos(3) + root_quat **xyzw**(4) + dof_pos(23); `qvel = (N, 29)`.
- A source is "immediately useful" when it can produce, or be cheaply converted to, that qpos/qvel on the 23-dof G1.

## Sources investigated (8)

| # | Source | Type | License | G1? | Category |
|---|--------|------|---------|-----|----------|
| 1 | [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym) | RL policy | BSD-3-Clause | yes (12-dof legs) | **Immediate** |
| 2 | [GMT](https://github.com/zixuan417/humanoid-general-motion-tracking) | Tracking policy | repo LICENSE (unverified type) | yes (23-dof) | **Already integrated** |
| 3 | [NVlabs ProtoMotions](https://github.com/NVlabs/ProtoMotions) | Tracking policy | NVIDIA (verify) | yes (zero-shot) | **Later** |
| 4 | [PHC](https://github.com/ZhengyiLuo/PHC) | RL policy | unverified | no (SMPL) | **Rejected** |
| 5 | [MDM](https://github.com/GuyTevet/motion-diffusion-model) | Diffusion | MIT (code) | no (SMPL/HumanML3D) | **Later** |
| 6 | [MLD](https://github.com/ChenFengYe/motion-latent-diffusion) | Diffusion | MIT (code) | no (SMPL/HumanML3D) | **Later** |
| 7 | [Unitree LAFAN1 Retargeting](https://huggingface.co/datasets/unitreerobotics/LAFAN1_Retargeting_Dataset) | Motion dataset | CC-BY-4.0 | yes (~29-dof CSV) | **Immediate** |
| 8 | [AMASS](https://amass.is.tue.mpg.de/) | Motion dataset | research-only, registration | no (SMPL-H) | **Rejected** |

Coverage vs. acceptance criteria: 8 sources investigated (≥5), 4 RL/tracking
policies (≥2), 2 diffusion models (≥2), each with license + checkpoint +
compatibility + conversion notes.

## Recommended for immediate integration

### Unitree RL Gym (RL policy, BSD-3-Clause)
Native Unitree G1, trains in Isaac Gym and ships a **MuJoCo sim2sim deploy path**
plus a small pretrained G1 walking policy *inside the repo* (no big download).
Slots straight into CHOREO's existing RL-rollout path — the `RLPolicyRolloutAdapter`
+ recording-runner pattern from N5. Caveat: the locomotion policy is **leg-only
(12 DOF)** with a different joint order than `gmt_g1_23`, so a rollout records a
walking gait and qpos must be mapped to the 23-dof layout before SkillMotion export.

### Unitree LAFAN1 Retargeting Dataset (motion dataset, CC-BY-4.0)
Ubisoft LAFAN1 mocap **already retargeted to Unitree G1** (and H1/H1_2). Per-clip
CSV: 7 floating-base columns (position + quaternion) followed by joint angles in
radians at 30 Hz. License is permissive (CC-BY-4.0; also respect the upstream
LAFAN1/Ubisoft terms). This is the strongest dataset candidate because **no
SMPL→robot retargeting is needed** — conversion is a CSV→qpos parse plus a joint
mapping, then the existing SkillMotion feature pipeline. Caveat: the G1 CSV uses
the **full ~29/30-dof G1 joint set**, not CHOREO's 23-dof GMT subset, so a
documented joint-subset/order mapping to `gmt_g1_23` is required, and each clip's
tracked playability under GMT must be checked (some clips are very dynamic).

## Recommended for later integration

- **NVlabs ProtoMotions** — a general tracking policy that transfers to G1
  zero-shot, with a MuJoCo CPU test path. Highest capability, but a heavy
  NVIDIA/Isaac dependency stack and an NVIDIA license that must be verified
  before any download. Best pursued once the lighter G1 sources are wired.
- **MDM** and **MLD** (text-to-motion diffusion, MIT code) — generate
  SMPL/HumanML3D kinematics, so they need a SMPL→G1 retargeting step (the same
  Interaction-Mesh/IK approach Unitree used for LAFAN1) before SkillMotion
  export, plus no physics-feasibility guarantee. Pick **one** if pursuing the
  diffusion conversion path; MDM is the more common baseline, MLD samples faster.

### Diffusion integration update (2026-06-14) — REAL MDM integration COMPLETE

**MDM was selected and a real pretrained-MDM motion is now integrated end-to-end**
at the upper-body level. See `diffusion_models/mdm/README.md`, the config
`configs/sources/diffusion_mdm_wave_real.yaml`, the generator
`scripts/diffusion/generate_mdm_motion.py`, and the adapter
`middle_architecture/source_adapters/diffusion_motion.py`
(`DiffusionMotionAdapter`). Status:

- A genuine MDM clip was generated offline with the pretrained **50-step encoder
  checkpoint** (prompt *"a person stands still and waves their right hand"*) in
  an isolated venv → `generated/results.npy` `(1,22,3,80)` HumanML3D positions,
  `synthetic_fixture: False`. SMPL body models were **not** needed (22-joint
  positions via `recover_from_ric`); repo/checkpoint/CLIP/venv are all gitignored.
- It was retargeted via `upper_body_wave_v1` into a **real** G1 SkillMotion
  `skillmotion_library/diffusion_mdm_wave_right_hand/` (qpos `(199,30)`, qvel
  `(199,29)`, dof 23, `gmt_g1_23`), distinct from the synthetic
  `diffusion_wave_right_hand` fixture.
- The demo `configs/sequences/demo_diffusion_mdm_wave_real.yaml` runs green under
  `--motion-source skillmotion`; all existing validations still pass.
- The adapter still **refuses to fabricate full-body G1 qpos**: unsupported
  profiles raise `DiffusionRetargetingNotImplemented`.
- **Remaining blocker:** full-body HumanML3D/SMPL → `gmt_g1_23` retargeting
  (only the right-arm `upper_body_wave_v1` MVP is implemented).

## Rejected (this phase)

- **PHC** — SMPL humanoid in Isaac Gym, not G1/MuJoCo; output is not G1 qpos and
  needs a full SMPL→G1 retarget. Interesting for fall-recovery ideas only.
- **AMASS** — requires account registration and a research-only,
  non-redistributable license (violates the no-login-download rule here); SMPL-H
  body needs retargeting. HumanML3D is derived from AMASS and inherits the same
  gating. The LAFAN1-retargeted dataset already gives a license-clean, G1-native
  alternative.

## Downloads in this pass

None. Per the task's caution rules, nothing large was fetched and no binaries
were committed. `scripts/download_external_motion_sources.py` provides an
idempotent, **dry-run-by-default** download path for the safe candidates
(Unitree RL Gym, LAFAN1) when you choose to fetch them; downloaded files land
under `external/motion_sources/<subdir>/` and are gitignored.

GMT is the exception: its checkpoint is **already vendored** at
`assets/pretrained_checkpoints/pretrained.pt` and already drives CHOREO.

## Next recommended integration target

**Unitree LAFAN1 → SkillMotion**, via a new `CsvClipAdapter`:

```text
LAFAN1 G1 CSV (base + joint angles, 30 Hz)
→ parse to qpos (root_pos + xyzw quat + dof), map ~29-dof G1 -> gmt_g1_23
→ derive qvel (existing window-19 helper)
→ feature extraction (existing populate_skillmotion_features)
→ SkillMotion export into skillmotion_library/
→ run through --motion-source skillmotion (track with GMT)
```

It reuses almost the entire existing pipeline, needs no policy rollout, and adds
a genuinely new, diverse, license-clean motion library on the correct robot. The
only real engineering is the CSV parse and the 29→23 dof mapping, both of which
should be validated with a playability check (track a few clips through GMT and
gate on success margin) before bulk conversion.

## Directory layout

```text
external/motion_sources/
  README.md               # this file
  sources_manifest.yaml   # structured manifest
  rl_policies/            # downloaded RL policies land here (gitignored content)
  motion_tracking_policies/
  diffusion_models/
  datasets/               # downloaded datasets land here (gitignored content)
```
