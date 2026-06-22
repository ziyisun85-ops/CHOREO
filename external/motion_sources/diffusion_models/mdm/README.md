# MDM (Motion Diffusion Model) — CHOREO external source

Selected diffusion candidate; **real integration completed 2026-06-14** on branch
`20260613`.

- Repo: https://github.com/GuyTevet/motion-diffusion-model (code: **MIT**)
- Paper: "Human Motion Diffusion Model" (Tevet et al.)
- CHOREO configs: `configs/sources/diffusion_mdm.yaml` (original),
  `configs/sources/diffusion_mdm_wave_real.yaml` (the real-output skill)
- Adapter: `middle_architecture/source_adapters/diffusion_motion.py`
- Generator helper: `scripts/diffusion/generate_mdm_motion.py`

## Why MDM was selected

Over MLD (the other shortlisted diffusion model): MIT code license, public
HumanML3D checkpoint, a clean scriptable offline generator, and — decisively —
its raw `results.npy` already yields HumanML3D **22-joint positions**, exactly
what the existing `upper_body_wave_v1` retargeter consumes (no extra format
decoder). MLD carries the identical SMPL→G1 retargeting burden with more deps.

## Integration status: REAL upper-body MVP — COMPLETE

A genuine pretrained-MDM motion has been generated, retargeted, exported as a G1
SkillMotion, and executed through CHOREO.

- **Real raw motion:** `generated/results.npy` (gitignored), produced by the
  pretrained **50-step encoder** checkpoint (`humanml_enc_512_50steps/model000750000.pt`),
  prompt *"a person stands still and waves their right hand"*, seed 10, guidance
  2.5 → `motion` shape `(1, 22, 3, 80)` HumanML3D joint positions (4 s @ 20 fps).
  The payload carries `choreo_provenance` with `synthetic_fixture: False`.
- **Real SkillMotion:** `skillmotion_library/diffusion_mdm_wave_right_hand/`
  (qpos `(199,30)`, qvel `(199,29)`, dof 23, `gmt_g1_23`, root xyzw, 50 fps),
  via `upper_body_wave_v1` (root/lower-body/waist/left-arm held to
  `stable_stand_bridge`; only `right_shoulder_pitch/roll/yaw` + `right_elbow`
  driven by the diffusion motion). Metadata: `synthetic_fixture: False`,
  `original_asset` = the real `results.npy`.
- **Demo:** `configs/sequences/demo_diffusion_mdm_wave_real.yaml` +
  `configs/skills_diffusion_mdm_real.yaml`, runs green under
  `--motion-source skillmotion`.

This is distinct from the **synthetic** `skillmotion_library/diffusion_wave_right_hand/`
(labeled `synthetic_fixture: true`), which is kept only for retargeter-plumbing
validation. Full-body retargeting is still unimplemented — unsupported profiles
raise `DiffusionRetargetingNotImplemented`; the adapter never fabricates qpos.

## How the real clip was generated here (reproducible)

Generation runs in an **isolated venv** (NOT the `gmt` runtime env), but turned
out to be lighter than first feared — **SMPL/SMPL-X body models are NOT needed**
for HumanML3D 22-joint *positions* (`recover_from_ric`); SMPL is only required
for mesh/`rot2xyz`, which `hml_vec` sampling never calls.

Environment built under this gitignored area:

- `repo/` — `git clone --depth 1` of the MDM code (MIT).
- `venv/` — `python -m venv --system-site-packages` off the `gmt` interpreter
  (inherits torch 2.4.1+cpu / numpy / torchvision / PIL / tqdm), plus
  `ftfy==6.1.3`, `regex`, `joblib==1.4.2` installed offline from wheels in
  `wheels/` (this host blocks pip's TLS to PyPI, so wheels were fetched with
  `urllib` and installed via `pip --no-index`).
- `clip_repo/` — `git clone` of openai/CLIP (added to `PYTHONPATH`).
- `clip_cache/ViT-B-32.pt` — genuine CLIP ViT-B/32 weights (SHA-verified).
- `checkpoints/humanml_enc_512_50steps/` — the unzipped 50-step checkpoint
  (`model000750000.pt` + `args.json`), fetched from the authors' Google Drive.
- `repo/model/smpl.py` — patched to a no-op SMPL stub (vendored clone only, not
  committed) so MDM instantiates without smplx / gated body models.

Run:

```bash
external/motion_sources/diffusion_models/mdm/venv/Scripts/python.exe \
  scripts/diffusion/generate_mdm_motion.py \
  --text "a person stands still and waves their right hand" \
  --motion-length 4.0 --seed 10
# -> external/motion_sources/diffusion_models/mdm/generated/results.npy (real MDM)
```

Then convert + export (runs in the `gmt` env, numpy only):

```python
from middle_architecture.source_adapters.diffusion_motion import (
    DiffusionMotionAdapter, DiffusionSourceConfig)
cfg = DiffusionSourceConfig.from_yaml("configs/sources/diffusion_mdm_wave_real.yaml")
ad = DiffusionMotionAdapter(cfg)
raw = ad.load_raw_motion("external/motion_sources/diffusion_models/mdm/generated/results.npy")
ad.export_skillmotion(raw)  # -> skillmotion_library/diffusion_mdm_wave_right_hand/
```

`repo/`, `venv/`, `clip_repo/`, `clip_cache/`, `wheels/`, `checkpoints/`, and
`generated/` are all **gitignored** — no large binaries are committed.

## TODO before full-body diffusion support

Implement full HumanML3D(22-joint)/SMPL → Unitree G1 `gmt_g1_23` retargeting
(IK / interaction-mesh, the family Unitree used for LAFAN1), then validate real
full-body MDM clips through qpos, features, SkillMotion export, and
`--motion-source skillmotion`. Until then, only `upper_body_wave_v1` is
supported and full-body profiles stay blocked by design.
