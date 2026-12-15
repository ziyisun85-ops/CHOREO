# Configuration reference

> 当前主线动作统一由 `configs/skills.yaml` 定义：**主线动作 = TaskPlan 可规划动作**。
> 用 `python scripts/inventory_assets.py --actions-only` 查看实时数量和逐动作状态；
> 轨迹文件数、内部转场/恢复动作及待验证候选分别统计，不作为产品可规划动作数。
> 2026-09-24 G1 基线的恢复证据见 `outputs/restore_g1_20260924_20261016_v1/`；
> 后续工程接入以当前配置与 `agent.md` 为准，旧恢复快照不代表当前数量。

All paths are resolved from the repository root unless an entry explicitly
states otherwise. The artifact does not add a second configuration layer.

## Runtime configuration

| File | Purpose |
| --- | --- |
| `configs/harness.yaml` | Unitree G1 model/checkpoint paths, Runtime output, timing, fall detection, recovery, transition, and matching settings |
| `configs/skills.yaml` | Canonical action, source, and admitted `asset_id` registry |
| `configs/transitions.yaml` | Transition parameters and admitted bridge motions |
| `configs/sequences/*.yaml` | Ordered `action_id` demo sequences |

`configs/skills.yaml` is the source of truth. Planner output contains
`action_id`; Runtime resolves the concrete `asset_id`. Do not put evaluator
gold labels into these files.

## Mainline action catalog

`configs/skills.yaml` version 3 is the only maintained action catalog.
`role.purpose: task` identifies a user task action; `internal` identifies an
execution helper. A task enters the mainline and TaskPlan together when the
same source has `single_skill: passed` and `stand_transition: passed`.
Pending, warning, failed, or missing checks keep it out of the mainline.
The old independent `planner_visible` switch is rejected in version 3.
Version 2 snapshots remain readable with their original visibility rules.

The planner prompt, semantic retriever, CLI inventory and demo all use
`SkillRegistry.mainline_actions()`. The prompt includes the whole catalog.
New registrations store the actual validation results; a caller's request to
make an action visible cannot turn a skipped check into a pass.

```bash
python scripts/inventory_assets.py --actions-only
python scripts/run_harness_sequence.py --list-actions
python demo/demo.py --list-actions
```

These commands report the same `mainline_action_count` and action statuses.
`internal_action_count` and `pending_action_count` are maintenance counts.
An action can have several trajectory assets; asset count is not action count.

`execution.default_asset_id`, when present, pins a registered source in the
same action definition. Otherwise Runtime uses source priorities. The normal
harness no longer reads `configs/production_assets.json`; its historical
100-action choices were preserved in these per-action defaults. The JSON file
remains unchanged for historical callers. An explicitly supplied runtime
manifest still overrides the normal selection for isolated uses.

The legacy `diffusion_wave_right_hand` action now aliases `wave_right_hand`,
using the validated TEXEDO asset `sm_ed99b7c46f84` within the frozen 3,102-asset
scope. The historical synthetic fixture mapping remains in old snapshots;
new experiments must freeze the updated mapping before execution.

Catalog admission describes planning availability and recorded checks.
Tracker resource/asset compatibility and sequence execution gates still apply;
this configuration migration does not certify new physical trials.

## Tracker profiles

Tracker contracts live under `configs/trackers/`. Each profile records the
robot model, checkpoint, input/output dimensions, joint order, frequency,
normalization, gains, and entry/exit conditions. The normal Runtime and demo
select profiles through the `trackers` section of `configs/harness.yaml`:

```yaml
trackers:
  profiles_dir: configs/trackers
  default_tracker_id: twist2_g1
  enabled_tracker_ids: [sonic_g1, twist2_g1, opentrack_g1, mimiclite_g1, hact_g1, holomotion_g1, protomotions_gtp_g1, humanoid_gpt_g1]
  required_joint_dimension: 29
  compatibility_matrix: assets/trackers/compatibility_matrix.json
tracker_routing:
  enabled: true
  mode: sequence_risk_aware
  autonomous: true
  require_asset_evidence: true
  execution_protocol: one_shot
  freeze_validation_db: true
  require_validated_handoff_routes: true
  validated_handoff_routes: []
handoff:
  enabled: true
```

The shipped configuration enables autonomous routing. `default_tracker_id`
identifies the fallback profile; it does not pin autonomous execution to TWIST2.
`required_joint_dimension` rejects a Tracker unless both its reference and
controlled joints are 29-dimensional, including an explicit `--tracker` choice.
The frozen GMT policy remains 23-dimensional and is excluded from normal routing.
Policy output size may differ from 29 (H-ACT outputs 21 actions while controlling
29 joints). Existing 23-joint Skill assets retain zero-filled wrist references;
this conversion does not add wrist motion or physical admission evidence.
Automatic routing requires matching passed asset-level evidence even for the
new default TWIST2; otherwise it reports no eligible Tracker.
`--tracker auto` explicitly enables autonomous `sequence_risk_aware` routing.
Omitting `--tracker` preserves the supplied configuration. A concrete profile,
such as `--tracker sonic_g1`, selects a single supported profile for the whole
task, including transitions, stabilization, and recovery. Neither mode silently
retries another policy after an execution failure.
Relative checkpoint and model paths are resolved from the repository root.
External policies run in their profile's isolated `runtime_python` environment.

`skill.joint_order` selects the G1 29-joint Skill representation.
`skill.tracker_spec` remains the legacy GMT profile for compatibility; it does
not select the active policy. That comes from configured routing or `--tracker`.
External adapters map the reference into their native joint order and frequency.

Inspect profiles and check local resources without task execution, policy
initialization, or an LLM call:

```bash
python scripts/run_harness_sequence.py --list-trackers
python scripts/run_harness_sequence.py --tracker sonic_g1 --check-trackers
```

The catalog lists GMT, SONIC, TWIST2, OpenTrack, MimicLite, HoloMotion,
H-ACT (the FRoM-W1 tracking component), ProtoMotions GTP, and Humanoid-GPT
with their actual support and resource states. In automatic mode, `--check-trackers`
succeeds when at least one configured supported profile has its required local
resources; unavailable alternatives remain listed and are excluded. In single
mode it checks the selected profile. The separate `from_w1_g1` profile remains
`candidate`; use `hact_g1` for the admitted H-ACT component. A resource
check does not run the policy or certify motion quality.

Select a tracker through the existing G1 SkillMotion pipeline:

```bash
python scripts/run_harness_sequence.py --tracker auto --sequence configs/sequences/reviewer_smoke.yaml
python scripts/run_harness_sequence.py --tracker sonic_g1 --sequence configs/sequences/reviewer_smoke.yaml
python scripts/run_harness_sequence.py --tracker twist2_g1 --sequence configs/sequences/reviewer_smoke.yaml
python scripts/run_harness_sequence.py --tracker opentrack_g1 --sequence configs/sequences/reviewer_smoke.yaml
python scripts/run_harness_sequence.py --tracker mimiclite_g1 --check-trackers
python scripts/run_harness_sequence.py --tracker mimiclite_g1 --sequence configs/sequences/reviewer_smoke.yaml
python scripts/run_harness_sequence.py --tracker protomotions_gtp_g1 --check-trackers
python scripts/run_harness_sequence.py --tracker humanoid_gpt_g1 --check-trackers
python demo/demo.py --tracker sonic_g1 --skills stable_stand_bridge --headless
```

`mimiclite_g1` uses the official G1 ONNX release and matching `policy.yaml`
from [MimicLite sim2real](https://github.com/EGalahad/sim2real). Both files have
frozen SHA256 values in `configs/trackers/mimiclite_g1.yaml`; preflight rejects
a changed checkpoint or deployment configuration. Its `runtime_python` points
to a separate local CPU environment. The adapter maps canonical G1 23-joint
references to the native 29-joint layout, fills the six wrist joints, and
builds the official reference and observation history. No motion-library
conversion or model training is required.

Explicit `--tracker mimiclite_g1` pins MimicLite for the task. Automatic use
depends on the configured enabled profiles and frozen evidence, as for the
other trackers. A successful resource check or short engineering rollout does
not certify the whole motion library or establish directed handoff evidence.

The planner accepts `--config` and `--tracker` too. Selection is saved into the
generated bundle's `harness.yaml`, so its printed command, `--execute`, and
later execution use the same selection mode and frozen evidence settings:

```bash
python scripts/plan_choreo_task.py --config configs/harness.yaml --tracker auto --text "walk forward and kick" --llm-live --dry-run
```

Autonomous routing scores supported, locally available profiles per action
using frozen compatibility and validation evidence; candidate and unavailable
profiles are excluded. The first controller can be chosen without a live
handoff. Every later controller change requires an admitted directed edge and
passing runtime handoff gates. Without these, the router retains an admissible
controller or reports that it cannot form a route. Selection does not train or
update a policy, and failure does not trigger another policy trial.

Tracker execution admission requires completion without a fall or early
termination. Foot-slip and joint-limit violation metrics remain recorded and
penalized in routing scores; their magnitudes do not reject candidates. New
assignment experiments use their existing execution-success criterion without
additional slip/limit admission gates. The mainline five-seed evidence overlay
uses `assets/trackers/single_action_auto_evidence_20261104.json`; its producer
still verifies complete successful trials, finite diagnostics and matching asset
and checkpoint identities. Historical matrices and frozen experiments retain
their original rules and results; use a new snapshot for a new experiment.

Enabling autonomous selection does not establish new physical handoff evidence.
Current integration has not verified arbitrary live switching. Historical
candidate results and benchmark gates are not authorization for new runs.
Follow `agent.md` for engineering checks and physical execution.

The shipped directed-edge list is empty. Autonomous routing can choose the
first controller and a common controller for a sequence; it does not invent
permission to switch. An admitted edge's report hash, source/target asset
fingerprints, primary/secondary checkpoints and profile hashes must match,
and the report must record a completed, quality-admitted switch. The existing
runtime state, prewarm and action-continuity gates still apply afterward.

## Motion sources

| Directory or file | Purpose |
| --- | --- |
| `configs/sources/` | Qpos, RL, and diffusion source definitions |
| `configs/motion_profiles/` | Source motion conventions |
| `configs/retargeting/` | Robot retargeting mappings |
| `configs/generators.yaml` | Registered generation backends |
| `configs/source_onboarding_adapters.yaml` | Source onboarding dispatch |

Source adapters produce a SkillMotion candidate. Only validation and admission
may add it to `assets/actions/skills/` and `configs/skills.yaml`.

## Paper experiments

| File | Purpose |
| --- | --- |
| `experiments/main_table/config/main_table.yaml` | Table 1 methods, seeds, thresholds, execution, and GPU policy |
| `experiments/main_table/config/skills_formal_snapshot.yaml` | Frozen action registry used for the formal run |
| `configs/benchmarks/` | Auxiliary benchmark/source-adapter settings |

Paper runs use frozen models and zero test-time gradient updates. Formal
workers must remain serial and preserve raw JSONL failures.

## Machine-local values

- API secrets belong in environment variables or the ignored
  `configs/local_llm_credentials.py`.
- `configs/local_llm_credentials.py.example` documents supported LLM settings.
- Baseline-specific paths and environments are recorded under
  `external_baselines/environments/`.
- Do not commit credentials, local caches, virtual environments, or generated
  runtime outputs.
