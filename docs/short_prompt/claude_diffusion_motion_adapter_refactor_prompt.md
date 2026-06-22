# Claude Code Prompt: General DiffusionMotionAdapter Refactor for CHOREO

You are working on HumaSkill / CHOREO on branch `20260613`.

## Goal

Refactor `DiffusionMotionAdapter` into a general diffusion-motion ingestion system.

The adapter should **not** assume that every diffusion model outputs human motion. When a new diffusion model is connected, it should automatically inspect the generated motion clip, detect its representation type, choose the correct conversion path, and export a tracker-usable `SkillMotion` whenever possible.

Do **not** modify `main`.  
Do **not** commit or push.  
Do **not** fabricate G1 qpos.  
Do **not** expose unvalidated motion to the planner.

---

## Current Context

CHOREO already has:

- `SkillMotion` as the standard robot motion unit
- final active library: `skillmotion_library/`
- final planner skill config: `configs/final_planner_skills.yaml`
- tracker-level validated skills
- real MDM diffusion demo: `diffusion_mdm_wave_right_hand`
- existing upper-body HumanML3D-to-G1 retargeting profile: `upper_body_wave_v1`

Current limitation:

`DiffusionMotionAdapter` mainly supports one real MDM / HumanML3D upper-body wave case. Now it should become a modular adapter that can handle multiple diffusion output types.

---

## Core Idea

The adapter should implement this pipeline:

```text
diffusion raw output
→ format/type detection
→ parser
→ canonical motion representation
→ conversion / retargeting / normalization
→ G1 qpos/qvel
→ SkillMotion export
→ schema/features validation
→ optional tracker-level validation
→ status report
```

Important distinction:

```text
Human diffusion output
→ human motion representation
→ human-to-G1 retargeter
→ SkillMotion

Robot qpos diffusion output
→ robot motion representation
→ robot motion normalizer
→ SkillMotion
```

Do **not** force all diffusion outputs into human motion.

---

## Required Modules and Their Meaning

Implement or refactor the diffusion adapter around the following modules.

### 1. `DiffusionMotionFormatDetector`

Purpose:

Detect what type of motion representation the diffusion output contains.

It should inspect:

- file extension
- array shape
- `.npz` / `.pkl` / `.json` keys
- joint count
- joint names
- fps
- robot name
- skeleton type
- qpos dimension
- root position / quaternion availability
- metadata fields
- value ranges

It should output:

```yaml
detected_type:
confidence:
required_parser:
required_conversion_path:
missing_fields:
warnings:
```

Possible detected types:

```text
human_joints
smpl_or_body_params
robot_qpos
robot_joint_targets
robot_actions_or_commands
unknown
```

If confidence is low, return `unknown` and block conversion honestly.

---

### 2. `DiffusionMotionParser`

Purpose:

Read the raw diffusion output and convert it into a canonical internal object.

Create parser classes as needed, for example:

- `MDMHumanML3DParser`
- `HumanML3DPositionParser`
- `RobotQposParser`
- `GenericJointPositionParser`
- `GenericMotionFileParser`

Each parser should:

- load the raw file
- validate shape and keys
- infer or read fps
- preserve source metadata
- return `CanonicalHumanMotion` or `CanonicalRobotMotion`

---

### 3. `CanonicalMotion`

Purpose:

Base class / shared dataclass for all intermediate motion representations.

It should contain common fields such as:

```yaml
motion_type:
fps:
num_frames:
source_path:
source_model:
prompt:
metadata:
```

This is not a SkillMotion yet. It is only an internal normalized representation before robot conversion.

---

### 4. `CanonicalHumanMotion`

Purpose:

Unified representation for human-body diffusion outputs.

Use this for:

- MDM / HumanML3D 22-joint position output
- generic 3D human joint positions
- SMPL-derived body joints if available

Suggested fields:

```yaml
joint_positions:
joint_names:
fps:
root_trajectory:
skeleton_type:
source_model:
prompt:
metadata:
```

Conversion path:

```text
CanonicalHumanMotion
→ RetargeterRegistry
→ human-to-G1 retargeter
→ G1 qpos/qvel
→ SkillMotion
```

---

### 5. `CanonicalRobotMotion`

Purpose:

Unified representation for robot motion diffusion outputs.

Use this when the diffusion model directly outputs:

- G1 qpos
- robot qpos
- robot joint positions
- joint targets
- robot reference trajectories

Suggested fields:

```yaml
robot:
qpos:
qvel:
joint_order:
fps:
root_pos:
root_quat:
joint_pos:
joint_vel:
metadata:
```

Conversion path:

```text
CanonicalRobotMotion
→ RobotMotionNormalizer
→ G1 qpos/qvel
→ SkillMotion
```

This path does not require human retargeting.

---

### 6. `RetargeterRegistry`

Purpose:

Select the correct human-to-G1 retargeter based on `retarget_profile`.

Supported profile for now:

```text
upper_body_wave_v1
```

This should call the existing HumanML3D right-arm wave retargeter.

Unsupported full-body profiles must be blocked clearly, for example:

```text
full_body_walk_v1
full_body_dance_v1
full_body_general_v1
```

If unsupported, raise or record:

```text
DiffusionRetargetingNotImplemented
```

Do not fake full-body G1 retargeting.

---

### 7. `RobotMotionNormalizer`

Purpose:

Normalize robot motion output into CHOREO-compatible G1 qpos/qvel.

It should check:

- qpos shape
- qvel shape, or compute qvel if missing
- fps
- joint order
- robot name
- root position availability
- root quaternion convention
- NaN / inf
- joint limits if available
- root height reasonableness
- velocity explosions

It should support robot qpos diffusion outputs when metadata is sufficient.

If required fields are missing, block conversion with a clear status.

---

### 8. `SkillMotionExporter`

Purpose:

Export final G1 qpos/qvel as a standard SkillMotion folder.

Each exported SkillMotion must include:

```text
metadata.yaml
qpos.npy
qvel.npy
features.npz
```

Metadata should preserve source traceability:

```yaml
source:
  type: diffusion_generated
  generator:
  original_asset:
  prompt:
  detected_type:
  conversion_path:
  retarget_profile:

tracking:
  tracker_validated:
  stand_transition_validated:
```

Do not expose exported motion to planner unless tracker-level validation passes.

---

### 9. `DiffusionConversionStatus`

Purpose:

Record the result of every conversion attempt.

It should write a status JSON for every attempt.

Supported statuses:

```text
converted
blocked_unknown_format
blocked_missing_required_fields
blocked_retarget_not_implemented
blocked_invalid_motion
debug_only_not_callable
validation_failed
tracker_validation_failed
```

Example success:

```yaml
status: converted
detected_type: human_joints
confidence: 0.94
parser: MDMHumanML3DParser
retarget_profile: upper_body_wave_v1
output_skillmotion: skillmotion_library/diffusion_mdm_wave_right_hand
warnings: []
errors: []
```

Example blocked:

```yaml
status: blocked_retarget_not_implemented
detected_type: smpl_or_body_params
reason: full_body_retargeter_not_available
output_skillmotion: null
```

---

## Supported Motion Categories

The adapter should consider these categories.

### 1. Human joint-position motion

Example:

```text
MDM / HumanML3D 22-joint output
```

Path:

```text
human joints
→ CanonicalHumanMotion
→ human-to-G1 retargeter
→ SkillMotion
```

### 2. SMPL / SMPL-X / body-model parameters

Path:

```text
SMPL params
→ body joints if possible
→ CanonicalHumanMotion
→ retargeter
→ SkillMotion
```

If body model assets are unavailable, mark blocked honestly.

### 3. Robot qpos motion

Example:

```text
diffusion model directly outputs G1 qpos
```

Path:

```text
robot qpos
→ CanonicalRobotMotion
→ RobotMotionNormalizer
→ SkillMotion
```

No human retargeting is needed.

### 4. Robot joint target motion without root

Path:

```text
joint targets
→ require or reconstruct root
→ CanonicalRobotMotion
→ SkillMotion or blocked
```

If root state is required but unavailable, block clearly.

### 5. Robot action / command trajectory

Example:

```text
action sequence
velocity commands
latent references
policy references
```

Path:

```text
actions / commands
→ rollout or reconstruct qpos if possible
→ SkillMotion
```

If qpos/qvel cannot be reconstructed, block.

### 6. Generic motion files

Supported extensions to inspect:

```text
.npy
.npz
.pkl
.json
.csv
```

Infer type only when confidence is high. Otherwise return `blocked_unknown_format`.

---

## Required Files

Create or update:

```text
middle_architecture/source_adapters/diffusion_motion.py
middle_architecture/source_adapters/diffusion_formats.py
middle_architecture/source_adapters/diffusion_parsers.py
middle_architecture/source_adapters/diffusion_retarget_registry.py
middle_architecture/source_adapters/robot_motion_normalizer.py
```

Add validation / demo support if needed.

---

## Example Configs

Add example configs for:

1. real MDM HumanML3D output
2. synthetic HumanML3D fixture
3. robot qpos diffusion output example
4. unsupported full-body request
5. unknown format blocked example

Do not break the existing real MDM demo:

```text
diffusion_mdm_wave_right_hand
```

---

## Validation Requirements

For every exported SkillMotion, validate:

- `metadata.yaml`
- `qpos.npy`
- `qvel.npy`
- `features.npz`
- qpos/qvel shape
- fps
- joint_order
- root quaternion convention
- no NaN / inf
- joint limits if available
- source traceability
- feature extraction

If the output is planner-facing, also validate:

```text
single-skill GMT/MuJoCo execution
stable_stand_bridge → skill → stable_stand_bridge
```

Do not add any diffusion-generated motion to planner configs unless it passes tracker-level validation.

---

## Validation Commands

Run:

```bash
python scripts/validation/validate_diffusion_adapter_smoke.py
python scripts/validation/validate_diffusion_retarget_upper_body.py
python scripts/validation/validate_skillmotion_schema.py
python scripts/validation/validate_skillmotion_features.py
python scripts/validation/validate_choreo_suite.py
python scripts/validation/validate_task_planner_mvp.py
python scripts/validation/validate_callable_skill_configs.py
python scripts/plan_choreo_task.py --task walk_and_wave
python scripts/generate_choreo_report.py
```

Also verify that the existing `diffusion_mdm_wave_right_hand` still works.

---

## Documentation

Update:

```text
Documentation.md
docs/context/Claude_Context_Summary.md
relevant diffusion/project reports if present
```

Document clearly:

- supported diffusion output categories
- automatic detection rules
- required metadata for each category
- conversion path for each category
- what can become SkillMotion directly
- what needs human-to-G1 retargeting
- what must be blocked
- how to add a new parser
- how to add a new retargeter
- how to add a robot qpos diffusion model
- why unsupported outputs are blocked instead of fabricated

---

## Hard Constraints

- Do not modify `main`.
- Do not commit or push.
- Do not fabricate qpos.
- Do not silently treat unsupported outputs as supported.
- Do not expose unvalidated outputs to planner.
- Do not break current final active `skillmotion_library/`.
- Do not break current final planner skills.
- Preserve existing real MDM demo behavior.
- Keep all blocked cases explicit and traceable.
- Do not modify runtime behavior unrelated to diffusion adapter.

---

## Done When

1. `DiffusionMotionAdapter` can automatically detect multiple diffusion motion output types.
2. Supported human-motion outputs can be retargeted into SkillMotion.
3. Supported robot-qpos outputs can be normalized directly into SkillMotion.
4. Unsupported or ambiguous outputs are blocked honestly with clear status.
5. Exported SkillMotions pass schema/features validation.
6. Planner-facing diffusion skills require tracker-level validation.
7. Existing `diffusion_mdm_wave_right_hand` still works.
8. All CHOREO validations pass.
