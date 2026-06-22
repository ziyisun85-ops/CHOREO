# CHOREO Real Diffusion Motion Integration Prompt

> Current status note (2026-06-14): this file records the earlier real-diffusion
> planning prompt. The active runtime architecture has since moved to
> SkillMotion-only execution: the old Registry runtime path is removed, and
> qpos clips are preserved only as offline import sources. See
> `Documentation.md` and `docs/choreo_codebase_reorg_zh.md` for the current
> architecture.

## Project Goal

Use branch `20260613` as the active CHOREO baseline and plan the next diffusion integration phase: move from the current synthetic HumanML3D upper-body fixture demo to one real pretrained diffusion motion model output that can be honestly converted, retargeted if needed, exported as G1-compatible SkillMotion, and executed through CHOREO.

This is a planning task only. Do not implement runtime code, download large checkpoints, merge branches, push to `main`, or modify `main`.

## Current Baseline

The `20260613` branch already contains:

- CHOREO SkillMotion schema and loader.
- qpos clip to SkillMotion conversion.
- RL rollout to SkillMotion path.
- Diffusion source adapter and MDM source config.
- `upper_body_wave_v1` synthetic HumanML3D-to-G1 retargeting MVP.
- `skillmotion_library/diffusion_wave_right_hand/` synthetic fixture demo.
- Tracker-aware runtime with `--motion-source skillmotion`.
- Recovery-aware execution.
- Validation scripts.
- Old registry path preserved.
- SkillMotion path preserved.

The current diffusion demo is not real MDM checkpoint output. It is a synthetic HumanML3D fixture that validates adapter and retargeting plumbing for a right-hand wave only.

## Non-Goals

- Do not rewrite the CHOREO runtime.
- Do not remove or replace the old registry path.
- Do not remove or replace the SkillMotion path.
- Do not remove existing qpos clip support.
- Do not remove validation scripts.
- Do not add online RL policy execution.
- Do not add multi-tracker handoff.
- Do not add LLM planner integration.
- Do not add learning-based transition inpainting.
- Do not claim full diffusion runtime support unless a real diffusion model output is converted and executed.
- Do not create fake G1 qpos and claim it came from a real diffusion model.

## Hard Constraints

- Active branch: `20260613`.
- Do not merge into `main`.
- Do not push to `main`.
- Do not modify `main`.
- Preserve backward compatibility with the existing registry path.
- Preserve backward compatibility with the existing SkillMotion path.
- Keep CHOREO runtime independent from heavy diffusion environments when possible.
- Keep large checkpoints, cloned repos, SMPL body models, generated videos, and heavy raw outputs out of git.
- Store generated diffusion outputs under predictable external folders.
- Metadata must honestly label each motion as real diffusion output, synthetic fixture, upper-body-only, full-body, retargeted, or directly compatible.

## Model Selection Criteria

For every candidate diffusion motion model, record:

- Model name.
- Repository.
- Paper.
- License.
- Checkpoint availability.
- Checkpoint size.
- Dependencies.
- Output format.
- Motion representation.
- Whether output is robot qpos, joint trajectories, SMPL, HumanML3D, AMASS, BVH, joint positions, or joint rotations.
- Whether output can be converted to Unitree G1 qpos.
- Whether a compatible retargeting method exists.
- Integration difficulty.
- Expected runtime path into CHOREO.

Preferred selection order:

1. A diffusion model that directly outputs robot-compatible qpos or joint trajectories.
2. A diffusion model with an existing robot retargeting pipeline.
3. A HumanML3D / SMPL / AMASS diffusion model plus a feasible retargeting path to G1.
4. A model that can at least output upper-body motion compatible with `upper_body_wave_v1`.

## Retargeting Decision Rules

Path A: no retargeting required. Use only if the model output already provides:

- G1-compatible qpos.
- qvel or enough data to compute qvel.
- Correct `gmt_g1_23` joint order or a documented deterministic mapping.
- Correct fps or enough metadata to resample safely.
- Valid root position and root orientation representation.
- Tracker-executable trajectory.

Path B: retargeting required. Use if the model outputs HumanML3D, SMPL, AMASS, BVH, human joint positions, or human joint rotations.

Retargeting options to investigate:

- Existing SMPL-to-G1 retargeting code.
- Existing AMASS-to-humanoid retargeting pipeline.
- Unitree G1 retargeting repository.
- IK-based retargeting.
- Upper-body-only retargeting using a stable G1 base pose.
- Hand-authored joint mapping for restricted skills.
- Motion optimization retargeting if feasible.

Recommended first retarget target:

- Upper-body wave.
- Stand and arm gesture.
- Simple upper-body gesture.
- Simple kick only if lower-body mapping is safe.
- Walk only if root and foot contact retargeting are reliable.

Do not start with full-body retargeting unless a reliable pipeline already exists.

## Deliverables

- Model audit and candidate comparison.
- Selected diffusion model.
- Selected or planned retargeting path.
- Controlled download and environment plan.
- Raw real diffusion output format record.
- SkillMotion export plan.
- Minimal demo sequence plan.
- Validation plan.
- Known limitations and risk register.
- Documentation updates after every milestone.

## Done-When Conditions

This planning phase is done when:

1. `Prompt.md`, `Plan.md`, `Implement.md`, and `Documentation.md` describe the real diffusion model integration phase.
2. Existing root planning files were archived under `archive/diffusion_integration_before_20260613/`.
3. The plan clearly distinguishes real diffusion output from synthetic fixture output.
4. The plan requires model-output-to-tracker-format matching before any runtime claim.
5. The plan includes retargeting selection if needed.
6. The old registry path remains preserved.
7. The SkillMotion path remains preserved.
8. No runtime code is implemented by this planning task.
9. No large checkpoint, SMPL model, generated video, or heavy raw output is downloaded or committed by this planning task.
10. `Documentation.md` records the archive action, baseline, validation commands, and known limitations.
