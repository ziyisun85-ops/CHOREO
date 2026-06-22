# Real Diffusion Model Integration Plan

> Current status note (2026-06-14): this plan is historical for the
> real-diffusion integration phase. The active runtime has moved to
> SkillMotion-only execution; old Registry runtime validation is no longer a
> gate. qpos clips remain supported as offline import sources. See
> `Documentation.md` and `docs/choreo_codebase_reorg_zh.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan milestone-by-milestone. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Select, obtain, inspect, convert or retarget, export, and validate one real pretrained diffusion motion model output through CHOREO without faking tracker-compatible G1 motion.

**Architecture:** Keep CHOREO runtime stable. Treat diffusion generation as an external source stage, exchange raw motion through `.npy` / `.npz` files and YAML metadata, then convert or retarget into SkillMotion only after format compatibility is proven.

**Tech Stack:** Python, NumPy, YAML, CHOREO SkillMotion, GMT G1 tracker, existing diffusion adapter, isolated diffusion model environment when needed.

---

## File Map

- `Prompt.md` - high-level project prompt and hard constraints.
- `Plan.md` - D1-D8 milestone plan for the real diffusion integration phase.
- `Implement.md` - execution discipline for Codex or Claude Code.
- `Documentation.md` - active phase documentation, validation log, risks, and changelog.
- `configs/sources/*.yaml` - source configs for selected diffusion model and retargeting options.
- `external/motion_sources/diffusion_models/` - gitignored cloned repos, checkpoints, and generated raw outputs.
- `middle_architecture/source_adapters/diffusion_motion.py` - current diffusion source adapter; modify only through small adapter changes if a later milestone needs it.
- `middle_architecture/source_adapters/humanml3d_retarget.py` - current synthetic upper-body retarget MVP; extend only if selected real output matches its scope.
- `skillmotion_library/` - SkillMotion exports only after valid G1 qpos/qvel are produced.
- `scripts/validation/` - validation scripts for adapter, retargeting, schema, features, runtime, and new real-output checks.

## Model Candidate Record Template

Every candidate model must be recorded in `Documentation.md` with these fields:

| Field | Required detail |
|---|---|
| Model name | Full project/model name |
| Repository | Public URL and commit/tag if selected |
| Paper | Paper title and venue/arXiv link |
| License | Code license and asset/data/license caveats |
| Checkpoint availability | Public, gated, requested, unavailable |
| Checkpoint size | Exact or approximate size before download |
| Dependencies | Python version, torch version, SMPL/body model needs |
| Output format | `.npy`, `.npz`, BVH, pickle, text, etc. |
| Motion representation | robot qpos, joint trajectories, SMPL, HumanML3D, AMASS, BVH, positions, rotations |
| G1 conversion path | direct, deterministic mapping, retargeting, unsupported |
| Compatible retargeting method | existing repo, IK, optimization, upper-body MVP, none |
| Integration difficulty | low, medium, high, reject |
| Expected CHOREO path | generate -> raw file -> convert/retarget -> SkillMotion -> runtime |

## Preferred Selection Order

1. Diffusion model directly outputs robot-compatible qpos or joint trajectories.
2. Diffusion model has an existing robot retargeting pipeline.
3. HumanML3D / SMPL / AMASS diffusion model has a feasible retargeting path to G1.
4. Model can at least output upper-body motion compatible with `upper_body_wave_v1`.

## Retargeting Decision Rules

Path A: no retargeting required.

- Use only when output includes G1-compatible qpos, qvel or qvel-derivable data, correct joint order, correct fps or resampling metadata, valid root representation, and tracker-executable trajectories.
- Convert directly through a small source adapter and SkillMotion export.

Path B: retargeting required.

- Use when output is HumanML3D, SMPL, AMASS, BVH, human joint positions, or human joint rotations.
- Investigate existing SMPL-to-G1, AMASS-to-humanoid, Unitree G1 retargeting, IK-based retargeting, motion optimization, or restricted upper-body mapping.
- Start with upper-body wave or standing arm gesture unless a robust full-body pipeline already exists.

---

## D1: Audit Current Diffusion and SkillMotion Baseline

**Objective:** Establish the exact current state before real diffusion integration.

**Scope:**

- Inspect current diffusion adapter, MDM config, synthetic fixture SkillMotion, validation scripts, tracker spec, and old registry path.
- Record the current qpos/qvel/root/joint-order contract.
- Confirm `diffusion_wave_right_hand` is synthetic fixture output.

**Files likely affected:**

- `Documentation.md`
- No runtime code changes.

**Acceptance criteria:**

- Documentation records active branch `20260613`.
- Documentation records archive location.
- Documentation states `diffusion_wave_right_hand` is synthetic HumanML3D fixture output, not real MDM checkpoint output.
- Documentation records qpos shape `(N,30)`, qvel shape `(N,29)`, dof `23`, root position + xyzw quaternion + `gmt_g1_23`.
- Documentation records old registry path and SkillMotion path behavior.

**Validation commands:**

```powershell
git branch --show-current
git status
git diff --stat
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_diffusion_adapter_smoke.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_diffusion_retarget_upper_body.py
```

**Risks:**

- Baseline documentation may accidentally overclaim synthetic fixture capability.
- Existing dirty worktree may include unrelated changes.

**Rollback strategy:**

- Revert only D1 documentation edits.
- Do not touch runtime files.

## D2: Investigate Candidate Diffusion Motion Models

**Objective:** Compare pretrained diffusion motion models by format compatibility and honest integration difficulty.

**Scope:**

- Audit at least two diffusion candidates, including MDM and at least one alternative.
- Prefer robot-compatible output over human-skeleton output.
- Record license, checkpoint access, checkpoint size, dependencies, output representation, and CHOREO path.

**Files likely affected:**

- `Documentation.md`
- `external/motion_sources/README.md` if the source inventory needs a docs-only update.
- `external/motion_sources/sources_manifest.yaml` only if a new source record is needed.

**Acceptance criteria:**

- Candidate table includes all required model selection fields.
- Each candidate has a decision: select, defer, reject, or fallback.
- Any gated or large checkpoint is documented before download.
- No checkpoint or cloned repo is downloaded in this planning milestone unless explicitly authorized later.

**Validation commands:**

```powershell
git status
git diff --stat
git ls-files --others --exclude-standard
```

**Risks:**

- Candidate repositories may have unclear licenses.
- Checkpoint pages may be gated or unstable.
- HumanML3D/AMASS assets may require account access.

**Rollback strategy:**

- Remove only the candidate documentation entries added in D2.
- Leave existing manifest and adapter files unchanged unless the docs-only manifest update is intentionally kept.

## D3: Select One Diffusion Model

**Objective:** Choose one model with the shortest honest path to CHOREO execution.

**Scope:**

- Select exactly one primary model and one fallback.
- State why the selected model is preferable under the selection order.
- Decide whether it is direct qpos-compatible, retargeting-compatible, or upper-body-only-compatible.

**Files likely affected:**

- `Documentation.md`
- `configs/sources/<selected_diffusion>.yaml` if a config is prepared in a later implementation pass.

**Acceptance criteria:**

- Documentation identifies selected model, fallback model, and rejection reasons for non-selected models.
- Documentation states whether the selected model output is Path A or Path B.
- Documentation states the exact raw output expected from the selected model.
- No claim of runtime support is made at selection time.

**Validation commands:**

```powershell
git status
git diff --stat
```

**Risks:**

- The shortest path model may still require gated body models.
- Public checkpoints may be too large for the current workflow.
- Output docs may not match actual output arrays.

**Rollback strategy:**

- Reopen D2 candidate comparison and select the fallback model.
- Keep old registry and SkillMotion paths unchanged.

## D4: Decide Retargeting Requirement and Method

**Objective:** Determine whether selected model output can be converted directly or must be retargeted.

**Scope:**

- Apply Path A / Path B rules.
- If Path A, define direct qpos/qvel conversion contract.
- If Path B, select a retargeting method or define a restricted MVP target.
- Prefer upper-body wave or standing arm gesture unless a reliable full-body retargeter already exists.

**Files likely affected:**

- `Documentation.md`
- `Plan.md` if milestone details need refinement.
- Future implementation may touch `middle_architecture/source_adapters/`.

**Acceptance criteria:**

- Decision is documented as Path A or Path B.
- If Path A, required qpos, qvel, root, fps, and joint-order checks are listed.
- If Path B, retargeting method, input representation, output representation, and validation gates are listed.
- Limitations are explicit: upper-body-only, full-body, synthetic, real, retargeted, or direct.

**Validation commands:**

```powershell
git status
git diff --stat
```

**Risks:**

- Retarget method may not support Unitree G1 or `gmt_g1_23`.
- Human skeleton joint order may be ambiguous.
- Full-body retargeting can fail on root motion and foot contacts.

**Rollback strategy:**

- Fall back to restricted upper-body target.
- Keep unsupported profiles blocked.
- Do not remove `upper_body_wave_v1`.

## D5: Controlled Download and Environment Plan

**Objective:** Prepare a safe, reproducible download and environment plan before fetching any large or gated asset.

**Scope:**

- Define external folder layout.
- Define isolated environment if selected model conflicts with `gmt`.
- Define which files are allowed in git and which must be ignored.
- Define manual steps for gated checkpoints or SMPL body models.

**Files likely affected:**

- `Documentation.md`
- `.gitignore` if new ignored paths are needed.
- `external/motion_sources/diffusion_models/<model>/README.md`
- `scripts/download_external_motion_sources.py` only if a small controlled hook is needed later.

**Acceptance criteria:**

- Download plan lists exact target directories.
- License and checkpoint size are checked before download.
- `.gitignore` covers cloned repos, checkpoints, SMPL models, generated videos, and heavy raw outputs.
- `gmt` runtime remains independent from heavy diffusion environment.

**Validation commands:**

```powershell
git status
git diff --stat
git check-ignore external/motion_sources/diffusion_models/<model>/repo
git check-ignore external/motion_sources/diffusion_models/<model>/checkpoints
```

**Risks:**

- Gated assets may not be available.
- Model environment may require incompatible Python or CUDA versions.
- Large outputs may accidentally enter git.

**Rollback strategy:**

- Remove new download hooks.
- Keep documentation-only environment plan.
- Keep ignored external folders.

## D6: Generate or Ingest One Real Diffusion Motion Output

**Objective:** Produce or ingest one real raw diffusion output and record its exact format.

**Scope:**

- Generate one short prompt, preferably right-hand wave or standing arm gesture.
- If generation cannot run locally, ingest a manually produced output file.
- Store raw output under a gitignored external folder.
- Record array keys, shapes, dtype, fps, text prompt, model checkpoint, and environment.

**Files likely affected:**

- `Documentation.md`
- `external/motion_sources/diffusion_models/<model>/README.md`
- Possible source-specific inspection script in `scripts/` if needed later.

**Acceptance criteria:**

- Raw output is explicitly labeled real diffusion output.
- Raw output path is gitignored if heavy or generated.
- Inspector records exact shape and representation.
- No SkillMotion is exported unless qpos compatibility or retargeting has been validated.

**Validation commands:**

```powershell
git status
git diff --stat
G:\App\Miniconda\envs\gmt\python.exe scripts\inspect_external_motion_source.py <raw-output-path>
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_diffusion_adapter_smoke.py
```

**Risks:**

- Model output differs from documentation.
- Output lacks root orientation or joint rotations.
- Prompt result may not contain a usable arm gesture.

**Rollback strategy:**

- Delete generated raw output from gitignored external folder.
- Keep the raw-format record if it is useful and honest.
- Return to D4 if retarget assumptions were wrong.

## D7: Convert or Retarget Real Output into G1 SkillMotion

**Objective:** Produce a G1-compatible SkillMotion only after raw output compatibility is proven.

**Scope:**

- Path A: direct conversion into qpos/qvel if output is robot-compatible.
- Path B: retarget raw human motion into G1 qpos/qvel using selected method.
- Compute qvel, features, contacts, metadata, and tracker audit.
- Metadata must state real diffusion output and whether it was retargeted or direct.

**Files likely affected:**

- `middle_architecture/source_adapters/`
- `configs/sources/<selected_diffusion>.yaml`
- `scripts/validation/`
- `skillmotion_library/<real_diffusion_skill>/`
- `Documentation.md`

**Acceptance criteria:**

- qpos shape is `(N,30)`.
- qvel shape is `(N,29)`.
- dof order is `gmt_g1_23`.
- fps is correct or resampled.
- root representation is valid.
- joint limits are respected.
- features are populated.
- metadata labels the motion as real diffusion output.
- synthetic fixture output is not labeled as real diffusion output.

**Validation commands:**

```powershell
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_skillmotion_schema.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_skillmotion_features.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_diffusion_adapter_smoke.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_diffusion_retarget_upper_body.py
```

Add a source-specific validation script if the selected model has a new format.

**Risks:**

- Retargeted motion may violate joint limits.
- Feet may slide or lose contact.
- Root height or orientation may be unsafe.
- Direct qpos output may use a different robot model or joint order.

**Rollback strategy:**

- Remove only the new real diffusion SkillMotion entry.
- Keep raw output and inspection docs.
- Keep unsupported runtime path blocked until valid.

## D8: Minimal Real Diffusion CHOREO Demo

**Objective:** Execute a minimal CHOREO sequence using the real diffusion SkillMotion if valid G1 qpos/qvel were produced.

**Scope:**

- Create a minimal demo sequence such as stand -> real diffusion wave.
- Keep the demo registry separate from `configs/skills.yaml` unless a stable default entry is justified.
- Run registry path, SkillMotion path, A/B comparison, and the new demo.

**Files likely affected:**

- `configs/skills_<diffusion_demo>.yaml`
- `configs/sequences/<diffusion_demo>.yaml`
- `outputs/<diffusion_demo>/` generated runtime outputs, gitignored unless explicitly documented.
- `Documentation.md`

**Acceptance criteria:**

- Existing registry path still passes.
- Existing SkillMotion path still passes.
- New real diffusion SkillMotion demo passes or is documented as blocked with exact reason.
- `main` is untouched.
- No large generated runtime output is committed.

**Validation commands:**

```powershell
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_choreo_suite.py
G:\App\Miniconda\envs\gmt\python.exe scripts\compare_registry_vs_skillmotion.py
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --motion-source skillmotion
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --sequence configs\sequences\<diffusion_demo>.yaml --skills configs\skills_<diffusion_demo>.yaml --motion-source skillmotion
```

**Risks:**

- Tracker may fail even if schema checks pass.
- Initial stabilization may hide poor retarget quality.
- Demo may only support a restricted upper-body gesture.

**Rollback strategy:**

- Remove demo registry/sequence if runtime fails.
- Keep SkillMotion export only if schema and feature validation pass.
- Document the exact blocker and keep old paths unchanged.

---

## Global Validation Gate

After any implementation milestone that changes code, configs, SkillMotion entries, or validation scripts, run at minimum:

```powershell
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_choreo_suite.py
G:\App\Miniconda\envs\gmt\python.exe scripts\compare_registry_vs_skillmotion.py
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --motion-source skillmotion
```

For diffusion-specific work, also run:

```powershell
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_diffusion_adapter_smoke.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_diffusion_retarget_upper_body.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_skillmotion_schema.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_skillmotion_features.py
```

Do not proceed from one milestone to the next until failures are fixed or documented as an explicit blocker for that milestone.
