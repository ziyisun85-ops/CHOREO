# Real Diffusion Model Integration Implementation Instructions

> Current status note (2026-06-14): these instructions are historical for the
> earlier diffusion-integration phase. The active runtime cleanup intentionally
> removed the old Registry execution path. SkillMotion-only runtime is now the
> current baseline; qpos clips remain available only through offline import.
> See `Documentation.md` and `docs/choreo_codebase_reorg_zh.md`.

## Execution Discipline

Follow `Plan.md` milestone order exactly: D1, D2, D3, D4, D5, D6, D7, D8.

For every milestone:

1. Read the milestone objective, scope, acceptance criteria, validation commands, risks, and rollback strategy.
2. Make small scoped diffs.
3. Prefer adapters, wrappers, configs, and isolated scripts over invasive runtime rewrites.
4. Do not rewrite unrelated modules.
5. Do not remove default registry path support.
6. Do not remove SkillMotion path support.
7. Do not remove qpos clip support.
8. Do not modify GMT tracker internals unless the milestone proves it is absolutely necessary.
9. Validate after the milestone.
10. Fix validation failures before continuing.
11. Update `Documentation.md` with changed files, validation results, decisions, blockers, and known issues.

This phase starts from the current `20260613` baseline. Do not merge into `main`, do not push to `main`, and do not overwrite `main`.

## Planning-Task Boundary

The current task only creates fresh planning files. Do not implement runtime code during this task.

For later implementation sessions:

- Do not implement later extensions unless `Plan.md` explicitly requires them.
- Do not add online RL policy execution.
- Do not add multi-tracker handoff.
- Do not add LLM planner integration.
- Do not add learning-based transition inpainting.
- Do not claim full diffusion support until a real diffusion model output is converted or retargeted into valid G1 qpos/qvel and executed.

## Diffusion Environment Rules

- Keep CHOREO runtime independent from heavy diffusion environments whenever possible.
- If the selected diffusion model needs a separate environment, document the environment and exchange raw files with CHOREO.
- Use `.npy` / `.npz` for motion arrays.
- Use YAML for metadata and source config.
- Keep generated diffusion outputs under predictable external folders, usually `external/motion_sources/diffusion_models/<model>/generated/`.
- Keep cloned repos, checkpoints, SMPL body models, generated videos, and heavy raw outputs ignored.
- Check license and checkpoint size before download.
- Do not commit checkpoints.
- Do not commit SMPL body models.
- Add `.gitignore` rules before producing new heavy generated files.

## Honesty Rules

- Never label synthetic fixture output as real diffusion output.
- Never create fake G1 qpos and claim it came from a diffusion model.
- Never claim full diffusion runtime support from `diffusion_wave_right_hand`; it is currently a synthetic upper-body fixture demo.
- Metadata must state whether the motion is:
  - real diffusion output,
  - synthetic fixture,
  - upper-body-only,
  - full-body,
  - retargeted,
  - directly compatible.
- Unsupported full-body diffusion paths must remain blocked with explicit errors until valid conversion exists.

## Format Compatibility Rules

Before exporting SkillMotion from any real diffusion output, validate:

- qpos shape is `(N,30)`.
- qvel shape is `(N,29)`.
- dof count is `23`.
- dof order is `gmt_g1_23`.
- root position is valid.
- root quaternion is valid and uses the expected order.
- fps is known and correct or explicitly resampled.
- qvel is provided or derived consistently.
- joint limits are respected.
- feature extraction succeeds.
- tracker audit is written.

If model output is HumanML3D, SMPL, AMASS, BVH, or human joint motion, retargeting is required before SkillMotion export unless a verified direct G1 mapping exists.

## Milestone Workflow

Use this loop for D1-D8:

```text
read milestone
inspect relevant files
make one scoped change
run milestone validation
fix failures
update Documentation.md
continue only after acceptance criteria pass or blocker is documented
```

If a milestone is blocked:

- Record the blocker in `Documentation.md`.
- State the exact missing asset, license, checkpoint, raw format, retargeting method, or validation failure.
- Keep old registry and SkillMotion paths passing.
- Do not fabricate output to pass the milestone.

## Required Validation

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

For a new real diffusion demo, also run:

```powershell
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --sequence configs\sequences\<diffusion_demo>.yaml --skills configs\skills_<diffusion_demo>.yaml --motion-source skillmotion
```

Record all commands and results in `Documentation.md`.

## Git and Artifact Hygiene

- Do not reset, delete, or overwrite unrelated user changes.
- Do not use destructive git commands.
- Do not force push.
- Do not push to `main`.
- Stage only files that belong to the current milestone.
- Inspect untracked files before staging.
- Keep generated videos and heavy outputs ignored.
- Commit only after validation passes and documentation is updated.

## Documentation Updates After Each Milestone

Update `Documentation.md` with:

- Milestone ID.
- Date.
- Changed files.
- Decisions made.
- Validation commands and results.
- Known issues.
- Rollback notes if relevant.
- Whether old registry path remains preserved.
- Whether SkillMotion path remains preserved.
- Whether any motion is real diffusion output or synthetic fixture output.
