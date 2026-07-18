# HumaSkill working agreement

## Git and data safety

- Do not commit, push, amend, force-push, or change branches unless requested.
- Preserve raw data, checkpoints, formal Skills, manifests, and user changes.
- Archive uncertain historical material under `archive/`; delete only
  reproducible caches or files proven redundant.

## Architecture contracts

- Planner outputs `action_id`, never `asset_id`.
- Runtime resolves `action_id` to a validated static or generated `asset_id`.
- `configs/skills.yaml` is the only action/source/asset registry.
- Qpos, RL, and Diffusion sources produce the common `Skill` format.
- Every action is converted to reference frames before Tracker execution.
- RL policies generate trajectories before a segment; they never control the
  Tracker loop directly.
- Transition, monitor, and recovery belong to `execution_runtime/`.
- Robot, Action, and Tracker assets remain independent sibling directories.

## Validation

- Formal assets require valid arrays, dual IDs, metadata, validation report,
  and Tracker audit.
- Planner-visible actions require single-skill and stand-transition evidence.
- Missing external models must fail before Tracker startup; do not fabricate
  motions or silently substitute another action.
- Keep these gates green:

```powershell
python scripts/validate_project.py
python scripts/validate_project.py --real
python scripts/validation/validate_choreo_suite.py
```

## Working style

- Read current code and configuration before proposing paths or APIs.
- Prefer deletion, existing modules, and standard-library solutions.
- Keep public CLIs in `scripts/`, optional utilities in `scripts/tools/`, and
  aggregate checks in `scripts/validation/`.
- Keep `README.md` and `PROJECT_STRUCTURE.md` aligned with physical layout.
- Report failed or skipped validation explicitly.
