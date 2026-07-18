# HumaSkill

HumaSkill turns user tasks and heterogeneous motion sources into trackable
humanoid robot action sequences.

```text
user task -> task_plan -> action_id sequence
Qpos / RL / Diffusion -> source_adapter -> Skill asset
action_id sequence -> execution_runtime -> asset_id -> reference -> Tracker
```

`action_id` is the semantic action selected by the Planner. `asset_id` is one
concrete immutable motion asset selected by Runtime. One action may have many
assets; one asset belongs to one action.

## Layout

```text
task_plan/          task decomposition and semantic action retrieval
source_adapter/     Qpos, RL, and Diffusion conversion to Skill
execution_runtime/ asset selection, trajectory preparation, transition,
                   monitor, recovery, and Tracker execution
assets/actions/     formal Skills, candidates, raw motions, action models
assets/robots/      robot models
assets/trackers/    Tracker checkpoints
configs/skills.yaml single action/source/asset registry
scripts/            public CLIs
scripts/tools/      optional research and asset tools
```

See [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for file-level responsibilities.

## Run

```powershell
python scripts/plan_choreo_task.py --text "walk forward and kick"
python scripts/run_harness_sequence.py
python scripts/view_skill.py --asset-id <asset_id>
```

Onboard a Qpos, RL, or Diffusion source:

```powershell
python scripts/onboard_motion_assets.py --help
```

## Validate

```powershell
python scripts/validate_project.py
python scripts/validate_project.py --real
python scripts/validation/validate_choreo_suite.py
```

RL policies generate a Skill before execution; they do not enter the Tracker
control loop. Runtime-generated Skills stay task-local unless explicitly
validated and promoted.
