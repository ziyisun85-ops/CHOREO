# HumaSkill

HumaSkill is a universal three-layer harness for executing long humanoid robot skill sequences across pluggable tracking and control models. GMT is the first integrated model backend, not the boundary of the project. The active CHOREO runtime consumes SkillMotion library entries only; qpos clips, RL rollouts, and diffusion outputs are imported or generated into SkillMotion before execution.

The first demo converts a fixed task sequence:

```text
walk_forward(10s) -> kick_leg -> crouch_down -> stand_up
```

into model-specific reference segments, inserts runtime transition references between skills, tracks the full chain without resetting simulator state, and records segment-level execution results.

## Project Structure

```text
HumaSkill/
├── task_plan/              # YAML task sequence parsing and skill table validation
├── middle_architecture/    # Resolver, SkillMotion loading, matching, transitions, orchestration
├── low_level_execution/    # Model runner interface and first backend runner
├── configs/                # Harness, runtime skills, source configs, transitions, demos
├── skillmotion_library/    # Runtime executable SkillMotion entries
├── assets/motions/         # Legacy qpos/pkl source assets for offline import only
└── outputs/                # Demo logs, generated task plans, validation artifacts
```

## Run

Configure the active model backend in `configs/harness.yaml`, then run:

```bash
python scripts/run_harness_sequence.py
```

The explicit SkillMotion flag is still accepted:

```bash
python scripts/run_harness_sequence.py --motion-source skillmotion
```

The old `--motion-source registry` runtime path and CLI alias have been removed.
Runtime execution is SkillMotion-only.

Generate a live LLM-backed top-level plan from free text:

```powershell
$env:ANTHROPIC_API_KEY="your-api-key"
$env:CHOREO_LLM_API_URL="https://api.anthropic.com/v1/messages"
python scripts/plan_choreo_task.py --text "walk forward and wave right hand" --planner real_llm --llm-live
```

For DeepSeek, use either `https://api.deepseek.com/anthropic` with its
Anthropic-compatible mode or `https://api.deepseek.com` with its
OpenAI-compatible chat mode. For one-off calls, pass the key and provider API
URL directly:

```bash
python scripts/plan_choreo_task.py --text "walk forward and wave right hand" --planner real_llm --llm-live --llm-api-key YOUR_KEY --llm-api-url https://api.anthropic.com/v1/messages
```

The top-level planner output is schema-validated, resolved against
`configs/final_planner_skills.yaml`, and lowered into the same second-layer
`sequence.yaml`, `skills.yaml`, `transitions.yaml`, and `harness.yaml` runtime
bundle.

Rebuild qpos-derived SkillMotion entries from legacy pkl sources:

```bash
python scripts/convert_qpos_clips_to_skillmotion.py --skills configs/sources/qpos_clip_import.yaml --output skillmotion_library
```

Run a single first-backend motion through the harness:

```bash
python scripts/run_single_gmt_motion.py --motion walk_stand.pkl --duration 5.0
```

## Status

The active SkillMotion-only runtime demo reports:

```json
{
  "task_id": "demo_walk_kick_crouch_stand",
  "success": true,
  "num_segments": 9,
  "failed_segments": []
}
```
