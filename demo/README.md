# CHOREO reviewer demo

This is a thin entry point over the repository's real CHOREO implementation. It
shows how a language instruction or offline normalized plan resolves to
SkillMotion assets, chooses frozen Tracker checkpoints, plans adaptive
transitions, and executes Unitree G1 in MuJoCo. It does not retrain source
models, policies, controllers, or Trackers.

## What is reused

| Demo element | Existing code module |
|---|---|
| Language planning | `task_plan/agent.py` (`TaskPlanAgent`) and `task_plan/planner.py` |
| Skill registry and retrieval | `task_plan/skill_registry.py` and `execution_runtime/skill_resolver.py` |
| SkillMotion loading | `source_adapter/skill.py` (`SkillLibraryAdapter`, `load_skill`) |
| Tracker selection | `execution_runtime/tracker/registry.py` (`TrackerRouter`) |
| GMT execution | `execution_runtime/tracker/gmt_runner.py` |
| Adaptive transition | `execution_runtime/transition/planner.py`, `builder.py`, and the paper's live-state fallback in `experiments/transition/run.py` |
| Sequence orchestration | `execution_runtime/orchestrator.py` |
| Unitree G1 MuJoCo viewer/recording | `execution_runtime/tracker/viewer.py` and `gmt_runner.py` |

## Requirements

Use the environment in the repository root:

```bash
conda env create -f environment.yml
conda activate choreo
```

The bundled smoke requires:

- `assets/robots/g1/g1.xml`
- `assets/trackers/gmt_g1/pretrained.pt`
- `assets/actions/skills/`
- enabled Tracker checkpoints named by `configs/trackers/*.yaml`

The five-action example reuses two existing real SkillMotion assets through
explicit demo-only selections:

- `rl_walk_forward` uses the validated short forward-walk asset
  `sm_f70c911901b7`.
- `rl_horse_squat` uses the official RoboJuDo-derived horse-stance asset
  `sm_ce6a8d60ac06`, previously executed successfully for 315 MuJoCo control
  steps with frozen GMT. The compact validated copy lives under
  `demo/assets/skills/`, outside generated experiment runtime trees.

The selected source type and original source asset remain visible in the demo
output. No animation or fabricated trajectory is substituted.

As in the frozen Table 3 CHOREO evaluation, a boundary rejected by all five
adaptive transition-motion searches falls back to a 24-frame Hermite
transition from the robot's measured live state into the pose-matched target
entry frame.

## Commands

Quick real MuJoCo/GMT smoke:

```bash
python demo/demo.py --mode smoke --headless
```

Live language planning and viewer (requires the configured LLM API key):

```bash
python demo/demo.py --instruction \
  "Walk forward, perform a horse squat, turn right, kick, and wave."
```

Offline planning bypasses only the LLM:

```bash
python demo/demo.py --skills walk_forward horse_squat turn_right kick wave
```

Headless recording:

```bash
python demo/demo.py \
  --skills walk_forward horse_squat turn_right kick wave \
  --headless --record --output-dir outputs/demo_01
```

Replay a real recorded run without rerunning planning or execution:

```bash
python demo/demo.py --mode replay --replay-dir outputs/demo_01
```

Important path overrides include `--skill-library`, `--bridge-library`,
`--model-path`, `--checkpoint-path`, `--device`, and `--output-dir`.
The current runtime uses one shared library for requested and bridge
SkillMotions, so the two library overrides must name the same directory.

## Web UI

A browser page wraps the same real pipeline (LLM decomposition → library
matching → MuJoCo/GMT execution) and shows the result as a side-by-side
Reference | Tracker video:

```bash
python -m pip install gradio   # optional UI dependency, not frozen-env pinned
python demo/app.py             # then open http://127.0.0.1:7860
```

- `demo/app.py` — Gradio page. Step ① decomposes the instruction with the
  live `TaskPlanAgent` (or an offline alias/skill list) and shows each action's
  matched `asset_id`, source, and eligibility. Step ② runs
  `demo/demo.py --headless --record` as a subprocess, streams the log, and
  displays the outcome.
- `demo/app_config.yaml` — same overlay as `demo_config.yaml` plus
  `runtime.save_reference_frames: true` so reference trajectories are exported.
- `demo/render_split_screen.py` — composes `split_screen.mp4` (reference
  trajectory left, tracker execution right, frame-synchronized per segment);
  also usable standalone: `python demo/render_split_screen.py <run_dir>`.

Runs are written under `outputs/app/run_<timestamp>/`.

Presentation-only renderers, matrix generators, and selection utilities live
under `scripts/demo/`. Their large local inputs are stored in
`external_assets/demo_assets/aaai27/`; repository-facing metadata remains in
`docs/manifests/`. The public Demo, Web UI, reviewer-video renderer, and
split-screen renderer keep their existing paths under `demo/`.

## Configuration

`demo/demo_config.yaml` overlays the existing `configs/harness.yaml`; existing
runtime keys are not renamed. Paths are repository-relative:

| Setting | Value/source |
|---|---|
| Repository root | `.` |
| Dataset root | not required for bundled SkillMotion playback |
| SkillMotion library | `skill.library_root` |
| Bridge library | `bridge_library_path` (same validated library) |
| Checkpoint root | `checkpoint_root` |
| Unitree G1 model / MuJoCo scene | `gmt.model_path` |
| Tracker checkpoint | `gmt.policy_path` and enabled Tracker profiles |
| Control frequency | `1 / runner_timing.control_dt` = 50 Hz |
| Rendering | viewer by default for full mode; `--headless` disables it |
| Output root | `runtime.output_root` |
| Seed | `demo.random_seed` |
| Default instruction/sequence | `demo/instructions.json` |

The viewer label shows the current segment. The terminal prints the original
instruction, normalized plan, per-action asset/source/Tracker/status,
transition mode/cost/bridges, progress, and final success/failure/rejection.

## Outputs

Every new run uses a unique timestamp unless `--output-dir` is given. A
non-empty explicit directory is rejected. Outputs include:

- `resolved_config.yaml`
- `normalized_task_plan.json`
- `asset_resolution.json`
- `environment.json`
- `execution/run_summary.json` and segment `result.json` files
- `execution/transition_diagnostics.json`
- `demo_summary.json`
- `choreo_continuous_demo.mp4` (16:9 reviewer cut with live pipeline metadata)
- per-segment `execution.mp4` files, PNG frames, or an `.npy` fallback when
  `--record` is set

Recording uses the installed MuJoCo renderer and OpenCV when available; it
does not require `ffmpeg`. The continuous video concatenates the real segment
recordings in execution order and adds only explanatory labels and title
cards; it does not synthesize or alter robot motion.

## Known limitations

- The live planner needs an external API key. Use `--skills` for offline
  evaluation.
- The current runtime does not expose an arbitrary-sequence direct-switching
  baseline with a shared initial-state contract. `--mode comparison` therefore
  reports this limitation. The validated frozen comparison is:

  ```bash
  python experiments/transition/run.py --methods direct choreo
  ```

- Replay opens recorded real-pipeline MP4 output; the runtime does not save a
  complete tracked-state trajectory suitable for deterministic simulator
  re-execution.
- The MuJoCo scene has no task props such as a physical box.
- Runtime and hardware estimates are not guessed here. Consult the measured
  commands and timings in `experiments/main_table/progress.md`.

## Troubleshooting

- `configuration not found`: pass the correct repository-relative path.
- `missing required runtime path`: provide the exact model/checkpoint/library
  shown in the error or use the corresponding CLI override.
- `unknown action_id`: use a planner-visible ID from `configs/skills.yaml` or
  one of the five aliases in `demo/demo_config.yaml`.
- `enabled Tracker checkpoint missing`: restore the checkpoint named by its
  `configs/trackers/*.yaml` profile; the demo will not fake it.
- headless OpenGL failure: configure a MuJoCo-supported offscreen backend for
  the host, or omit `--record`.
