# CLAUDE_CHOREO_PLANNING_PROMPT.md

You are now taking over the CHOREO / HumaSkill project.

Your task is to read the current repository and create an implementation-oriented engineering plan for several missing system capabilities.

This task is planning only. Code implementation will be handled later by Codex. Your output must be detailed enough for Codex to implement directly from your file-level plan.

You must read the real repository before planning. All proposed file paths, class names, function names, schemas, CLI commands, tests, and integration points must be based on the current codebase.

## Project context

The project currently has these foundations:

1. SkillMotion standard and motion library.
2. CHOREO runtime.
3. A simple rule-based planner.
4. Partial qpos / RL / diffusion integration.
5. A right-hand wave diffusion demo.
6. Bridge / interpolation based transition handling.
7. Early Execution Monitor / Recovery Manager capability.
8. GMT / MuJoCo execution and several validation scripts.

The core capabilities that still need implementation are:

1. Top-level LLM planner.
2. Automatic SkillMotion generation when the motion library lacks a required skill.
3. Full-body diffusion to G1 retargeting.
4. A more general motion source selector.
5. Automatic validation and registration of newly generated skills into the planner skill list.
6. Learning-based transition inpainting.
7. RL is out of scope for this round. Keep only a future extension enum and interface for RL.

## Target system architecture

The target task execution loop is:

```text
Natural language task
    ↓
LLM Task Planner
    ↓
Structured Skill Sequence
    ↓
Skill Retriever
    ↓
SkillMotion Library
    ↓
CHOREO Runtime
    ↓
GMT / MuJoCo Execution
```

When the motion library lacks a required skill, the target loop is:

```text
Missing Skill
    ↓
Motion Source Selector
    ↓
Diffusion Generator / qpos Clip / Manual Retarget / Future RL
    ↓
SkillMotion Adapter
    ↓
Validation Gate
    ↓
SkillMotion Library Update
    ↓
Planner Skill Config Update
    ↓
Continue original task execution
```

When two skills have poor transition quality, the target loop is:

```text
Skill A end state
    ↓
Transition Inpainting Request
    ↓
Transition Generator
    ↓
Intermediate SkillMotion
    ↓
Validation Gate
    ↓
Runtime Transition Execution
    ↓
Skill B start state
```

These loops should share the same SkillMotion schema, metadata system, validation system, registry logic, and runtime integration strategy.

## Required final output

You must generate exactly four Markdown planning files.

Use these fixed file names:

```text
01_LLM_PLANNER_AND_SKILL_RETRIEVER_PLAN.md
02_MISSING_MOTION_GENERATION_AND_SOURCE_SELECTION_PLAN.md
03_FULL_BODY_DIFFUSION_TO_G1_RETARGETING_PLAN.md
04_VALIDATION_AUTOREGISTER_AND_TRANSITION_INPAINTING_PLAN.md
```

Each Markdown file must be written as directly saveable `.md` content.

Each Markdown file must include these fixed sections:

```text
1. Target capability
2. Reusable parts in the current codebase
3. New modules to add
4. Files to modify
5. Core data structures
6. Call flow
7. CLI design
8. Test plan
9. Acceptance criteria
10. Codex implementation tasks
```

Each file must end with a concrete Codex implementation task list.

## Global planning requirements

All four files must satisfy the following requirements:

1. Base every plan on real paths in the current repository.
2. Identify reusable modules, current entry points, current schemas, current validation scripts, runtime integration points, and places where new modules should be added.
3. For every new module, provide suggested file path, class name, function names, inputs, outputs, and exception handling behavior.
4. For every modified file, explain why it needs modification and how to preserve current behavior.
5. New capabilities should be additive and should be integrated through separate CLI commands, feature flags, or clearly isolated modules.
6. The default behavior of the current project should remain stable.
7. All planner outputs must pass schema validation before entering the runtime.
8. All generated SkillMotion files must pass Validation Gate before entering the planner-available skill list.
9. RL should only appear as `future_rl` enum and a future extension interface in this planning round.
10. Focus on LLM planner, missing motion generation, diffusion retargeting, motion source selection, validation auto-registration, and transition inpainting.
11. Each milestone must clearly state what Codex should implement first, what to test, and how completion should be judged.
12. If a capability already exists partially, describe how to reuse it.
13. If a capability exists only as an offline script, describe how to wrap it into a reusable interface.
14. If a capability exists only in documentation, describe the code modules needed to make it executable.
15. If a proposed feature is high risk, split it into a dry-run interface, an MVP implementation, and a later full implementation.

## File 1 requirements

Create:

```text
01_LLM_PLANNER_AND_SKILL_RETRIEVER_PLAN.md
```

This file should focus on the top-level LLM planner and Skill Retriever.

It must include:

1. The real location, entry files, call flow, and reusable parts of the current rule-based planner.
2. The target capability of the top-level LLM planner.
3. Planner interface design.
4. Mock LLM planner design.
5. Future real LLM API integration design.
6. Planner output schema.
7. Schema validator design.
8. Skill sequence schema.
9. Skill Retriever design.
10. A staged implementation plan for exact matching, alias matching, and semantic tag matching.
11. Planner to runtime integration point.
12. CLI design.
13. Unit tests and integration tests.
14. V1 acceptance criteria.
15. Codex implementation task breakdown.

Example input:

```text
Walk over there, wave, then crouch down.
```

Example planner output:

```json
{
  "task_text": "Walk over there, wave, then crouch down.",
  "planner_type": "mock_llm",
  "skills": [
    {
      "intent": "walk_forward",
      "canonical_skill": "walk_forward",
      "params": {
        "distance": "short"
      },
      "constraints": {
        "start_state": "stand_ready",
        "end_state": "stand_ready_or_moving"
      },
      "fallback": {
        "on_missing": "invoke_motion_source_selector",
        "on_failure": "recover_to_stand"
      }
    },
    {
      "intent": "wave_right_hand",
      "canonical_skill": "wave_right_hand",
      "params": {},
      "constraints": {
        "start_state": "stand_ready",
        "end_state": "stand_ready"
      },
      "fallback": {
        "on_missing": "invoke_motion_source_selector",
        "on_failure": "recover_to_stand"
      }
    },
    {
      "intent": "crouch_down",
      "canonical_skill": "crouch_down",
      "params": {},
      "constraints": {
        "start_state": "stand_ready",
        "end_state": "crouch"
      },
      "fallback": {
        "on_missing": "invoke_motion_source_selector",
        "on_failure": "recover_to_stand"
      }
    }
  ]
}
```

Recommended CLI shape:

```bash
python plan_choreo_task.py --text "Walk over there, wave, then crouch down." --planner mock_llm --dry-run
```

The plan should include how this CLI prints:

1. Original task text.
2. Planner output.
3. Schema validation result.
4. Skill retrieval result.
5. Missing skill result if any skill is absent.
6. Final executable or dry-run skill sequence.

## File 2 requirements

Create:

```text
02_MISSING_MOTION_GENERATION_AND_SOURCE_SELECTION_PLAN.md
```

This file should focus on the automatic generation loop for missing motions and the Motion Source Selector.

It must include:

1. Structured representation of a missing skill.
2. Skill Retriever missing result format.
3. Motion Source Selector input schema.
4. Motion Source Selector output schema.
5. Motion source enum design:

```text
existing_library
qpos_clip
diffusion_upper_body
diffusion_full_body
manual_retarget
future_rl
unsupported
```

`future_rl` should remain an enum value and future interface only. This round should focus on qpos, diffusion, and manual retargeting.

It must also include:

1. First version rule-based selector implementation.
2. Future learned selector extension plan.
3. How the selector makes decisions based on action type, risk level, contact change, locomotion requirement, and whether the motion must return to stand.
4. How missing skills enter the generation pipeline.
5. Temporary directory design for candidate SkillMotion outputs.
6. Metadata fields for generated skills.
7. Dry-run mode.
8. Structured errors for generation failure.
9. How to store prompt, model name, source type, retarget method, and validation result.
10. Codex implementation task breakdown.

Example selector input:

```json
{
  "intent": "dance",
  "task_context": {
    "previous_skill": "stand_ready",
    "next_skill": "stand_ready",
    "requires_locomotion": false,
    "requires_contact_change": true
  },
  "constraints": {
    "robot": "Unitree G1",
    "runtime": "CHOREO",
    "must_return_to_stand": true
  },
  "library_matches": []
}
```

Example selector output:

```json
{
  "source_type": "diffusion_full_body",
  "confidence": 0.62,
  "risk_level": "high",
  "reason": "expressive full-body motion with no exact library match",
  "required_pipeline": [
    "text_to_human_motion",
    "full_body_retarget",
    "validation_gate"
  ],
  "fallback_source": "manual_retarget"
}
```

Target missing motion generation loop:

```text
planner skill intent
    ↓
Skill Retriever queries motion library
    ↓
missing skill result
    ↓
Motion Source Selector chooses source
    ↓
Diffusion / qpos clip / manual retarget
    ↓
candidate SkillMotion
    ↓
Validation Gate
    ↓
approved SkillMotion written to library
    ↓
planner skill config update
    ↓
continue original task execution
```

The plan should distinguish these levels:

1. Dry-run source decision.
2. Candidate generation interface.
3. Candidate SkillMotion export.
4. Validation Gate admission.
5. Approved library write.
6. Planner config update.

## File 3 requirements

Create:

```text
03_FULL_BODY_DIFFUSION_TO_G1_RETARGETING_PLAN.md
```

This file should focus on the engineering pipeline for full-body diffusion to G1 SkillMotion.

It must include:

1. Reusable parts from the current right-hand wave upper-body retarget demo.
2. Target flow for full-body diffusion to G1 retargeting.
3. DiffusionMotionGenerator design.
4. HumanMotionParser design.
5. G1Retargeter design.
6. ContactAwareFootPlanner design.
7. RootTrajectoryAdapter design.
8. JointLimitProjector design.
9. DynamicsFeasibilityChecker design.
10. SkillMotionExporter design.
11. Data conversion flow from human skeleton motion to G1 qpos.
12. Handling plan for root trajectory, foot contact, joint limits, self-collision, and dynamics feasibility.
13. Staged implementation roadmap.
14. Full-body diffusion dry-run interface.
15. Full-body retargeting MVP.
16. Codex implementation task breakdown.

Target flow:

```text
natural language motion description
    ↓
DiffusionMotionGenerator
    ↓
human skeleton motion
    ↓
HumanMotionParser
    ↓
G1Retargeter
    ↓
ContactAwareFootPlanner
    ↓
RootTrajectoryAdapter
    ↓
JointLimitProjector
    ↓
DynamicsFeasibilityChecker
    ↓
SkillMotionExporter
    ↓
candidate SkillMotion
    ↓
Validation Gate
    ↓
approved SkillMotion
```

The plan must explicitly address the difficult parts of full-body retargeting:

1. Mapping a human skeleton to Unitree G1 joints.
2. Root position, yaw, height, and velocity adaptation.
3. Foot contact consistency.
4. Foot sliding reduction.
5. Joint limit projection.
6. Self-collision checks.
7. Dynamics feasibility and tracker followability.
8. Stand to skill to stand compatibility.

The staged implementation roadmap must include:

```text
Stage A: standing upper-body motion expansion
Stage B: in-place full-body motion, such as turning, crouching, and simple dancing
Stage C: locomotion motion, such as walking, side-stepping, and circling
Stage D: complex contact motion, such as kicking, jumping, and fast dancing
```

For each stage, include:

1. Input.
2. Output.
3. Required modules.
4. Reusable current code.
5. New files.
6. Validation method.
7. Failure conditions.
8. Acceptance criteria.

## File 4 requirements

Create:

```text
04_VALIDATION_AUTOREGISTER_AND_TRANSITION_INPAINTING_PLAN.md
```

This file should focus on Validation Gate, automatic registration, and learning-based transition inpainting.

It must include:

1. Current validation scripts, including real file locations, inputs, outputs, and reusable parts.
2. Unified Validation Gate entry design.
3. Validation result schema.
4. Approval record schema.
5. Candidate SkillMotion admission flow.
6. Failed candidate quarantine mechanism.
7. Rules for writing approved skills into skillmotion_library.
8. Automatic skill registry update mechanism.
9. Automatic planner skill config update mechanism.
10. Runtime mechanism for loading approved skills only.
11. Rollback strategy when update steps fail.
12. Validation report generation.
13. Reusable parts from current bridge, interpolation, and tracker-aware transition planning.
14. TransitionInpaintingRequest schema.
15. TransitionGenerator interface.
16. Baseline transition generator.
17. Diffusion transition inpainting extension interface.
18. Export flow from transition output to SkillMotion.
19. Transition validation, including joint continuity, velocity continuity, contact continuity, and tracker audit.
20. Transition cache mechanism.
21. Runtime selection policy between old bridge and generated transition.
22. Codex implementation task breakdown.

Validation Gate target flow:

```text
candidate SkillMotion
    ↓
schema validation
    ↓
feature validation
    ↓
joint limit validation
    ↓
contact validation
    ↓
single skill rollout
    ↓
stand skill stand validation
    ↓
tracker audit
    ↓
approval record
    ↓
write to skillmotion_library
    ↓
update skill registry
    ↓
update planner skill config
```

Transition Inpainting target flow:

```text
skill A end state
    ↓
TransitionInpaintingRequest
    ↓
TransitionGenerator
    ↓
candidate transition SkillMotion
    ↓
Validation Gate
    ↓
runtime transition execution
    ↓
skill B start state
```

Example approval record:

```json
{
  "skill_id": "generated_dance_001",
  "candidate_path": "generated_motions/pending/generated_dance_001",
  "checks": {
    "schema": "pass",
    "features": "pass",
    "joint_limits": "pass",
    "contact": "warning",
    "stand_skill_stand": "pass",
    "tracker_audit": "pass"
  },
  "approved": true,
  "approved_library_path": "skillmotion_library/generated/generated_dance_001",
  "planner_config_updated": true
}
```

Example transition request:

```json
{
  "from_skill": "walk_forward",
  "to_skill": "wave_right_hand",
  "from_state": {
    "qpos_last_frame": "...",
    "qvel_last_frame": "...",
    "contact": "left_stance"
  },
  "to_state": {
    "qpos_first_frame": "...",
    "qvel_first_frame": "...",
    "contact": "double_support"
  },
  "duration_frames": 30,
  "method": "baseline_or_diffusion_inpainting"
}
```

## Recommended milestone structure

Use these milestones across the four files.

### Milestone 1: LLM planner V1

Implement:

1. Planner interface.
2. Mock LLM planner.
3. Planner output schema.
4. Schema validator.
5. Natural language to skill sequence dry-run CLI.

Acceptance:

1. The input task text can be converted into a structured skill sequence.
2. The planner output passes schema validation.
3. The existing rule-based planner remains usable.

### Milestone 2: Skill Retriever and Motion Source Selector

Implement:

1. Skill Retriever.
2. Exact matching.
3. Alias matching.
4. Missing skill result.
5. Rule-based Motion Source Selector.
6. Source decision dry-run.

Acceptance:

1. Existing skills can be matched.
2. Missing skills return structured missing results.
3. Missing skills trigger source selection instead of failing silently.

### Milestone 3: Validation Gate and Auto Register

Implement:

1. Unified Validation Gate wrapper.
2. Validation result schema.
3. Candidate approval record.
4. Approved library write.
5. Planner skill config update.
6. Rollback strategy.

Acceptance:

1. Candidate SkillMotion files can be validated through a unified entry.
2. Approved skills are written into the approved library area.
3. Planner skill config can be updated after validation approval.

### Milestone 4: Full-body diffusion planning interface

Implement:

1. Full-body diffusion pipeline interface.
2. Human motion parser interface.
3. Retargeting pipeline interface.
4. Dry-run candidate generation record.
5. Directory structure and metadata schema.

Acceptance:

1. Missing full-body skills can produce a planned diffusion pipeline decision.
2. Dry-run can create a candidate generation plan.
3. The interface is ready for a real diffusion backend.

### Milestone 5: Full-body retargeting MVP

Implement:

1. Human skeleton to G1 qpos MVP.
2. Root trajectory adapter.
3. Joint limit projection.
4. Contact-aware checks.
5. SkillMotion export.

Acceptance:

1. In-place full-body motions can be converted to candidate SkillMotion format.
2. The candidate can enter Validation Gate.
3. Failure cases return structured errors.

### Milestone 6: Transition inpainting MVP

Implement:

1. TransitionInpaintingRequest.
2. TransitionGenerator interface.
3. Baseline constrained interpolation generator.
4. Transition SkillMotion export.
5. Transition validation.
6. Runtime selection hook.

Acceptance:

1. Runtime can request a generated transition between two skills.
2. Baseline transition output can pass basic continuity checks.
3. Existing bridge and interpolation remain available as fallback.

## Codex handoff requirements

At the end of each Markdown file, include a concrete Codex handoff section.

The Codex handoff must state:

1. Implement Milestone 1 to Milestone 3 first.
2. For full-body diffusion and transition inpainting, implement interfaces, schemas, dry-run behavior, and tests first.
3. Keep RL as `future_rl` enum and future interface only.
4. Validate every planner output before runtime.
5. Validate every generated SkillMotion before planner registration.
6. Preserve current default project behavior.
7. Add new functionality through isolated modules, independent CLI commands, or feature flags.
8. List all new tests and validation commands.
9. After implementation, output changed files, test results, known limitations, and recommended next steps.

## Final response format

Your final response must contain exactly four Markdown file contents.

Use this format:

```text
# 01_LLM_PLANNER_AND_SKILL_RETRIEVER_PLAN.md

<full content>

# 02_MISSING_MOTION_GENERATION_AND_SOURCE_SELECTION_PLAN.md

<full content>

# 03_FULL_BODY_DIFFUSION_TO_G1_RETARGETING_PLAN.md

<full content>

# 04_VALIDATION_AUTOREGISTER_AND_TRANSITION_INPAINTING_PLAN.md

<full content>
```

Each file must be complete and directly saveable.
