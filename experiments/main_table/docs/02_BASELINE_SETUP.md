# Baseline Acquisition and Setup

This is the acquisition record for the completed Table 1 experiment, not a
queue of baseline jobs to start now. The current outcome is: OMG integrated
with 500 trials; TextOp, UniAct, ARDY + SONIC, and FRoM-W1 are N/A for their
recorded official-release or integration blockers. Read
`../results/baseline_readiness.json` for method-specific evidence.

## 1. Target methods

```text
TextOp
UniAct
OMG
ARDY
SONIC
FRoM-W1
```

ARDY and SONIC are downloaded and verified separately. The main table reports the fixed combined setting `ARDY + SONIC`.

## 2. Local layout

The original acquisition used this Windows checkout:

```text
G:\Code\Python\HumaSkill\external_baselines\
```

```text
external_baselines/
├── textop/
├── uniact/
├── omg/
├── ardy/
├── sonic/
├── from_w1/
├── environments/
└── downloads/
```

Keep baseline code isolated from formal CHOREO modules.

## 3. Official-source verification

Use this priority:

```text
official project page
official repository linked by the paper
author or institution repository
official checkpoint page
official Hugging Face repository
```

Cross-check paper title, authors, repository owner, project page, and released checkpoints.

## 4. Download procedure

For each baseline, locate the official paper and project page, verify the repository, download code, record the commit SHA, download checkpoints and assets, compute SHA256, record license and dependencies, preserve README files, and save download commands and URLs.

## 5. Isolated environments

Create one environment per method. Record environment name, Python, PyTorch, CUDA, simulator version, system packages, lock information, and GPU requirements.

Environment setup must preserve the active CHOREO motion-library expansion process.

In the original Windows acquisition, Linux-only releases used WSL2 rather
than Windows Conda. The current Linux checkout does not require WSL2:

| Method | Isolation | Environment |
|---|---|---|
| TextOp MDAR | Ubuntu 20.04 WSL | `table1_textop_mdar` |
| TextOp Tracker | Ubuntu 20.04 WSL | `table1_textop_tracker` |
| UniAct | Ubuntu 22.04 WSL | `table1_uniact` |
| OMG | Ubuntu 22.04 WSL | `table1_omg` |
| ARDY | Ubuntu 22.04 WSL | `table1_ardy` |
| SONIC | Ubuntu 22.04 WSL | official `.venv_sim` |
| FRoM-W1 | Ubuntu 22.04 WSL | `table1_from_w1` |

TextOp has two environments because its official release separates motion
generation and IsaacLab tracking. ARDY uses its official
`TEXT_ENCODER_DEVICE=cpu` option on this 8 GiB GPU. SONIC is extracted from
the pinned official archive inside the WSL ext4 filesystem so Linux symlinks
are retained.

Provision exactly one method at a time:

```text
python scripts/benchmarks/provision_baseline_environment.py --method <name> --execute
```

The command refuses to run while CHOREO is incomplete unless the operator
explicitly passes `--allow-choreo-running`. That override is limited to one
low-memory environment or checkpoint task for the current baseline; official
GPU demos and Table 1 smoke tests remain exclusive benchmark workers. The
command records stdout, stderr, environment names, timestamps, prerequisites,
and exit status.

When WSL reports that a localhost proxy cannot be mirrored in NAT mode, pass
the reachable WSL host address explicitly, for example:

```text
python scripts/benchmarks/provision_baseline_environment.py --method uniact --execute --allow-choreo-running --wsl-proxy http://172.25.0.1:7897
```

Historical execution decision: TextOp was deferred as N/A rather than
installing a second Ubuntu 20.04 distro. The other baselines were resolved
serially in Ubuntu 22.04 WSL. Only OMG reached the integrated 500-trial
result. Any new baseline attempt needs a fresh resource and license audit;
the earlier guarded CPU CHOREO worker has finished.

The audited UniAct Google Drive inventory contained `decoder.pt`, `policy.pt`, and
11 motion-generator configuration/tokenizer files. Its
`model.safetensors.index.json` references two absent weight shards totaling
7,509,245,952 bytes. Open upstream issues #2 and #4 report the same omission.
Do not substitute the structurally compatible base Qwen weights and report
them as UniAct weights; a plumbing-only diagnostic must remain separate from
the official baseline result.

## 6. Official minimal demo

Before adapter development, run the official minimal example. Capture the exact command, working directory, environment, stdout, stderr, exit code, runtime, peak GPU memory, and generated outputs.

A method reaches `official_demo_verified` after released code and a released checkpoint produce the expected minimal output.

## 7. Capability audit

Record native language input, instruction format, single-action capability, multi-action capability, native embodiment, motion representation, control frequency, native tracker, released action vocabulary, released maximum sequence length, Unitree G1 support, retarget requirements, extra tracker requirements, and test-time adaptation behavior.

## 8. Baseline manifest

Create `experiments/main_table/results/baseline_manifests/<method>.json`:

```json
{
  "method": "textop",
  "official_paper": "",
  "official_project_page": "",
  "official_repository": "",
  "repository_verification_evidence": [],
  "local_path": "",
  "commit_sha": "",
  "checkpoint_download_urls": [],
  "checkpoint_paths": [],
  "checkpoint_hashes": {},
  "license": "",
  "environment_name": "",
  "python_version": "",
  "required_dependencies": [],
  "supported_embodiment": "",
  "native_input": "",
  "native_output": "",
  "control_frequency_hz": null,
  "official_demo_command": "",
  "official_demo_status": "",
  "unitree_g1_status": "",
  "adapter_status": "",
  "blocking_reasons": []
}
```

## 9. Readiness states

```text
source_verified
repository_downloaded
checkpoint_ready
environment_ready
official_demo_verified
adapter_ready
benchmark_ready
integration_blocked
```

Generate `experiments/main_table/results/baseline_readiness.json`.

## 10. Failure categories

```text
integration_unavailable
unsupported_instruction
semantic_failure
physical_failure
runtime_failure
resource_failure
```

`integration_unavailable` maps to N/A in Table 1. For an integrated method, an unsupported ontology action counts as a formal benchmark failure.

## 11. Common method interface

```python
class LanguageToMotionMethod:
    def prepare(self, config) -> None:
        ...

    def reset(self, seed: int, initial_state) -> None:
        ...

    def execute_prompt(self, prompt: str) -> "MethodExecutionResult":
        ...
```

Required outputs include method name, task ID, prompt, predicted actions, executed actions, selected assets, semantic events, action events, transition events, runtime events, fall events, termination reason, simulated time, wall time, frame log, and method log.

## 12. Adapter rules

CHOREO adapter calls `TaskPlanAgent`, `SkillRegistry`, `SkillResolver`, `HarnessOrchestrator`, and `GMTTrackingRunner`.

Baseline adapters call official code and official checkpoints. Record source robot, source representation, source frequency, G1 conversion, retarget method, tracker method, and extra training updates.

Evaluation uses zero test-time gradient updates.
