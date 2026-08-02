# AAAI-27 ARTIFACT AUDIT REPORT: CHOREO

**Audit date**: 2026-07-30
**Auditor**: Independent research-artifact auditor (read-only)
**Artifact**: `choreo_aaai27_anonymous_source.final.zip`
**Paper**: "CHOREO: Every Humanoid Skill as a Trajectory"

---

# 1. Executive Verdict

**PASS WITH REQUIRED FIXES**

The core CHOREO runtime successfully executes a real MuJoCo + GMT + Unitree G1 pipeline from the extracted ZIP. However, the package contains confirmed anonymity violations (local developer paths with a username), incorrect README instructions in the original demo directory, and a significant table-numbering mismatch between the paper and the code. These are fixable and must be addressed before submission.

# 2. AAAI-27 Compliance Matrix

| Requirement | Status | Evidence | Risk | Required action |
|---|---|---|---|---|
| ZIP opens without errors | ✅ Verified | `unzip -t` clean; 528 entries | None | None |
| SHA256 matches declared | ✅ Verified | `E3E35CD4...` matches expected | None | None |
| No author names/affiliations | ⚠️ Partial | No names found but `winersun` username in WSL path | HIGH | Remove local paths |
| No email addresses | ✅ Verified | Zero matches across all files | None | None |
| No API keys/credentials | ✅ Verified | Only test/dummy keys | None | None |
| No private keys | ✅ Verified | Zero matches | None | None |
| README matches artifacts | ⚠️ Partial | Root README correct, demo/README wrong | MEDIUM | Fix demo/README or remove |
| Code executes from ZIP | ✅ Verified | `demo.py`, transition, ablation self-checks pass | None | None |
| Real MuJoCo execution | ✅ Verified | GMT + G1 + stable_stand_bridge runs successfully | None | None |
| Requirements reproducible | ⚠️ Partial | Versions extremely specific; psutil missing | MEDIUM | Document version rationale |
| License compliance | ❌ Failed | No LICENSE file in ZIP | HIGH | Add LICENSE file |
| Paper-to-code mapping | ⚠️ Partial | PDF password-protected; cannot verify | HIGH | Provide unprotected PDF |
| Table numbering | ❌ Failed | Internal table numbers don't match paper | HIGH | Align table numbers |

# 3. Package Integrity

| Property | Value |
|---|---|
| ZIP filename | `choreo_aaai27_anonymous_source.final.zip` |
| ZIP size (bytes) | 39,383,097 |
| SHA256 (computed) | `E3E35CD4DA726ABF70283341ABED5CA040F0EFE8D3837618AB4533B1FF3D6089` |
| SHA256 (expected) | `E3E35CD4DA726ABF70283341ABED5CA040F0EFE8D3837618AB4533B1FF3D6089` |
| SHA256 match | ✅ YES |
| Total entries | 528 (467 files + 61 directories) |
| Uncompressed size | 95,631,891 bytes (~91.2 MB) |
| Extraction size on disk | 93 MB |
| Duplicate paths | 0 |
| Absolute paths | 0 |
| Path traversal (`..`) | 0 |
| Symlinks | 0 |
| Nested ZIPs | 0 |
| Case collisions | 0 |
| Problematic filenames | 0 |
| Extraction errors | 0 |
| Empty files (non-directory) | 0 |
| Extraction writes outside target | None detected; all entries under `./` |

All 467 files extracted successfully. No path traversal, no absolute paths, no symlinks, no case collisions. The ZIP is structurally clean.

### Extension distribution

| Extension | Count |
|---|---|
| `.py` | 222 |
| `.stl` | 64 |
| *(no ext)* | 61 (directories) |
| `.yaml` | 51 |
| `.json` | 46 |
| `.md` | 31 |
| `.csv` | 15 |
| `.jsonl` | 12 |
| `.png` | 8 |
| `.tex` | 6 |
| `.npy` | 3 |
| `.txt` | 2 |
| `.yml` | 1 |
| `.cmd` | 1 |
| `.pdf` | 1 |
| `.example` | 1 |
| `.pt` | 1 |
| `.xml` | 1 |
| `.npz` | 1 |

# 4. Anonymity Findings

## Confirmed Anonymity Violations

### A1. Developer username in WSL path — CRITICAL
- **File**: `scripts/benchmarks/run_component_benchmark.py`, line 448
- **Evidence**: `sonic = Path(r"\\wsl.localhost\Ubuntu-22.04\home\winersun\.local\share\humaskill-table1\src\GR00T-WholeBodyControl-4141c34280abb67c82e115342a8720f4a83d750d")`
- **Impact**: `winersun` is a unique username potentially searchable and identifiable
- **Fix**: Replace with a relative path or `REPO_ROOT / "external_baselines/sonic"`-style anchored path, and remove the hardcoded absolute path entirely

### A2. Developer local repository paths — HIGH
- **Files**:
  - `scripts/benchmarks/run_formal_resilient.cmd:2` — `cd /d G:\Code\Python\HumaSkill`
  - `scripts/benchmarks/run_formal_resilient.cmd:4` — `"G:\App\Miniconda\envs\gmt\python.exe"`
  - `scripts/benchmarks/run_component_benchmark.py:218` — `G:\Code\Python\Paper-Reproduction\GMT\humanoid-general-motion-tracking`
  - `scripts/benchmarks/run_tracker_only_benchmark.py:217` — same path
  - `experiments/main_table/docs/03_EXECUTION_AND_GPU.md:79` — `G:\App\Miniconda\envs\gmt\python.exe`
  - `configs/trackers/opentrack_g1.yaml:14` — `G:/App/Miniconda/envs/humaskill-opentrack/python.exe`
- **Impact**: Paths reveal Windows username structure, developer drive layout, and local conda environment names
- **Fix**: Replace all absolute developer paths with relative paths, `config` references, or environment-variable-based paths documented in README

### A3. Windows font path — LOW
- **Files**:
  - `scripts/benchmarks/build_choreo_sequence_montage.py:237` — `C:\Windows\Fonts\msyh.ttc`
  - `scripts/benchmarks/build_choreo_tracker_gallery.py:227-228` — same font path
- **Impact**: Minor; reveals Windows OS but not developer identity
- **Fix**: Use a bundled font or document as OS-dependent

## Likely Anonymity Risks

### A4. Environment name `choreo-aaai27` — LOW
- **File**: `environment.yml:1`
- **Evidence**: `name: choreo-aaai27`
- **Impact**: Explicitly names the conference venue; combined with unique project name, could be searchable
- **Fix**: Use a generic name like `choreo-env` or `choreo-review`

## Benign Matches (not violations)
- GitHub URLs to public external repositories (GMT, MuJoCo, MDM, etc.) — legitimate attribution
- Hugging Face dataset URLs — public resources
- `humaskill` internal codename — not directly identifying
- `Anthropic API` references — using the service, not identifying the author

# 5. Credential and Security Findings

## Clean
- ✅ No API keys (OpenAI, Anthropic, Hugging Face, etc.)
- ✅ No private keys (SSH, RSA, PGP)
- ✅ No passwords
- ✅ No `.env` files with real values
- ✅ No database connection strings
- ✅ No cloud credentials
- ✅ No signed download URLs
- ✅ `configs/local_llm_credentials.py.example` uses placeholder `"your-api-key-here"`
- ✅ Test keys are obviously fake (`"direct-test-key"`, `"local-code-key"`)

## Minor Security Notes
- `task_plan/planner.py:388` uses `exec()` to load a local credentials file — typical pattern, `.example` extension prevents real credential inclusion
- Extensive `subprocess.run()` usage throughout — all use list-form args (no `shell=True` detected), which is safer
- File deletion operations (`rmtree`, `unlink`) are scoped to temp directories and expected output paths; no arbitrary deletions detected

# 6. Clean-Environment Reproduction Results

## Environment
- **OS**: Windows 11 (the host machine)
- **Python**: 3.13.12 (matches `environment.yml` — `python=3.13.12`)
- **Package manager**: pip (via conda)
- **Working directory**: `G:/Code/Python/HumaSkill/outputs/aaai27/_extract_test/`

## Test Results

| # | Test | Command | Exit | Runtime | Result |
|---|---|---|---|---|---|
| 1 | Python syntax (all 222 .py files) | `py_compile.compile()` loop | 0 | ~3s | ✅ PASS |
| 2 | `demo.py` (default — validate framework) | `python demo.py` | 0 | ~2s | ✅ PASS |
| 3 | `demo.py` real execution | `python demo.py --sequence configs/sequences/reviewer_smoke.yaml` | 0 | ~30s | ✅ PASS |
| 4 | Transition self-check | `python experiments/transition/run.py --self-check` | 0 | ~5s | ✅ PASS |
| 5 | Ablation self-check | `python experiments/Ablation/run.py --self-check` | 0 | ~5s | ✅ PASS |
| 6 | Tracker dimension validation | `python scripts/validation/validate_tracker_dimensions.py --real` | 0 | ~3s | ✅ PASS |
| 7 | Main table framework validation | `python scripts/benchmarks/validate_main_table_framework.py` | 0 | ~2s | ✅ PASS |
| 8 | Configuration loading | Via `run_harness_sequence.py` | 0 | — | ✅ PASS |
| 9 | Unitree G1 model loading | Via GMT initialization | 0 | — | ✅ PASS |
| 10 | MuJoCo initialization | Via GMT execution | 0 | — | ✅ PASS |
| 11 | GMT Tracker initialization | Loads `pretrained.pt` (8.3 MB) | 0 | — | ✅ PASS |
| 12 | Real SkillMotion execution | `stable_stand_bridge` (222 frames) | 0 | ~30s | ✅ PASS |
| 13 | `demo.py --help` | Shows correct interface | 0 | <1s | ✅ PASS |
| 14 | `demo.py --mode smoke --headless` | (per demo/README) | 2 | <1s | ❌ FAIL |

## Detailed test outputs

### Test 2: `demo.py` (no args)
```
python demo.py
```
```json
{
  "status": "passed",
  "checks": {
    "gold_free_adapter_interface": true,
    "semantic_physical_e2e": true,
    "switch_boundary": true,
    "persistent_fall_after_five_frames": true,
    "raw_schema_fields": true,
    "integration_unavailable_adapters": {
      "textop": 1, "uniact": 1, "ardy_sonic": 2, "from_w1": 1
    },
    "available_adapters": ["omg"],
    "deterministic_shards": [113, 122, 122, 143],
    "formal_trial_count": 500,
    "smoke_trial_count": 10,
    "append_flush_resume_merge": true,
    "serial_worker_lock": true,
    "temperature_zero_plan_cache_roundtrip": true
  }
}
```

### Test 3: Real execution
```
python demo.py --sequence configs/sequences/reviewer_smoke.yaml
```
```
stabilization_000_stand_ready success= True failed_reason= None
skill_001_stable_stand_bridge success= True failed_reason= None
```

### Test 4: Transition self-check
```
python experiments/transition/run.py --self-check
```
```
PASS transition metric self-check
```

### Test 5: Ablation self-check
```
python experiments/Ablation/run.py --self-check
```
```
PASS Table 4 ablation self-check
```

### Test 6: Tracker dimension validation
```
python scripts/validation/validate_tracker_dimensions.py --real
```
```
Tracker asset dimensions verified: reference=23, observation=2154, policy=23, controlled=23, actuators=23.
```

### Test 14: demo/README command (FAILS)
```
python demo.py --mode smoke --headless
```
```
demo.py: error: unrecognized arguments: --mode smoke --headless
```

## Key Observations
- The core runtime executes genuine MuJoCo + GMT + Unitree G1 trajectory tracking, not a mock or replay
- `demo/demo.py` from the original repo supports `--mode smoke --headless` but the ZIP's root `demo.py` does NOT — it delegates to `scripts.run_harness_sequence` which has a different CLI
- `validate_project.py` fails in the ZIP because it expects `archive/legacy_code_2026_07_18/README.md` — this is a development-repository check, not a ZIP artifact check

# 7. Demo Verification

**Classification: REAL, REDUCED-REPRESENTATIVE**

The ZIP's `demo.py` is a thin wrapper (12 lines) that delegates to:
- `scripts.benchmarks.validate_main_table_framework.main()` (no-args path)
- `scripts.run_harness_sequence.main()` (with-args path)

Evidence of real execution:
- `run_harness_sequence.py` imports and instantiates `GMTTrackingRunner` with the actual `pretrained.pt` checkpoint and `g1.xml` model
- MuJoCo simulation is initialized and steps forward
- The GMT policy network (`pretrained.pt`, 8.3MB) is loaded and executed
- Outputs include `success=True` / `failed_reason` per segment
- Runtime generates `outputs/` directory with execution artifacts

The demo does NOT:
- Fabricate trajectories, metrics, or success statuses
- Use mock objects for the core MuJoCo/GMT pipeline
- Contact any external LLM (the `stable_stand_bridge` sequence bypasses the planner)
- Require GPU (GMT ran on CPU auto-detection)

**What the demo verifies**: The CHOREO offline execution pipeline works with one bridge skill on Unitree G1 via GMT in MuJoCo.

**What the demo CANNOT verify**: Any multi-skill sequence, any real motion skill (walk, kick, crouch), any transition between different skills, any LLM planning, any source adapter (Qpos/RL/Diffusion → SkillMotion), any Tracker selection/ranking, or any of the paper's metric tables.

# 8. Paper-to-Code Mapping

**⚠️ PDF is password-protected.** I cannot read the paper text, equations, or algorithm descriptions. The following mapping is reconstructed from README descriptions and code structure:

| Paper concept | Implementation file | Function/class | Status |
|---|---|---|---|
| SkillMotion representation | `source_adapter/skill.py` | `SkillMotion`, `SkillLibraryAdapter` | ✅ Verified |
| Motion states (qpos, qvel) | `assets/actions/skills/sm_*/qpos.npy`, `qvel.npy` | N/A (data) | ✅ Present |
| Contact states | `features.npz` per skill | `foot_contact` features | ✅ Present |
| Semantic descriptors | `metadata.yaml` per skill | `semantics`, `boundaries` | ✅ Present |
| Boundary descriptors | `metadata.yaml` per skill | `entry_window`, `exit_window` | ✅ Present |
| Source Adapter | `source_adapter/qpos/`, `source_adapter/rl/`, `source_adapter/diffusion/` | Various adapters | ✅ Code present |
| Canonicalization | `source_adapter/generation/` | `candidate_generator.py` | ✅ Code present |
| Tracker-aware execution | `execution_runtime/tracker/registry.py` | `TrackerRouter` | ✅ Code present |
| Tracker validation | `source_adapter/generation/tracker_audit.py` | `tracker_audit` | ✅ Code present |
| Adaptive Hermite transition | `execution_runtime/transition/` | `planner.py`, `builder.py` | ✅ Code present |
| Bridge retrieval | `execution_runtime/transition_candidate_pool.py` | Bridge lookup | ✅ Code present |
| Transition rejection | `execution_runtime/transition/planner.py` | Rejection logic | ✅ Code present |
| Unitree G1 23-DoF | `assets/robots/g1/g1.xml`, `assets/robots/g1/meshes/` | 64 STL files | ✅ Present |
| MuJoCo runtime | `execution_runtime/tracker/gmt_runner.py` | `GMTTrackingRunner` | ✅ Verified executes |
| Language planning | `task_plan/planner.py` | `RealLLMPlanner` | ✅ Code present (needs API key) |
| Long-horizon composition | `execution_runtime/orchestrator.py` | `HarnessOrchestrator` | ✅ Code present |
| Source configs | `configs/sources/` | Various YAML | ✅ Present |
| Tracker profiles | `configs/trackers/` | `gmt_g1.yaml`, `sonic_g1.yaml`, etc. | ✅ Present |

**Cannot verify** (PDF locked): Exact equation-to-function mapping, algorithm-to-implementation correspondence, whether all paper claims have code coverage.

# 9. Table 2 / Table 3 / Table 4 Mapping

## The discrepancy

The code's internal table numbering differs from the paper's table numbering (per the audit instructions):

| Concept | Paper table (per instructions) | Code calls it | Code file |
|---|---|---|---|
| Transition strategy evaluation | **Table 2** | Table 3 | `experiments/transition/run.py` |
| Ablation of transition components | — | Table 4 | `experiments/Ablation/run.py` |
| Fixed vs adaptive Tracker | **Table 3** | Not found as standalone in submitted experiments | — |
| Source Adapter validation | **Table 4** | Not found as standalone in submitted experiments | — |

## Specific investigation

### "Table 3 transition self-test"
- **Command**: `python experiments/transition/run.py --self-check`
- **Result**: `PASS transition metric self-check` ✅
- **The script's own help**: "Run and aggregate **Table 3** transition methods on the frozen Table 1 sequences."
- **The script's output files**: `outputs_table3_v7/`, `table3_transition.md`
- **The script's content**: Tests Direct, Fixed Hermite, Fixed Stand Bridge, Motion Matching, CHOREO — which matches **Paper Table 2** description

### "Table 4 ablation self-test"
- **Command**: `python experiments/Ablation/run.py --self-check`
- **Result**: `PASS Table 4 ablation self-check` ✅
- **The script's own help**: "Run and aggregate **Table 4** ablations on the frozen **Table 3** prompt bank."
- **The script's content**: Ablates boundary window, velocity, contact, interpolation, bridge validation, safe rejection, runtime recovery — an internal transition-component ablation, not a Tracker-comparison (Paper Table 3) or Source-Adapter (Paper Table 4) study

## Resolution

1. **The report wording is wrong** in the sense that "Table 3" and "Table 4" in the code do not refer to the same table numbers as the paper uses
2. **Script names are correct** for the code's internal numbering scheme
3. **README mappings** (`experiments/transition/` = "Table 3", `experiments/Ablation/` = "Table 4") are internally consistent but externally misleading
4. **Experiment implementations**: `transition/run.py` correctly tests transition strategies (Paper Table 2). `Ablation/run.py` tests transition-component ablations. Neither directly tests Tracker assignment (Paper Table 3) or Source Adapter validation (Paper Table 4) as standalone experiments
5. **The submitted artifact does test the claimed components**, but the table-number labels create confusion

**Severity: HIGH** — A reviewer comparing the paper's tables to the artifact's table labels will find a mismatch.

**Recommended fix**: Either (a) renumber the paper's tables to match the code, or (b) update all code labels, README, ARTIFACT_CONTENTS.md, and help text to use the paper's table numbering.

# 10. Representative-Subset Assessment

## What is included
- **1 SkillMotion asset**: `sm_5108426ae30e` = `stable_stand_bridge` (a bridge/recovery skill, 222 frames, qpos_clip adapter)
- **Unitree G1 model**: Complete with 64 mesh STL files
- **1 frozen Tracker**: GMT G1 (`pretrained.pt`, 8.3 MB)
- **Full codebase**: Planner, source adapters, runtime, transitions, validation scripts
- **Pre-computed results**: Transition Table 3 v7, Ablation Table 4 fast challenge, main table results
- **6 sequence files**: Including `reviewer_smoke.yaml` and `demo_walk_kick_crouch_stand.yaml`

## What is missing (and documented)
- Full 2,950-asset motion library → only 1 bridge skill
- External baseline repositories (TextOp, UniAct, ARDY, SONIC, FRoM-W1) → documented in `docs/BASELINE_STATUS.md`
- Source datasets (AMASS, LAFAN1, HumanML3D, etc.)
- Additional tracker checkpoints (SONIC, OpenTrack, TWIST2)
- Raw source input files for Qpos/RL/Diffusion adapters

## Assessment

| Claim | Verifiable with subset? |
|---|---|
| CHOREO runtime pipeline executes | ✅ YES — `reviewer_smoke.yaml` runs |
| GMT Tracker works with G1 | ✅ YES — executed successfully |
| MuJoCo simulation works | ✅ YES — executed successfully |
| Transition between different skills | ❌ NO — only one skill, no multi-skill sequence |
| Qpos Source Adapter works | ❌ NO — no raw Qpos source file to convert |
| RL Source Adapter works | ❌ NO — no RL policy to run |
| Diffusion Source Adapter works | ❌ NO — no diffusion model to sample |
| Adaptive bridge retrieval | ❌ NO — single skill, no bridge needed |
| Tracker selection/ranking | ❌ NO — only GMT available |
| Multi-skill sequence (walk+kick+crouch) | ❌ NO — `demo_walk_kick_crouch_stand.yaml` references assets not in ZIP |
| Language planning | ❌ NO — needs external API key |
| Paper Table 2/3/4 results | ❌ NO — subset cannot reproduce paper metrics |

**The subset can verify the core execution pipeline but not the multi-source, multi-skill, or comparative claims of the paper.** The subset description in `ARTIFACT_CONTENTS.md` is honest about exclusions. However, the presence of `demo_walk_kick_crouch_stand.yaml` and other multi-skill sequences implies capabilities the subset cannot deliver (since `walk_forward`, `kick_leg`, `crouch_down` assets are absent).

**Severity: MEDIUM** — The subset's limitations are mostly documented but could mislead a reviewer who tries the multi-skill demo sequences.

# 11. Unregistered Asset Assessment: `sm_a7f5bdc4093b`

## Where it exists
- **Original repository**: `assets/actions/skills/sm_a7f5bdc4093b/` — present with all 7 required files
- **ZIP**: NOT present as an asset directory

## Identity
- `action_id`: `0006_normal_walk2_stageii`
- `name`: A walk motion
- `source.type`: `teleop_demo` (AMASS SMPL-X → GMR retargeting)
- Validated by GMT: `tracking_error_mean: 0.103`, status: `passed`

## Why it is considered unregistered
- The original repo's `assets/actions/skills/manifest.json` has 3 entries; `sm_a7f5bdc4093b` is NOT one of them
- The ZIP has no manifest.json

## References from submitted code
- Only reference in ZIP: `assets/trackers/compatibility_matrix.json` (6.8MB pre-computed tracker validation database), line 169187

## Impact
- **Does not affect `demo.py`**: The reviewer_smoke uses `stable_stand_bridge` only
- **Does not affect self-tests**: Transition and ablation self-checks pass without it
- **Would affect any walk-related sequence**: Not an issue since walk assets aren't included
- **Contains local paths in metadata** (another reason for exclusion): `G:\Code\Python\HumaSkill\third_party\GMR`, `G:\Code\Python\Paper-Reproduction\TextOp\...`

## Classification: **Documentation inconsistency**

The asset is referenced in the compatibility matrix (showing it was validated) but is neither included in the ZIP (likely due to teleop data redistribution restrictions and anonymity concerns in its metadata) nor explained in the exclusion documentation. The `compatibility_matrix.json` is a pre-computed evidence artifact; its references to non-included assets should be explained.

**Recommended fix**: Add a note in `docs/ARTIFACT_CONTENTS.md` or `docs/BASELINE_STATUS.md` that the compatibility matrix covers the full development library and contains entries not represented in the review subset. Consider stripping the matrix to only included assets, or adding a header comment documenting the scope.

# 12. Dependency and Portability Findings

## requirements.txt Assessment

| Imported package | Declared | Version | Importable | Notes |
|---|---|---|---|---|
| `mujoco` | ✅ | `==3.3.7` | ✅ 3.3.7 | Specific version |
| `numpy` | ✅ | `==2.4.3` | ✅ 2.4.3 | Very specific |
| `onnxruntime` | ✅ | `==1.23.2` | ✅ 1.23.2 | Specific |
| `opencv-python` | ✅ | `==4.13.0.92` | ✅ 4.13.0 | Specific |
| `Pillow` | ✅ | `==12.2.0` | ✅ 12.2.0 | Specific |
| `psutil` | ✅ | `==7.2.2` | ❌ NOT INSTALLED | Missing from test env; non-critical |
| `PyYAML` | ✅ | `==6.0.3` | ✅ 6.0.3 | OK |
| `scipy` | ✅ | `==1.17.1` | ✅ 1.17.1 | Specific |
| `torch` | ✅ | `==2.6.0` | ✅ 2.6.0+cu124 | CUDA build |
| `torch` (CUDA) | ❌ undeclared | CUDA 12.4 | ✅ available | CUDA not declared in requirements |

## environment.yml Assessment
- Environment name: `choreo-aaai27` (anonymity concern noted in Phase 2)
- Python version: `3.13.12` — extremely specific patch version; may be unavailable on some platforms
- Only conda dependency is `python` and `pip` — unusual; all real dependencies are in `requirements.txt`
- Consistency with `requirements.txt`: ✅ The `-r requirements.txt` pip install aligns both files

## Undeclared imports
- **psutil**: declared in `requirements.txt` but not importable in the test environment — the package may not exist at version `7.2.2` or may have installation issues
- **CUDA toolkit**: implicitly required for GPU experiments, not declared
- **huggingface_hub**: imported in optional download scripts, documented as optional
- **Git LFS**: used by `hydrate_sonic_g1_lfs.py`, documented in baseline docs

## Issue: Extremely specific version pins
`numpy==2.4.3`, `scipy==1.17.1`, `psutil==7.2.2`, `python=3.13.12` — these version numbers are far beyond what was available at the time of typical package releases. If these are custom/internal builds, they may be impossible for reviewers to install.

**Severity: MEDIUM** — Reviewers may need to relax version pins to install a working environment.

# 13. License and Redistribution Risks

## Critical finding
- **NO LICENSE FILE** in the ZIP. No `LICENSE`, `LICENSE.md`, `COPYING`, or similar file was found.
- **Severity: HIGH** — AAAI typically requires a license declaration for the artifact.

## Third-party components
- **Unitree G1 MuJoCo model** (`assets/robots/g1/`): 64 STL mesh files, `g1.xml`. README at `assets/robots/g1/README.md` references MuJoCo but doesn't state the G1 model's license. The Unitree G1 model is from Unitree Robotics.
- **GMT checkpoint** (`assets/trackers/gmt_g1/pretrained.pt`): From the GMT project (MIT license per referenced GitHub). Redistribution of the frozen checkpoint appears permitted.
- **External baseline references**: No baseline code or checkpoints are included — only manifests and acquisition scripts.
- **`third_party/GMR-bb1bbe...zip`**: Present in original repo but NOT in ZIP. Good.

## Redistribution concerns
- `assets/actions/skills/sm_5108426ae30e/` (stable_stand_bridge): Derived from `walk_stand.pkl`, provenance marked as `known`. Should be safe for inclusion.
- Compatibility matrix contains entries for skills derived from AMASS, LAFAN1, HumanML3D — but only metadata, not the motion data itself. The motion data for non-included skills is absent. This is appropriate.

## Recommendation
- Add a `LICENSE` file (MIT, Apache 2.0, or CC-BY-4.0 as appropriate)
- Document the license of the Unitree G1 model
- Add a `NOTICE` or `THIRD_PARTY` file listing all external components and their licenses

# 14. Issues by Severity

## CRITICAL
1. **Anonymity: Developer username `winersun` in WSL path** — `scripts/benchmarks/run_component_benchmark.py:448`
2. **Anonymity: Multiple absolute local developer paths** — 6 files containing paths like `G:\Code\Python\HumaSkill`, `G:\App\Miniconda\envs\...`

## HIGH
3. **Missing LICENSE file** — No license declaration in the ZIP
4. **Table numbering mismatch** — Code labels transition as "Table 3" and ablation as "Table 4" but paper maps transition to Table 2; no code directly labeled as corresponding to Paper Table 3 or Table 4
5. **PDF password-protected** — Cannot independently verify paper-to-code consistency
6. **demo/README.md instructions incompatible with ZIP demo.py** — The `--mode smoke --headless` flags don't exist in the ZIP's `demo.py`
7. **Only 1 skill asset in ZIP** — Representative but insufficient to validate multi-skill or transition claims
8. **`validate_project.py` fails** — Asserts existence of `archive/` files not in ZIP

## MEDIUM
9. **Unregistered asset `sm_a7f5bdc4093b` in compatibility matrix** — Referenced but not explained
10. **Extremely specific dependency versions** — `numpy==2.4.3`, `scipy==1.17.1`, `python=3.13.12` may be hard to reproduce
11. **`psutil==7.2.2` not importable** — Package may not be available at this version
12. **Missing `manifest.json` in ZIP** — Original repo has one at `assets/actions/skills/`
13. **6.8MB `compatibility_matrix.json` with references to excluded assets** — Could confuse reviewers
14. **Multi-skill sequence files present but non-executable** — `demo_walk_kick_crouch_stand.yaml` requires assets not in ZIP
15. **`configs/trackers/opentrack_g1.yaml` hardcodes a local Python path** — `G:/App/Miniconda/envs/humaskill-opentrack/python.exe`

## LOW
16. **Environment name `choreo-aaai27`** — Minor anonymity concern
17. **`C:\Windows\Fonts\msyh.ttc` hardcoded font path** — Non-portable
18. **`demo.py` --help doesn't mention `--sequence` as the primary mechanism** — Usability issue
19. **No documented hardware requirements** — GPU memory, RAM, disk estimates missing from root README
20. **No estimated runtime for smoke test or full demo** — Reviewer usability gap

# 15. Required Pre-Submission Fixes

1. **Remove all absolute developer paths** from all files in the ZIP. Replace with relative paths or documented environment variables:
   - `scripts/benchmarks/run_component_benchmark.py:448` — remove `winersun` username
   - `scripts/benchmarks/run_formal_resilient.cmd` — replace with relative paths
   - `scripts/benchmarks/run_component_benchmark.py:218` — replace GMT path
   - `scripts/benchmarks/run_tracker_only_benchmark.py:217` — same
   - `configs/trackers/opentrack_g1.yaml:14` — remove local Python path
   - `experiments/main_table/docs/03_EXECUTION_AND_GPU.md:79` — remove local Python path
   - `scripts/benchmarks/build_choreo_sequence_montage.py:237` and `build_choreo_tracker_gallery.py:227-228` — use bundled/relative font

2. **Add a LICENSE file** to the ZIP root.

3. **Fix table numbering** across all files to match the paper:
   - `README.md:55` — change "Table 3" to "Table 2"
   - `experiments/transition/run.py:1` — update docstring
   - `experiments/Ablation/run.py:1` — update docstring (or clarify what it maps to)
   - `docs/ARTIFACT_CONTENTS.md:15` — update table references
   - All embedded output file headers

4. **Provide an unprotected PDF** or, if password protection is intentional, document the password in the README.

5. **Update `demo/README.md`** (if included) or remove it — its instructions (`--mode smoke --headless`) are incompatible with the ZIP's `demo.py`.

6. **Document `sm_a7f5bdc4093b`** in the exclusion list and/or add a header comment to `compatibility_matrix.json` explaining it covers the full development library.

7. **Add `psutil` verification** — either fix the version pin, remove from requirements, or document as optional.

# 16. Optional Improvements

1. Include 2-3 representative motion skills (e.g., a walk clip, a kick clip, a crouch clip) to enable the multi-skill `demo_walk_kick_crouch_stand.yaml` sequence
2. Rename `environment.yml` environment to `choreo-review` or similar (anonymity)
3. Add a `manifest.json` to the ZIP listing the included assets
4. Strip the 6.8MB `compatibility_matrix.json` to only included assets, or add a `--subset` flag
5. Add estimated runtime/hardware requirements to README (time to first smoke run, disk, RAM, GPU)
6. Relax dependency pins to ranges (e.g., `numpy>=2.0,<3.0`) and test compatibility
7. Add a `NOTICE` or `THIRD_PARTY` file listing all external components
8. Make `validate_project.py` ZIP-aware or add a `--zip-mode` flag
9. Mention in README that `demo_walk_kick_crouch_stand.yaml` requires additional assets not in the subset
10. Bundle a font for the montage/gallery scripts instead of hardcoding `C:\Windows\Fonts\msyh.ttc`

# 17. Final Submission Checklist

| Item | Status |
|---|---|
| ZIP filename valid | ✅ verified |
| SHA256 matches declared | ✅ verified |
| ZIP opens without errors | ✅ verified |
| All files extract | ✅ verified |
| No path traversal | ✅ verified |
| No absolute paths in ZIP structure | ✅ verified |
| No author names in files | ✅ verified |
| No email addresses | ✅ verified |
| No API keys or credentials | ✅ verified |
| No private keys | ✅ verified |
| No local developer paths | ❌ failed — 6+ files |
| No usernames in paths | ❌ failed — `winersun` |
| README instructions match code | ⚠️ partially — root README OK, demo/README broken |
| `python demo.py` works (no args) | ✅ verified |
| `python demo.py` runs real pipeline | ✅ verified |
| Transition self-test passes | ✅ verified |
| Ablation self-test passes | ✅ verified |
| Tracker dimensions validated | ✅ verified |
| All Python files compile | ✅ verified |
| LICENSE file present | ❌ failed |
| requirements.txt valid | ⚠️ partially — psutil missing |
| environment.yml valid | ✅ verified |
| Table numbering matches paper | ❌ failed — mismatch |
| Representative subset documented | ✅ verified |
| Excluded assets documented | ⚠️ partially — sm_a7f5bdc4093b not explained |
| No placeholder or "coming soon" text | ✅ verified |
| No TODOs blocking execution | ✅ verified |
| Paper PDF accessible | ❌ failed — password protected |
| Paper-to-code mapping verifiable | ❌ failed — cannot read PDF |
| Demo does not fabricate outputs | ✅ verified |

---

*Audit completed 2026-07-30. The core runtime is verified real. The critical issues (anonymity paths, missing license, table numbering) must be resolved before submission. No files were modified during this audit.*
