# CHOREO release report

Release tree for the paper "CHOREO: From Single Skill to Continuous Humanoid Execution"
(arXiv 2609.22274v2), prepared 2026-12-15.

## What ships

- Code: `task_plan/`, `source_adapter/`, `execution_runtime/`, `scripts/`, `demo/`, `deploy/`, `tests/`.
- Configurations in `configs/`. `configs/harness.yaml` is the configuration of the frozen paper run
  `outline_transition_nogmt_20261105_v3`.
- The Unitree G1 MuJoCo model (`assets/robots/g1/`).
- 150 SkillMotion assets with motion payloads; metadata and validation records for 2,967 more; and
  `assets/actions/release_manifest.json` (3,217 records).
- The frozen Eq. (2) evidence and copies of the paper run's assignment inputs, the 3,102-asset scope
  manifest, and the 400 sequence prompts.
- Paper PDF, project page, documentation and archived licence texts.
- Paper result records: compact per-episode simulation records under `experiments/paper_results/`
  (10 gzip files, 25.8 MB), verified with `scripts/tools/recompute_paper_tables.py --check`
  (580 paper values checked, 0 mismatches).

## What is withheld and why

| Item | Reason | What users do |
| --- | --- | --- |
| Motion payloads of 2,967 assets: AMASS (2,785), LAFAN1 (158), AMASS-retargeted GMT motion library (15), HY-Motion/derivative (4), FlowMDM (3), DDC GPL-3.0 (2), plus the LAFAN1-derived demo clip and 9 third-party audio files | The source licences do not permit public MIT redistribution | Regenerate from the original datasets (`python scripts/tools/regenerate_withheld_assets.py`); the README says which recipes were tested and which assets have none |
| All tracker weights; the GMT checkpoint was removed from the tree | Third-party weights under their own terms | Download from the official sources; `configs/trackers/*.yaml` give path and SHA-256 |
| 100 paper-scope assets (`source_study_20261024_v2`) | Not in this checkout | None |
| Frozen run directories, LLM planner outputs, real-robot trial logs and videos | Not distributed | Compact simulation records ship in `experiments/paper_results/` (580 values checked); Tab. 2 fixed-tracker MPJPE/velocity error, Tabs. S5–S6/App. E, validation rollouts, planner outputs, and real-robot 45/45 remain unarchived |

## Verification

Tested on Python 3.13.12 CPU (2026-12-15), all exit 0:

- `python demo.py`
- `python scripts/tools/reproduce_eq2_assignment.py --check` (400/400; split 302/79/18/1)
- `python scripts/tools/recompute_paper_tables.py --check` (580 values checked, 0 mismatches, 1 wording note)
- `python scripts/validation/validate_tracker_dimensions.py`
- `python experiments/transition/run.py --self-check` (skips withheld fixture)
- `python experiments/ablation/run.py --self-check`
- `python scripts/run_harness_sequence.py --list-trackers`
- `python scripts/tools/check_release_tree.py` (`RESULT: PASS`)
- `python -m pytest tests -q` (`305 passed, 12 skipped, 19 subtests passed`)

## Known limitations

- 580 reported simulation values are re-computed from `experiments/paper_results/`; full simulation
  re-execution and real-robot trials require external assets and checkpoints. The README's
  "Reproducibility levels" section says what runs at which level.
- All 400 paper sequences use at least one withheld asset. The reviewer smoke config and the demo's
  smoke mode need the withheld `stable_stand_bridge` asset `sm_5108426ae30e`.
- With the shipped `configs/transitions.yaml`, the harness stopped on all three paper sequences tried
  (missing transition specs). They ran only with the paper run's `transitions.yaml`, which is not in
  this release.
- No tracker runs until its checkpoint and isolated runtime are installed. Until then
  `--tracker auto` stops with `segment 0 has no eligible tracker for category ...`.
- The 23-DOF GMT tracker is rejected by the runtime's 29-joint requirement.
- `validate_tracker_dimensions.py --real` fails with `AssertionError: {29, 23}`.
  `finalize_benchmark.py --check` fails because `configs/skills.yaml` no longer matches the hash
  frozen in a historical benchmark manifest.
- Assignment evidence: `frozen_v3/assignments.json` records post-hoc `sonic_g1` exclusions for two
  assets after test-seed falls, and the wave asset `sm_ed99b7c46f84` has evidence only from the
  single-action overlay. The README section "Tracker selection (Eq. 2)" gives the details.
- `deploy/` is a standalone deployment example. It cannot reproduce the paper's real-robot
  experiment.
- On the exFAT working copy, macOS `._*` metadata files make `ruff check .` report E902 on
  `source_adapter/._skill.py`. `.gitignore` excludes them; plain zip archives of the tree would include them.

## Open items for the owner

1. `main` has been reset to a clean release commit; if historical closed-PR refs (`refs/pull/*/head`)
   or cached GitHub commit views must be cleared, file a GitHub Support cache-purge request.
2. Confirm that the LLM API key found in a working copy of `configs/local_llm_credentials.py`
   before release has been revoked. The file is not in the release.
3. The saved Llama licence page contained session values, now redacted in
   `docs/licenses/standard/Llama-3.1-Community-License.html` and `THIRD_PARTY_LICENSES`.
   `docs/licenses/manifest.json` still lists the pre-redaction SHA-256.
4. Public motion asset audit completed: 12 restricted/unlicensed/copyleft assets and 9 third-party
   audio files were withheld, leaving 150 public assets (`THIRD_PARTY_LICENSES` Part A.2). Upstream
   checkpoint/dataset terms for some remaining generated and RL assets remain unverified and retain
   their upstream licences.
5. `demo/assets/skills/sm_ce6a8d60ac06` (LAFAN1-derived via `openhe/g1-retargeted-motions`): its
   motion payloads (`features.npz`, `local_body_pos.npy`, `qpos.npy`, `qvel.npy`) have been
   withheld; only metadata remains.
6. `fig1_assets/` row 1 renders an AMASS sample (CMU 140_02) posed with the SMPL-X body model. Confirm
   these terms permit the renders.
7. Research-workspace paths and user names remain in frozen evidence files and some scripts and
   configs (for example `experiments/trajectory_scope/assets_3102.json`, whose hash is pinned by
   `tests/test_trajectory_scope.py`, and `configs/trackers/gmt_g1.yaml` `upstream_root`).
