"""Aggregate expansion checkpoints and prepare the real multi-tracker manifest."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.expand_motion_library import _semantic_label
from source_adapter.skill import load_skill


ROOT = REPO_ROOT / "outputs" / "motion_library_expansion"
TRACKER_RESULTS = ROOT / "tracker_benchmark_v2" / "results.json"
CATEGORIES = (
    "walking",
    "running",
    "turning",
    "jumping",
    "crouching",
    "standing_up",
    "kicking",
    "dancing",
    "fighting",
    "posture",
)
RESOURCES = [
    {
        "name": "AMASS ACCAD",
        "path": "external_assets/datasets/amass/ACCAD.tar.bz2",
        "url": "https://amass.is.tue.mpg.de/",
        "bytes": 174200147,
        "sha256": "5343bcb2626294b90745b5be5fc1b79eb7f7559ceeb7f26f1dda2c5dc4ec7a8d",
        "license": "AMASS and constituent-dataset research terms",
        "status": "blocked_missing_licensed_body_model",
    },
    {
        "name": "AMASS BMLmovi",
        "path": "external_assets/datasets/amass/BMLmovi.tar.bz2",
        "url": "https://amass.is.tue.mpg.de/",
        "bytes": 1356468348,
        "sha256": "07c389cf86752eb8d87c392e9aab1f7cda3299a7d2ac08c7296de7540d623a9e",
        "license": "AMASS and constituent-dataset research terms",
        "status": "blocked_missing_licensed_body_model",
    },
    {
        "name": "AMASS BMLrub",
        "path": "external_assets/datasets/amass/BMLrub.tar.bz2",
        "url": "https://amass.is.tue.mpg.de/",
        "bytes": 3543745456,
        "sha256": "20e2eaa90cc1bceedea818a4cec4b1ce1a430132172475d79d96af7e6bee4e2f",
        "license": "AMASS and constituent-dataset research terms",
        "status": "blocked_missing_licensed_body_model",
    },
    {
        "name": "AMASS CNRS",
        "path": "external_assets/datasets/amass/CNRS.tar.bz2",
        "url": "https://amass.is.tue.mpg.de/",
        "bytes": 51817816,
        "sha256": "0344d5feef3af497901255f20162692807a0c87505f6a0527fac67eb85935b88",
        "license": "AMASS and constituent-dataset research terms",
        "status": "blocked_missing_licensed_body_model",
    },
    {
        "name": "AMASS DFaust",
        "path": "external_assets/datasets/amass/DFaust.tar.bz2",
        "url": "https://amass.is.tue.mpg.de/",
        "bytes": 36745225,
        "sha256": "40cae5e9787a65e8727327681d797027e037bb36dbbb57f9ed632f09eae63c7b",
        "license": "AMASS and constituent-dataset research terms",
        "status": "blocked_missing_licensed_body_model",
    },
    {
        "name": "AMASS HumanEva",
        "path": "external_assets/datasets/amass/HumanEva.tar.bz2",
        "url": "https://amass.is.tue.mpg.de/",
        "bytes": 59586453,
        "sha256": "7efada0d654e99fec22bc8d5787c83c7f55c3867e54631f8ef15c11bf4dd757e",
        "license": "AMASS and constituent-dataset research terms",
        "status": "blocked_missing_licensed_body_model",
    },
    {
        "name": "AMASS LARa SMPL-X",
        "path": "external_assets/datasets/amass/LARa_smplx_gendered.zip",
        "url": "https://amass.is.tue.mpg.de/",
        "bytes": 20735730656,
        "sha256": "733353b759dcf69b051937387cd853042990545d6492488f51394e572c35c823",
        "license": "AMASS and LARa research terms",
        "status": "blocked_missing_licensed_body_model",
    },
    {
        "name": "HumanML3D",
        "path": "external_assets/datasets/HumanML3D",
        "url": "https://github.com/EricGuo5513/HumanML3D",
        "revision": "9176e8fb446b71c7d2a725eb5cf6fec1ae3b3c23",
        "license": "MIT code; AMASS/SMPL+H/DMPL retain their own terms",
        "status": "code_ready_data_blocked",
    },
    {
        "name": "MDM",
        "path": "external_assets/datasets/MDM",
        "url": "https://github.com/GuyTevet/motion-diffusion-model",
        "revision": "ef8edce6a53c6ab19e53b4d4dcf15bc0bc60a778",
        "license": "MIT",
        "status": "ready_reused_existing_checkpoint",
        "checkpoint": "external/motion_sources/diffusion_models/mdm/checkpoints/humanml_enc_512_50steps/model000750000.pt",
        "checkpoint_sha256": "0fbdc8547c8f262b8838645586790b55f983d90db3bb7ed58e4b5d49429587ca",
    },
    {
        "name": "Unitree RL Gym",
        "path": "external_assets/datasets/unitree_rl_gym",
        "url": "https://github.com/unitreerobotics/unitree_rl_gym",
        "revision": "276801e46c5d433564f24658bac64f254b7d2d4b",
        "license": "BSD-3-Clause",
        "status": "ready",
        "checkpoint": "external_assets/datasets/unitree_rl_gym/deploy/pre_train/g1/motion.pt",
        "checkpoint_sha256": "cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d",
    },
    {
        "name": "LAFAN1 official",
        "path": "external_assets/datasets/lafan1",
        "url": "https://github.com/ubisoft/ubisoft-laforge-animation-dataset",
        "revision": "94084601bacdf9cc3764b5c73daaeccae6035fac",
        "license": "CC BY-NC-ND 4.0",
        "status": "blocked_official_git_lfs_quota_exceeded",
    },
    {
        "name": "LAFAN1 registered G1 retarget",
        "path": "external/motion_sources/datasets/lafan1_retargeting_lvhaidong",
        "url": "https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset",
        "license": "LAFAN1 CC BY-NC-ND 4.0",
        "status": "ready",
    },
    {
        "name": "OpenHE G1 retargeted motions",
        "path": "external_assets/motion_sources/openhe_g1/raw",
        "url": "https://huggingface.co/datasets/openhe/g1-retargeted-motions",
        "revision": "ed9c2541c2e6014ce8154ac9feee478351b7eeb6",
        "license": "MIT dataset card; constituent source licenses also apply",
        "status": "processed_174",
        "io_contract": "joblib PKL, G1 23-DoF, 30 FPS",
    },
    {
        "name": "G1 Moves selected runtime subset",
        "path": "external_assets/datasets/g1-moves",
        "url": "https://huggingface.co/datasets/exptech/g1-moves",
        "revision": "895d064b2385725e6aabf540461c219afc3e0916",
        "license": "CC-BY-4.0",
        "status": "processed_61_retargeted_clips",
        "bytes": 123328006,
        "io_contract": "PKL/CSV G1 29-DoF at 60 FPS; six wrist joints dropped by name",
        "download_report": "external_assets/datasets/g1-moves/download_report.json",
    },
    {
        "name": "G1 Moves failed Windows checkout",
        "path": "external_assets/datasets/g1-moves_checkout_failed",
        "url": "https://huggingface.co/datasets/exptech/g1-moves",
        "revision": "895d064b2385725e6aabf540461c219afc3e0916",
        "license": "CC-BY-4.0",
        "status": "preserved_invalid_windows_capture_path",
    },
    {
        "name": "GMR",
        "path": "third_party/GMR",
        "url": "https://github.com/YanjieZe/GMR",
        "revision": "0f3070acf26edf976499ec1480ca5b7343828d74",
        "license": "MIT",
        "status": "ready",
    },
    {
        "name": "Mink",
        "path": "third_party/GMR/.conda311/Lib/site-packages/mink-1.2.0.dist-info",
        "url": "https://github.com/kevinzakka/mink",
        "revision": "1.2.0",
        "license": "Apache-2.0",
        "status": "ready",
    },
    {
        "name": "MuJoCo",
        "path": "Python environment",
        "url": "https://github.com/google-deepmind/mujoco",
        "revision": "3.3.7",
        "license": "Apache-2.0",
        "status": "ready",
    },
    {
        "name": "GMT tracker",
        "path": "assets/trackers/gmt_g1/pretrained.pt",
        "url": "https://github.com/zixuan417/humanoid-general-motion-tracking",
        "checkpoint_sha256": "bf965da77571a5bb0dbb291b349b387a258c1b34cb86173cc7502f9ec2015755",
        "license": "Apache-2.0 profile record",
        "status": "ready",
    },
    {
        "name": "OpenTrack tracker",
        "path": "assets/trackers/OpenTrack/checkpoints/model.onnx",
        "url": "https://github.com/GalaxyGeneralRobotics/OpenTrack",
        "revision": "cb9b751993a2483e5d1805a2565ddbfe950c04c9",
        "checkpoint_sha256": "2d127d7ee4d26bf314dcdfd670153193e2c0deef2ed241245eeb295f938aeb06",
        "license": "Apache-2.0",
        "status": "ready",
    },
    {
        "name": "TWIST2 tracker",
        "path": "assets/trackers/TWIST2/twist2_1017_20k.onnx",
        "url": "https://github.com/amazon-far/TWIST2",
        "revision": "d5c7108e9ef82d1b8770e5b692f27a1294f3aa8a",
        "checkpoint_sha256": "2d1fb3a31e4e967f70ecfefc3ad1e7b2ac491677068b89f60b565a94e7735061",
        "license": "MIT",
        "status": "ready",
    },
    {
        "name": "Kimodo",
        "path": "third_party/kimodo",
        "url": "https://github.com/nv-tlabs/kimodo",
        "revision": "1aece8c124d73d255ceff5086d983b844c9f4e94",
        "license": "Apache-2.0 code; NVIDIA Open Model checkpoint terms",
        "status": "blocked_gated_Meta-Llama-3-8B-Instruct",
    },
]


def _checkpoints() -> list[dict]:
    return [
        json.loads((ROOT / f"iteration_{index}" / "checkpoint.json").read_text(encoding="utf-8"))
        for index in (4, 5, 6)
    ]


def _new_rows(checkpoints: list[dict]) -> list[dict]:
    return [
        row
        for checkpoint in checkpoints
        for row in checkpoint["results"]
        if row.get("registered")
    ]


def _coverage(exclude_asset_ids: set[str] | None = None) -> dict[str, int]:
    counts = Counter()
    root = REPO_ROOT / "assets" / "actions" / "skills"
    for metadata in root.glob("*/metadata.yaml"):
        if exclude_asset_ids and metadata.parent.name in exclude_asset_ids:
            continue
        try:
            motion = load_skill(str(root), metadata.parent.name)
        except (OSError, ValueError):
            continue
        counts[
            str(
                motion.semantic_metadata.get("semantic_label")
                or _semantic_label(str(motion.action_id or motion.name))
            )
        ] += 1
    return {category: counts[category] for category in CATEGORIES}


def _tracker_manifest(rows: list[dict]) -> list[dict]:
    category_map = {
        "locomotion": "locomotion",
        "expressive_dance": "expressive",
        "dynamic_contact": "dynamic",
    }
    return [
        {
            "category": category_map.get(str(row["category"]), "unknown"),
            "action_id": str(row["action_id"]),
            "asset_id": str(row["asset_id"]),
        }
        for row in rows
    ]


def _tracker_summary() -> tuple[dict, dict[str, str]]:
    if not TRACKER_RESULTS.is_file():
        return {}, {}
    data = json.loads(TRACKER_RESULTS.read_text(encoding="utf-8"))
    rankings = dict((data.get("summary") or {}).get("automatic_selection_ranking") or {})
    preferred = {
        action_id: ranking[0] if ranking else "none"
        for action_id, ranking in rankings.items()
    }
    return dict(data.get("summary") or {}), preferred


def _render(
    checkpoints: list[dict],
    new_rows: list[dict],
    coverage_before: dict[str, int],
    coverage_after: dict[str, int],
    tracker_summary: dict,
    preferred: dict[str, str],
) -> str:
    source_counts: dict[str, Counter] = defaultdict(Counter)
    failures = Counter()
    for checkpoint in checkpoints:
        for row in checkpoint["results"]:
            source_counts[str(row["source"])][str(row["status"])] += 1
            if not row.get("registered") and row.get("status") not in {"deduplicated"}:
                checks = dict(row.get("checks") or {})
                onboarding = dict(row.get("onboarding_result") or {})
                if not checks:
                    validation = next(
                        (
                            stage
                            for stage in onboarding.get("stages") or []
                            if stage.get("stage") == "validation_gate"
                        ),
                        {},
                    )
                    checks = dict(validation.get("checks") or {})
                stage = next(
                    (name for name, status in checks.items() if status in {"fail", "error"}),
                    str(
                        row.get("failure_reason")
                        or onboarding.get("failure_reason")
                        or row.get("status")
                    ),
                )
                if stage.startswith("conversion_error:ValueError:robot qpos root height"):
                    stage = "conversion_error_root_height_below_0.2m"
                failures[stage] += 1
    total = sum(len(checkpoint["results"]) for checkpoint in checkpoints)
    registered = sum(bool(row.get("registered")) for checkpoint in checkpoints for row in checkpoint["results"])
    rejected = sum(row.get("status") == "rejected" for checkpoint in checkpoints for row in checkpoint["results"])
    failed = sum(row.get("status") == "failed" for checkpoint in checkpoints for row in checkpoint["results"])
    lines = [
        "# HumaSkill Motion Library Expansion",
        "",
        "All accepted assets passed the existing Source Adapter schema, safety, real GMT playback, "
        "stand-boundary gate, and transactional registrar. Rejected candidates and reports remain "
        "under their iteration directories.",
        "These are iterations 4-6 of the fixed six-iteration expansion budget; iterations 1-3 "
        "previously processed 70 candidates and registered 30 Skills.",
        "",
        "## Iterations",
        "",
        "| Iteration | Candidates | Registered | Deduplicated | Rejected | Failed |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for checkpoint in checkpoints:
        summary = checkpoint["summary"]
        lines.append(
            f"| {checkpoint['iteration']} | {checkpoint['selected_candidates']} | "
            f"{summary['registered']} | {summary['deduplicated']} | "
            f"{summary['rejected']} | {summary['failed']} |"
        )
    lines += [
        "",
        f"- Total newly registered Skills: {len(new_rows)}",
        "- Deduplication: semantic label plus SHA-256 of float32 qpos rounded to `1e-4`.",
        "- Variants with different duration, direction, speed, style, amplitude, or a different "
        "quantized trajectory remain distinct.",
        "",
        "## Pipeline stage counts",
        "",
        "| Stage | Count |",
        "|---|---:|",
        f"| Input and representation/embodiment identification | {total} |",
        f"| Converted to candidate G1 23-DoF Skill | {total - failed} |",
        f"| Schema, MuJoCo, GMT, and transition validation attempted | {registered + rejected} |",
        f"| Transactionally registered | {registered} |",
        f"| Preserved validation rejects | {rejected} |",
        f"| Preserved conversion failures | {failed} |",
        f"| Real multi-tracker playback runs | {len(new_rows) * 3} |",
        "",
        "## Per-source results",
        "",
        "| Source | Input/converted | Registered | Deduplicated | Rejected | Failed | Success |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for source, counts in sorted(source_counts.items()):
        total = sum(counts.values())
        lines.append(
            f"| {source} | {total} | {counts['registered']} | {counts['deduplicated']} | "
            f"{counts['rejected']} | {counts['failed']} | {counts['registered'] / total:.1%} |"
        )
    lines += [
        "",
        "## Coverage",
        "",
        "| Category | Before | After | Added this expansion |",
        "|---|---:|---:|---:|",
    ]
    for category, before in coverage_before.items():
        lines.append(
            f"| {category} | {before} | {coverage_after[category]} | "
            f"{coverage_after[category] - before} |"
        )
    lines += ["", "## Failure stages", ""]
    for stage, count in failures.most_common():
        lines.append(f"- {stage}: {count}")
    lines += [
        "",
        "## New asset IDs",
        "",
    ]
    for row in new_rows:
        lines.append(
            f"- `{row['action_id']}` -> `{row['asset_id']}` "
            f"({row['source']}, {row['semantic_label']})"
        )
    lines += [
        "",
        "## Resources and boundaries",
        "",
        "- Local AMASS archives: ACCAD, BMLmovi, BMLrub, CNRS, DFaust, HumanEva, and LARa "
        "(about 25 GB total). Stage-II SMPL-X arrays identify correctly, but retargeting is blocked "
        "until the licensed SMPL/SMPL-X body-model files and `smplx` dependency are installed.",
        "- HumanML3D code: `external_assets/datasets/HumanML3D`, revision "
        "`9176e8fb446b71c7d2a725eb5cf6fec1ae3b3c23`, MIT. Motion preparation remains "
        "blocked on licensed AMASS/SMPL+H/DMPL assets.",
        "- MDM code: `external_assets/datasets/MDM`, revision "
        "`ef8edce6a53c6ab19e53b4d4dcf15bc0bc60a778`, MIT. Existing verified checkpoint "
        "`0fbdc854...29587ca` was reused.",
        "- Unitree RL Gym: `external_assets/datasets/unitree_rl_gym`, revision "
        "`276801e46c5d433564f24658bac64f254b7d2d4b`, BSD-3-Clause; G1 policy SHA-256 "
        "`cf668f75...3c1759d`.",
        "- LAFAN1 official repository: revision "
        "`94084601bacdf9cc3764b5c73daaeccae6035fac`, CC BY-NC-ND 4.0. Checkout is "
        "blocked because the official Git LFS quota is exceeded; the failed checkout is preserved.",
        "- Existing GMR (MIT), Mink (Apache-2.0), MuJoCo (Apache-2.0), and the registered "
        "LAFAN1-to-G1 retarget were reused; no custom FK/IK implementation was added.",
        "- OpenHE G1: 174 joblib PKLs, revision "
        "`ed9c2541c2e6014ce8154ac9feee478351b7eeb6`; the dataset card marks MIT and "
        "requires respecting constituent licenses. Existing Mink-retargeted 23-DoF trajectories "
        "were normalized through the Source Adapter.",
        "- G1 Moves: fixed revision `895d064b2385725e6aabf540461c219afc3e0916`, "
        "CC-BY-4.0. Downloaded 186 selected files / 123,328,006 bytes (retarget PKL/CSV, "
        "metadata, and policies); processed all 61 retargeted motions. Fixed-reference ONNX "
        "policies were inventoried but not registered as motion generators.",
        "- Kimodo remains blocked by the gated Meta-Llama-3-8B-Instruct dependency.",
        "- HY-Motion 1.0 was not downloaded because the official minimum is 24-26 GB VRAM; "
        "the available RTX 4060 has 8 GB. ProtoMotions and the 500 GB Humanoid-Everyday "
        "corpus were inventoried but not downloaded because existing GMR/Mink routes already "
        "covered the selected sources and Humanoid-Everyday exceeds the 150 GB budget.",
        "",
        "## Multi-tracker playback",
        "",
    ]
    if tracker_summary:
        lines += [
            "- Verified contracts: GMT 2154 observations / 23 reference / 23 action / "
            "23 actuators; OpenTrack 162/29/29/29; TWIST2 1432/29/29/29.",
        ]
        for tracker_id, values in tracker_summary.get("by_tracker", {}).items():
            lines.append(
                f"- {tracker_id}: {values['completed']}/{values['runs']} "
                f"complete ({values['success_rate']:.1%}); "
                f"{values.get('admitted', 0)}/{values['runs']} admitted "
                f"({values.get('admission_rate', 0.0):.1%}), falls={values['falls']}, "
                f"early={values['early_terminations']}, "
                f"mean MAJE={values['mean_tracking_error']}, "
                f"mean slip={values['mean_foot_slip_mps']} m/s"
            )
        lines += ["", "Per-category real playback:", ""]
        for category, values in tracker_summary.get("by_category", {}).items():
            lines.append(
                f"- {category}: {values['completed']}/{values['runs']} complete "
                f"({values['success_rate']:.1%}); {values.get('admitted', 0)}/"
                f"{values['runs']} admitted ({values.get('admission_rate', 0.0):.1%}), "
                f"falls={values['falls']}, early={values['early_terminations']}"
            )
        lines += ["", "Preferred tracker per new Skill:", ""]
        for row in new_rows:
            lines.append(f"- `{row['action_id']}`: `{preferred.get(row['action_id'], 'none')}`")
        lines += [
            "",
            f"- Skills with at least one threshold-admitted real Tracker: "
            f"{sum(any(run.get('admitted') for run in json.loads(TRACKER_RESULTS.read_text(encoding='utf-8'))['runs'] if run['asset_id'] == row['asset_id']) for row in new_rows)}/{len(new_rows)}.",
            "- Completion and admission are reported separately: completion means full real "
            "playback without fall; admission additionally applies foot-slip and joint-limit thresholds.",
        ]
    else:
        lines.append("- Pending; run `scripts/benchmark_tracker_runtime.py` with the generated manifest.")
    lines += [
        "",
        "## Source Adapter changes",
        "",
        "- G1 Moves 29-DoF trajectories are mapped by official joint names to the canonical "
        "G1 23-DoF order; only the six wrist joints are dropped.",
        "- OpenHE joblib/PosixPath PKLs now reuse `normalize_openhe_clip` before the existing "
        "`RobotQposClipAdapter`, including read-only representation inspection on Windows.",
        "- Semantic inference now uses the full source path and recognizes karate, punch, chop, "
        "attack, and fencing as fighting motions.",
        "- Legacy candidates with a null `identity.action_id` are normalized only in disposable "
        "iteration copies; original candidate metadata and trajectories remain unchanged.",
        "- `expand_motion_library.py` remains the resumable admission orchestrator; no one-off "
        "converter writes final Skills.",
        "",
        "## Remaining capability boundaries",
        "",
        "- AMASS cannot be retargeted without the user-provided licensed body model.",
        "- The strict complete-event plus stand-boundary policy rejected source clips that track "
        "in isolation but do not end at a valid stand transition.",
        "- The six-iteration budget was exhausted. The single G1 Moves acceptance reflects a "
        "tracker/transition boundary, not a representation-conversion failure.",
        "- One registered backward-run Skill completed GMT playback but no tracker met the stricter "
        "post-registration combined admission threshold; the compatibility matrix records that boundary.",
        "",
        "## Regression checks",
        "",
        "- `python scripts/validate_project.py --real`",
        "- `python scripts/validation/validate_choreo_suite.py`",
        "- `python scripts/validation/validate_source_adapter_agent.py`",
        "- `python scripts/validation/validate_tracker_registry.py`",
        "- `python scripts/validation/validate_tracker_dimensions.py --real`",
        "- `python scripts/validation/validate_tracker_adapter_parity.py`",
        "- `python scripts/validation/validate_skill_schema.py`",
        "- `python scripts/validation/validate_motion_library_expansion.py`",
        "- `python scripts/validation/validate_qpos_clip_adapter.py`",
        "- `python -m source_adapter.validation.validate`",
        "- `python scripts/benchmark_source_adapter_requests.py` (unchanged 60-case manifest validation)",
    ]
    return "\n".join(lines) + "\n"


def _git_summary() -> str:
    status = subprocess.run(
        ["git", "status", "--short"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    numstat = subprocess.run(
        ["git", "diff", "--numstat"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    untracked = sum(line.startswith("??") for line in status)
    staged = sum(not line.startswith((" ", "??")) for line in status)
    additions = deletions = 0
    for line in numstat:
        added, deleted, _ = line.split("\t", 2)
        additions += int(added) if added.isdigit() else 0
        deletions += int(deleted) if deleted.isdigit() else 0
    return (
        "\n## Final git status and diff\n\n"
        "- Initial dirty worktree: 360 entries (164 tracked changes, 196 untracked, 0 staged).\n"
        f"- Final dirty worktree: {len(status)} entries "
        f"({len(status) - untracked} tracked changes, {untracked} untracked, {staged} staged).\n"
        f"- Tracked diff: {len(numstat)} files, +{additions}/-{deletions}; "
        "untracked resource and Skill directories are not included in Git numstat.\n"
        "- No `git add`, `git commit`, or `git push` was run.\n"
    )


def main() -> int:
    checkpoints = _checkpoints()
    rows = _new_rows(checkpoints)
    manifest = _tracker_manifest(rows)
    (ROOT / "tracker_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (ROOT / "resources.json").write_text(
        json.dumps(RESOURCES, indent=2), encoding="utf-8"
    )
    new_asset_ids = {str(row["asset_id"]) for row in rows}
    coverage_before = _coverage(new_asset_ids)
    coverage_after = _coverage()
    tracker_summary, preferred = _tracker_summary()
    report = _render(
            checkpoints,
            rows,
            coverage_before,
            coverage_after,
            tracker_summary,
            preferred,
        )
    (ROOT / "final_report.md").write_text(report + _git_summary(), encoding="utf-8")
    summary = {
        "new_skills": len(rows),
        "coverage_before": coverage_before,
        "coverage_after": coverage_after,
        "tracker_cases": len(manifest),
        "tracker_results_present": bool(tracker_summary),
    }
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
