"""N6 validation: sequence execution with one RL-generated SkillMotion.

Runs demo_walk_rl_stand_kick through the SkillMotion runtime path and checks
that the RL-generated segment executed with full logging (entry frame,
metrics, motion_source provenance) and that transitions around it carry
diagnostics. Skips cleanly if the RL library entry is absent and cannot be
generated (asset gap).
"""
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TASK_ID = "demo_walk_rl_stand_kick"
RL_ENTRY = REPO_ROOT / "skillmotion_library" / "rl_stabilize_stand"
RL_CONFIG = REPO_ROOT / "configs" / "sources" / "rl_rollout_gmt_stand.yaml"
RUN_DIR = REPO_ROOT / "outputs" / TASK_ID


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    if not (RL_ENTRY / "metadata.yaml").exists():
        policy = REPO_ROOT / "assets" / "pretrained_checkpoints" / "pretrained.pt"
        if not policy.exists():
            print("SKIP: RL library entry absent and rollout policy asset unavailable; "
                  "only placeholder mode exists. The RL demo sequence is not claimed "
                  "to be runtime-playable. Record the asset gap in Documentation.md.")
            return 0
        print("RL library entry missing; generating via exporter...")
        subprocess.check_call(
            [sys.executable,
             str(REPO_ROOT / "scripts" / "rollout_rl_policy_to_skillmotion.py"),
             "--config", str(RL_CONFIG)],
            cwd=str(REPO_ROOT),
        )

    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_harness_sequence.py"),
         "--sequence", "configs/sequences/demo_walk_rl_stand_kick.yaml",
         "--skills", "configs/skills_rl_demo.yaml",
         "--transitions", "configs/transitions_rl_demo.yaml",
         "--motion-source", "skillmotion"],
        cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    output = result.stdout.decode("utf-8", errors="replace")
    assert result.returncode == 0, f"RL demo sequence failed:\n{output}"
    print("RL demo sequence run OK")

    run_summary = load_json(RUN_DIR / "run_summary.json")
    assert run_summary["success"] is True
    assert run_summary["task_id"] == TASK_ID

    rl_result = load_json(RUN_DIR / "skill_002_rl_stabilize_stand" / "result.json")
    assert rl_result["success"] is True
    assert isinstance(rl_result["start_frame"], int), "selected entry frame must be logged"
    metrics = rl_result["metrics"] or {}
    assert metrics.get("maje") is not None
    assert metrics.get("success_margin") is not None
    source = rl_result["motion_source"] or {}
    assert source.get("type") == "skillmotion"
    assert source.get("library_entry") == "rl_stabilize_stand"
    assert source.get("source_type") == "rl_rollout", source
    assert (source.get("role") or {}).get("recovery_tag") == "safe_reentry"
    print(f"RL segment OK (entry frame {rl_result['start_frame']}, "
          f"maje {metrics['maje']:.4f}, margin {metrics['success_margin']:.4f})")

    transition_dirs = [
        "transition_001_walk_forward_to_rl_stabilize_stand_post",
        "transition_002_rl_stabilize_stand_to_kick_leg",
    ]
    for name in transition_dirs:
        t = load_json(RUN_DIR / name / "result.json")
        assert t["success"] is True, name
        tm = t.get("transition_metrics") or {}
        assert tm.get("seam_vel_delta") is not None, name
        assert tm.get("peak_jerk") is not None, name
        plan = t.get("transition_plan") or {}
        assert plan.get("decision"), name
        print(f"{name}: decision={plan['decision']} "
              f"seam={tm['seam_vel_delta']:.4f} jerk={tm['peak_jerk']:.3f}")

    print("RL SkillMotion sequence validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
