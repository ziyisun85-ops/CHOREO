#!/usr/bin/env python
"""Transition Comparison: Fixed Stand Bridge vs Retrieval Bridge.

Generates 20 random 5-action chains, runs each with both bridge methods
(fixed_stand and retrieval), produces 4-panel comparison MP4 videos and
comprehensive reports.

Usage:
  python scripts/tools/run_transition_comparison.py [--seed 42] [--limit 3]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import textwrap
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OUTPUT_ROOT = REPO_ROOT / "outputs" / "validation" / "transition_comparison"
TEMP_CONFIGS = OUTPUT_ROOT / "_temp_configs"

# ═══════════════════════════════════════════════════════════════════════════
# Skill pool for diverse chain generation
# ═══════════════════════════════════════════════════════════════════════════

# All skills usable in chains (planner-ready + core, excluding bridge/internal aliases)
ELIGIBLE_SKILLS: List[str] = []

# Skills that are "bridge-only" or "internal" — excluded from action chains
INTERNAL_SKILLS = {
    "stable_stand_bridge", "kick_recover_to_stand", "crouch_to_stand_ready",
    "stand_ready", "crouchwalk_bridge", "rl_stabilize_stand",
}

# Category groups for ensuring diversity
SKILL_CATEGORIES = {
    "locomotion": [
        "walk_forward", "step_forward_once", "walk_forward_short",
        "walk_forward_leaning",
    ],
    "turning": [
        "turn_left_crouched", "step_back_right_face_right_diagonal",
        "step_back_turn_right_45_slow", "turn_left_110", "turn_right_90",
    ],
    "pose_shift": [
        "jolt_then_stand_tall", "shy_body_sway", "at_ease_then_step_back",
        "crouch_down", "hands_rest_forward", "stand_idle", "squat_back",
    ],
    "upper_body": [
        "raise_both_arms", "spread_both_arms", "raise_and_spread_both_arms",
        "raise_right_hand_fast", "hold_arms_out", "diffusion_wave_right_hand",
        "diffusion_mdm_wave_right_hand", "raise_arms_then_lean_forward",
        "raise_arms_forward_arc",
    ],
    "extreme_pose": [
        "bend_forward_hands_between_legs", "fighting_ready_stance",
        "lean_forward_arms_open",
    ],
    "kick": ["kick_leg", "kick_walk"],
    "composite": ["step_forward_then_torso_twist"],
    "dance": ["dance", "dance_waltz", "put_down_raised_hands"],
}


def _load_eligible_skills() -> List[str]:
    """Load all eligible skills from the final callable skills config.

    Includes core + planner-ready + retrieval-only + runtime-review-needed skills.
    Excludes internal bridge aliases.
    """
    callable_path = REPO_ROOT / "configs" / "skills.yaml"
    if not callable_path.exists():
        print(f"WARNING: {callable_path} not found, using hardcoded list")
        skills = []
        for cat_skills in SKILL_CATEGORIES.values():
            for s in cat_skills:
                if s not in INTERNAL_SKILLS and s not in skills:
                    skills.append(s)
        return skills

    with open(callable_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    skills = []
    skills_dict = config.get("skills", {})
    for name, meta in skills_dict.items():
        # Skip internal bridge aliases
        if meta.get("internal_bridge"):
            continue
        # Skip any skill that is explicitly an alias without stand_transition_validated
        if meta.get("alias_of") and not meta.get("stand_transition_validated"):
            continue
        # Include all validated skills that aren't internal
        if meta.get("stand_transition_validated") or meta.get("group") == "core":
            skills.append(name)

    return skills


def _get_skill_library_entry(skill_name: str) -> str:
    """Get the library entry name for a skill (may differ from skill name)."""
    callable_path = REPO_ROOT / "configs" / "skills.yaml"
    if callable_path.exists():
        with open(callable_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        for group in config.get("groups", []):
            for skill in group.get("skills", []):
                if skill.get("name") == skill_name:
                    return skill.get("library_entry", skill_name)
    # Fallback: check planner config
    planner_path = REPO_ROOT / "configs" / "skills.yaml"
    if planner_path.exists():
        with open(planner_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        for group in config.get("groups", []):
            for skill in group.get("skills", []):
                if skill.get("name") == skill_name:
                    return skill.get("library_entry", skill_name)
    return skill_name


# ═══════════════════════════════════════════════════════════════════════════
# Chain generation
# ═══════════════════════════════════════════════════════════════════════════


def generate_diverse_chains(
    num_chains: int = 20,
    chain_length: int = 5,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Generate diverse random action chains.

    Uses weighted sampling with per-skill usage tracking to ensure:
    - No skill appears in more than ~30% of chains
    - Chains don't overlap more than 40% of their actions
    - Skills within a chain are unique
    """
    global ELIGIBLE_SKILLS
    if not ELIGIBLE_SKILLS:
        ELIGIBLE_SKILLS = _load_eligible_skills()

    rng = random.Random(seed)

    # Filter eligible skills to exclude bridge/internal types
    action_skills = [
        s for s in ELIGIBLE_SKILLS
        if s not in INTERNAL_SKILLS
        and s not in ("stable_stand_bridge", "kick_recover_to_stand",
                      "crouch_to_stand_ready", "stand_ready")
    ]

    # Build category→skills mapping
    cat_skills = {}
    for cat, names in SKILL_CATEGORIES.items():
        available = [n for n in names if n in action_skills]
        if available:
            cat_skills[cat] = available

    categories = sorted(cat_skills.keys())
    chains = []
    used_action_sets: List[set] = []
    skill_usage_count: Dict[str, int] = {s: 0 for s in action_skills}
    max_usage = max(3, num_chains * chain_length // len(action_skills) + 2)

    for chain_idx in range(num_chains):
        best_actions = None
        best_score = -1

        for _ in range(200):  # Try 200 random combinations, pick the best
            # Pick 5 different categories
            if len(categories) >= chain_length:
                chosen_cats = rng.sample(categories, chain_length)
            else:
                chosen_cats = rng.choices(categories, k=chain_length)

            # Pick 1 skill from each category, preferring less-used skills
            actions = []
            for cat in chosen_cats:
                pool = [s for s in cat_skills[cat] if s not in actions]
                if not pool:
                    pool = cat_skills[cat]

                # Weighted by inverse usage
                weights = [1.0 / (1.0 + skill_usage_count[s]) for s in pool]
                total_w = sum(weights)
                probs = [w / total_w for w in weights]
                actions.append(rng.choices(pool, weights=probs, k=1)[0])

            action_set = set(actions)

            # Score this candidate
            score = 0.0
            # Penalty for over-used skills
            for a in actions:
                score -= skill_usage_count[a] * 2.0
            # Penalty for overlap with previous chains
            for prev_set in used_action_sets:
                overlap = len(action_set & prev_set)
                if overlap >= 3:
                    score -= 100  # Heavy penalty for high overlap
                elif overlap >= 2:
                    score -= 10
                elif overlap >= 1:
                    score -= 1
            # Bonus for using under-used skills
            for a in actions:
                if skill_usage_count[a] == 0:
                    score += 5

            if score > best_score:
                best_score = score
                best_actions = actions

        if best_actions is None:
            # Fallback: pure random
            best_actions = rng.sample(action_skills, min(chain_length, len(action_skills)))

        # Update usage counts
        for a in best_actions:
            skill_usage_count[a] += 1

        used_action_sets.append(set(best_actions))
        chain_seed = rng.randint(0, 2**31 - 1)
        chains.append({
            "chain_id": f"chain_{chain_idx + 1:03d}",
            "actions": best_actions,
            "seed": chain_seed,
        })

    return chains


# ═══════════════════════════════════════════════════════════════════════════
# Config generation
# ═══════════════════════════════════════════════════════════════════════════


def build_transitions_yaml(actions: List[str]) -> Dict[str, Any]:
    """Build transitions.yaml for a sequence of actions.

    Each consecutive pair gets a bridge-mode transition with stable_stand_bridge
    as the fallback bridge skill.
    """
    transitions = []
    for i in range(len(actions) - 1):
        transitions.append({
            "from_skill": actions[i],
            "to_skill": actions[i + 1],
            "mode": "bridge",
            "bridge_skill": "stable_stand_bridge",
            "pre_bridge_interp_frames": 20,
            "post_bridge_interp_frames": 24,
            "reason": f"bridge_{actions[i]}_to_{actions[i+1]}",
        })
    return {"transitions": transitions}


def build_sequence_yaml(chain_id: str, actions: List[str]) -> Dict[str, Any]:
    """Build sequence YAML for an action chain."""
    sequence_items = []
    for i, action in enumerate(actions):
        entry = {
            "skill": action,
            "kind": "skill",
        }
        # Add reasonable durations for locomotion skills
        if action in ("walk_forward",) or action.startswith("sem_walk_"):
            entry["duration"] = 4.0
        sequence_items.append(entry)

    return {
        "task_id": chain_id,
        "sequence": sequence_items,
    }


def build_harness_config(
    chain_id: str,
    use_retrieval: bool,
    base_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build harness config with appropriate bridge_retrieval setting."""
    if base_config is None:
        harness_path = REPO_ROOT / "configs" / "harness.yaml"
        with open(harness_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
    else:
        config = dict(base_config)

    # Set output root for this specific run
    method = "retrieval" if use_retrieval else "fixed_stand"
    config.setdefault("runtime", {})
    config["runtime"]["output_root"] = str(OUTPUT_ROOT / chain_id / method)
    config["runtime"]["save_reference_frames"] = True

    # Configure bridge retrieval
    config.setdefault("transition_planner", {})
    config["transition_planner"]["bridge_retrieval"] = {
        "enabled": use_retrieval,
        "top_k": 5,
        "min_bridge_frames": 30,
        "score_threshold": 3.0,
    }

    # Disable executable recovery for cleaner comparison
    config.setdefault("execution_monitor", {})
    config["execution_monitor"]["enabled"] = True
    config.setdefault("execution_monitor", {}).setdefault("recovery", {})
    config["execution_monitor"]["recovery"]["executable"] = False

    # Disable initial stabilization to reduce overhead
    config["initial_stabilization"] = {
        "enabled": True,
        "stand_ready_skill": "stable_stand_bridge",
        "blend_frames": 20,
        "hold_frames": 10,
        "preserve_initial_root_height": False,
        "reset_to_stand_ready": True,
        "action_ramp_frames": 20,
    }

    return config


# ═══════════════════════════════════════════════════════════════════════════
# Execution
# ═══════════════════════════════════════════════════════════════════════════


def run_chain_execution(
    chain: Dict[str, Any],
    use_retrieval: bool,
    harness_config: Dict[str, Any],
    transitions_config: Dict[str, Any],
    sequence_config: Dict[str, Any],
    skills_config_path: str = "configs/skills.yaml",
) -> Dict[str, Any]:
    """Run a chain through the harness orchestrator via subprocess.

    Returns structured result with success, segment results, transition plans, etc.
    """
    chain_id = chain["chain_id"]
    method = "retrieval" if use_retrieval else "fixed_stand"
    method_dir = OUTPUT_ROOT / chain_id / method

    # Clean previous run
    if method_dir.exists():
        shutil.rmtree(method_dir)
    method_dir.mkdir(parents=True, exist_ok=True)

    # Write temp config files
    TEMP_CONFIGS.mkdir(parents=True, exist_ok=True)
    temp_harness = TEMP_CONFIGS / f"{chain_id}_{method}_harness.yaml"
    temp_transitions = TEMP_CONFIGS / f"{chain_id}_{method}_transitions.yaml"
    temp_sequence = TEMP_CONFIGS / f"{chain_id}_{method}_sequence.yaml"

    with open(temp_harness, "w", encoding="utf-8") as f:
        yaml.safe_dump(harness_config, f, sort_keys=False)
    with open(temp_transitions, "w", encoding="utf-8") as f:
        yaml.safe_dump(transitions_config, f, sort_keys=False)
    with open(temp_sequence, "w", encoding="utf-8") as f:
        yaml.safe_dump(sequence_config, f, sort_keys=False)

    # Run harness
    start_time = time.time()
    env = os.environ.copy()
    env["HUMASKILL_RECORD"] = "1"

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_harness_sequence.py"),
        "--config", str(temp_harness),
        "--sequence", str(temp_sequence),
        "--skills", str(REPO_ROOT / skills_config_path),
        "--transitions", str(temp_transitions),
    ]

    print(f"  [{method}] Running: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=600,  # 10 minute timeout per run
        )
        elapsed = time.time() - start_time
        success = result.returncode == 0
        stderr_tail = result.stderr[-2000:] if result.stderr else ""
        stdout_tail = result.stdout[-2000:] if result.stdout else ""
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start_time
        success = False
        stderr_tail = "TIMEOUT after 600s"
        stdout_tail = ""

    # Collect results from disk
    run_summary = {}
    summary_path = method_dir / chain_id / "run_summary.json"
    if summary_path.exists():
        try:
            run_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    execution_log = []
    log_path = method_dir / chain_id / "execution_log.json"
    if log_path.exists():
        try:
            execution_log = json.loads(log_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    # Collect per-segment results
    segment_results = []
    if (method_dir / chain_id).exists():
        for seg_dir in sorted((method_dir / chain_id).iterdir()):
            if not seg_dir.is_dir():
                continue
            result_json = seg_dir / "result.json"
            if not result_json.exists():
                continue
            try:
                seg_data = json.loads(result_json.read_text(encoding="utf-8"))
                seg_data["_segment_dir"] = str(seg_dir)
                seg_data["_has_video"] = (seg_dir / "execution.mp4").exists()
                seg_data["_has_reference_frames"] = (seg_dir / "reference_frames.npz").exists()
                seg_data["_video_size"] = (
                    (seg_dir / "execution.mp4").stat().st_size
                    if (seg_dir / "execution.mp4").exists() else 0
                )
                segment_results.append(seg_data)
            except Exception:
                pass

    # Extract transition decisions
    transition_decisions = []
    for seg in segment_results:
        tp = seg.get("transition_plan")
        if tp:
            transition_decisions.append({
                "segment_id": seg.get("segment_id"),
                "segment_type": seg.get("segment_type"),
                "decision": tp.get("decision"),
                "reason": tp.get("reason"),
                "diagnostics": tp.get("diagnostics"),
                "from_skill": seg.get("from_skill"),
                "to_skill": seg.get("to_skill"),
            })

    return {
        "chain_id": chain_id,
        "method": method,
        "use_retrieval": use_retrieval,
        "success": success,
        "elapsed_s": round(elapsed, 1),
        "returncode": result.returncode if 'result' in dir() else None,
        "stderr_tail": stderr_tail if 'stderr_tail' in dir() else "",
        "stdout_tail": stdout_tail if 'stdout_tail' in dir() else "",
        "run_summary": run_summary,
        "execution_log": execution_log,
        "segment_results": segment_results,
        "transition_decisions": transition_decisions,
        "method_dir": str(method_dir),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Seam-level analysis
# ═══════════════════════════════════════════════════════════════════════════


def extract_seam_analysis(
    chain: Dict[str, Any],
    fixed_result: Dict[str, Any],
    retrieval_result: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Extract per-seam analysis comparing both methods."""
    actions = chain["actions"]
    seams = []

    for i in range(len(actions) - 1):
        source_action = actions[i]
        target_action = actions[i + 1]
        seam_idx = i + 1

        seam_entry = {
            "seam_index": seam_idx,
            "source_action": source_action,
            "target_action": target_action,
            "fixed_stand": _extract_method_seam(fixed_result, source_action, target_action, seam_idx),
            "retrieval": _extract_method_seam(retrieval_result, source_action, target_action, seam_idx),
        }
        seams.append(seam_entry)

    return seams


def _extract_method_seam(
    result: Dict[str, Any],
    source_action: str,
    target_action: str,
    seam_idx: int,
) -> Dict[str, Any]:
    """Extract transition details for one method at one seam."""
    info = {
        "method": result.get("method", "unknown"),
        "route_kind": "unknown",
        "selected_bridge_asset": None,
        "selected_bridge_frame_range": None,
        "retrieval_attempted": result.get("use_retrieval", False),
        "retrieval_top_k": None,
        "fixed_stand_fallback_used": False,
        "recovery_used": False,
        "replan_used": False,
        "execution_status": "unknown",
        "trajectory_quality_status": "unknown",
        "failure_reason": None,
    }

    # Find transition segments for this seam
    trans_prefix = f"transition_{seam_idx:03d}_{source_action}_to_{target_action}"
    for seg in result.get("segment_results", []):
        seg_id = seg.get("segment_id", "")
        if not seg_id.startswith(trans_prefix):
            continue

        tp = seg.get("transition_plan") or {}
        decision = tp.get("decision", "")

        info["execution_status"] = "success" if seg.get("success") else "failed"
        info["failure_reason"] = seg.get("failed_reason")

        if decision == "single_bridge_retrieval":
            info["route_kind"] = "retrieval"
            diag = tp.get("diagnostics", {})
            info["selected_bridge_asset"] = diag.get("selected_bridge")
            info["selected_bridge_frame_range"] = diag.get("selected_frame_range")
            info["retrieval_top_k"] = len(diag.get("retrieval_report", {}).get("candidates", []))
            info["fixed_stand_fallback_used"] = False
        elif decision in ("keep_bridge_not_stand_ready", "skip_bridge_near_stand_ready"):
            info["route_kind"] = "fixed_stand_bridge"
            info["selected_bridge_asset"] = "stable_stand_bridge"
            info["fixed_stand_fallback_used"] = True
        elif decision == "compiled_transition_route":
            info["route_kind"] = "compiled"
        elif decision == "keep_config_interpolation":
            info["route_kind"] = "interpolation"
        elif decision == "fallback_config":
            info["route_kind"] = "fallback_config"

        # Check for recovery
        recovery = seg.get("recovery", {})
        if recovery.get("events"):
            info["recovery_used"] = True

        # Quality status from metrics
        metrics = seg.get("metrics") or {}
        info["trajectory_quality_status"] = (
            "good" if metrics.get("success_margin", 0) > 0.3
            else "marginal" if metrics.get("success_margin", 0) > 0.1
            else "poor"
        )

        break  # Only process the first matching segment (bridge body)

    # Check for replan events
    for seg in result.get("segment_results", []):
        tp = seg.get("transition_plan") or {}
        if "replan" in str(tp.get("decision", "")).lower():
            info["replan_used"] = True

    return info


# ═══════════════════════════════════════════════════════════════════════════
# Video utilities
# ═══════════════════════════════════════════════════════════════════════════


def concat_videos_segments(
    segment_dirs: List[Path],
    output_path: Path,
    fps: float = 30.0,
) -> bool:
    """Concatenate per-segment execution.mp4 videos into one continuous video.

    Uses ffmpeg concat demuxer for lossless concatenation.
    """
    # Collect all existing video files in order
    video_files = []
    for seg_dir in segment_dirs:
        mp4 = seg_dir / "execution.mp4"
        if mp4.exists() and mp4.stat().st_size > 1000:
            video_files.append(mp4)

    if not video_files:
        print(f"    No segment videos found for {output_path}")
        return False

    if len(video_files) == 1:
        shutil.copy2(str(video_files[0]), str(output_path))
        return True

    # Write concat file list
    concat_list = output_path.parent / f"{output_path.stem}_concat.txt"
    with open(concat_list, "w", encoding="utf-8") as f:
        for vf in video_files:
            f.write(f"file '{vf.as_posix()}'\n")

    # Use ffmpeg concat
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                "-i", str(concat_list),
                "-c", "copy",
                str(output_path),
            ],
            capture_output=True,
            timeout=120,
            check=True,
        )
        concat_list.unlink(missing_ok=True)
        return output_path.exists() and output_path.stat().st_size > 1000
    except Exception as e:
        print(f"    ffmpeg concat failed: {e}")
        # Fallback: use OpenCV
        return _concat_videos_opencv(video_files, output_path, fps)


def _concat_videos_opencv(
    video_files: List[Path],
    output_path: Path,
    fps: float,
) -> bool:
    """Fallback video concatenation using OpenCV."""
    try:
        import cv2
    except ImportError:
        print("    OpenCV not available for video concat")
        return False

    frames = []
    target_size = None
    for vf in video_files:
        cap = cv2.VideoCapture(str(vf))
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if target_size is None:
                target_size = (frame.shape[1], frame.shape[0])
            elif (frame.shape[1], frame.shape[0]) != target_size:
                frame = cv2.resize(frame, target_size)
            frames.append(frame)
        cap.release()

    if not frames:
        return False

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
    for frame in frames:
        writer.write(frame)
    writer.release()
    return output_path.exists() and output_path.stat().st_size > 1000


def render_reference_playback(
    segment_dirs: List[Path],
    output_path: Path,
    gmt_root: str,
    robot: str = "g1",
    fps: float = 30.0,
    resolution: Tuple[int, int] = (640, 480),
) -> bool:
    """Render reference trajectory playback in MuJoCo without policy tracking.

    Loads all reference_frames.npz files from segment directories, concatenates them,
    and plays them back by setting the robot's qpos directly at each frame.
    """
    try:
        import mujoco
    except ImportError:
        print("    mujoco not available for reference playback")
        return False

    # Collect all reference frames in order
    all_root_pos = []
    all_root_rot = []
    all_dof_pos = []

    for seg_dir in segment_dirs:
        ref_npz = seg_dir / "reference_frames.npz"
        if not ref_npz.exists():
            continue  # Silently skip missing — not all segments may have reference frames
        try:
            data = np.load(ref_npz)
            all_root_pos.append(data["root_pos"])
            all_root_rot.append(data["root_rot"])
            all_dof_pos.append(data["dof_pos"])
        except Exception as e:
            print(f"    Failed to load reference frames from {ref_npz}: {e}")
            continue

    if not all_root_pos:
        print(f"    No reference frames collected for {output_path}")
        return False

    # Concatenate along time axis
    root_pos = np.concatenate(all_root_pos, axis=0)
    root_rot = np.concatenate(all_root_rot, axis=0)
    dof_pos = np.concatenate(all_dof_pos, axis=0)
    num_frames = len(root_pos)
    print(f"    Reference playback: {num_frames} frames from {len(all_root_pos)} segments")

    # Build full qpos: [root_pos(3), root_rot(4), dof_pos(N)]
    # root_rot is xyzw → convert to wxyz for MuJoCo
    qpos_all = np.zeros((num_frames, 7 + dof_pos.shape[1]), dtype=np.float64)
    qpos_all[:, :3] = root_pos
    # Convert root_rot from xyzw to wxyz
    qpos_all[:, 3] = root_rot[:, 3]  # w
    qpos_all[:, 4] = root_rot[:, 0]  # x
    qpos_all[:, 5] = root_rot[:, 1]  # y
    qpos_all[:, 6] = root_rot[:, 2]  # z
    qpos_all[:, 7:] = dof_pos

    # Load MuJoCo model
    gmt_root_path = (REPO_ROOT / gmt_root).resolve()
    model_xml = gmt_root_path / "assets" / "robots" / robot / f"{robot}.xml"
    if not model_xml.exists():
        print(f"    MuJoCo model not found: {model_xml}")
        return False

    model = mujoco.MjModel.from_xml_path(str(model_xml))
    data = mujoco.MjData(model)

    # Create offscreen renderer — same resolution as GMT execution videos
    renderer = mujoco.Renderer(model, height=resolution[1], width=resolution[0])

    # Set camera: use first camera from the dual-camera tuple (MuJoCo 3.x API)
    # renderer.scene.camera is a tuple of 2 MjvGLCamera objects
    cam = renderer.scene.camera[0]
    cam.pos[:] = [2.0, -2.0, 2.0]      # camera position in world frame
    cam.forward[:] = [-0.55, 0.55, -0.55]  # look direction
    cam.up[:] = [0.0, 0.0, 1.0]

    # Render frames
    import cv2
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, resolution)

    for i in range(num_frames):
        data.qpos[:] = qpos_all[i]
        mujoco.mj_forward(model, data)

        # Track camera to follow robot
        robot_pos = data.qpos[0:3].copy()
        cam0 = renderer.scene.camera[0]
        cam0.pos[:] = [robot_pos[0] + 2.0, robot_pos[1] - 2.0, robot_pos[2] + 2.0]
        look_target = np.array([robot_pos[0], robot_pos[1], robot_pos[2] + 0.8], dtype=np.float64)
        fwd = look_target - cam0.pos[:]
        norm = float(np.linalg.norm(fwd))
        if norm > 1e-6:
            cam0.forward[:] = fwd / norm
        cam0.up[:] = [0.0, 0.0, 1.0]

        renderer.update_scene(data, camera=-1)
        pixels = renderer.render()
        # MuJoCo renders RGB, OpenCV needs BGR
        frame_bgr = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        writer.write(frame_bgr)

    writer.release()
    renderer.close()

    return output_path.exists() and output_path.stat().st_size > 1000


def compose_4panel_video(
    tl_path: Path,  # fixed_stand execution
    tr_path: Path,  # fixed_stand reference
    bl_path: Path,  # retrieval execution
    br_path: Path,  # retrieval reference
    output_path: Path,
    chain: Dict[str, Any],
    fixed_result: Dict[str, Any],
    retrieval_result: Dict[str, Any],
    fps: float = 30.0,
    resolution: Tuple[int, int] = (640, 480),
) -> bool:
    """Compose 4 videos into a synchronized 4-panel comparison MP4.

    Each panel is resized to half resolution. Labels are overlaid.
    Panel layout:
      TL: fixed_stand execution    TR: fixed_stand reference
      BL: retrieval execution      BR: retrieval reference
    """
    try:
        import cv2
    except ImportError:
        print("    OpenCV not available for 4-panel composition")
        return False

    # Open all 4 videos
    caps = []
    for path in [tl_path, tr_path, bl_path, br_path]:
        if not path.exists():
            print(f"    Missing video: {path}")
            return False
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            print(f"    Cannot open video: {path}")
            return False
        caps.append(cap)

    # Determine output dimensions
    panel_w = resolution[0] // 2
    panel_h = resolution[1] // 2
    output_w = resolution[0]
    output_h = resolution[1]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (output_w, output_h))

    # Find the longest video to determine total frames
    total_frames = 0
    for cap in caps:
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total_frames = max(total_frames, nf)

    actions = chain["actions"]
    action_labels = " → ".join(actions)
    chain_id = chain["chain_id"]

    # Build segment timeline annotations per method
    def _build_timeline(result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Build per-frame annotation timeline from segment results."""
        timeline = []
        cumulative_frames = 0
        for seg in result.get("segment_results", []):
            nf = seg.get("num_frames", 0)
            if nf <= 0:
                continue
            seg_type = seg.get("segment_type", "?")
            skill = seg.get("skill_name") or ""
            tp = seg.get("transition_plan") or {}
            decision = tp.get("decision", "")
            bridge = ""
            if decision == "single_bridge_retrieval":
                bridge = tp.get("diagnostics", {}).get("selected_bridge", "")
                decision = "retrieval"
            elif "bridge" in decision:
                bridge = "stable_stand_bridge"
                decision = "fixed_bridge"

            rec = seg.get("recovery", {})
            has_recovery = bool(rec.get("events")) if rec else False

            timeline.append({
                "start_frame": cumulative_frames,
                "end_frame": cumulative_frames + nf,
                "seg_type": seg_type,
                "skill": skill,
                "decision": decision,
                "bridge": bridge,
                "has_recovery": has_recovery,
                "success": seg.get("success", True),
            })
            cumulative_frames += nf
        return timeline

    fixed_timeline = _build_timeline(fixed_result)
    ret_timeline = _build_timeline(retrieval_result)

    def _get_seg_info(timeline: List[Dict], frame_idx: int) -> Dict[str, Any]:
        for seg in timeline:
            if seg["start_frame"] <= frame_idx < seg["end_frame"]:
                return seg
        if timeline and frame_idx >= timeline[-1]["end_frame"]:
            return {"seg_type": "end", "skill": "DONE", "decision": "", "bridge": "", "has_recovery": False, "success": True}
        return {"seg_type": "?", "skill": "", "decision": "", "bridge": "", "has_recovery": False, "success": True}

    # Panel labels
    method_names = ["Fixed Stand", "Fixed Stand", "Retrieval", "Retrieval"]
    panel_types = ["EXEC", "REF", "EXEC", "REF"]
    panel_timelines = [fixed_timeline, fixed_timeline, ret_timeline, ret_timeline]
    results = [fixed_result, fixed_result, retrieval_result, retrieval_result]

    for frame_idx in range(total_frames):
        # Create blank canvas
        canvas = np.zeros((output_h, output_w, 3), dtype=np.uint8)

        for panel_idx, cap in enumerate(caps):
            ret, frame = cap.read()
            panel_row = panel_idx // 2
            panel_col = panel_idx % 2
            x0 = panel_col * panel_w
            y0 = panel_row * panel_h
            x1 = x0 + panel_w
            y1 = y0 + panel_h

            method_name = method_names[panel_idx]
            seg_info = _get_seg_info(panel_timelines[panel_idx], frame_idx)
            time_sec = frame_idx / fps

            if ret and frame is not None and frame.size > 0:
                # Resize frame to panel size
                resized = cv2.resize(frame, (panel_w, panel_h))
                canvas[y0:y1, x0:x1] = resized

                # ── Top bar: method + type ──
                header = f"{method_name} [{panel_types[panel_idx]}]"
                cv2.putText(canvas, header, (x0 + 6, y0 + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 2)
                cv2.putText(canvas, header, (x0 + 6, y0 + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

                # ── Time ──
                cv2.putText(canvas, f"t={time_sec:.1f}s",
                            (x0 + panel_w - 90, y0 + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 2)
                cv2.putText(canvas, f"t={time_sec:.1f}s",
                            (x0 + panel_w - 90, y0 + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)

                # ── Current segment info (row 2) ──
                seg_label = f"{seg_info['seg_type']}: {seg_info['skill'][:30]}" if seg_info["skill"] else f"{seg_info['seg_type']}"
                cv2.putText(canvas, seg_label, (x0 + 6, y0 + 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 255), 2)
                cv2.putText(canvas, seg_label, (x0 + 6, y0 + 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)

                # ── Bridge/transition info (row 3) ──
                if seg_info["decision"]:
                    bridge_text = f"bridge: {seg_info['decision'][:25]}"
                    if seg_info["bridge"]:
                        bridge_text += f" [{seg_info['bridge'][:20]}]"
                    cv2.putText(canvas, bridge_text, (x0 + 6, y0 + 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (180, 255, 180), 1)

                # ── Recovery/replan indicator ──
                if seg_info["has_recovery"]:
                    cv2.putText(canvas, "!RECOVERY", (x0 + panel_w - 110, y0 + 34),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 2)
                    cv2.putText(canvas, "!RECOVERY", (x0 + panel_w - 110, y0 + 34),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 50, 150), 1)

                # ── Chain info at bottom of top-left panel ──
                if panel_idx == 0:
                    cv2.putText(canvas, f"{chain_id}", (x0 + 6, y1 - 24),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
                    cv2.putText(canvas, action_labels[:70], (x0 + 6, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (180, 180, 180), 1)

            else:
                # Video ended — show failure/dark panel
                canvas[y0:y1, x0:x1] = (25, 25, 25)
                result = results[panel_idx]
                is_failed = not result.get("success", False)
                status_text = "FAILED" if is_failed else "ENDED"
                color = (0, 0, 255) if is_failed else (120, 120, 120)

                # Method label
                cv2.putText(canvas, f"{method_name}", (x0 + 8, y0 + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

                # Status
                cv2.putText(canvas, status_text,
                            (x0 + panel_w // 2 - 50, y0 + panel_h // 2 - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                if is_failed:
                    # Failure details
                    last_seg = panel_timelines[panel_idx][-1] if panel_timelines[panel_idx] else {}
                    fail_time = last_seg.get("start_frame", 0) / fps if last_seg else 0
                    fail_skill = last_seg.get("skill", "?")

                    cv2.putText(canvas, f"Failed at seam: {fail_skill}",
                                (x0 + 8, y0 + panel_h // 2 + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
                    cv2.putText(canvas, f"Time: t~{fail_time:.1f}s",
                                (x0 + 8, y0 + panel_h // 2 + 42),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
                    err = result.get("stderr_tail", "")
                    if err:
                        for li, line in enumerate(err.split("\n")[:3]):
                            cv2.putText(canvas, line[:55],
                                        (x0 + 8, y0 + panel_h // 2 + 64 + li * 18),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 255), 1)

        writer.write(canvas)

    for cap in caps:
        cap.release()
    writer.release()

    return output_path.exists() and output_path.stat().st_size > 1000


def _scan_disk_segments(method_dir: Path) -> Tuple[List[Path], List[Dict[str, Any]]]:
    """Scan a method output directory for segment dirs and their result.json files."""
    seg_dirs = []
    seg_results = []
    if not method_dir.exists():
        return seg_dirs, seg_results

    # Find the task directory (e.g. chain_001/)
    task_dir = None
    for child in sorted(method_dir.iterdir()):
        if child.is_dir() and not child.name.startswith("_") and not child.name.endswith(".mp4"):
            task_dir = child
            break

    if not task_dir:
        return seg_dirs, seg_results

    for seg_dir in sorted(task_dir.iterdir()):
        if not seg_dir.is_dir():
            continue
        rj = seg_dir / "result.json"
        has_video = (seg_dir / "execution.mp4").exists()
        if has_video:
            seg_dirs.append(seg_dir)
        if rj.exists():
            try:
                d = json.loads(rj.read_text(encoding="utf-8"))
                d["_segment_dir"] = str(seg_dir)
                d["_has_video"] = has_video
                d["_has_reference_frames"] = (seg_dir / "reference_frames.npz").exists()
                d["_video_size"] = (seg_dir / "execution.mp4").stat().st_size if has_video else 0
                seg_results.append(d)
            except Exception:
                pass

    return seg_dirs, seg_results


def _determine_success_from_disk(seg_results: List[Dict[str, Any]], expected_skills: int = 5) -> bool:
    """Determine overall success from on-disk segment results.

    A chain is considered successful only if ALL expected skill segments
    completed successfully (not just the ones that ran before early failure).
    """
    if not seg_results:
        return False
    skill_segments = [s for s in seg_results if s.get("segment_type") == "skill"]
    if len(skill_segments) < expected_skills:
        return False
    return all(s.get("success", False) for s in skill_segments)


def _get_transition_decisions_from_segments(seg_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract transition decisions from segment results."""
    decisions = []
    for seg in seg_results:
        tp = seg.get("transition_plan") or {}
        if tp:
            decisions.append({
                "segment_id": seg.get("segment_id"),
                "segment_type": seg.get("segment_type"),
                "decision": tp.get("decision"),
                "reason": tp.get("reason"),
                "diagnostics": tp.get("diagnostics"),
                "from_skill": seg.get("from_skill"),
                "to_skill": seg.get("to_skill"),
            })
    return decisions


def _read_failure_from_disk(method_dir: Path) -> Dict[str, Any]:
    """Read failure details from on-disk segment results."""
    info = {"skills_executed": 0, "failed_at_seam": "unknown",
            "failed_at_skill": "unknown", "failure_reason": "unknown"}

    task_dir = None
    for child in sorted(method_dir.iterdir()) if method_dir.exists() else []:
        if child.is_dir() and not child.name.startswith("_"):
            task_dir = child
            break
    if not task_dir:
        return info

    skill_count = 0
    last_skill = None
    for seg_dir in sorted(task_dir.iterdir()):
        if not seg_dir.is_dir():
            continue
        rj = seg_dir / "result.json"
        if not rj.exists():
            continue
        try:
            d = json.loads(rj.read_text(encoding="utf-8"))
        except Exception:
            continue
        if d.get("segment_type") == "skill":
            skill_count += 1
            last_skill = d.get("skill_name", "")
            if not d.get("success"):
                info["failed_at_seam"] = f"skill_{skill_count}"
                info["failed_at_skill"] = last_skill
                info["failure_reason"] = d.get("failed_reason", "seg_failed")
                info["skills_executed"] = skill_count - 1
                return info
        # Also check transitions/stabilization for failures
        if not d.get("success") and d.get("segment_type") != "skill":
            failed_reason = d.get("failed_reason", "")
            if failed_reason and failed_reason != "pruned_non_executable":
                info["failed_at_seam"] = f"after_skill_{skill_count}_{d.get('segment_type','?')}"
                info["failed_at_skill"] = last_skill or "stabilization"
                info["failure_reason"] = failed_reason
                info["skills_executed"] = skill_count
                return info

    info["skills_executed"] = skill_count
    if skill_count < 5:
        info["failed_at_seam"] = f"after_skill_{skill_count}"
        info["failed_at_skill"] = last_skill or "unknown"
        info["failure_reason"] = "chain truncated — transition or skill failed"
    return info


def _scan_video_manifests_from_disk() -> List[Dict[str, Any]]:
    """Scan disk for actual comparison_4panel.mp4 files."""
    manifests = []
    for chain_dir in sorted(OUTPUT_ROOT.iterdir()):
        if not chain_dir.is_dir() or chain_dir.name.startswith("_"):
            continue
        cmp_path = chain_dir / "comparison_4panel.mp4"
        vm_path = chain_dir / "video_manifest.json"
        if vm_path.exists():
            try:
                manifests.append(json.loads(vm_path.read_text(encoding="utf-8")))
                continue
            except Exception:
                pass
        manifests.append({
            "chain_id": chain_dir.name,
            "comparison_mp4_path": str(cmp_path),
            "comparison_mp4_exists": cmp_path.exists() and cmp_path.stat().st_size > 1000,
            "comparison_mp4_size_bytes": cmp_path.stat().st_size if cmp_path.exists() else 0,
            "recording_status": "VIDEO_PASS" if (cmp_path.exists() and cmp_path.stat().st_size > 1000) else "VIDEO_FAILED",
        })
    return manifests


# ═══════════════════════════════════════════════════════════════════════════
# Report generation
# ═══════════════════════════════════════════════════════════════════════════


def generate_reports(
    chains: List[Dict[str, Any]],
    all_results: List[Dict[str, Any]],
    all_seam_analyses: List[List[Dict[str, Any]]],
    video_manifests: List[Dict[str, Any]],
    seed: int,
) -> Tuple[Path, Path]:
    """Generate report.json and report.md."""
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    # Compute statistics
    fixed_success = sum(1 for r in all_results if r["method"] == "fixed_stand" and r["success"])
    retrieval_success = sum(1 for r in all_results if r["method"] == "retrieval" and r["success"])
    total = len(chains)

    # Per-chain comparison
    chain_comparisons = []
    for chain in chains:
        cid = chain["chain_id"]
        fixed_r = next((r for r in all_results if r["chain_id"] == cid and r["method"] == "fixed_stand"), None)
        ret_r = next((r for r in all_results if r["chain_id"] == cid and r["method"] == "retrieval"), None)
        seams = next((s for s in all_seam_analyses if s and s[0].get("chain_id") == cid), [])

        fixed_fixed_bridge = sum(
            1 for s in seams for v in [s.get("fixed_stand", {})]
            if v.get("fixed_stand_fallback_used")
        )
        ret_retrieval = sum(
            1 for s in seams for v in [s.get("retrieval", {})]
            if v.get("route_kind") == "retrieval"
        )
        ret_fallback = sum(
            1 for s in seams for v in [s.get("retrieval", {})]
            if v.get("fixed_stand_fallback_used")
        )

        chain_comparisons.append({
            "chain_id": cid,
            "actions": chain["actions"],
            "seed": chain.get("seed", 0),
            "fixed_stand_success": fixed_r["success"] if fixed_r else False,
            "retrieval_success": ret_r["success"] if ret_r else False,
            "fixed_stand_elapsed_s": fixed_r["elapsed_s"] if fixed_r else 0,
            "retrieval_elapsed_s": ret_r["elapsed_s"] if ret_r else 0,
            "seams": [
                {
                    "source": s["source_action"],
                    "target": s["target_action"],
                    "fixed_route": s["fixed_stand"]["route_kind"],
                    "fixed_bridge": s["fixed_stand"]["selected_bridge_asset"],
                    "retrieval_route": s["retrieval"]["route_kind"],
                    "retrieval_bridge": s["retrieval"]["selected_bridge_asset"],
                    "retrieval_frame_range": s["retrieval"]["selected_bridge_frame_range"],
                    "fixed_fallback": s["fixed_stand"]["fixed_stand_fallback_used"],
                    "retrieval_fallback": s["retrieval"]["fixed_stand_fallback_used"],
                    "recovery_used": s["fixed_stand"]["recovery_used"] or s["retrieval"]["recovery_used"],
                }
                for s in seams
            ],
            "fixed_fallback_count": fixed_fixed_bridge,
            "retrieval_count": ret_retrieval,
            "retrieval_fallback_count": ret_fallback,
        })

    # Video manifest summary
    videos_ok = sum(1 for v in video_manifests if v.get("comparison_mp4_exists"))
    videos_total = len(video_manifests)

    # Conclusion
    if fixed_success == retrieval_success:
        conclusion = "相同 (same)"
    elif retrieval_success > fixed_success:
        conclusion = "更好 (retrieval better)"
    elif fixed_success > retrieval_success:
        conclusion = "更差 (retrieval worse)"

    if fixed_success == 0 and retrieval_success == 0:
        conclusion = "证据不足 (insufficient evidence — both methods failed all chains)"

    # Build report JSON
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "num_chains": total,
        "chain_length": 5,
        "summary": {
            "fixed_stand_success": fixed_success,
            "fixed_stand_success_rate": round(fixed_success / max(total, 1), 3),
            "retrieval_success": retrieval_success,
            "retrieval_success_rate": round(retrieval_success / max(total, 1), 3),
            "videos_produced": videos_ok,
            "videos_total": videos_total,
            "conclusion": conclusion,
        },
        "chains": chain_comparisons,
        "video_manifests": video_manifests,
    }

    report_json_path = OUTPUT_ROOT / "report.json"
    report_json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReport JSON: {report_json_path}")

    # Build report MD
    md_lines = [
        "# Transition Comparison: Fixed Stand Bridge vs Retrieval Bridge",
        "",
        f"**Generated:** {datetime.now(timezone.utc).isoformat()}",
        f"**Random Seed:** {seed}",
        f"**Chains:** {total} chains × {5} actions each",
        "",
        "## 1. Random Action Chains",
        "",
        "| # | Chain ID | Action Chain | Seed | Fixed OK | Retrieval OK |",
        "|---|----------|-------------|------|----------|-------------|",
    ]

    for cc in chain_comparisons:
        actions_str = " → ".join(cc["actions"])
        f_ok = "✅" if cc["fixed_stand_success"] else "❌"
        r_ok = "✅" if cc["retrieval_success"] else "❌"
        md_lines.append(
            f"| {cc['chain_id'][-3:]} | {cc['chain_id']} | {actions_str} | "
            f"{cc['seed']} | {f_ok} | {r_ok} |"
        )

    md_lines.extend([
        "",
        "## 2. Success Rates",
        "",
        f"| Method | Success | Rate |",
        f"|--------|---------|------|",
        f"| Fixed Stand Bridge | {fixed_success}/{total} | {fixed_success / max(total, 1):.1%} |",
        f"| Retrieval Bridge | {retrieval_success}/{total} | {retrieval_success / max(total, 1):.1%} |",
        "",
        "## 3. Per-Chain Comparison",
        "",
    ])

    for cc in chain_comparisons:
        md_lines.extend([
            f"### {cc['chain_id']}: {' → '.join(cc['actions'])}",
            "",
            f"- **Fixed Stand:** {'PASS' if cc['fixed_stand_success'] else 'FAIL'} ({cc['fixed_stand_elapsed_s']}s)",
            f"- **Retrieval:** {'PASS' if cc['retrieval_success'] else 'FAIL'} ({cc['retrieval_elapsed_s']}s)",
            f"- **Retrieval bridges used:** {cc['retrieval_count']}/{len(cc['seams'])}",
            f"- **Retrieval fallbacks:** {cc['retrieval_fallback_count']}/{len(cc['seams'])}",
            "",
            "| Seam | Source → Target | Fixed Route | Fixed Bridge | Retrieval Route | Retrieval Bridge | Recovery |",
            "|------|----------------|-------------|--------------|-----------------|------------------|----------|",
        ])
        for s in cc["seams"]:
            rec = "⚠️" if s["recovery_used"] else ""
            md_lines.append(
                f"| | {s['source']} → {s['target']} | {s['fixed_route']} | "
                f"{s['fixed_bridge']} | {s['retrieval_route']} | "
                f"{s['retrieval_bridge']} | {rec} |"
            )
        md_lines.append("")

    md_lines.extend([
        "## 4. Seam-Level Bridge Sources",
        "",
        "See per-chain tables above for bridge sources, frame ranges, fallback and recovery details.",
        "",
        "## 5. 4-Panel Comparison Videos",
        "",
        "| Chain | MP4 Path | Size | Status |",
        "|-------|----------|------|--------|",
    ])

    for vm in video_manifests:
        size_mb = round(vm.get("comparison_mp4_size_bytes", 0) / 1e6, 2)
        status = "✅" if vm.get("comparison_mp4_exists") else "❌"
        show_path = vm.get("comparison_mp4_path", "N/A")
        if show_path != "N/A":
            try:
                show_path = str(Path(show_path).relative_to(REPO_ROOT))
            except ValueError:
                pass
        md_lines.append(f"| {vm.get('chain_id', '?')} | {show_path} | {size_mb} MB | {status} |")

    # Fallback: scan disk for videos not in manifest
    shown_chains = {vm.get("chain_id") for vm in video_manifests}
    for cc in chain_comparisons:
        cid = cc["chain_id"]
        if cid in shown_chains:
            continue
        cmp_path = OUTPUT_ROOT / cid / "comparison_4panel.mp4"
        if cmp_path.exists():
            size_mb = round(cmp_path.stat().st_size / 1e6, 2)
            show_path = str(cmp_path.relative_to(REPO_ROOT))
            md_lines.append(f"| {cid} | {show_path} | {size_mb} MB | ✅ |")

    md_lines.extend([
        "",
        "## 6. Failure Analysis",
        "",
    ])

    for cc in chain_comparisons:
        for method_label, success_key in [("Fixed Stand", "fixed_stand_success"), ("Retrieval", "retrieval_success")]:
            if cc[success_key]:
                continue
            method_dirname = "fixed_stand" if method_label == "Fixed Stand" else "retrieval"
            fail_info = _read_failure_from_disk(OUTPUT_ROOT / cc["chain_id"] / method_dirname)
            md_lines.extend([
                f"### {cc['chain_id']} — {method_label}",
                f"- Skills executed before failure: {fail_info.get('skills_executed', 0)}/5",
                f"- Failed at seam: {fail_info.get('failed_at_seam', 'unknown')}",
                f"- Last skill: {fail_info.get('failed_at_skill', 'unknown')}",
                f"- Reason: {fail_info.get('failure_reason', 'unknown')}",
                "",
            ])

    md_lines.extend([
        "## 7. Conclusion",
        "",
        f"**Retrieval bridge compared to fixed stand bridge: {conclusion}**",
        "",
        f"- Fixed stand bridge success rate: {fixed_success / max(total, 1):.1%} ({fixed_success}/{total})",
        f"- Retrieval bridge success rate: {retrieval_success / max(total, 1):.1%} ({retrieval_success}/{total})",
        "",
    ])

    if retrieval_success > fixed_success:
        md_lines.append("The retrieval bridge method shows improved success compared to fixed stand bridge.")
    elif fixed_success > retrieval_success:
        md_lines.append("The fixed stand bridge method shows better reliability. Retrieval may need candidate pool refinement.")
    elif fixed_success == retrieval_success and fixed_success > 0:
        md_lines.append("Both methods performed equally. Retrieval bridge provides diversity without degrading reliability.")

    md_lines.extend([
        "",
        f"*Report generated from {total} paired chain runs with seed {seed}.*",
    ])

    report_md_path = OUTPUT_ROOT / "report.md"
    report_md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Report MD: {report_md_path}")

    return report_json_path, report_md_path


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for chain generation")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of chains to run (0=all 20)")
    parser.add_argument("--gmt-root", default="", help="Override GMT root path")
    parser.add_argument("--skip-execution", action="store_true", help="Skip execution, only do post-processing")
    parser.add_argument("--skip-videos", action="store_true", help="Skip video rendering")
    args = parser.parse_args()

    # Clean old output
    if not args.skip_execution and not args.skip_videos:
        if OUTPUT_ROOT.exists():
            print(f"Cleaning old output: {OUTPUT_ROOT}")
            shutil.rmtree(OUTPUT_ROOT)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    TEMP_CONFIGS.mkdir(parents=True, exist_ok=True)

    # Load harness base config
    harness_path = REPO_ROOT / "configs" / "harness.yaml"
    with open(harness_path, "r", encoding="utf-8") as f:
        base_harness_config = yaml.safe_load(f) or {}

    if args.gmt_root:
        base_harness_config.setdefault("gmt", {})["root"] = args.gmt_root

    # Stage 1: Generate chains
    print("=" * 70)
    print("Stage 1: Generating random action chains")
    print("=" * 70)

    chains = generate_diverse_chains(num_chains=20, seed=args.seed)
    if args.limit > 0:
        chains = chains[:args.limit]

    for chain in chains:
        print(f"  {chain['chain_id']}: {' → '.join(chain['actions'])} (seed={chain['seed']})")

    print(f"\nGenerated {len(chains)} diverse chains.")

    # Write chains manifest
    (OUTPUT_ROOT / "chains_manifest.json").write_text(
        json.dumps(chains, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Stage 2: Execute chains
    all_results = []
    all_seam_analyses = []
    video_manifests = []

    if not args.skip_execution:
        print("\n" + "=" * 70)
        print("Stage 2: Executing chains (both methods)")
        print("=" * 70)

        for chain_idx, chain in enumerate(chains):
            chain_id = chain["chain_id"]
            actions = chain["actions"]
            print(f"\n{'─' * 60}")
            print(f"[{chain_idx + 1}/{len(chains)}] {chain_id}: {' → '.join(actions)}")
            print(f"{'─' * 60}")

            # Build configs for this chain
            transitions_config = build_transitions_yaml(actions)
            sequence_config = build_sequence_yaml(chain_id, actions)

            # ── Run fixed_stand ──
            print(f"  Running fixed_stand...")
            fixed_config = build_harness_config(
                chain_id, use_retrieval=False, base_config=base_harness_config,
            )
            fixed_result = run_chain_execution(
                chain, use_retrieval=False,
                harness_config=fixed_config,
                transitions_config=transitions_config,
                sequence_config=sequence_config,
            )
            all_results.append(fixed_result)
            print(f"  Fixed stand: {'PASS' if fixed_result['success'] else 'FAIL'} "
                  f"({fixed_result['elapsed_s']}s)")

            # ── Run retrieval ──
            print(f"  Running retrieval...")
            retrieval_config = build_harness_config(
                chain_id, use_retrieval=True, base_config=base_harness_config,
            )
            retrieval_result = run_chain_execution(
                chain, use_retrieval=True,
                harness_config=retrieval_config,
                transitions_config=transitions_config,
                sequence_config=sequence_config,
            )
            all_results.append(retrieval_result)
            print(f"  Retrieval: {'PASS' if retrieval_result['success'] else 'FAIL'} "
                  f"({retrieval_result['elapsed_s']}s)")

            # ── Seam analysis ──
            seams = extract_seam_analysis(chain, fixed_result, retrieval_result)
            all_seam_analyses.append(seams)

    # Stage 3: Video processing + results collection from disk
    print("\n" + "=" * 70)
    print("Stage 3: Collecting results + Video processing")
    print("=" * 70)

    gmt_root = args.gmt_root or base_harness_config.get("gmt", {}).get("root", "../Paper-Reproduction/GMT/humanoid-general-motion-tracking")

    for chain_idx, chain in enumerate(chains):
        chain_id = chain["chain_id"]
        chain_dir = OUTPUT_ROOT / chain_id
        comparison_path = chain_dir / "comparison_4panel.mp4"

        print(f"\n[{chain_idx + 1}/{len(chains)}] {chain_id}")

        # ── Collect results from disk ──
        chain_methods = {}
        for method in ["fixed_stand", "retrieval"]:
            mdir = chain_dir / method
            # Collect results from disk always (needed for reports)
            seg_dirs, seg_results = _scan_disk_segments(mdir)
            success = _determine_success_from_disk(seg_results, expected_skills=len(chain["actions"]))
            chain_methods[method] = {
                "chain_id": chain_id,
                "method": method,
                "use_retrieval": method == "retrieval",
                "success": success,
                "elapsed_s": 0,
                "run_summary": {"status": "PASS" if success else "FAILED"},
                "segment_results": seg_results,
                "method_dir": str(mdir),
            }
            all_results.append(chain_methods[method])

            if not args.skip_videos:
                # ── Concat execution videos ──
                exec_path = chain_dir / method / "execution_concatenated.mp4"
                exec_ok = concat_videos_segments(seg_dirs, exec_path)
                chain_methods[method]["exec_concatenated_ok"] = exec_ok
                chain_methods[method]["exec_concatenated_path"] = exec_path

                # ── Render reference playback ──
                ref_path = chain_dir / method / "reference_playback.mp4"
                ref_ok = render_reference_playback(seg_dirs, ref_path, gmt_root)
                chain_methods[method]["ref_playback_ok"] = ref_ok
                chain_methods[method]["ref_playback_path"] = ref_path
                print(f"  {method}: exec={exec_ok}, ref={ref_ok}")

        # ── Seam analysis from disk data ──
        seams = extract_seam_analysis(chain, chain_methods["fixed_stand"], chain_methods["retrieval"])
        all_seam_analyses.append(seams)

        # ── Compose 4-panel video ──
        if not args.skip_videos:
            fm = chain_methods["fixed_stand"]
            rm = chain_methods["retrieval"]
            fixed_exec_path = fm.get("exec_concatenated_path")
            fixed_ref_path = fm.get("ref_playback_path")
            ret_exec_path = rm.get("exec_concatenated_path")
            ret_ref_path = rm.get("ref_playback_path")
            fixed_exec_ok = fm.get("exec_concatenated_ok", False)
            fixed_ref_ok = fm.get("ref_playback_ok", False)
            ret_exec_ok = rm.get("exec_concatenated_ok", False)
            ret_ref_ok = rm.get("ref_playback_ok", False)

            print(f"  Composing 4-panel comparison video...")
            panel_ok = False
            if fixed_exec_ok and ret_exec_ok and fixed_ref_ok and ret_ref_ok:
                panel_ok = compose_4panel_video(
                    tl_path=fixed_exec_path, tr_path=fixed_ref_path,
                    bl_path=ret_exec_path, br_path=ret_ref_path,
                    output_path=comparison_path, chain=chain,
                    fixed_result=fm, retrieval_result=rm,
                )
            else:
                print(f"    Missing: exec_f={fixed_exec_ok}, ref_f={fixed_ref_ok}, "
                      f"exec_r={ret_exec_ok}, ref_r={ret_ref_ok}")

            manifest = {
                "chain_id": chain_id,
                "action_chain": chain["actions"],
                "fps": 30.0, "resolution": [640, 480],
                "fixed_execution_video_source": str(fixed_exec_path) if fixed_exec_ok else None,
                "fixed_reference_video_source": str(fixed_ref_path) if fixed_ref_ok else None,
                "retrieval_execution_video_source": str(ret_exec_path) if ret_exec_ok else None,
                "retrieval_reference_video_source": str(ret_ref_path) if ret_ref_ok else None,
                "comparison_mp4_path": str(comparison_path),
                "comparison_mp4_exists": comparison_path.exists() and comparison_path.stat().st_size > 1000,
                "comparison_mp4_size_bytes": comparison_path.stat().st_size if comparison_path.exists() else 0,
                "recording_backend": "mujoco_offscreen",
                "recording_status": "VIDEO_PASS" if panel_ok else "VIDEO_FAILED",
                "recording_error": None if panel_ok else "Missing source videos or composition failed",
            }
            video_manifests.append(manifest)
            (chain_dir / "video_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"  4-panel video: {'OK' if panel_ok else 'FAILED'}")

    # Fill in video manifests from disk if they weren't populated during execution
    if not video_manifests:
        video_manifests = _scan_video_manifests_from_disk()

    # Stage 4: Generate reports
    print("\n" + "=" * 70)
    print("Stage 4: Generating reports")
    print("=" * 70)

    generate_reports(chains, all_results, all_seam_analyses, video_manifests, args.seed)

    # Final summary
    fixed_success = sum(1 for r in all_results if r["method"] == "fixed_stand" and r.get("success"))
    retrieval_success = sum(1 for r in all_results if r["method"] == "retrieval" and r.get("success"))
    print(f"\n{'=' * 70}")
    print(f"COMPLETE: {len(chains)} chains tested")
    print(f"  Fixed stand:  {fixed_success}/{len(chains)} passed")
    print(f"  Retrieval:    {retrieval_success}/{len(chains)} passed")
    print(f"  Videos:       {sum(1 for v in video_manifests if v.get('comparison_mp4_exists'))}/{len(chains)} generated")
    print(f"{'=' * 70}")


def _get_segment_dirs(result: Dict[str, Any]) -> List[Path]:
    """Get sorted segment directories from a run result."""
    seg_dirs = []
    for seg in result.get("segment_results", []):
        seg_dir = seg.get("_segment_dir")
        if seg_dir:
            p = Path(seg_dir)
            if p.exists():
                seg_dirs.append(p)
    # Also scan the output directory directly
    method_dir = Path(result.get("method_dir", ""))
    if method_dir.exists():
        task_dir = None
        for child in method_dir.iterdir():
            if child.is_dir() and child.name != "_temp_configs":
                task_dir = child
                break
        if task_dir:
            # Add any directories not already covered
            for seg_dir in sorted(task_dir.iterdir()):
                if seg_dir.is_dir() and seg_dir not in seg_dirs:
                    if (seg_dir / "result.json").exists():
                        seg_dirs.append(seg_dir)
    return seg_dirs


if __name__ == "__main__":
    main()
