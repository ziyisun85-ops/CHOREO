#!/usr/bin/env python
"""Recompute the CHOREO paper's simulation tables from the shipped per-episode records.

Reads the gzip JSONL records in experiments/paper_results/data/ (after checking
their sha256 against experiments/paper_results/provenance.json), recomputes each
table/figure value that the records support and prints it next to the value
printed in the paper (arXiv 2609.22274v2; citations refer to its tables,
figures and sections).  A recomputed value matches when it rounds to the
paper's value at the paper's printed precision.  Lines marked NOTE flag a paper
sentence whose wording differs from the definition that reproduces its number;
they are listed at the end and do not count as mismatches.

    python scripts/tools/recompute_paper_tables.py            # print everything
    python scripts/tools/recompute_paper_tables.py --check    # exit 1 on any mismatch

Aggregation follows the archived analysis code: scripts/tools/report_outline_study.py
(Tabs. 3, 4, S7-S13), transition_nogmt_study_20261105_v3/transition_timing.py
(Tab. 3 time/share, here from per-segment step counts instead of telemetry),
scripts/tools/run_tracker_selection_baselines.py (Tab. 2 selection baselines),
scripts/tools/analyze_mainline400_ablation.py (Figs. 4, 5) and
scripts/tools/analyze_tracker_selection_20261115.py (Apps. F, J).  The
bootstrap intervals use numpy's default_rng with the archived seeds.

The fixed-tracker rows of Tab. 2 come from per-trial outcomes of the earlier
run outline_prepared_20261102_v4.  The CHOREO rows and every other exported
run use the frozen v3 group-0 tracker assignment, which includes post-hoc SONIC
exclusions decided after test-seed falls.  Sections marked "disclosure" print
values that have no paper counterpart: the fixed trackers on CHOREO's inputs
and CHOREO without the post-hoc exclusions.  See
experiments/paper_results/README.md.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import io
import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "paper_results"
SEEDS = (11, 23, 37, 53, 71)
LENGTHS = (2, 3, 5, 8)
TRIALS, PER_LENGTH = 2000, 500
BOOTSTRAP_SEED, BOOTSTRAP, RANDOMIZATIONS = 20261022, 2000, 10000
METHODS = ("direct", "fixed_hermite", "fixed_stand_bridge", "motion_matching", "choreo")
NAMES = {"direct": "Direct Concatenation", "fixed_hermite": "Fixed Hermite",
         "fixed_stand_bridge": "Fixed Stand Bridge", "motion_matching": "Motion Matching",
         "choreo": "CHOREO"}
TRACKER_NAMES = {"sonic_g1": "SONIC", "mimiclite_g1": "MimicLite", "twist2_g1": "TWIST2",
                 "opentrack_g1": "OpenTrack", "hact_g1": "FRoM-W1", "holomotion_g1": "HoloMotion",
                 "protomotions_gtp_g1": "ProtoMotions GTP", "humanoid_gpt_g1": "Humanoid-GPT",
                 "from_w1_g1": "FRoM-W1"}
V4_TRACKER = {"hact_g1": "from_w1_g1"}  # v3 runs name the FRoM-W1 checkpoint hact_g1, the v4 run from_w1_g1
ABLATION = (("B1a", "w/o measured state"), ("B1b", "w/o bridge search"),
            ("B1c", "w/o adaptive decision"), ("B1d", "w/o standing fallback"),
            ("A_wo_compat", "w/o entry matching"), ("A_wo_continuity", "w/o continuity score"))
ROBUST_METHODS = (("choreo", "CHOREO"), ("B1a", "CHOREO w/o measured state"),
                  ("fixed_stand_bridge", "Fixed Stand Bridge"), ("fixed_hermite", "Fixed Hermite"))
INTENSITIES = (("0p0", 0.0), ("0p3", 0.3), ("0p6", 0.6), ("0p9", 0.9))

# --------------------------------------------------------------------------- paper values
# Transcribed from the paper text (arXiv 2609.22274v2).  Per-length tuples are L=2,3,5,8,All.
PAPER = {
    "tab2": {  # Table 2
        "choreo": {"ssr": (100.00, 97.80, 96.40, 89.00, 95.80),
                   "vel": (0.130, 0.113, 0.115, 0.136, 0.123), "mpjpe": 0.0280},
        "random_eligible": {"ssr": (85.69, 83.21, 72.67, 71.46, 78.26),
                            "vel": (0.214, 0.189, 0.185, 0.193, 0.195), "mpjpe": 0.0619},
        "success_only": {"ssr": (93.60, 92.49, 85.49, 81.07, 88.17),
                         "vel": (0.184, 0.154, 0.157, 0.167, 0.166), "mpjpe": 0.0496},
    },
    "tab2_fixed": {  # Table 2, fixed-tracker rows, SSR only (in the paper's row order)
        "sonic_g1": (91.60, 90.60, 82.20, 69.40, 83.45), "mimiclite_g1": (77.00, 67.20, 44.40, 24.20, 53.20),
        "twist2_g1": (44.00, 29.00, 5.40, 1.00, 19.85), "opentrack_g1": (8.60, 12.60, 4.20, 0.00, 6.35),
        "from_w1_g1": (65.60, 68.40, 46.40, 28.60, 52.25), "holomotion_g1": (89.20, 87.00, 82.00, 81.20, 84.85),
        "protomotions_gtp_g1": (59.40, 50.00, 28.40, 10.00, 36.95),
        "humanoid_gpt_g1": (70.20, 74.80, 49.60, 23.80, 54.60),
    },
    "tab3": {  # Table 3: J_theta, J_dtheta, transition time (s), share (%)
        "direct": (0.3358, 0.438, 0.00, 0.0), "fixed_hermite": (0.0421, 0.314, 0.78, 8.7),
        "fixed_stand_bridge": (0.0325, 0.212, 5.54, 39.0),
        "motion_matching": (0.0378, 0.237, 5.20, 40.2), "choreo": (0.0342, 0.216, 3.24, 29.0),
    },
    "tab4": {  # Table 4: SSR L=2,3,5,8,All; TSR; FR; MPJPE seq, trans; executed J_theta, J_dtheta
        "direct": (88.40, 87.20, 83.60, 73.00, 83.05, 99.48, 15.30, 0.0406, 0.0536, 0.0430, 2.683),
        "fixed_hermite": (90.60, 89.40, 88.80, 78.00, 86.70, 98.86, 12.55, 0.0346, 0.0322, 0.0183, 1.106),
        "fixed_stand_bridge": (94.60, 97.00, 96.00, 84.60, 93.05, 98.95, 6.20, 0.0279, 0.0245, 0.0164, 0.969),
        "motion_matching": (92.20, 86.40, 88.60, 81.20, 87.10, 97.00, 12.45, 0.0313, 0.0315, 0.0160, 0.941),
        "choreo": (100.00, 97.80, 96.40, 89.00, 95.80, 99.07, 3.95, 0.0280, 0.0251, 0.0160, 0.938),
    },
    "s7": {  # Table S7: successes, SSR, TSR, falls, FR
        "direct": (1661, 83.05, 99.48, 306, 15.30), "fixed_hermite": (1734, 86.70, 98.86, 251, 12.55),
        "fixed_stand_bridge": (1861, 93.05, 98.95, 124, 6.20),
        "motion_matching": (1742, 87.10, 97.00, 249, 12.45), "choreo": (1916, 95.80, 99.07, 79, 3.95),
    },
    "s8": {  # Table S8: seq MPJPE, transition MPJPE, seq Ev, interior Ev, transition Ev
        "direct": (0.0406, 0.0536, 0.173, 0.151, 0.549), "fixed_hermite": (0.0346, 0.0322, 0.147, 0.136, 0.204),
        "fixed_stand_bridge": (0.0279, 0.0245, 0.121, 0.125, 0.121),
        "motion_matching": (0.0313, 0.0315, 0.135, 0.128, 0.151), "choreo": (0.0280, 0.0251, 0.123, 0.126, 0.126),
    },
    "s9": {  # Table S9: ref J_theta, ref J_dtheta, exec J_theta, exec J_dtheta
        "direct": (0.3358, 0.438, 0.0430, 2.683), "fixed_hermite": (0.0421, 0.314, 0.0183, 1.106),
        "fixed_stand_bridge": (0.0325, 0.212, 0.0164, 0.969),
        "motion_matching": (0.0378, 0.237, 0.0160, 0.941), "choreo": (0.0342, 0.216, 0.0160, 0.938),
    },
    "s10": {  # Table S10: peak velocity, mean acceleration, peak acceleration
        "direct": (11.57, 44.4, 556.6), "fixed_hermite": (5.15, 19.8, 277.5),
        "fixed_stand_bridge": (4.41, 15.1, 233.6), "motion_matching": (4.28, 15.8, 231.5),
        "choreo": (4.22, 14.5, 222.0),
    },
    "s11": {  # Table S11: difference (pp), CI low, CI high, Holm p
        "direct": (12.75, 9.65, 16.05, 0.0004), "fixed_hermite": (9.10, 6.50, 11.90, 0.0004),
        "fixed_stand_bridge": (2.75, 1.05, 4.65, 0.0029), "motion_matching": (8.70, 6.05, 11.35, 0.0004),
    },
    # Table S4: instructions, action slots, trials, boundaries; rows L=2, 3, 5, 8, All
    "s4": ((100, 200, 500, 500), (100, 300, 500, 1000), (100, 500, 500, 2000), (100, 800, 500, 3500),
           (400, 1800, 2000, 7000)),
    "s12": {  # Table S12: planned, attempted, successful, rejected, unreached
        "direct": (7000, 6307, 6274, 0, 693), "fixed_hermite": (7000, 6420, 6347, 0, 580),
        "fixed_stand_bridge": (7000, 6670, 6600, 0, 330), "motion_matching": (7000, 6469, 6275, 0, 531),
        "choreo": (7000, 6743, 6680, 0, 257),
    },
    "s13": {  # Table S13: physical, transition/tracking, assignment, resource/runtime/timeout, observed frames
        "direct": (306, 28, 5, 0, 2839664), "fixed_hermite": (251, 10, 5, 0, 3160214),
        "fixed_stand_bridge": (124, 10, 5, 0, 4899588), "motion_matching": (249, 4, 5, 0, 4273928),
        "choreo": (79, 0, 5, 0, 3905672),
    },
    "fig4a": {"B1a": -5.35, "B1b": -3.05, "B1c": -0.60, "B1d": -5.70, "A_wo_compat": -4.05,
              "A_wo_continuity": -3.25},  # Fig. 4(a); B1c "n.s.", all others "***"
    "fig4b": {"B1a": (-6.0, -8.4, -3.8, -3.2), "B1b": (-2.0, -3.0, 0.4, -7.6),
              "B1c": (-0.6, -1.2, -0.4, -0.2), "B1d": (-4.8, -7.8, -5.4, -4.8),
              "A_wo_compat": (-5.4, -1.2, -4.2, -5.4), "A_wo_continuity": (-4.2, -1.0, -2.2, -5.6)},
    "fig5_choreo": (95.80, 94.50, 90.75, 83.30),  # Sec. 4.5: CHOREO at 0, 0.3, 0.6, 0.9 m/s
    "fig5_at_0p3": {"fixed_stand_bridge": 91.60, "B1a": 89.95, "fixed_hermite": 85.55},  # Sec. 4.5
    "appF": {"falls": 79, "stand": 72, "direct_hermite": 4, "before_first_boundary": 3,
             "in_transition": 54, "in_action": 25, "by_length": (0, 6, 18, 55),
             "top_actions": (("g4_-spinning_back_kick_stageii", "spinning back kick", 7),
                             ("c9_-_run_backwards_turn_run_forward_stageii", "running backward with a turn", 5),
                             ("g20_-_reverse_spin_cresent_right_stageii", "reverse spinning crescent kick", 4))},
    "figS1": {("motion_data", "motion_data"): (5972, 98.9), ("motion_data", "rl_rollout"): (322, 100.0),
              ("motion_data", "generated"): (52, 100.0), ("rl_rollout", "motion_data"): (340, 100.0),
              ("rl_rollout", "rl_rollout"): (5, 100.0), ("generated", "motion_data"): (52, 100.0),
              ("rl_rollout", "generated"): (0, None), ("generated", "rl_rollout"): (0, None),
              ("generated", "generated"): (0, None)},
    "s15": {  # Table S15: instructions, segments, in, out (runtime action id: paper name)
        "rl_horse_squat": ("horse_squat", 54, 253, 143, 121),
        "rl_turn_right_180": ("turn_right_180", 11, 50, 45, 45),
        "rl_walk_forward": ("walk_forward", 10, 50, 40, 45),
        "rl_turn_right_45": ("turn_right_45", 10, 50, 30, 50),
        "rl_turn_left_45": ("turn_left_45", 10, 49, 44, 44),
        "rl_turn_left_90": ("turn_left_90", 7, 35, 20, 35),
        "diffusion_wave_right_hand": ("wave_right_hand", 12, 57, 52, 52),
        "All": ("All", 103, 544, 374, 392),
    },
    "s16": ((1, 302, 1482, 1510, 98.15), (2, 302, 1330, 1510, 88.08), (3, 247, 1101, 1235, 89.15),
            (4, 211, 940, 1055, 89.10), (5, 172, 724, 860, 84.19), (6, 113, 487, 565, 86.19),
            (7, 55, 237, 275, 86.18), (8, 20, 95, 100, 95.00)),  # Table S16
    "s17": {"edges": (0.0184, 0.0265, 0.0414),  # Table S17: (failures, boundaries, %)
            "rank1": ((0, 1888, 0.00), (0, 1185, 0.00), (4, 1292, 0.31), (1, 321, 0.31)),
            "other": ((7, 2594, 0.27), (20, 3296, 0.61), (52, 3190, 1.63), (201, 4161, 4.83))},
    "s18": ((1, 8, 46.84, 46.84), (2, 28, 65.55, 62.53), (3, 56, 75.66, 69.59), (4, 70, 82.23, 73.42),
            (5, 56, 86.95, 75.64), (6, 28, 90.58, 76.98), (7, 8, 93.47, 77.78), (8, 1, 95.80, 78.26)),
    "loo": {"sonic_g1": 85.80, "holomotion_g1": 86.70, "humanoid_gpt_g1": 95.55, "mimiclite_g1": 96.50,
            "hact_g1": 95.80, "opentrack_g1": 95.80, "protomotions_gtp_g1": 95.80, "twist2_g1": 95.80},
}

NOT_REPRODUCIBLE = (
    ("Tab. 2, velocity-error and MPJPE columns of the eight fixed-tracker rows; Sec. 4.2 'CHOREO's "
     "MPJPE (0.0280 m) is within 0.2 mm of the most precise fixed tracker, SONIC'",
     "the per-episode metrics of outline_prepared_20261102_v4 are not in the archive; the surviving "
     "per-episode table of its fixed phase has outcomes only (the archived aggregate "
     "fixed_trackers_v3_changed_actions_20261115_v1/results/fixed_rows_v3.json, v4_table2, agrees with "
     "the printed values)"),
    ("Tabs. S5, S6 and App. E (124,080 single-asset rollouts)",
     "SONIC/MimicLite run source_tracker_comparison_20261026_parallel_v2 is not in the archive; "
     "the other six trackers (source_all_trackers_20261027_v4) are not exported"),
    ("Sec. 3.2, Fig. 2, App. C validation volume ('1,010 assets', '24,240 rollouts')",
     "the validation rollouts come from outline_prepared_20261102_v4 (not in the archive); the shipped "
     "group-0 evidence (experiments/tracker_assignment/frozen_v3/evidence_group0_records.json) covers "
     "102 distinct assets: 101 assets x 8 trackers x 3 rollouts (2,424) plus 2 trackers x 5 rollouts for "
     "the generated wave"),
    ("App. B / Sec. 4.1 'planner recovers the ground truth for all 400 instructions'",
     "no planner output records were found in the archive"),
    ("Tab. S14, Sec. 4.6, Fig. 3 (45 real-robot trials)", "not a simulation result; no trial logs"),
)


# --------------------------------------------------------------------------- reporting
class Report:
    def __init__(self):
        self.lines, self.checked, self.failed, self.notes = [], 0, [], []
        self.section = ""

    def head(self, title, note=None):
        self.section = title
        self.lines.append("")
        self.lines.append(title)
        self.lines.append("-" * len(title))
        if note:
            self.lines.append(f"  ({note})")

    def text(self, line):
        self.lines.append("  " + line)

    def _add(self, label, shown, paper_shown, ok, cite):
        self.checked += 1
        status = "ok" if ok else "MISMATCH"
        if not ok:
            self.failed.append(f"{self.section}: {label} recomputed {shown} vs paper {paper_shown} [{cite}]")
        self.lines.append(f"  {label:<58} {shown:>14} {paper_shown:>12}  {status:<8} {cite}")

    def num(self, label, value, paper, decimals, cite):
        if value is None:
            self._add(label, "None", f"{paper:.{decimals}f}", False, cite)
            return
        ok = abs(value - paper) <= 0.5 * 10 ** -decimals + 1e-9
        self._add(label, f"{value:.{decimals + 2}f}", f"{paper:.{decimals}f}", ok, cite)

    def count(self, label, value, paper, cite):
        self._add(label, str(value), str(paper), value == paper, cite)

    def claim(self, label, ok, detail, cite):
        self._add(label, detail, "claim", bool(ok), cite)

    def note(self, line):
        self.notes.append(f"{self.section}: {line}")
        self.lines.append("  NOTE " + line)


# --------------------------------------------------------------------------- data
# Figs. 4 and 5 need only these fields; dropping the rest while parsing keeps memory low.
SLIM = {"ablation_episodes.jsonl.gz": ("arm", "task_id", "seed", "status", "success"),
        "robustness_episodes.jsonl.gz": ("arm", "task_id", "seed", "status", "success"),
        "table2_fixed_trackers_v3_rerun_episodes.jsonl.gz": ("arm", "tracker", "task_id", "seed", "status",
                                                             "success")}


def read_records(provenance, verify=True):
    """Read each exported file once and, unless verify is False, check its sha256 and row count."""
    records, problems = {}, []
    for name, info in provenance["files"].items():
        try:
            blob = (RESULTS / info["path"]).read_bytes()
        except FileNotFoundError:
            problems.append(f"missing {info['path']}")
            continue
        if verify and hashlib.sha256(blob).hexdigest() != info["sha256"]:
            problems.append(f"sha256 mismatch for {info['path']}")
            continue
        keep = SLIM.get(name)
        with gzip.open(io.BytesIO(blob), "rt", encoding="ascii") as handle:
            if keep:
                rows = [{key: row[key] for key in keep} for row in map(json.loads, handle)]
            else:
                rows = [json.loads(line) for line in handle]
        if verify and len(rows) != info["rows"]:
            problems.append(f"{info['path']} has {len(rows)} rows, provenance.json says {info['rows']}")
        records[name] = rows
    return records, problems


def mean(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return math.fsum(values) / len(values) if values else None


def pct(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else None


# --------------------------------------------------------------------------- Tabs. 3, 4, S7-S13
EDGE = {("reference", "position_jump_rad"): "ref_position_jump_rad",
        ("reference", "velocity_jump_rad_s"): "ref_velocity_jump_rad_s",
        ("executed", "position_jump_rad"): "exec_position_jump_rad",
        ("executed", "velocity_jump_rad_s"): "exec_velocity_jump_rad_s",
        ("executed", "window_max_abs_velocity_rad_s"): "exec_window_max_abs_velocity_rad_s",
        ("executed", "window_mean_abs_acceleration_rad_s2"): "exec_window_mean_abs_acceleration_rad_s2",
        ("executed", "window_max_abs_acceleration_rad_s2"): "exec_window_max_abs_acceleration_rad_s2"}


def summarize(rows, planned):
    """report_outline_study.summarize on the exported fields."""
    observed = [r for r in rows if (r.get("observed_frames") or 0) > 0]
    boundaries = [b for r in rows for b in r["boundaries"]]
    attempted = sum(bool(b.get("attempted")) for b in boundaries)
    succeeded = sum(bool(b.get("transition_success")) for b in boundaries)
    out = {"successes": sum(r["success"] is True for r in rows),
           "falls": sum(r["fall"] is True for r in rows), "attempted": attempted,
           "transition_successes": succeeded, "planned_boundaries": len(boundaries),
           "rejects": sum(bool(b.get("reject")) for b in boundaries),
           "unreached": sum(not b.get("reached") for b in boundaries),
           "observed_frames": sum(r.get("observed_frames") or 0 for r in rows),
           "failure_counts": collections.Counter(r.get("failure_category") or "unspecified"
                                                 for r in rows if not r["success"])}
    out["ssr"] = pct(out["successes"], planned)
    out["fr"] = pct(out["falls"], planned)
    out["tsr"] = pct(succeeded, attempted)
    for name in ("sequence_mpjpe_m", "transition_mpjpe_m", "sequence_velocity_error_m_s",
                 "transition_velocity_error_m_s", "segment_velocity_error_m_s"):
        out[name] = mean(r["metrics"].get(name) for r in observed)
    for (kind, field), key in EDGE.items():
        per_episode = [mean(mean(e.get(key) for e in b.get("edges") or []) for b in r["boundaries"])
                       for r in rows]
        out[f"{kind}_{field}"] = mean(per_episode)
    return out


def transition_timing(rows):
    """transition_timing.py: non-skill steps between consecutive skills, successful boundaries."""
    per_boundary, shares = [], []
    for r in rows:
        dt = r["metrics"].get("control_dt")
        if dt is None:
            continue
        ok = {b["boundary_id"]: bool(b.get("transition_success")) for b in r["boundaries"]}
        skills, gap, index, skill_steps, total_steps, current = 0, 0, 0, 0, 0, None
        for seg in r["segments"]:
            steps = seg.get("num_frames") or 0
            if seg["kind"] == "skill":
                if skills and seg["id"] != current:
                    index += 1
                    if ok.get(index):
                        per_boundary.append(gap * dt)
                if not skills or seg["id"] != current:
                    gap = 0
                skills, current = skills + 1, seg["id"]
                skill_steps += steps
                total_steps += steps
            elif skills:
                gap += steps
                if seg["kind"] == "transition":
                    total_steps += steps
        if r["success"] and total_steps:
            shares.append(1.0 - skill_steps / total_steps)
    return {"boundaries": len(per_boundary), "mean_s": mean(per_boundary),
            "share_percent": 100.0 * mean(shares) if shares else None}


def paired_s11(rows_by_method, task_order, lengths):
    """report_outline_study.paired: one generator shared by the four contrasts."""
    lookup = {(m, r["task_id"], r["seed"]): bool(r["success"]) for m, rows in rows_by_method.items()
              for r in rows}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    strata = [np.array([i for i, t in enumerate(task_order) if lengths[t] == L]) for L in LENGTHS]
    out = []
    for method in METHODS[:-1]:
        delta = np.array([np.mean([int(lookup["choreo", t, s]) - int(lookup[method, t, s]) for s in SEEDS])
                          for t in task_order])
        draws = [float(delta[np.concatenate([rng.choice(ids, len(ids), replace=True) for ids in strata])].mean())
                 for _ in range(BOOTSTRAP)]
        signs = rng.choice([-1.0, 1.0], size=(RANDOMIZATIONS, len(task_order)))
        p = (1 + np.count_nonzero(np.abs((signs * delta).mean(axis=1)) >= abs(delta.mean()) - 1e-12)) \
            / (len(signs) + 1)
        out.append({"baseline": method, "diff": float(delta.mean() * 100),
                    "ci": (np.quantile(draws, [0.025, 0.975]) * 100).tolist(), "p": float(p)})
    running = 0.0
    for rank, item in enumerate(sorted(out, key=lambda x: x["p"])):
        running = max(running, min(1.0, (len(out) - rank) * item["p"]))
        item["holm"] = running
    return {item["baseline"]: item for item in out}


def of_length(rows, length):
    """Rows of one sequence length; length None keeps all rows."""
    return [r for r in rows if length is None or r["sequence_length"] == length]


def section_transitions(rep, choreo, baselines, instructions):
    by_method = {m: [r for r in baselines if r["arm"] == m] for m in METHODS[:-1]}
    by_method["choreo"] = choreo
    summaries, timing = {}, {}
    for method, rows in by_method.items():
        summaries[method] = s = summarize(rows, TRIALS)
        s["by_length"] = {L: summarize([r for r in rows if r["sequence_length"] == L], PER_LENGTH)
                          for L in LENGTHS}
        timing[method] = transition_timing(rows)

    rep.head("Table 3: reference transitions before tracking",
             "J_theta rad, J_dtheta rad/s, time s per successful boundary, share % of successful-trial time")
    for method in METHODS:
        s, t, p = summaries[method], timing[method], PAPER["tab3"][method]
        name = NAMES[method]
        rep.num(f"{name}: J_theta", s["reference_position_jump_rad"], p[0], 4, "Tab. 3")
        rep.num(f"{name}: J_dtheta", s["reference_velocity_jump_rad_s"], p[1], 3, "Tab. 3")
        rep.num(f"{name}: transition time", t["mean_s"], p[2], 2, "Tab. 3")
        rep.num(f"{name}: transition share", t["share_percent"], p[3], 1, "Tab. 3")
        rep.count(f"{name}: boundaries timed (= successful, Tab. S12)", t["boundaries"],
                  PAPER["s12"][method][2], "Tab. S12")
    shorter = 100.0 * (1.0 - timing["choreo"]["mean_s"] / timing["fixed_stand_bridge"]["mean_s"])
    rep.num("CHOREO transitions shorter than Fixed Stand Bridge (%)", shorter, 42, 0, "Abstract, Sec. 4.3")

    rep.head("Table 4 / Table S7: execution in simulation", "SSR, TSR, FR in %, MPJPE in m, jumps rad and rad/s")
    for method in METHODS:
        s, p, p7 = summaries[method], PAPER["tab4"][method], PAPER["s7"][method]
        name = NAMES[method]
        for i, L in enumerate(LENGTHS):
            rep.num(f"{name}: SSR L={L}", s["by_length"][L]["ssr"], p[i], 2, "Tab. 4")
        rep.num(f"{name}: SSR All", s["ssr"], p[4], 2, "Tab. 4, Tab. S7")
        rep.num(f"{name}: TSR", s["tsr"], p[5], 2, "Tab. 4, Tab. S7")
        rep.num(f"{name}: FR", s["fr"], p[6], 2, "Tab. 4, Tab. S7")
        rep.num(f"{name}: MPJPE sequence", s["sequence_mpjpe_m"], p[7], 4, "Tab. 4, Tab. S8")
        rep.num(f"{name}: MPJPE transition", s["transition_mpjpe_m"], p[8], 4, "Tab. 4, Tab. S8")
        rep.num(f"{name}: executed J_theta", s["executed_position_jump_rad"], p[9], 4, "Tab. 4, Tab. S9")
        rep.num(f"{name}: executed J_dtheta", s["executed_velocity_jump_rad_s"], p[10], 3, "Tab. 4, Tab. S9")
        rep.count(f"{name}: successes", s["successes"], p7[0], "Tab. S7")
        rep.count(f"{name}: falls", s["falls"], p7[3], "Tab. S7")

    rep.head("Table S8: tracking errors (equal weight per trial, observed prefixes included)")
    for method in METHODS:
        s, p = summaries[method], PAPER["s8"][method]
        name = NAMES[method]
        rep.num(f"{name}: sequence E_v", s["sequence_velocity_error_m_s"], p[2], 3, "Tab. S8")
        rep.num(f"{name}: interior E_v", s["segment_velocity_error_m_s"], p[3], 3, "Tab. S8")
        rep.num(f"{name}: transition E_v", s["transition_velocity_error_m_s"], p[4], 3, "Tab. S8")

    rep.head("Table S9 / S10: boundary discontinuity and window smoothness")
    for method in METHODS:
        s, p9, p10 = summaries[method], PAPER["s9"][method], PAPER["s10"][method]
        name = NAMES[method]
        rep.num(f"{name}: reference J_theta", s["reference_position_jump_rad"], p9[0], 4, "Tab. S9")
        rep.num(f"{name}: reference J_dtheta", s["reference_velocity_jump_rad_s"], p9[1], 3, "Tab. S9")
        rep.num(f"{name}: peak velocity", s["executed_window_max_abs_velocity_rad_s"], p10[0], 2, "Tab. S10")
        rep.num(f"{name}: mean acceleration", s["executed_window_mean_abs_acceleration_rad_s2"], p10[1], 1, "Tab. S10")
        rep.num(f"{name}: peak acceleration", s["executed_window_max_abs_acceleration_rad_s2"], p10[2], 1, "Tab. S10")

    task_order = sorted(e["task_id"] for e in instructions)
    lengths = {e["task_id"]: e["sequence_length"] for e in instructions}
    stats = paired_s11(by_method, task_order, lengths)
    rep.head("Table S11: paired SSR, CHOREO minus baseline (pp)",
             "instruction-clustered, length-stratified bootstrap and sign randomization; Holm over four")
    for method in METHODS[:-1]:
        st, p = stats[method], PAPER["s11"][method]
        name = NAMES[method]
        rep.num(f"{name}: difference", st["diff"], p[0], 2, "Tab. S11, Sec. 4.3")
        rep.num(f"{name}: 95% CI low", st["ci"][0], p[1], 2, "Tab. S11")
        rep.num(f"{name}: 95% CI high", st["ci"][1], p[2], 2, "Tab. S11")
        rep.num(f"{name}: Holm p", st["holm"], p[3], 4, "Tab. S11")

    rep.head("Table S12 / S13: semantic boundaries, failure categories, observed frames")
    for method in METHODS:
        s, p12, p13 = summaries[method], PAPER["s12"][method], PAPER["s13"][method]
        name = NAMES[method]
        rep.count(f"{name}: boundaries planned", s["planned_boundaries"], p12[0], "Tab. S12")
        rep.count(f"{name}: boundaries attempted", s["attempted"], p12[1], "Tab. S12")
        rep.count(f"{name}: boundaries successful", s["transition_successes"], p12[2], "Tab. S12")
        rep.count(f"{name}: boundaries rejected", s["rejects"], p12[3], "Tab. S12")
        rep.count(f"{name}: boundaries unreached", s["unreached"], p12[4], "Tab. S12")
        fc = s["failure_counts"]
        rep.count(f"{name}: physical failures", fc.get("physical", 0), p13[0], "Tab. S13")
        rep.count(f"{name}: transition/tracking failures", fc.get("transition_or_tracking", 0), p13[1], "Tab. S13")
        rep.count(f"{name}: assignment failures", fc.get("assignment_reject", 0), p13[2], "Tab. S13")
        rep.count(f"{name}: resource/runtime/timeout failures",
                  sum(fc.get(k, 0) for k in ("resource", "runtime", "timeout")), p13[3], "Tab. S13")
        rep.count(f"{name}: observed frames", s["observed_frames"], p13[4], "Tab. S13")
        other = sorted(set(fc) - {"physical", "transition_or_tracking", "assignment_reject",
                                  "resource", "runtime", "timeout"})
        rep.claim(f"{name}: no uncategorised failure", not other, ",".join(other) or "none", "Tab. S13")

    rep.head("Table S4: benchmark composition", "trials and boundaries must be the same for each of the five methods")
    for paper, L in zip(PAPER["s4"], (*LENGTHS, None)):
        label = "All" if L is None else f"L={L}"
        tasks = of_length(instructions, L)
        rep.count(f"{label}: instructions", len(tasks), paper[0], "Tab. S4")
        rep.count(f"{label}: action slots", sum(len(e["asset_ids"]) for e in tasks), paper[1], "Tab. S4")
        rows_by_method = [of_length(rows, L) for rows in by_method.values()]
        for column, values, expected in (
                ("trials", {len(rows) for rows in rows_by_method}, paper[2]),
                ("boundaries", {sum(len(r["boundaries"]) for r in rows) for rows in rows_by_method}, paper[3])):
            value = values.pop() if len(values) == 1 else "differ: " + "/".join(map(str, sorted(values)))
            rep.count(f"{label}: {column} per method", value, expected, "Tab. S4")

    rep.head("Sec. 4.3 statements")
    c, f = summaries["choreo"], summaries["fixed_stand_bridge"]
    ratios = [summaries["direct"]["reference_position_jump_rad"] / summaries[m]["reference_position_jump_rad"]
              for m in METHODS[1:]]
    rep.num("Direct Concatenation reference J_theta (rad)", summaries["direct"]["reference_position_jump_rad"],
            0.336, 3, "Sec. 4.3")
    rep.claim("... '8 to 10 times larger than the other rules'",
              round(min(ratios)) == 8 and round(max(ratios)) == 10,
              f"{min(ratios):.2f}-{max(ratios):.2f}x", "Sec. 4.3")
    rep.claim("CHOREO has the highest SSR at every length and overall",
              all(c["by_length"][L]["ssr"] > summaries[m]["by_length"][L]["ssr"]
                  for L in LENGTHS for m in METHODS[:-1])
              and all(c["ssr"] > summaries[m]["ssr"] for m in METHODS[:-1]), "every L", "Sec. 4.3")
    rep.claim("CHOREO has the lowest FR", all(c["fr"] < summaries[m]["fr"] for m in METHODS[:-1]),
              f"{c['fr']:.2f} vs {f['fr']:.2f}", "Sec. 4.3")
    rep.claim("CHOREO has the lowest peak velocity and accelerations near boundaries",
              all(c[k] < summaries[m][k] for m in METHODS[:-1] for k in (
                  "executed_window_max_abs_velocity_rad_s", "executed_window_mean_abs_acceleration_rad_s2",
                  "executed_window_max_abs_acceleration_rad_s2")), "Tab. S10 columns", "Sec. 4.3")
    rep.claim("TSR is at least 97% for every method", all(summaries[m]["tsr"] >= 97.0 for m in METHODS),
              f"min {min(summaries[m]['tsr'] for m in METHODS):.2f}", "Sec. 4.3")
    rep.claim("all four paired gains have CIs excluding zero, Holm p <= 0.0029",
              all(stats[m]["ci"][0] > 0 and stats[m]["holm"] <= 0.0029 + 5e-5 for m in METHODS[:-1]),
              f"max Holm p {max(stats[m]['holm'] for m in METHODS[:-1]):.5f}", "Sec. 4.3")
    rep.num("Fixed Hermite failures (100 - SSR, %)", 100.0 - summaries["fixed_hermite"]["ssr"], 13, 0, "Sec. 1")
    rep.num("CHOREO minus Fixed Stand Bridge SSR (pp)", c["ssr"] - f["ssr"], 2.8, 1, "Abstract, Sec. 5")
    same_tracker = all(len({r["tracker"] for rows in by_method.values() for r in rows
                            if r["task_id"] == t}) == 1 for t in task_order)
    rep.claim("every method uses the same per-instruction tracker", same_tracker,
              "400/400" if same_tracker else "differs", "Tab. 4 caption, Sec. 4.3")
    origin = collections.Counter((r["arm"], r.get("origin_run")) for r in baselines)
    rep.text("baseline rows by executing run: " + ", ".join(
        f"{NAMES[m]} {n} from {o.replace('outline_transition_nogmt_', '')}" for (m, o), n in sorted(origin.items())))
    return summaries


# --------------------------------------------------------------------------- Tab. 2 and Sec. 4.2
def paired_contrast(a, b, task_order, lengths):
    """Mean per-instruction difference a - b (pp), length-stratified bootstrap 95% CI and
    sign-flip randomization p, as in run_tracker_selection_baselines.paired_contrast
    (one fresh generator per contrast)."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    delta = np.array([a[t] - b[t] for t in task_order], dtype=float)
    strata = [np.array([i for i, t in enumerate(task_order) if lengths[t] == L]) for L in LENGTHS]
    draws = [float(delta[np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])].mean())
             for _ in range(BOOTSTRAP)]
    signs = rng.choice([-1.0, 1.0], size=(RANDOMIZATIONS, len(task_order)))
    p = (1 + np.count_nonzero(np.abs((signs * delta).mean(axis=1)) >= abs(delta.mean()) - 1e-12)) \
        / (RANDOMIZATIONS + 1)
    return {"delta": float(delta.mean() * 100),
            "ci": [float(np.quantile(draws, q) * 100) for q in (0.025, 0.975)], "p": float(p)}


def selection_section(rep, choreo, matrix, instructions):
    frozen = {(r["task_id"], r["seed"]): r for r in choreo}
    cells = {(r["task_id"], r["tracker"], r["seed"]): r for r in matrix if r.get("group") == "matrix"}
    entries = {e["task_id"]: e for e in instructions}
    task_order = sorted(entries)
    lengths = {t: entries[t]["sequence_length"] for t in task_order}

    def cell(task, tracker, seed):
        if tracker == entries[task]["choreo_pick"]:
            return frozen.get((task, seed))
        return cells.get((task, tracker, seed))

    def choice(arm, entry):
        if arm == "choreo":
            return [entry["choreo_pick"]] if entry["choreo_pick"] else []
        return entry[f"tie_set_{arm}"]

    def summarize_arm(arm):
        succ, fall, values = {}, {}, collections.defaultdict(list)
        for t in task_order:
            s_seed, f_seed = [], []
            for seed in SEEDS:
                trackers = choice(arm, entries[t])
                pairs = [(1.0 / len(trackers), cell(t, k, seed)) for k in trackers] or [(1.0, None)]
                s_seed.append(sum(w * bool(r and r.get("success") is True) for w, r in pairs))
                f_seed.append(sum(w * bool(r and r.get("fall") is True) for w, r in pairs))
                for w, r in pairs:
                    for metric in ("sequence_mpjpe_m", "sequence_velocity_error_m_s"):
                        value = ((r or {}).get("metrics") or {}).get(metric)
                        if value is not None and math.isfinite(value):
                            values[(metric, lengths[t])].append((w, value))
                            values[metric].append((w, value))
            succ[t], fall[t] = float(np.mean(s_seed)), float(np.mean(f_seed))

        def weighted(key):
            pairs = values[key]
            return math.fsum(w * v for w, v in pairs) / math.fsum(w for w, _ in pairs) if pairs else None

        return {"ssr": 100.0 * float(np.mean(list(succ.values()))),
                "ssr_by_length": {L: 100.0 * float(np.mean([succ[t] for t in task_order if lengths[t] == L]))
                                  for L in LENGTHS},
                "mpjpe": weighted("sequence_mpjpe_m"), "vel": weighted("sequence_velocity_error_m_s"),
                "vel_by_length": {L: weighted(("sequence_velocity_error_m_s", L)) for L in LENGTHS},
                "per_task": succ, "missing": sum(cell(t, k, s) is None for t in task_order
                                                 for k in entries[t]["pool"] for s in SEEDS)}

    arms = {arm: summarize_arm(arm) for arm in ("choreo", "random_eligible", "success_only", "wilson_only")}
    rep.head("Table 2: evidence-guided assignment vs selection baselines",
             "the eight fixed-tracker rows follow in the next section")
    labels = {"choreo": "CHOREO", "random_eligible": "Random eligible", "success_only": "Validation success"}
    for arm, label in labels.items():
        a, p = arms[arm], PAPER["tab2"][arm]
        for i, L in enumerate(LENGTHS):
            rep.num(f"{label}: SSR L={L}", a["ssr_by_length"][L], p["ssr"][i], 2, "Tab. 2")
        rep.num(f"{label}: SSR All", a["ssr"], p["ssr"][4], 2, "Tab. 2")
        for i, L in enumerate(LENGTHS):
            rep.num(f"{label}: velocity error L={L}", a["vel_by_length"][L], p["vel"][i], 3, "Tab. 2")
        rep.num(f"{label}: velocity error All", a["vel"], p["vel"][4], 3, "Tab. 2")
        rep.num(f"{label}: MPJPE", a["mpjpe"], p["mpjpe"], 4, "Tab. 2")
    rep.count("eligible (instruction, tracker, seed) cells without a record",
              arms["random_eligible"]["missing"], 0, "Tab. 2 caption")

    tests = {rule: paired_contrast(arms["choreo"]["per_task"], arms[rule]["per_task"], task_order, lengths)
             for rule in ("success_only", "wilson_only", "random_eligible")}
    running = 0.0
    for rank, rule in enumerate(sorted(tests, key=lambda k: tests[k]["p"])):
        running = max(running, min(1.0, (len(tests) - rank) * tests[rule]["p"]))
        tests[rule]["holm"] = running
    rep.head("Sec. 4.2 and App. C: assignment statements")
    rep.num("CHOREO minus Validation success (pp)", tests["success_only"]["delta"], 7.63, 2, "Sec. 4.2")
    rep.num("CHOREO minus Random eligible (pp)", tests["random_eligible"]["delta"], 17.54, 2, "Sec. 4.2")
    rep.num("Validation success failures (%)", 100.0 - arms["success_only"]["ssr"], 11.83, 2, "Sec. 4.2")
    rep.num("CHOREO failures (%)", 100.0 - arms["choreo"]["ssr"], 4.20, 2, "Sec. 4.2")
    rep.num("random choice among best-validated fails (%)", 100.0 - arms["success_only"]["ssr"], 12, 0, "Sec. 1")
    rep.num("most precise best-validated tracker fails (%)", 100.0 - arms["choreo"]["ssr"], 4, 0, "Sec. 1")
    rep.num("Holm p, CHOREO vs Validation success", tests["success_only"]["holm"], 0.0003, 4, "Sec. 4.2")
    rep.num("Holm p, CHOREO vs Random eligible", tests["random_eligible"]["holm"], 0.0003, 4, "Sec. 4.2")
    rep.claim("both gains have 95% CIs excluding zero",
              tests["success_only"]["ci"][0] > 0 and tests["random_eligible"]["ci"][0] > 0,
              "[{:.2f}, {:.2f}] / [{:.2f}, {:.2f}]".format(*tests["success_only"]["ci"],
                                                         *tests["random_eligible"]["ci"]), "Sec. 4.2")
    rep.text("the Holm family has three members (Validation success, Wilson-only, Random eligible); "
             "the Wilson-only rule is not reported in the paper")

    pool_sizes = [len(e["pool"]) for e in instructions]
    tie_sizes = [len(e["tie_set_success_only"]) for e in instructions]
    rep.count("instructions decided by MPJPE (several tie at top success)",
              sum(1 for p, t in zip(pool_sizes, tie_sizes) if p >= 2 and t >= 2), 302, "Sec. 3.2, Sec. 4.2, App. C")
    rep.count("instructions decided by pooled validation success",
              sum(1 for p, t in zip(pool_sizes, tie_sizes) if p >= 2 and t == 1), 79, "Sec. 4.2, App. C")
    rep.count("instructions with a single eligible tracker", pool_sizes.count(1), 18, "App. C")
    rep.count("instructions with no eligible tracker", pool_sizes.count(0), 1, "Sec. 4.2, App. C")
    empty = [e for e in instructions if not e["pool"]]
    rep.claim("the instruction without an eligible tracker has L=3",
              len(empty) == 1 and empty[0]["sequence_length"] == 3,
              empty[0]["task_id"] if empty else "none", "Sec. 4.2")
    rep.count("assignable instructions with a perfectly validated candidate",
              sum(1 for e in instructions if e["pool"] and max(e["scores"][k]["success_rate"] for k in e["pool"]) == 1.0),
              377, "App. C")
    single = [e for e in instructions if len(e["tie_set_success_only"]) == 1]
    rep.claim("where success decides, success-only ranking picks CHOREO's tracker",
              all(e["tie_set_success_only"][0] == e["choreo_pick"] for e in single), f"{len(single)} instructions",
              "Sec. 4.2")

    def precision_unique(e):
        tie = e["tie_set_success_only"]
        if len(tie) < 2:
            return True
        values = sorted(e["scores"][k]["mpjpe_m"] for k in tie)
        return values[0] != values[1]
    rep.claim("velocity error and tracker id never decide",
              all(precision_unique(e) for e in instructions), "no MPJPE tie at the top", "App. C")
    rep.claim("CHOREO pick = minimum MPJPE among the tied trackers",
              all(e["choreo_pick"] == min(e["tie_set_success_only"], key=lambda k: (
                  e["scores"][k]["mpjpe_m"], e["scores"][k]["velocity_error_mps"], k))
                  for e in instructions if e["tie_set_success_only"]), "400 instructions", "Eq. (2)")
    return {"cell": cell, "entries": entries, "task_order": task_order, "lengths": lengths,
            "per_task": {arm: a["per_task"] for arm, a in arms.items()},
            "ssr": {arm: [a["ssr_by_length"][L] for L in LENGTHS] + [a["ssr"]] for arm, a in arms.items()}}


# --------------------------------------------------------------------------- Tab. 2 fixed trackers
def outcomes_by_tracker(rows):
    """Tracker id (v4 naming) -> {(task, seed): success}."""
    out = collections.defaultdict(dict)
    for r in rows:
        out[V4_TRACKER.get(r["tracker"], r["tracker"])][(r["task_id"], r["seed"])] = r["success"] is True
    return out


def ssr_row(outcomes, task_order, lengths):
    """SSR at L=2, 3, 5, 8 and over all trials; a trial without an outcome counts as failed."""
    row = [100.0 * sum(outcomes.get((t, s), False) for t in task_order if lengths[t] == L for s in SEEDS)
           / PER_LENGTH for L in LENGTHS]
    return row + [100.0 * sum(outcomes.get((t, s), False) for t in task_order for s in SEEDS) / TRIALS]


def task_means(outcomes, task_order):
    return {t: float(np.mean([float(outcomes.get((t, s), False)) for s in SEEDS])) for t in task_order}


def section_fixed_trackers(rep, ctx, fixed_v4):
    task_order, lengths = ctx["task_order"], ctx["lengths"]
    v4 = outcomes_by_tracker(fixed_v4)
    rows = {t: ssr_row(v4[t], task_order, lengths) for t in PAPER["tab2_fixed"]}
    rep.head("Table 2: eight fixed trackers (SSR)",
             "outcome of every trial of outline_prepared_20261102_v4, fixed phase; its velocity-error and "
             "MPJPE columns are not in the shipped records")
    for tracker, paper in PAPER["tab2_fixed"].items():
        for i, L in enumerate(LENGTHS + ("All",)):
            label = "All" if L == "All" else f"L={L}"
            rep.num(f"{TRACKER_NAMES[tracker]}: SSR {label}", rows[tracker][i], paper[i], 2, "Tab. 2")
    blocked = collections.Counter(V4_TRACKER.get(r["tracker"], r["tracker"])
                                  for r in fixed_v4 if r["status"] == "blocked")
    rep.text("trials blocked before execution and counted as failed (that run lacked the generated wave "
             "asset): " + ", ".join(f"{TRACKER_NAMES[t]} {blocked[t]}" for t in PAPER["tab2_fixed"]))

    overall = {t: rows[t][4] for t in rows}
    ranked = sorted(overall, key=overall.get, reverse=True)
    best = ranked[0]
    leaders = [max(rows, key=lambda t: rows[t][i]) for i in range(len(LENGTHS))]
    choreo_row, ssr = ctx["ssr"]["choreo"], ctx["ssr"]
    rep.head("Abstract, Secs. 1, 2, 4.2 and 5: statements about the fixed trackers")
    rep.claim("the best fixed tracker is HoloMotion", best == "holomotion_g1", TRACKER_NAMES[best], "Sec. 4.2")
    rep.num("best fixed tracker SSR (%)", overall[best], 84.9, 1, "Abstract, Sec. 1, Sec. 5")
    rep.num("CHOREO SSR (%)", choreo_row[4], 95.8, 1, "Abstract, Sec. 1, Sec. 5")
    rep.num("mean SSR of the eight fixed trackers (%)", mean(overall.values()), 48.9, 1, "Abstract")
    rep.num("lowest fixed-tracker SSR (%)", min(overall.values()), 6.35, 2, "Sec. 2")
    rep.num("highest fixed-tracker SSR (%)", max(overall.values()), 84.85, 2, "Sec. 2")
    rep.claim("the two strongest trackers are HoloMotion and SONIC",
              set(ranked[:2]) == {"holomotion_g1", "sonic_g1"},
              " and ".join(TRACKER_NAMES[t] for t in ranked[:2]), "Sec. 1")
    rep.num("SONIC failures at L=2 (%)", 100.0 - rows["sonic_g1"][0], 8.4, 1, "Sec. 1")
    rep.num("HoloMotion failures at L=2 (%)", 100.0 - rows["holomotion_g1"][0], 10.8, 1, "Sec. 1")
    rep.claim("SONIC leads at L<=5", leaders[:3] == ["sonic_g1"] * 3,
              "/".join(TRACKER_NAMES[t] for t in leaders[:3]), "Sec. 4.2")
    rep.num("SONIC SSR at L=8 (%)", rows["sonic_g1"][3], 69.40, 2, "Sec. 4.2")
    rep.claim("HoloMotion is the strongest at L=8", leaders[3] == "holomotion_g1",
              TRACKER_NAMES[leaders[3]], "Sec. 4.2")
    rep.num("HoloMotion SSR at L=8 (%)", rows["holomotion_g1"][3], 81.20, 2, "Sec. 4.2")
    others = max(overall[t] for t in ranked[2:])
    rep.claim("the other six stay below 55% overall", others < 55.0, f"highest {others:.2f}", "Sec. 4.2")
    rep.claim("Random eligible is below the best fixed tracker", ssr["random_eligible"][4] < overall[best],
              f"{ssr['random_eligible'][4]:.2f} < {overall[best]:.2f}", "Sec. 4.2")
    test = paired_contrast(ctx["per_task"]["choreo"], task_means(v4[best], task_order), task_order, lengths)
    rep.num("CHOREO minus the best fixed tracker (pp)", test["delta"], 10.95, 2, "Sec. 4.2")
    rep.num("  95% CI, lower bound", test["ci"][0], 7.55, 2, "Sec. 4.2")
    rep.num("  95% CI, upper bound", test["ci"][1], 14.30, 2, "Sec. 4.2")
    for i, (L, paper) in enumerate(zip(LENGTHS, (8.40, 7.20, 14.20, 7.80))):
        rep.num(f"CHOREO minus the strongest fixed tracker at L={L} (pp)",
                choreo_row[i] - rows[leaders[i]][i], paper, 2, "Sec. 4.2")
    rep.num("breaking validation ties by precision adds (points)",
            choreo_row[4] - ssr["success_only"][4], 7.6, 1, "Sec. 1, Sec. 5")
    return v4, rows


def section_fixed_same_inputs(rep, ctx, v4, rows, rerun, matrix, choreo):
    """Disclosure: the fixed-tracker rows with CHOREO's assets and entry rules."""
    task_order, lengths = ctx["task_order"], ctx["lengths"]
    rr = outcomes_by_tracker(rerun)
    rerun_tasks = {t for outcomes in rr.values() for t, _ in outcomes}
    same = {t: {**v4[t], **rr.get(t, {})} for t in PAPER["tab2_fixed"]}
    same_rows = {t: ssr_row(same[t], task_order, lengths) for t in same}
    rep.head("Fixed trackers on CHOREO's inputs (disclosure, no paper value)",
             f"v3 re-run for the {len(rerun_tasks)} instructions with the generated wave or squat_back, "
             "v4 outcomes for the other instructions")
    rep.text(f"{'SSR (%)':<17} {'L=2':>6} {'L=3':>6} {'L=5':>6} {'L=8':>6} {'All':>6}   Tab. 2 All")
    for t in PAPER["tab2_fixed"]:
        rep.text(f"{TRACKER_NAMES[t]:<17} " + " ".join(f"{v:6.2f}" for v in same_rows[t]) + f"   {rows[t][4]:6.2f}")
    overall = {t: same_rows[t][4] for t in same_rows}
    best = max(overall, key=overall.get)
    test = paired_contrast(ctx["per_task"]["choreo"], task_means(same[best], task_order), task_order, lengths)
    choreo_row = ctx["ssr"]["choreo"]
    margins = [choreo_row[i] - max(same_rows[t][i] for t in same_rows) for i in range(len(LENGTHS))]
    rep.text(f"best fixed tracker {TRACKER_NAMES[best]} {overall[best]:.2f}%; CHOREO minus it {test['delta']:+.2f} pp "
             f"(95% CI [{test['ci'][0]:.2f}, {test['ci'][1]:.2f}]); minus the strongest fixed tracker at L=2, 3, 5, 8: "
             + ", ".join(f"{m:+.2f}" for m in margins) + f" pp; mean of the eight {mean(overall.values()):.2f}%")

    def agrees(row, outcomes):
        return (row["success"] is True) == outcomes.get((row["task_id"], row["seed"]))

    cells = [r for r in matrix if r.get("group") == "matrix"]
    old = [r for r in cells if r["task_id"] not in rerun_tasks]
    new = [r for r in cells if r["task_id"] in rerun_tasks]
    rep.text(f"tracker-matrix cells (v3 pipeline) agree with the v4 outcomes on the other instructions in "
             f"{sum(agrees(r, v4[V4_TRACKER.get(r['tracker'], r['tracker'])]) for r in old)}/{len(old)} and "
             f"with the re-run in {sum(agrees(r, rr[V4_TRACKER.get(r['tracker'], r['tracker'])]) for r in new)}/{len(new)}")
    assigned = [r for r in choreo if r["tracker"]]
    rep.text("CHOREO's outcome equals the outcome of its assigned tracker in these rows in "
             f"{sum(agrees(r, same[V4_TRACKER.get(r['tracker'], r['tracker'])]) for r in assigned)}/{len(assigned)} trials")
    return same


def section_post_hoc(rep, choreo, instructions, same, lengths):
    """Disclosure: CHOREO with the Eq. (2) picks made without the post-hoc SONIC exclusions."""
    alt = {e["task_id"]: e["pick_without_post_hoc_exclusions"] for e in instructions
           if e["pick_without_post_hoc_exclusions"] != e["choreo_pick"]}
    swaps = collections.Counter((e["choreo_pick"], alt[e["task_id"]]) for e in instructions if e["task_id"] in alt)
    outcome = {}
    for r in choreo:
        key = (r["task_id"], r["seed"])
        if r["task_id"] in alt:
            outcome[key] = bool(same[V4_TRACKER.get(alt[r["task_id"]], alt[r["task_id"]])].get(key))
        else:
            outcome[key] = r["success"] is True
    affected = [r for r in choreo if r["task_id"] in alt]
    published = sum(r["success"] is True for r in affected)
    without = sum(outcome[(r["task_id"], r["seed"])] for r in affected)
    total = sum(outcome.values())
    by_length = [100.0 * sum(v for k, v in outcome.items() if lengths[k[0]] == L) / PER_LENGTH for L in LENGTHS]
    rep.head("Post-hoc tracker exclusions (disclosure, no paper value)")
    rep.text(f"{len(alt)} instructions ({len(affected)} trials) get another tracker without the two post-hoc SONIC "
             "exclusions: " + ", ".join(f"{TRACKER_NAMES[a]} -> {TRACKER_NAMES[b]} on {n}" for (a, b), n in swaps.items()))
    rep.text(f"CHOREO succeeds in {published}/{len(affected)} of these trials with the published picks and in "
             f"{without}/{len(affected)} with the other picks (outcomes read from the fixed trackers on CHOREO's inputs)")
    rep.text(f"CHOREO's SSR without the exclusions: {100.0 * total / TRIALS:.2f}% ({total}/{TRIALS}); L=2, 3, 5, 8: "
             + ", ".join(f"{v:.2f}" for v in by_length) + " (published: 95.80%)")


# --------------------------------------------------------------------------- App. J
def spearman(x, y):
    def ranks(values):
        values = np.asarray(values, dtype=float)
        order = np.argsort(values, kind="mergesort")
        out = np.empty(len(values))
        sorted_values = values[order]
        i = 0
        while i < len(values):
            j = i
            while j + 1 < len(values) and sorted_values[j + 1] == sorted_values[i]:
                j += 1
            out[order[i:j + 1]] = (i + j) / 2.0 + 1.0
            i = j + 1
        return out
    rx, ry = ranks(x), ranks(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def failure_boundary(episode):
    """analyze_tracker_selection_20261115.failure_boundary."""
    if episode.get("success") is True:
        return None
    for seg in episode.get("segments") or []:
        if seg.get("success"):
            continue
        sid = str(seg.get("id") or "")
        match = re.match(r"transition_(\d+)_", sid)
        if match:
            return int(match.group(1))
        match = re.match(r"skill_(\d+)_", sid)
        if match:
            index = int(match.group(1))
            return index - 1 if index >= 2 else None
        return None
    reached = [b["boundary_id"] for b in episode.get("boundaries") or []
               if b.get("reached") and b.get("boundary_time") is not None]
    if episode.get("fall"):
        return max(reached) if reached else None
    bad = [b["boundary_id"] for b in episode.get("boundaries") or []
           if b.get("reached") and not b.get("transition_success")]
    if bad:
        return min(bad)
    return max(reached) if reached else None


def section_app_j(rep, ctx):
    cell, entries, task_order, lengths = ctx["cell"], ctx["entries"], ctx["task_order"], ctx["lengths"]

    def success(t, k, s):
        row = cell(t, k, s)
        return 1 if (row is not None and row.get("success") is True) else 0

    def ranked(t):
        e = entries[t]
        return sorted(e["tie_set_success_only"], key=lambda k: (e["scores"][k]["mpjpe_m"],
                                                                 e["scores"][k]["velocity_error_mps"], k))

    tied = [t for t in task_order if len(entries[t]["tie_set_success_only"]) > 1]
    rep.head("App. J, Table S16: tied trackers ranked by validation MPJPE")
    for rank, n_tasks, n_succ, n_trials, ssr in PAPER["s16"]:
        sub = [t for t in tied if len(ranked(t)) >= rank]
        succ = sum(success(t, ranked(t)[rank - 1], s) for t in sub for s in SEEDS)
        rep.count(f"rank {rank}: instructions", len(sub), n_tasks, "Tab. S16")
        rep.count(f"rank {rank}: successes / {len(sub) * len(SEEDS)}", succ, n_succ, "Tab. S16")
        rep.num(f"rank {rank}: SSR", pct(succ, len(sub) * len(SEEDS)), ssr, 2, "Tab. S16")

    def block(ids):
        deltas, s1, s2 = [], 0, 0
        for t in ids:
            k1, k2 = ranked(t)[:2]
            a = [success(t, k1, s) for s in SEEDS]
            b = [success(t, k2, s) for s in SEEDS]
            s1, s2 = s1 + sum(a), s2 + sum(b)
            deltas.append(float(np.mean(a)) - float(np.mean(b)))
        deltas = np.asarray(deltas, dtype=float)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        draws = np.array([deltas[rng.integers(0, len(deltas), len(deltas))].mean() for _ in range(BOOTSTRAP)])
        return {"delta": 100.0 * (s1 - s2) / (len(ids) * len(SEEDS)),
                "ci": [100.0 * float(np.quantile(draws, q)) for q in (0.025, 0.975)]}

    rep.head("App. J: precision among tied trackers (Sec. 4.2, Sec. J)")
    overall = block(tied)
    rep.num("rank 1 minus rank 2 (pp)", overall["delta"], 10.07, 2, "Sec. J")
    rep.num("... 95% CI low", overall["ci"][0], 6.69, 2, "Sec. J")
    rep.num("... 95% CI high", overall["ci"][1], 13.77, 2, "Sec. J")
    for L, paper in zip(LENGTHS, (5.06, 5.43, 14.10, 18.93)):
        rep.num(f"rank 1 minus rank 2 at L={L} (pp)", block([t for t in tied if lengths[t] == L])["delta"],
                paper, 2, "Sec. 4.2, Sec. J")
    pairs = [(entries[t]["scores"][k]["mpjpe_m"], float(np.mean([success(t, k, s) for s in SEEDS])), lengths[t])
             for t in tied for k in ranked(t)]
    rep.count("instruction-tracker pairs", len(pairs), 1422, "Sec. J")
    rep.num("Spearman rho (validation MPJPE, sequence success)",
            spearman([p[0] for p in pairs], [p[1] for p in pairs]), -0.32, 2, "Sec. 4.2, Sec. J")
    for L, paper in ((2, -0.29), (8, -0.40)):
        sub = [p for p in pairs if p[2] == L]
        rep.num(f"Spearman rho at L={L}", spearman([p[0] for p in sub], [p[1] for p in sub]), paper, 2, "Sec. J")

    records = collections.defaultdict(list)
    for t in tied:
        for position, tracker in enumerate(ranked(t), 1):
            group = "rank1" if position == 1 else "other"
            for seed in SEEDS:
                episode = cell(t, tracker, seed)
                if episode is None:
                    continue
                failed_at = failure_boundary(episode)
                for b in episode.get("boundaries") or []:
                    if not b.get("reached") or b.get("boundary_time") is None:
                        continue
                    if b.get("entry_error_m") is not None:
                        records[group].append((float(b["entry_error_m"]), int(b["boundary_id"] == failed_at)))
    edges = np.quantile(np.asarray([c for g in ("rank1", "other") for c, _ in records[g]]), [0.25, 0.5, 0.75])
    rep.head("App. J, Table S17: failures after a boundary by entry-error quartile")
    for i, paper in enumerate(PAPER["s17"]["edges"]):
        rep.num(f"quartile edge {i + 1} (m)", float(edges[i]), paper, 4, "Tab. S17")
    bounds = list(zip([-math.inf, *edges], [*edges, math.inf]))
    for group in ("rank1", "other"):
        for i, (lo, hi) in enumerate(bounds):
            sub = [f for c, f in records[group] if lo <= c < hi]
            fails, n, paper_pct = PAPER["s17"][group][i]
            label = "rank 1" if group == "rank1" else "other ranks"
            rep.count(f"{label}, quartile {i + 1}: failures", sum(sub), fails, "Tab. S17")
            rep.count(f"{label}, quartile {i + 1}: boundaries", len(sub), n, "Tab. S17")
            rep.num(f"{label}, quartile {i + 1}: failure rate (%)", pct(sum(sub), len(sub)), paper_pct, 2, "Tab. S17")

    per_task = {t: {k: sum(success(t, k, s) for s in SEEDS) for k in entries[t]["pool"]} for t in task_order}

    def pick(t, poolset):
        e = entries[t]
        pool = [k for k in e["pool"] if k in poolset]
        if not pool:
            return None
        return min(pool, key=lambda k: (-e["scores"][k]["success_rate"], e["scores"][k]["mpjpe_m"],
                                        e["scores"][k]["velocity_error_mps"], k))

    def choreo_ssr(poolset):
        return 100.0 * sum(per_task[t][pick(t, poolset)] for t in task_order if pick(t, poolset)) / TRIALS

    def random_ssr(poolset):
        values = []
        for t in task_order:
            pool = [k for k in entries[t]["pool"] if k in poolset]
            values.append(float(np.mean([per_task[t][k] / len(SEEDS) for k in pool])) if pool else 0.0)
        return 100.0 * float(np.mean(values))

    trackers = sorted({k for e in entries.values() for k in e["pool"]})
    rep.head("App. J, Table S18 and tracker-pool statements")
    full = choreo_ssr(set(trackers))
    rep.count("Eq. (2) over all eight trackers reproduces CHOREO's successes",
              round(full * TRIALS / 100), 1916, "Sec. J")
    best, best_sets = -1.0, []
    for n_trackers, n_subsets, paper_choreo, paper_random in PAPER["s18"]:
        subsets = list(itertools.combinations(trackers, n_trackers))
        values = [choreo_ssr(set(s)) for s in subsets]
        randoms = [random_ssr(set(s)) for s in subsets]
        rep.count(f"{n_trackers} trackers: subsets", len(subsets), n_subsets, "Tab. S18")
        rep.num(f"{n_trackers} trackers: CHOREO rule SSR", float(np.mean(values)), paper_choreo, 2, "Tab. S18")
        rep.num(f"{n_trackers} trackers: random eligible SSR", float(np.mean(randoms)), paper_random, 2, "Tab. S18")
        for s, v in zip(subsets, values):
            if v > best + 1e-12:
                best, best_sets = v, [s]
            elif abs(v - best) <= 1e-12:
                best_sets.append(s)
    rep.num("best subset in hindsight (%)", best, 96.50, 2, "Sec. J")
    smallest = min(best_sets, key=len)
    rep.claim("the smallest best subset is SONIC + HoloMotion",
              set(smallest) == {"sonic_g1", "holomotion_g1"} and len([s for s in best_sets if len(s) == 2]) == 1,
              "+".join(TRACKER_NAMES[k] for k in smallest), "Sec. J")
    rep.num("best subset minus full pool (pp)", best - full, 0.70, 2, "Sec. J")
    for tracker in trackers:
        rep.num(f"without {TRACKER_NAMES[tracker]}", choreo_ssr(set(trackers) - {tracker}),
                PAPER["loo"][tracker], 2, "Sec. J")


# --------------------------------------------------------------------------- Figs. 4 and 5
def mcnemar_exact(gains, losses):
    n = gains + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(gains, losses) + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def holm(items):
    running = 0.0
    for index, item in enumerate(sorted(items, key=lambda x: x["p"])):
        running = max(running, min(1.0, (len(items) - index) * item["p"]))
        item["holm"] = running


def fill(rows, keys):
    """Every planned (task, seed); trials without a row (no feasible tracker) count as failed."""
    by_key = {(r["task_id"], r["seed"]): r for r in rows}
    return {k: bool(by_key[k]["success"] is True) if k in by_key and by_key[k]["status"] != "blocked" else False
            for k in keys}


def compare(variant, reference, keys, lengths):
    gains = sum(variant[k] and not reference[k] for k in keys)
    losses = sum(reference[k] and not variant[k] for k in keys)
    out = {"delta": 100.0 * (sum(variant[k] for k in keys) - sum(reference[k] for k in keys)) / len(keys),
           "gains": gains, "losses": losses, "p": mcnemar_exact(gains, losses), "by_length": {}}
    for L in LENGTHS:
        sub = [k for k in keys if lengths[k[0]] == L]
        out["by_length"][L] = 100.0 * (sum(variant[k] for k in sub) - sum(reference[k] for k in sub)) / len(sub)
    return out


def section_fig4(rep, choreo, ablation, lengths):
    keys = [(t, s) for t in sorted(lengths) for s in SEEDS]
    reference = fill(choreo, keys)
    results = {}
    for arm, _ in ABLATION:
        rows = [r for r in ablation if r["arm"] == arm]
        results[arm] = compare(fill(rows, keys), reference, keys, lengths)
        results[arm]["successes"] = sum(fill(rows, keys).values())
        results[arm]["rows"] = len(rows)
        results[arm]["errors"] = sum(r["status"] == "error" for r in rows)
    holm(list(results.values()))
    rep.head("Fig. 4: ablation of the composition rule (change in SSR from CHOREO, pp)",
             "McNemar exact tests on 2,000 paired trials, Holm over six; the unassignable instruction fails in every arm")
    for arm, label in ABLATION:
        r = results[arm]
        rep.num(f"{label}: all lengths", r["delta"], PAPER["fig4a"][arm], 2, "Fig. 4(a)")
        for L, paper in zip(LENGTHS, PAPER["fig4b"][arm]):
            rep.num(f"{label}: L={L}", r["by_length"][L], paper, 1, "Fig. 4(b)")
        expected = "n.s." if arm == "B1c" else "***"
        got = "***" if r["holm"] < 0.001 else ("n.s." if r["holm"] >= 0.05 else "*")
        rep.claim(f"{label}: significance {expected}", got == expected,
                  f"Holm p={r['holm']:.2g}", "Fig. 4(a)")
        rep.count(f"{label}: rows (runtime errors)", r["rows"] - r["errors"], 1995, "App. G")
    rep.num("SSR without measured state (%)", 95.80 + results["B1a"]["delta"], 90.45, 2, "Sec. 4.4")
    rep.num("SSR without standing fallback (%)", 95.80 + results["B1d"]["delta"], 90.10, 2, "Sec. 4.4")
    for arm, label in (("B1a", "w/o measured state"), ("B1d", "w/o standing fallback"),
                       ("B1c", "w/o adaptive decision")):
        rep.claim(f"{label} lowers SSR at every length",
                  all(results[arm]["by_length"][L] < 0 for L in LENGTHS), "every L", "Sec. 4.4")
    rep.claim("w/o bridge search costs most at L=8",
              min(LENGTHS, key=lambda L: results["B1b"]["by_length"][L]) == 8,
              f"{results['B1b']['by_length'][8]:.2f}", "Sec. 4.4")
    rep.claim("the adaptive decision contributes least",
              max(results, key=lambda a: results[a]["delta"]) == "B1c", "smallest |delta|", "Sec. 4.4")
    rep.num("planning from nominal endpoints costs (points)", -results["B1a"]["delta"], 5.4, 1, "Sec. 5")
    return reference


def section_fig5(rep, robustness, lengths, choreo_reference):
    keys = [(t, s) for t in sorted(lengths) for s in SEEDS]
    cells, info = {}, {}
    for method, _ in ROBUST_METHODS:
        for tag, value in INTENSITIES:
            rows = [r for r in robustness if r["arm"] == f"R_{method}_{tag}"]
            cells[(method, value)] = fill(rows, keys)
            info[(method, value)] = {"rows": len(rows), "errors": sum(r["status"] == "error" for r in rows)}
    contrasts = {}
    for _, value in INTENSITIES:
        for method, _ in ROBUST_METHODS[1:]:
            contrasts[(method, value)] = compare(cells[(method, value)], cells[("choreo", value)], keys, lengths)
    holm(list(contrasts.values()))
    ssr = {k: 100.0 * sum(v.values()) / TRIALS for k, v in cells.items()}
    rep.head("Fig. 5: robustness to a root velocity impulse before boundaries",
             "SSR over 2,000 trials; McNemar exact vs CHOREO at the same magnitude, Holm over 12")
    for (tag, value), paper in zip(INTENSITIES, PAPER["fig5_choreo"]):
        rep.num(f"CHOREO SSR at {value} m/s", ssr[("choreo", value)], paper, 2, "Sec. 4.5, Fig. 5(a)")
    for method, paper in PAPER["fig5_at_0p3"].items():
        label = dict(ROBUST_METHODS)[method]
        rep.num(f"{label} SSR at 0.3 m/s", ssr[(method, 0.3)], paper, 2, "Sec. 4.5")
    for method, label in ROBUST_METHODS[1:]:
        rep.text(f"{label}: SSR " + ", ".join(f"{ssr[(method, v)]:.2f}" for _, v in INTENSITIES)
                 + "; minus CHOREO " + ", ".join(f"{contrasts[(method, v)]['delta']:+.2f}"
                                                 f"{'' if contrasts[(method, v)]['holm'] < 0.05 else ' (n.s.)'}"
                                                 for _, v in INTENSITIES))
    below = all(contrasts[(m, v)]["delta"] < 0 and contrasts[(m, v)]["holm"] < 0.05
                for m, _ in ROBUST_METHODS[1:] for v in (0.0, 0.3))
    rep.claim("up to 0.3 m/s CHOREO is significantly above all three alternatives", below,
              "Holm p<0.05 at 0 and 0.3", "Sec. 4.5")
    rep.claim("CHOREO remains above Fixed Hermite at every magnitude",
              all(contrasts[("fixed_hermite", v)]["delta"] < 0 and contrasts[("fixed_hermite", v)]["holm"] < 0.05
                  for _, v in INTENSITIES), "Holm p<0.05 at all", "Sec. 4.5")
    rep.claim("Fixed Stand Bridge and w/o measured state catch up at 0.6 and 0.9 m/s",
              all(not (contrasts[(m, v)]["delta"] < 0 and contrasts[(m, v)]["holm"] < 0.05)
                  for m in ("fixed_stand_bridge", "B1a") for v in (0.6, 0.9)),
              "not significantly below", "Sec. 4.5, Fig. 5(b)")
    rep.claim("w/o measured state leads at 0.9 m/s",
              contrasts[("B1a", 0.9)]["delta"] > 0 and contrasts[("B1a", 0.9)]["holm"] < 0.05,
              f"{contrasts[('B1a', 0.9)]['delta']:+.2f} pp", "Sec. 4.5, Fig. 5(b)")
    for method, paper, cite in (("choreo", 95.80, "Tab. 4"), ("B1a", 90.45, "Fig. 4"),
                                ("fixed_stand_bridge", 93.05, "Tab. 4"), ("fixed_hermite", 86.70, "Tab. 4")):
        rep.num(f"{dict(ROBUST_METHODS)[method]} SSR at 0 m/s (same as {cite})", ssr[(method, 0.0)], paper, 2, "App. G")
    same = sum(cells[("choreo", 0.0)][k] == choreo_reference[k] for k in keys)
    rep.text(f"CHOREO at 0 m/s re-executed in this run matches the main-run outcome on {same}/{len(keys)} trials")
    errors = {f"{m}@{v}": i["errors"] for (m, v), i in info.items() if i["errors"]}
    rep.text("runtime-error rows counted as failed: " + (", ".join(f"{k} {n}" for k, n in errors.items()) or "none"))


# --------------------------------------------------------------------------- App. F and App. H
def section_app_f(rep, choreo, falls):
    rep.head("App. F: CHOREO failures and falls", "fall onsets derived from frame-level telemetry by the archived analysis")
    failed = [r for r in choreo if not r["success"]]
    rep.count("CHOREO falls", sum(r["fall"] is True for r in choreo), PAPER["appF"]["falls"], "Sec. 4.3, App. F")
    rep.claim("every failed CHOREO trial is a fall except the five unassigned ones",
              all(r["fall"] or r["failure_category"] == "assignment_reject" for r in failed)
              and sum(r["failure_category"] == "assignment_reject" for r in failed) == 5,
              f"{len(failed)} failed", "Sec. 4.3")
    rep.claim("at L=8 every failed trial is a fall",
              all(r["fall"] for r in failed if r["sequence_length"] == 8), "L=8", "Sec. 4.2")
    fall_keys = {(r["task_id"], r["seed"]) for r in choreo if r["fall"]}
    rep.claim("fall-onset records cover exactly the CHOREO falls",
              {(f["task_id"], f["seed"]) for f in falls} == fall_keys and len(falls) == len(fall_keys),
              f"{len(falls)} records", "App. F")
    types = collections.Counter(f["transition_type"] for f in falls)
    kinds = collections.Counter(f["segment_kind"] for f in falls)
    rep.count("falls after a standing fallback", types.get("stand", 0), PAPER["appF"]["stand"], "Sec. 4.3, App. F")
    rep.count("falls after a Hermite transition", types.get("direct_hermite", 0), PAPER["appF"]["direct_hermite"], "App. F")
    rep.count("falls before the first boundary (no preceding boundary)",
              sum(f["boundary_id"] is None for f in falls), PAPER["appF"]["before_first_boundary"], "App. F")
    rep.count("falls inside a transition", kinds.get("transition", 0), PAPER["appF"]["in_transition"], "App. F")
    rep.count("falls inside an action", kinds.get("skill", 0), PAPER["appF"]["in_action"], "App. F")
    by_length = collections.Counter(r["sequence_length"] for r in choreo if r["fall"])
    for L, paper in zip(LENGTHS, PAPER["appF"]["by_length"]):
        rep.count(f"falls at L={L}", by_length.get(L, 0), paper, "Sec. 4.3, App. F")
    actions = collections.Counter(f["segment_action"] for f in falls if f["segment_kind"] == "skill").most_common()
    for (action, name, paper), (got_action, got) in zip(PAPER["appF"]["top_actions"], actions):
        rep.count(f"most falls #{actions.index((got_action, got)) + 1}: {name} ({action})",
                  got if got_action == action else f"{got_action}:{got}", paper, "App. F")
    rep.claim("no other action reaches the third count",
              len(actions) < 4 or actions[3][1] < PAPER["appF"]["top_actions"][2][2],
              f"4th: {actions[3][1] if len(actions) > 3 else 0}", "App. F")
    first = collections.Counter()
    for r in choreo:
        if r["fall"]:
            seg = next((s for s in r["segments"] if not s["success"]), None)
            first["none" if seg is None else ("action" if seg["kind"] == "skill" else "transition")] += 1
    rep.text(f"for comparison, the first failed segment of the episode record is a transition in "
             f"{first['transition']} and an action in {first['action']} of the falls"
             + (f" (none in {first['none']})" if first["none"] else "")
             + "; the paper's split uses the fall onset from frame-level telemetry")


def section_app_h(rep, choreo, instructions):
    entries = {e["task_id"]: e for e in instructions}
    pairs = collections.Counter()
    ok = collections.Counter()
    cross_pairs, cross_motion, per_action = set(), set(), collections.defaultdict(lambda: [0, 0, 0, 0])
    asset_action = {}
    for r in choreo:
        for seg in r["segments"]:
            if seg["kind"] == "skill":
                asset_action[seg["asset_id"]] = seg["action"]
    special = {a for e in instructions for a, s in zip(e["asset_ids"], e["asset_sources"]) if s != "motion_data"}
    for r in choreo:
        e = entries[r["task_id"]]
        src, ids = e["asset_sources"], e["asset_ids"]
        for b in r["boundaries"]:
            if not b.get("attempted"):
                continue
            i = b["boundary_id"]
            key = (src[i - 1], src[i])
            pairs[key] += 1
            ok[key] += bool(b.get("transition_success"))
            if "motion_data" in key and key != ("motion_data", "motion_data"):
                cross_pairs.add((ids[i - 1], ids[i]))
                cross_motion.add(ids[i - 1] if src[i - 1] == "motion_data" else ids[i])
            if key[0] == "motion_data" and ids[i] in special:
                per_action[ids[i]][2] += 1
            if key[1] == "motion_data" and ids[i - 1] in special:
                per_action[ids[i - 1]][3] += 1
        for seg in r["segments"]:
            if seg["kind"] == "skill" and seg["asset_id"] in special:
                per_action[seg["asset_id"]][1] += 1
    for asset in special:
        per_action[asset][0] = sum(asset in e["asset_ids"] for e in instructions)
    rep.head("App. H, Fig. S1: boundaries CHOREO attempts, by asset source (preceding -> following)")
    for key, (paper_n, paper_pct) in PAPER["figS1"].items():
        label = f"{key[0]} -> {key[1]}"
        rep.count(f"{label}: boundaries", pairs.get(key, 0), paper_n, "Fig. S1")
        if paper_pct is not None:
            rep.num(f"{label}: success (%)", pct(ok[key], pairs[key]), paper_pct, 1, "Fig. S1")
    cross = [k for k in pairs if "motion_data" in k and k != ("motion_data", "motion_data")]
    rep.count("boundaries between motion data and an RL rollout or generated motion",
              sum(pairs[k] for k in cross), 766, "Sec. 4.3, App. H")
    rep.claim("... all succeed", all(ok[k] == pairs[k] for k in cross), "100%", "Sec. 4.3, App. H")
    planned = collections.defaultdict(set)
    for e in instructions:
        src, ids = e["asset_sources"], e["asset_ids"]
        for i in range(1, len(ids)):
            key = (src[i - 1], src[i])
            if "motion_data" in key and key != ("motion_data", "motion_data"):
                planned[(ids[i - 1], ids[i])].add(e["task_id"])
    source = {a: s for e in instructions for a, s in zip(e["asset_ids"], e["asset_sources"])}
    planned_motion = {a if source[a] == "motion_data" else b for a, b in planned}
    rep.count("... distinct action pairs among the planned boundaries", len(planned), 149, "Sec. 4.3, App. H")
    rep.count("... distinct motion-data actions in these pairs", len(planned_motion), 70, "App. H")
    never = sorted(set(planned) - cross_pairs)
    if never:
        rep.note("Sec. 4.3 and App. H credit the 766 boundaries with 149 pairs and 70 motion-data actions, but "
                 "these counts, like the archived source-coverage analysis, include planned boundaries that no "
                 f"CHOREO trial reached; the 766 boundaries cover {len(cross_pairs)} pairs and "
                 f"{len(cross_motion)} motion-data actions. Never reached: " + "; ".join(
                     f"{asset_action.get(a, a)} -> {asset_action.get(b, b)} ({', '.join(sorted(planned[(a, b)]))})"
                     for a, b in never))
    failed_md = pairs[("motion_data", "motion_data")] - ok[("motion_data", "motion_data")]
    failed_all = sum(pairs.values()) - sum(ok.values())
    rep.claim("every failed boundary joins two motion-data assets", failed_md == failed_all,
              f"{failed_all} failed", "Sec. 4.3, App. H")
    rep.head("App. H, Table S15: actions whose assets are RL rollouts or generated motions")
    totals = [0, 0, 0, 0]
    for asset in sorted(special, key=lambda a: asset_action.get(a, a)):
        action = asset_action.get(asset, asset)
        name, *paper = PAPER["s15"].get(action, (action, None, None, None, None))
        values = per_action[asset]
        for column, value, expected in zip(("instructions", "segments", "in", "out"), values, paper):
            rep.count(f"{name}: {column}", value, expected, "Tab. S15")
        totals = [t + v for t, v in zip(totals, values)]
    instr_any = sum(1 for e in instructions if special & set(e["asset_ids"]))
    paper_all = PAPER["s15"]["All"]
    rep.count("All: instructions", instr_any, paper_all[1], "Tab. S15")
    for column, value, expected in zip(("segments", "in", "out"), totals[1:], paper_all[2:]):
        rep.count(f"All: {column}", value, expected, "Tab. S15")
    segs = [seg for r in choreo for seg in r["segments"] if seg["kind"] == "skill" and seg["asset_id"] in special]
    rep.claim("every listed segment succeeds", all(seg["success"] for seg in segs), f"{len(segs)} segments", "Tab. S15")


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true",
                        help="exit 1 if any recomputed value differs from the paper")
    parser.add_argument("--no-verify", action="store_true", help="skip the sha256 check of the data files")
    args = parser.parse_args(argv)

    provenance = json.loads((RESULTS / "provenance.json").read_text(encoding="utf-8"))
    records, problems = read_records(provenance, verify=not args.no_verify)
    if problems:
        print("data files do not match provenance.json:\n  " + "\n  ".join(problems))
        return 2
    choreo = records["choreo_v3_episodes.jsonl.gz"]
    baselines = records["transition_baselines_v3_table_episodes.jsonl.gz"]
    instructions = records["tracker_selection_instructions.jsonl.gz"]
    matrix = records["tracker_selection_matrix_episodes.jsonl.gz"]
    ablation = records["ablation_episodes.jsonl.gz"]
    robustness = records["robustness_episodes.jsonl.gz"]
    falls = records["choreo_v3_fall_onsets.jsonl.gz"]
    fixed_v4 = records["table2_fixed_trackers_v4_outcomes.jsonl.gz"]
    rerun = records["table2_fixed_trackers_v3_rerun_episodes.jsonl.gz"]
    lengths = {e["task_id"]: e["sequence_length"] for e in instructions}

    rep = Report()
    rep.lines.append("CHOREO paper tables recomputed from experiments/paper_results/data "
                     "(columns: recomputed, paper, status, citation)")
    rep.lines.append("The fixed-tracker rows of Tab. 2 come from the earlier run outline_prepared_20261102_v4; "
                     "all other exported runs use the frozen v3 group-0 tracker assignment with post-hoc SONIC "
                     "exclusions (see experiments/paper_results/README.md).")
    ctx = selection_section(rep, choreo, matrix, instructions)
    v4, fixed_table = section_fixed_trackers(rep, ctx, fixed_v4)
    section_transitions(rep, choreo, baselines, instructions)
    section_app_f(rep, choreo, falls)
    section_app_h(rep, choreo, instructions)
    reference = section_fig4(rep, choreo, ablation, lengths)
    section_fig5(rep, robustness, lengths, reference)
    section_app_j(rep, ctx)
    same = section_fixed_same_inputs(rep, ctx, v4, fixed_table, rerun, matrix, choreo)
    section_post_hoc(rep, choreo, instructions, same, lengths)

    rep.head("Paper numbers not reproducible from the shipped records")
    for claim, reason in NOT_REPRODUCIBLE:
        rep.text(f"- {claim}: {reason}")

    rep.lines.append("")
    rep.lines.append(f"{rep.checked} values checked, {len(rep.failed)} mismatches, "
                     f"{len(rep.notes)} wording notes.")
    for line in rep.notes:
        rep.lines.append("  NOTE " + line)
    for line in rep.failed:
        rep.lines.append("  MISMATCH " + line)
    print("\n".join(rep.lines))
    return 1 if (args.check and rep.failed) else 0


if __name__ == "__main__":
    sys.exit(main())
