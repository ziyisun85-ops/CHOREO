"""Paper Sec. 3.2 / Eq. (2): the committed evidence reproduces the frozen
400-instruction assignment exactly, with the 79/302/18/1 decision split.

``--restore-post-hoc-exclusions`` is the opt-in counterfactual that re-adds the
two (asset, sonic_g1) validation records the frozen run removed after test-seed
falls (``frozen_v3/assignments.json``: ``post_hoc_tracker_exclusions``); see
``experiments/tracker_assignment/README.md``."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/tools/reproduce_eq2_assignment.py"
TA = ROOT / "experiments/tracker_assignment"
EVIDENCE = TA / "assignment_evidence_v3_group0.json"
FROZEN = TA / "frozen_v3"
ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
needs_evidence = pytest.mark.skipif(not EVIDENCE.exists(), reason="evidence file not generated")

CHECK_STDOUT = """{
 "instructions": 400,
 "matches_frozen_group0": 400,
 "deciding_criterion_counts": {
  "mpjpe": 302,
  "pooled_success": 79,
  "rejected": 1,
  "single_eligible": 18
 },
 "paper_counts": {
  "pooled_success": 79,
  "mpjpe": 302,
  "single_eligible": 18,
  "rejected": 1
 }
}
"""
PAPER_SPLIT = {"mpjpe": 302, "pooled_success": 79, "rejected": 1, "single_eligible": 18}
RESTORED_SPLIT = {"mpjpe": 308, "pooled_success": 78, "rejected": 1, "single_eligible": 13}
# All 21 move from holomotion_g1 to sonic_g1.
CHANGED = ["sequence_3_033_v0", "sequence_3_053_v0", "sequence_3_083_v0",
           "sequence_5_012_v0", "sequence_5_026_v0", "sequence_5_067_v0", "sequence_5_068_v0",
           "sequence_5_072_v0", "sequence_5_098_v0",
           "sequence_8_009_v0", "sequence_8_020_v0", "sequence_8_058_v0", "sequence_8_060_v0",
           "sequence_8_065_v0", "sequence_8_078_v0", "sequence_8_082_v0", "sequence_8_086_v0",
           "sequence_8_088_v0", "sequence_8_092_v0", "sequence_8_096_v0", "sequence_8_097_v0"]
# Paper App. I, Tab. S14 (real-robot experiment).
TABLE_S14 = ["sequence_5_000_v0", "sequence_5_015_v0", "sequence_5_035_v0", "sequence_5_075_v0",
             "sequence_5_084_v0", "sequence_5_085_v0", "sequence_5_008_v0", "sequence_5_057_v0",
             "sequence_5_076_v0"]


def run(*args, cwd=ROOT, env=ENV):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True,
                          cwd=cwd, env=env)


def load(path):
    return json.loads(Path(path).read_text())


def digests(root: Path) -> dict:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


@needs_evidence
def test_committed_evidence_reproduces_frozen_assignment():
    out = run(SCRIPT, "--check")
    assert out.returncode == 0, out.stderr + out.stdout
    assert '"matches_frozen_group0": 400' in out.stdout
    assert out.stdout == CHECK_STDOUT and out.stderr == ""


@needs_evidence
def test_rebuild_from_frozen_copies_reproduces_committed_evidence(tmp_path):
    """Default (rebuild) mode, run in a copy so the committed files are not rewritten."""
    tools = tmp_path / "scripts/tools"
    tools.mkdir(parents=True)
    for name in ("reproduce_eq2_assignment.py", "choreo_paths.py"):
        shutil.copy(SCRIPT.parent / name, tools / name)
    v3 = tmp_path / "outputs/outline_transition_nogmt_20261105_v3"
    v3.mkdir(parents=True)
    for name in ("assignments.json", "assets.json", "tasks.json", "manifest.json"):
        shutil.copy(FROZEN / name, v3 / name)
    group0 = tmp_path / "outputs/tracker_selection_baselines_20261115_v1"
    group0.mkdir()
    shutil.copy(FROZEN / "evidence_group0_records.json", group0 / "evidence_group0.json")
    env = {**ENV, "CHOREO_OUTPUTS": str(tmp_path / "outputs"), "PYTHONPATH": str(ROOT)}
    out = run(tools / "reproduce_eq2_assignment.py", cwd=tmp_path, env=env)
    assert out.returncode == 0, out.stderr + out.stdout
    assert out.stdout == CHECK_STDOUT
    rebuilt = tmp_path / "experiments/tracker_assignment"
    assert (rebuilt / "assignment_evidence_v3_group0.json").read_bytes() == EVIDENCE.read_bytes()
    report, committed = load(rebuilt / "reproduction_report.json"), load(TA / "reproduction_report.json")
    # frozen_inputs_sha256 is excluded: the committed report hashes the original run files, and
    # the frozen_v3 copies of assignments/assets/manifest have since had paths redacted.
    for doc in (report, committed):
        doc.pop("frozen_inputs_sha256")
    assert report == committed


@needs_evidence
def test_restore_post_hoc_exclusions_counterfactual():
    before = digests(TA)
    out = run(SCRIPT, "--restore-post-hoc-exclusions")
    assert out.returncode == 0, out.stderr + out.stdout
    assert out.stderr == ""
    result = json.loads(out.stdout)
    assert digests(TA) == before  # writes nothing

    frozen = load(FROZEN / "assignments.json")
    group0 = load(FROZEN / "evidence_group0_records.json")
    committed = load(EVIDENCE)["assets"]
    pairs = sorted((e["asset_id"], e["tracker"]) for e in frozen["post_hoc_tracker_exclusions"])
    assert pairs == [("sm_6144c829310d", "sonic_g1"), ("sm_c653b4e63830", "sonic_g1")]
    restored = {(r["asset_id"], r["tracker"]): r for r in result["restored_records"]}
    assert sorted(restored) == pairs
    for asset, tracker in pairs:
        assert tracker not in committed[asset]
        source = group0[f"{asset}|{tracker}"]
        assert source["successes"] == source["runs"] == 3
        assert {k: restored[asset, tracker][k] for k in source} == source

    assert result["checks"] == {"evidence_equals_group0_records_minus_exclusions": True,
                                "evidence_provenance_lists_same_exclusions": True,
                                "group0_records_sha256_matches_evidence_provenance": True}
    assert result["paper_run"] == {"instructions": 400, "matches_frozen_group0": 400,
                                   "deciding_criterion_counts": PAPER_SPLIT}
    assert result["restored"]["deciding_criterion_counts"] == RESTORED_SPLIT
    assert result["changed_instructions"] == {
        t: f"L={t.split('_')[1]} holomotion_g1 -> sonic_g1" for t in CHANGED}
    assert result["changed_by_length"] == {"3": 3, "5": 6, "8": 12}
    assert result["test_seeds"] == load(FROZEN / "manifest.json")["test_seeds"] == [11, 23, 37, 53, 71]
    assert result["affected_trials"] == 21 * 5
    assert result["instructions_using_restored_assets"] == 23
    assert list(result["table_s14"]) == TABLE_S14 and result["table_s14_changed"] == []
    # The frozen run's own record: these 21 were sonic_g1 in v2, before the exclusion.
    from_v2 = {t for t, v in frozen["group0_changed_from_v2"].items()
               if (v["v2"], v["v3"]) == ("sonic_g1", "holomotion_g1")}
    assert from_v2 == set(CHANGED)


@needs_evidence
def test_wave_asset_evidence_is_the_five_run_single_action_overlay():
    """The wave asset has no group-0 validation records; its two records copy the
    five-run single-action overlay, with tracking_error_mean in both precision fields."""
    wave = load(FROZEN / "assignments.json")["wave_evidence"]
    overlay_file = ROOT / wave["source"]
    if not overlay_file.exists():
        pytest.skip(f"{wave['source']} not present")
    overlay = load(overlay_file)["skills"][wave["asset_id"]]["trackers"]
    records = load(EVIDENCE)["assets"][wave["asset_id"]]
    assert sorted(records) == wave["trackers"] == ["hact_g1", "holomotion_g1"]
    for tracker, record in records.items():
        error = overlay[tracker]["tracking_error_mean"]
        assert record == {"runs": 5, "successes": 5, "mpjpe_m": error, "velocity_error_mps": error,
                          "source": "single_action_overlay"}


@needs_evidence
def test_wave_overlay_values_decide_no_assignment():
    """Recording the wave records as 3 of 3 runs, or giving both trackers the same
    precision on the wave asset, changes no pick and no deciding criterion."""
    from execution_runtime.tracker.evidence_assignment import AssignmentEvidence, assign_instruction

    committed = load(EVIDENCE)
    wave = load(FROZEN / "assignments.json")["wave_evidence"]["asset_id"]
    assets, tasks = load(FROZEN / "assets.json"), load(FROZEN / "tasks.json")
    instructions = {t["task_id"]: [assets[a]["asset_id"] for a in t["actions"]] for t in tasks}

    def decisions(**wave_fields):
        table = {a: dict(row) for a, row in committed["assets"].items()}
        table[wave] = {t: {**r, **wave_fields} for t, r in table[wave].items()}
        evidence = AssignmentEvidence(table, committed["trackers"])
        picks = {t: assign_instruction(ids, evidence) for t, ids in instructions.items()}
        return {t: (d["tracker"], d["deciding_criterion"]) for t, d in picks.items()}

    paper = decisions()
    assert decisions(runs=3, successes=3) == paper
    assert decisions(mpjpe_m=0.0, velocity_error_mps=0.0) == paper
    wave_tasks = [t for t, ids in instructions.items() if wave in ids]
    assert len(wave_tasks) == 12 and {paper[t][0] for t in wave_tasks} == {"holomotion_g1"}
