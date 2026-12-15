import json

from scripts.benchmarks.summarize_multitracker import (
    summarize_pairwise,
    write_pairwise_outputs,
)


def test_pairwise_summary_outputs_route_quality_and_csv(tmp_path):
    (tmp_path / "run_manifest.json").write_text(
        json.dumps(
            {
                "protocol": "multi_tracker_v1",
                "tracker_ids": ["gmt_g1", "sonic_g1"],
                "directed_pairs": [
                    {"source_tracker": "gmt_g1", "target_tracker": "sonic_g1"}
                ],
                "task": {"task_id": "sequence_2_002_v0"},
                "handoff_config_overrides": {
                    "prewarm_steps": 6,
                    "ramp_steps": 6,
                },
            }
        ),
        encoding="utf-8",
    )
    record = {
        "protocol": "multi_tracker_v1",
        "execution_device": "cpu",
        "seed": 20260726,
        "task_id": "sequence_2_002_v0",
        "pair": {"source_tracker": "gmt_g1", "target_tracker": "sonic_g1"},
        "actual_tracker_path": ["gmt_g1", "sonic_g1"],
        "actual_switch_count": 1,
        "sequence_success": True,
        "fall": False,
        "tracker_segment_reports": [
            {
                "executed_tracker": "gmt_g1",
                "attempts": [
                    {
                        "tracker_id": "gmt_g1",
                        "completed": True,
                        "quality_admitted": True,
                        "fell": False,
                        "tracking_error_mean": 0.01,
                        "foot_slip_mean_mps": 0.02,
                    }
                ],
            },
            {
                "executed_tracker": "sonic_g1",
                "switch_requested": True,
                "switch_execution_started": True,
                "switch_executed": True,
                "switch_completed": True,
                "warm_start": {"committed": True, "history_steps": 3},
                "target_joint_limit_projection": {
                    "control_steps": 10,
                    "clipped_control_steps": 2,
                    "clipped_joint_count": 3,
                    "max_correction_rad": 0.04,
                },
                "attempts": [
                    {
                        "tracker_id": "sonic_g1",
                        "completed": True,
                        "quality_admitted": True,
                        "fell": False,
                        "tracking_error_mean": 0.03,
                        "foot_slip_mean_mps": 0.04,
                    }
                ],
            },
        ],
        "boundaries": [
            {
                "source_tracker": "gmt_g1",
                "target_tracker": "sonic_g1",
                "switch_success": True,
                "target_continued": True,
                "target_sustain_success": True,
                "switch_latency_s": 0.2,
                "delta_q_rad": 0.01,
                "delta_qdot_rad_s": 0.02,
                "mean_jerk_rad_s3": 1.0,
                "foot_slip_m_s": 0.03,
                "root_position_jump_m": 0.004,
                "root_velocity_jump_m_s": 0.05,
                "contact_state_change_rate": 0.0,
            }
        ],
    }
    (tmp_path / "raw_pairs.jsonl").write_text(
        json.dumps(record) + "\n", encoding="utf-8"
    )

    summary = summarize_pairwise(tmp_path)
    assert summary["pairwise_coverage"]["expected_pairs"] == 1
    assert summary["outcomes"]["actual_source_target_edges"] == 1
    assert summary["outcomes"]["whole_path_quality_admitted"] == 1
    assert summary["tracker_metrics"]["sonic_g1"]["target_projection_clipped_joint_count"] == 3

    write_pairwise_outputs(tmp_path, summary)
    assert (tmp_path / "results/multi_tracker_pairwise_metrics.json").is_file()
    csv_text = (tmp_path / "results/multi_tracker_pairwise_metrics.csv").read_text(
        encoding="utf-8-sig"
    )
    assert "switch_latency_s" in csv_text
    assert "gmt_g1,sonic_g1" in csv_text
