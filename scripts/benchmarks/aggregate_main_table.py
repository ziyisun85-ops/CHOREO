"""Validate 500 trials and generate every Table 1 result artifact."""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import random
import shutil
from pathlib import Path
from typing import Any, Callable

import yaml


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/main_table/results"
OUTPUTS = ROOT / "experiments/main_table/outputs"
METHODS = (
    ("textop", "TextOp"),
    ("uniact", "UniAct"),
    ("omg", "OMG"),
    ("ardy_sonic", "ARDY + SONIC"),
    ("from_w1", "FRoM-W1"),
    ("choreo", "CHOREO"),
)
METRICS = (
    ("coverage", "Coverage ↑"),
    ("atomic_e2e", "Atomic E2E-SR ↑"),
    ("semantic", "Semantic SR ↑"),
    ("physical", "Physical SR ↑"),
    ("switch", "Switch SR ↑"),
    ("action_2", "2-Action SR ↑"),
    ("action_3", "3-Action SR ↑"),
    ("action_5", "5-Action SR ↑"),
    ("action_8", "8-Action SR ↑"),
    ("fall_rate", "Fall Rate ↓"),
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def method_raw(method: str, output_roots: dict[str, Path]) -> Path | None:
    output = output_roots.get(method, OUTPUTS / method)
    for path in (
        output / "raw_trials.jsonl",
        output / "workers/formal-s000/raw_trials.jsonl",
    ):
        if path.is_file():
            return path
    worker_raw = sorted((output / "workers").glob("*/raw_trials.jsonl"))
    if len(worker_raw) == 1:
        return worker_raw[0]
    if len(worker_raw) > 1:
        raise ValueError(
            f"ambiguous worker outputs for {method} under {output}: {worker_raw}"
        )
    return None


def parse_output_roots(values: list[str]) -> dict[str, Path]:
    known = {method for method, _ in METHODS}
    roots: dict[str, Path] = {}
    for value in values:
        method, separator, raw_path = value.partition("=")
        if not separator or not method or not raw_path:
            raise ValueError(
                f"invalid --method-output {value!r}; expected METHOD=OUTPUT_DIR"
            )
        if method not in known:
            raise ValueError(f"unknown method in --method-output: {method}")
        if method in roots:
            raise ValueError(f"duplicate --method-output for {method}")
        roots[method] = Path(raw_path).expanduser().resolve()
    return roots


def archive_existing_raw(final_raw: Path, replacement: Path) -> Path | None:
    if not final_raw.is_file() or sha256(final_raw) == sha256(replacement):
        return None
    archive = final_raw.parent / "archive"
    archive.mkdir(parents=True, exist_ok=True)
    destination = archive / f"raw_trials_{sha256(final_raw)}.jsonl"
    if destination.is_file():
        assert sha256(destination) == sha256(final_raw)
    else:
        temporary = destination.with_suffix(".jsonl.tmp")
        shutil.copyfile(final_raw, temporary)
        os.replace(temporary, destination)
    return destination


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(256 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mean(values: list[bool | float]) -> float:
    return sum(float(value) for value in values) / len(values)


def group(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    values: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        values[str(row[key])].append(row)
    return dict(values)


def interval(samples: list[float]) -> tuple[float, float]:
    samples.sort()
    return samples[int(0.025 * (len(samples) - 1))], samples[int(0.975 * (len(samples) - 1))]


def bootstrap_scores(
    scores: dict[str, float],
    rng: random.Random,
    iterations: int,
) -> tuple[float, float]:
    names = sorted(scores)
    samples = [
        mean([scores[rng.choice(names)] for _ in names])
        for _ in range(iterations)
    ]
    return interval(samples)


def bootstrap_switch(
    scores: dict[str, tuple[int, int]],
    rng: random.Random,
    iterations: int,
) -> tuple[float, float]:
    names = sorted(scores)
    samples = []
    for _ in range(iterations):
        chosen = [scores[rng.choice(names)] for _ in names]
        samples.append(
            sum(success for success, _ in chosen)
            / sum(attempts for _, attempts in chosen)
        )
    return interval(samples)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fieldnames,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def validate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    schema = json.loads(
        (ROOT / "experiments/main_table/schemas/raw_trial.schema.json").read_text(
            encoding="utf-8"
        )
    )
    required = set(schema["required"])
    assert len(rows) == 500, f"expected 500 trials, found {len(rows)}"
    assert len({row["trial_key"] for row in rows}) == len(rows)
    assert all(set(row) == required for row in rows)
    counts = collections.Counter(int(row["sequence_length"]) for row in rows)
    assert counts == {1: 100, 2: 100, 3: 100, 5: 100, 8: 100}
    tasks = group(rows, "canonical_task_id")
    assert len(tasks) == 500
    assert all(len(task_rows) == 1 for task_rows in tasks.values())
    assert all(
        collections.Counter(row["prompt_variant_id"] for row in task_rows)
        == {0: 1}
        for task_rows in tasks.values()
    )
    switches = sum(len(row["switch_successes"]) for row in rows)
    assert switches == 1400, switches
    return {"sequence_counts": dict(counts), "canonical_tasks": 500, "switches": switches}


def metrics(rows: list[dict[str, Any]], iterations: int) -> tuple[dict, dict, list, list]:
    atomic = [row for row in rows if row["sequence_length"] == 1]
    atomic_groups = group(atomic, "canonical_task_id")
    multi_groups = group([row for row in rows if row["sequence_length"] > 1], "canonical_task_id")
    all_groups = group(rows, "canonical_task_id")

    atomic_e2e = {
        name: mean([row["e2e_success"] for row in values])
        for name, values in atomic_groups.items()
    }
    atomic_semantic = {
        name: mean([row["semantic_success"] for row in values])
        for name, values in atomic_groups.items()
    }
    atomic_physical = {
        name: mean([row["physical_success"] for row in values])
        for name, values in atomic_groups.items()
    }
    coverage = {name: float(value >= 0.6) for name, value in atomic_e2e.items()}
    sequence_scores = {
        length: {
            name: mean([row["e2e_success"] for row in values])
            for name, values in group(
                [row for row in rows if row["sequence_length"] == length],
                "canonical_task_id",
            ).items()
        }
        for length in (2, 3, 5, 8)
    }
    switch_scores = {
        name: (
            sum(sum(row["switch_successes"]) for row in values),
            sum(len(row["switch_successes"]) for row in values),
        )
        for name, values in multi_groups.items()
    }
    fall_scores = {
        name: mean([row["fall"] for row in values])
        for name, values in all_groups.items()
    }
    points = {
        "coverage": mean(list(coverage.values())),
        "atomic_e2e": mean([row["e2e_success"] for row in atomic]),
        "semantic": mean([row["semantic_success"] for row in atomic]),
        "physical": mean([row["physical_success"] for row in atomic]),
        "switch": (
            sum(success for success, _ in switch_scores.values())
            / sum(attempts for _, attempts in switch_scores.values())
        ),
        **{
            f"action_{length}": mean([
                row["e2e_success"] for row in rows if row["sequence_length"] == length
            ])
            for length in (2, 3, 5, 8)
        },
        "fall_rate": mean([row["fall"] for row in rows]),
    }
    rng = random.Random(20260727)
    score_maps = {
        "coverage": coverage,
        "atomic_e2e": atomic_e2e,
        "semantic": atomic_semantic,
        "physical": atomic_physical,
        **{f"action_{length}": values for length, values in sequence_scores.items()},
        "fall_rate": fall_scores,
    }
    confidence = {
        name: bootstrap_scores(values, rng, iterations)
        for name, values in score_maps.items()
    }
    confidence["switch"] = bootstrap_switch(switch_scores, rng, iterations)

    per_action = []
    for name in sorted(atomic_groups):
        values = atomic_groups[name]
        gold = values[0]["gold_action_ids"][0]
        per_action.append({
            "canonical_task_id": name,
            "canonical_action_id": gold,
            "trials": len(values),
            "semantic_sr": mean([row["semantic_success"] for row in values]),
            "physical_sr": mean([row["physical_success"] for row in values]),
            "e2e_sr": atomic_e2e[name],
            "covered_at_0_6": int(coverage[name]),
        })
    per_sequence = []
    for name in sorted(multi_groups):
        values = multi_groups[name]
        per_sequence.append({
            "canonical_task_id": name,
            "sequence_length": values[0]["sequence_length"],
            "gold_action_ids": "|".join(values[0]["gold_action_ids"]),
            "trials": len(values),
            "semantic_sr": mean([row["semantic_success"] for row in values]),
            "physical_sr": mean([row["physical_success"] for row in values]),
            "e2e_sr": mean([row["e2e_success"] for row in values]),
            "switch_successes": sum(sum(row["switch_successes"]) for row in values),
            "switch_attempts": sum(len(row["switch_successes"]) for row in values),
            "falls": sum(row["fall"] for row in values),
        })
    return points, confidence, per_action, per_sequence


def self_check() -> None:
    assert mean([True, False, True, True, False]) == 0.6
    assert mean([0.5, 1.0]) == 0.75
    rng = random.Random(1)
    low, high = bootstrap_scores({"a": 0.0, "b": 1.0}, rng, 1000)
    assert 0.0 <= low <= 0.5 <= high <= 1.0
    low, high = bootstrap_switch({"a": (1, 2), "b": (3, 6)}, rng, 1000)
    assert low == high == 0.5
    synthetic = [
        {
            "canonical_task_id": "atomic",
            "sequence_length": 1,
            "prompt_variant_id": 0,
            "e2e_success": success,
            "semantic_success": variant != 2,
            "physical_success": variant != 1,
            "switch_successes": [],
            "fall": False,
            "gold_action_ids": ["stand_still"],
        }
        for variant, success in enumerate((True, True, False))
    ]
    synthetic.extend([
        {
            "canonical_task_id": f"sequence_{length}",
            "sequence_length": length,
            "prompt_variant_id": 0,
            "e2e_success": e2e,
            "semantic_success": True,
            "physical_success": e2e,
            "switch_successes": switches,
            "fall": length == 8,
            "gold_action_ids": ["stand_still"] * length,
        }
        for length, e2e, switches in (
            (2, True, [True]),
            (3, False, [True, False]),
            (5, True, [True, True, True, True]),
            (8, False, [False] * 7),
        )
    ])
    points, _, _, _ = metrics(synthetic, 100)
    assert points["coverage"] == 1.0
    assert points["atomic_e2e"] == 2 / 3
    assert points["semantic"] == 2 / 3
    assert points["physical"] == 2 / 3
    assert points["switch"] == 6 / 14
    assert [points[f"action_{length}"] for length in (2, 3, 5, 8)] == [1, 0, 1, 0]
    assert points["fall_rate"] == 1 / 7


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    parser.add_argument(
        "--method-output",
        action="append",
        default=[],
        metavar="METHOD=OUTPUT_DIR",
        help="select a non-default preserved output directory for a method",
    )
    args = parser.parse_args()
    self_check()
    benchmark_config = yaml.safe_load(
        (ROOT / "experiments/main_table/config/main_table.yaml").read_text(
            encoding="utf-8"
        )
    )
    previous_summary = {}
    previous_summary_path = RESULTS / "main_table_metrics.json"
    if previous_summary_path.is_file():
        previous_summary = json.loads(
            previous_summary_path.read_text(encoding="utf-8")
        )
    output_roots = parse_output_roots(args.method_output)
    integrated: dict[str, dict[str, Any]] = {}
    for method, display in METHODS:
        source_root = output_roots.get(method, OUTPUTS / method)
        source = method_raw(method, output_roots)
        if source is None:
            continue
        rows = read_jsonl(source)
        if len(rows) != 500:
            continue
        validation = validate(rows)
        points, confidence, per_action, per_sequence = metrics(
            rows, args.bootstrap_iterations
        )
        final_raw = OUTPUTS / method / "raw_trials.jsonl"
        archived_raw = None
        if source != final_raw:
            archived_raw = archive_existing_raw(final_raw, source)
            if archived_raw is None:
                previous_archive = (
                    previous_summary.get("methods", {})
                    .get(method, {})
                    .get("archived_previous_raw_trials")
                )
                if previous_archive and (ROOT / previous_archive).is_file():
                    archived_raw = ROOT / previous_archive
                elif archived_raw is None:
                    candidates = sorted(
                        (final_raw.parent / "archive").glob("raw_trials_*.jsonl")
                    )
                    if len(candidates) == 1 and sha256(candidates[0]) != sha256(source):
                        archived_raw = candidates[0]
            temporary = final_raw.with_suffix(".jsonl.tmp")
            shutil.copyfile(source, temporary)
            os.replace(temporary, final_raw)
        for row in per_action:
            row["method"] = display
        for row in per_sequence:
            row["method"] = display
        integrated[method] = {
            "display": display,
            "raw": final_raw,
            "source_raw": source,
            "source_root": source_root,
            "archived_raw": archived_raw,
            "validation": validation,
            "points": points,
            "confidence": confidence,
            "per_action": per_action,
            "per_sequence": per_sequence,
            "rows": rows,
        }
    assert "choreo" in integrated, "CHOREO does not have 500 valid trials"

    table_rows = []
    for method, display in METHODS:
        result = integrated.get(method)
        row = {"Method": display}
        for key, label in METRICS:
            row[label] = f"{100 * result['points'][key]:.1f}" if result else "N/A"
        table_rows.append(row)
    table_fields = ["Method", *[label for _, label in METRICS]]
    write_csv(RESULTS / "table1_main_results.csv", table_fields, table_rows)

    ci_rows = []
    for result in integrated.values():
        for key, label in METRICS:
            ci_rows.append({
                "method": result["display"],
                "metric": label,
                "point_percent": f"{100 * result['points'][key]:.6f}",
                "lower_95_percent": f"{100 * result['confidence'][key][0]:.6f}",
                "upper_95_percent": f"{100 * result['confidence'][key][1]:.6f}",
                "bootstrap_unit": (
                    "400 canonical multi-action sequences"
                    if key == "switch"
                    else "500 canonical tasks"
                    if key == "fall_rate"
                    else "100 canonical tasks"
                ),
                "iterations": args.bootstrap_iterations,
            })
    write_csv(
        RESULTS / "table1_confidence_intervals.csv",
        list(ci_rows[0]),
        ci_rows,
    )
    per_action = [
        row for result in integrated.values() for row in result["per_action"]
    ]
    per_sequence = [
        row for result in integrated.values() for row in result["per_sequence"]
    ]
    write_csv(RESULTS / "per_action_results.csv", list(per_action[0]), per_action)
    write_csv(
        RESULTS / "per_sequence_results.csv", list(per_sequence[0]), per_sequence
    )

    failure_rows = []
    for method, display in METHODS:
        result = integrated.get(method)
        if result is None:
            failure_rows.append({
                "method": display,
                "category": "integration_unavailable",
                "count": "",
                "rate": "",
                "status": "N/A",
            })
            continue
        failure_counts = collections.Counter(
            row["failure_category"] or "success" for row in result["rows"]
        )
        failure_rows.extend({
            "method": display,
            "category": category,
            "count": count,
            "rate": f"{count / len(result['rows']):.8f}",
            "status": "integrated",
        } for category, count in sorted(failure_counts.items()))
    write_csv(
        RESULTS / "failure_breakdown.csv", list(failure_rows[0]), failure_rows
    )

    markdown = [
        "# Table 1: Overall Language-Conditioned Humanoid Capability",
        "",
        "| " + " | ".join(table_fields) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(table_fields) - 1)) + "|",
        *[
            "| " + " | ".join(row[field] for field in table_fields) + " |"
            for row in table_rows
        ],
        "",
        "Values are percentages. N/A means the official released method has no complete "
        "500-trial result; see `baseline_readiness.json` for the recorded blocker.",
    ]
    (RESULTS / "table1_main_results.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    column_spec = "l" + "r" * (len(table_fields) - 1)
    latex = [
        "\\begin{tabular}{" + column_spec + "}",
        "\\toprule",
        " & ".join(field.replace("↑", "$\\uparrow$").replace("↓", "$\\downarrow$") for field in table_fields) + " \\\\",
        "\\midrule",
        *[
            " & ".join(row[field] for field in table_fields) + " \\\\"
            for row in table_rows
        ],
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (RESULTS / "table1_main_results.tex").write_text(
        "\n".join(latex) + "\n", encoding="utf-8"
    )
    summary = {
        "methods": {
            method: {
                "raw_trials": str(result["raw"].relative_to(ROOT)).replace("\\", "/"),
                "raw_trials_sha256": sha256(result["raw"]),
                "selected_source_output_root": str(
                    result["source_root"].relative_to(ROOT)
                ).replace("\\", "/"),
                "selected_source_raw_trials": str(
                    result["source_raw"].relative_to(ROOT)
                ).replace("\\", "/"),
                "selected_source_raw_trials_sha256": sha256(result["source_raw"]),
                "archived_previous_raw_trials": (
                    str(result["archived_raw"].relative_to(ROOT)).replace("\\", "/")
                    if result["archived_raw"] is not None
                    else None
                ),
                "validation": result["validation"],
                "metrics": result["points"],
                "confidence_intervals": {
                    key: {"lower": value[0], "upper": value[1]}
                    for key, value in result["confidence"].items()
                },
            }
            for method, result in integrated.items()
        },
        "bootstrap_iterations": args.bootstrap_iterations,
        "n_a_methods": [display for method, display in METHODS if method not in integrated],
        "device": "cpu",
        "max_parallel_benchmark_workers": 1,
        "test_time_gradient_updates": 0,
        "temperature_zero_plan_cache": bool(
            benchmark_config["execution"][
                "cache_temperature_zero_plans_across_repetitions"
            ]
        ),
    }
    (RESULTS / "main_table_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS / "experiment_summary.md").write_text(
        "\n".join([
            "# Table 1 Experiment Summary",
            "",
            f"- Integrated methods: {', '.join(result['display'] for result in integrated.values())}",
            f"- Complete raw trials: {500 * len(integrated)}",
            f"- Attempted switch boundaries: {1400 * len(integrated)}",
            "- Benchmark worker count: 1",
            "- Test-time gradient updates: 0",
            "- Each canonical task was represented once in the final 500-trial evaluation.",
            "- Incomplete comparison baselines remain N/A for the blockers in `baseline_readiness.json`.",
        ]) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
