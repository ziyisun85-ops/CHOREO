"""Freeze and validate the formal Table 1 ontology and prompt bank."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml

from build_draft_benchmark import validate
from task_plan.skill_registry import SkillRegistry


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "experiments" / "main_table" / "data"
RESULTS = ROOT / "experiments" / "main_table" / "results"
FORMAL_SKILLS = ROOT / "experiments" / "main_table" / "config" / "skills_formal_snapshot.yaml"
NAMES = {
    1: "atomic_prompts.jsonl",
    2: "sequence_2_prompts.jsonl",
    3: "sequence_3_prompts.jsonl",
    5: "sequence_5_prompts.jsonl",
    8: "sequence_8_prompts.jsonl",
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(256 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build() -> dict:
    draft = yaml.safe_load((DATA / "action_ontology_draft.yaml").read_text(encoding="utf-8"))
    rows = draft["actions"]
    readiness_path = RESULTS / "baseline_readiness.json"
    readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
    verified = {
        method
        for method, item in readiness.items()
        if "official_demo_verified" in item["states"]
    }
    for row in rows:
        for method, value in row["method_mapping"].items():
            if method == "choreo" or value is None:
                continue
            required = {"ardy", "sonic"} if method == "ardy_sonic" else {method}
            assert required <= verified, (
                f"unverified baseline mapping must remain null: {method} -> {value}"
            )

    registry_path = FORMAL_SKILLS if FORMAL_SKILLS.exists() else ROOT / "configs" / "skills.yaml"
    registry = SkillRegistry.from_yaml(registry_path)
    planner = registry.planner_actions()
    missing = [row["method_mapping"]["choreo"] for row in rows if row["method_mapping"]["choreo"] not in planner]
    assert not missing, f"formal CHOREO mappings are no longer planner eligible: {missing}"

    ontology = {
        "benchmark_name": "choreo_language_main_table_v1",
        "benchmark_version": 1,
        "status": "formal",
        "mapping_policy": "Only official-demo-verified per-action mappings are non-null.",
        "action_primitive_policy": (
            "Each canonical action is one frozen method action/asset and one evaluator label. "
            "A source clip may contain an internal transition; internal phases are not switch boundaries."
        ),
        "actions": rows,
    }
    ontology_path = DATA / "action_ontology.yaml"
    ontology_path.write_text(yaml.safe_dump(ontology, sort_keys=False, allow_unicode=True), encoding="utf-8")

    banks: dict[int, list[dict]] = {}
    paths: dict[int, Path] = {}
    for length, name in NAMES.items():
        source = DATA / "draft" / name
        target = DATA / name
        shutil.copyfile(source, target)
        paths[length] = target
        banks[length] = read_jsonl(target)
    validation = validate(rows, banks)

    mappings = [
        {
            "canonical_action_id": row["canonical_action_id"],
            "method_mapping": row["method_mapping"],
            "source_evidence": row["source_evidence"],
        }
        for row in rows
    ]
    mappings_path = DATA / "method_mappings.json"
    mappings_path.write_text(json.dumps(mappings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    baseline_hashes = {
        path.name: digest(path)
        for path in sorted((RESULTS / "baseline_manifests").glob("*.json"))
    }
    combined = hashlib.sha256(b"".join(paths[length].read_bytes() for length in NAMES)).hexdigest()
    manifest = {
        "benchmark_name": "choreo_language_main_table_v1",
        "benchmark_version": 1,
        "status": "formal_frozen",
        "ontology_actions": 100,
        "canonical_tasks": 500,
        "prompt_count": 500,
        "episodes_per_integrated_method": 500,
        "attempted_switch_boundaries_per_integrated_method": 1400,
        "prompt_variants_per_task": 1,
        "repetitions": 1,
        "sequence_lengths": list(NAMES),
        "mapping_decision": (
            "OMG is integrated through its verified motion-only interface and frozen semantic "
            "evaluator, so it does not require a finite per-action adapter mapping. Other baselines "
            "without a verified complete interface retain null mappings and report N/A."
        ),
        "composite_review_decision": (
            "Retained one-asset transition/composite-labelled clips as indivisible behavior primitives; "
            "the evaluator assigns one canonical label and no internal switch boundary."
        ),
        "registry_snapshot": {
            "path": str(registry_path.relative_to(ROOT)).replace("\\", "/"),
            "total_actions": len(registry.skills),
            "planner_eligible_actions": len(planner),
            "skills_yaml_sha256": digest(registry_path),
        },
        "validation": validation,
        "sha256": {
            "action_ontology.yaml": digest(ontology_path),
            **{path.name: digest(path) for path in paths.values()},
            "combined_prompt_bank": combined,
            "method_mappings.json": digest(mappings_path),
            "main_table.yaml": digest(ROOT / "experiments" / "main_table" / "config" / "main_table.yaml"),
            "baseline_readiness.json": digest(readiness_path),
        },
        "baseline_manifest_sha256": baseline_hashes,
    }
    manifest_path = DATA / "benchmark_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    (DATA / "formal_review.md").write_text(
        "# Formal Benchmark Review\n\n"
        "The validated draft is frozen unchanged: 100 behavior primitives, 500 canonical tasks, "
        "and one direct-command prompt per task.\n\n"
        "OMG is integrated through its verified motion-only interface and frozen semantic evaluator. "
        "It therefore does not require a finite action-label adapter mapping. Other comparison "
        "baselines remain integration-unavailable and retain null mappings; unavailable methods "
        "report N/A rather than failures.\n\n"
        "Transition- or composite-labelled CHOREO clips are retained as indivisible behavior "
        "primitives because each maps to one frozen action ID and one asset. The evaluator assigns "
        "one semantic label to the complete clip and does not count internal phases as action switches.\n\n"
        "High-risk combat, dynamic, and low-posture actions remain in scope. Their stabilization, "
        "bridge, recovery, and tracker frames are part of the physical evaluation and Fall Rate.\n\n"
        "`gold_action_ids` occur only in evaluator-owned JSONL and are not present in method config "
        "or adapter inputs.\n",
        encoding="utf-8",
    )
    return manifest


def check() -> dict:
    manifest = json.loads((DATA / "benchmark_manifest.json").read_text(encoding="utf-8"))
    ontology = yaml.safe_load((DATA / "action_ontology.yaml").read_text(encoding="utf-8"))
    paths = {length: DATA / name for length, name in NAMES.items()}
    banks = {length: read_jsonl(path) for length, path in paths.items()}
    assert validate(ontology["actions"], banks) == manifest["validation"]
    assert digest(DATA / "action_ontology.yaml") == manifest["sha256"]["action_ontology.yaml"]
    assert all(digest(path) == manifest["sha256"][path.name] for path in paths.values())
    assert digest(DATA / "method_mappings.json") == manifest["sha256"]["method_mappings.json"]
    combined = hashlib.sha256(b"".join(paths[length].read_bytes() for length in NAMES)).hexdigest()
    assert combined == manifest["sha256"]["combined_prompt_bank"]
    registry_path = ROOT / manifest["registry_snapshot"]["path"]
    assert digest(registry_path) == manifest["registry_snapshot"]["skills_yaml_sha256"]
    registry = SkillRegistry.from_yaml(registry_path)
    planner = registry.planner_actions()
    assert all(
        row["method_mapping"]["choreo"] in planner for row in ontology["actions"]
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = check() if args.check else build()
    print(json.dumps({"status": result["status"], "validation": result["validation"], "sha256": result["sha256"]}, indent=2))


if __name__ == "__main__":
    main()
