"""Cheap pre-screen: rank 2/3-action tasks by boundary difficulty (no physics).

For every frozen Table 1 task, maps gold_action_ids through the ontology and
runs the CHOREO TransitionPlanner on each consecutive pair. Pairs whose direct
boundary is incompatible (planner selects bridge / high direct cost) are the
ones where Direct / Fixed Hermite / Motion Matching are most likely to fail
while CHOREO still succeeds.

Output: outputs/transition_matrix_test/ranked_candidates.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OUT_DIR = Path("outputs/transition_matrix_test")


def main() -> None:
    from demo.demo import _apply_asset_overrides
    from execution_runtime.transition.planner import TransitionPlanner
    from source_adapter.skill import SkillLibraryAdapter
    from task_plan.skill_registry import SkillRegistry

    registry = SkillRegistry.from_yaml(
        REPO_ROOT / "experiments/main_table/config/skills_formal_snapshot.yaml"
    )
    app_demo = yaml.safe_load((REPO_ROOT / "demo/app_config.yaml").read_text(encoding="utf-8"))
    _apply_asset_overrides(
        registry, dict(app_demo.get("demo", {}).get("asset_overrides") or {})
    )
    adapter = SkillLibraryAdapter("assets/actions/skills", registry)
    harness = yaml.safe_load((REPO_ROOT / "configs/harness.yaml").read_text(encoding="utf-8"))
    planner = TransitionPlanner(
        skill_registry=registry,
        motion_adapter=adapter,
        config=harness["transition_planner"],
    )

    ontology = yaml.safe_load(
        (REPO_ROOT / "experiments/main_table/data/action_ontology.yaml").read_text(encoding="utf-8")
    )
    mapping = {item["canonical_action_id"]: item["method_mapping"]["choreo"] for item in ontology["actions"]}

    ranked = []
    for length in (2, 3):
        path = REPO_ROOT / f"experiments/main_table/data/sequence_{length}_prompts.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            task = json.loads(line)
            try:
                action_ids = [mapping[a] for a in task["gold_action_ids"]]
            except KeyError:
                continue
            pairs = []
            usable = True
            for src, tgt in zip(action_ids, action_ids[1:]):
                try:
                    plan = planner.plan_pair(src, tgt)
                except Exception as exc:
                    usable = False
                    pairs.append({"pair": [src, tgt], "error": str(exc)[:80]})
                    break
                diag = dict(plan.diagnostics or {})
                direct = dict(diag.get("direct_match") or {})
                bridges = list(diag.get("selected_transitions") or [])
                pairs.append({
                    "pair": [src, tgt],
                    "decision": plan.decision,
                    "cost": direct.get("total_cost"),
                    "compatible": bool(direct.get("compatible", True)),
                    "n_bridges": len(bridges),
                })
            if not usable or not pairs:
                continue
            costs = [p["cost"] for p in pairs if p["cost"] is not None]
            bridge_pairs = sum(1 for p in pairs if p["n_bridges"] > 0)
            reject_pairs = sum(1 for p in pairs if p["decision"] == "reject")
            ranked.append({
                "task_id": task["task_id"],
                "prompt": task["prompt"],
                "action_ids": action_ids,
                "pairs": pairs,
                "max_cost": max(costs) if costs else 0.0,
                "sum_cost": sum(costs) if costs else 0.0,
                "bridge_pairs": bridge_pairs,
                "reject_pairs": reject_pairs,
                # screening score: prefer bridge-needed boundaries, penalize rejects
                "score": bridge_pairs * 2.0 + (max(costs) if costs else 0.0) - reject_pairs * 5.0,
            })

    ranked.sort(key=lambda r: (-r["bridge_pairs"], -r["max_cost"]))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "ranked_candidates.json"
    out.write_text(json.dumps(ranked, indent=2), encoding="utf-8")
    print(f"{len(ranked)} tasks screened -> {out}")
    print("\nTop 15 (bridge-needed first):")
    for r in ranked[:15]:
        print(
            f"  {r['task_id']:24s} bridges={r['bridge_pairs']} rejects={r['reject_pairs']} "
            f"max_cost={r['max_cost']:.3f}  {r['action_ids']}"
        )


if __name__ == "__main__":
    main()
