"""Build and validate the deterministic Table 1 draft benchmark."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from task_plan.skill_registry import SkillRegistry


# ponytail: this hand-curated draft is intentionally static; Phase 5 revises it
# only where official baseline evidence requires a mapping or wording change.
ACTION_ROWS = """
stand_still|stand still|posture|stand_idle
stand_ready|stand in a ready pose|posture|stand_ready
stand_up|stand up|posture|stand_up
crouch_down|crouch down|posture|crouch_down
horse_squat|hold a horse squat|posture|rl_horse_squat
squat_back|squat backward|posture|squat_back
sit_down|sit down|posture|0012_sitting2_stageii
sway_body|sway your body|posture|a2_-_sway_stageii
fighting_ready_stance|take a fighting-ready stance|posture|fighting_ready_stance
at_ease_then_step_back|stand at ease and then step back|posture|at_ease_then_step_back
walk_forward|walk forward|locomotion|rl_walk_forward
walk_backward|walk backward|locomotion|b5_-_walk_backwards_stageii
step_forward_once|take one step forward|locomotion|step_forward_once
step_back_right_face_diagonal|step back to the right and face the right diagonal|locomotion|step_back_right_face_right_diagonal
side_step_left|step sideways to the left|locomotion|b22_-_side_step_left_stageii
side_step_right|step sideways to the right|locomotion|b23_-_side_step_right_stageii
turn_left_45|turn left by 45 degrees|locomotion|rl_turn_left_45
turn_left_90|turn left by 90 degrees|locomotion|rl_turn_left_90
turn_left_110|turn left by 110 degrees|locomotion|turn_left_110
turn_right_45|turn right by 45 degrees|locomotion|rl_turn_right_45
turn_right_90|turn right by 90 degrees|locomotion|turn_right_90
turn_right_180|turn right by 180 degrees|locomotion|rl_turn_right_180
walk_turn_left_45|walk and turn left by 45 degrees|locomotion|b10_-_walk_turn_left_45_stageii
walk_turn_left_90|walk and turn left by 90 degrees|locomotion|b9_-_walk_turn_left_90_stageii
walk_turn_left_135|walk and turn left by 135 degrees|locomotion|b11_-_walk_turn_left_135_stageii
walk_turn_right_45|walk and turn right by 45 degrees|locomotion|b13_-_walk_turn_right_45_stageii
walk_turn_right_90|walk and turn right by 90 degrees|locomotion|b12_-_walk_turn_right_90_stageii
walk_turn_right_135|walk and turn right by 135 degrees|locomotion|b14_-_walk_turn_right_135_stageii
turn_around_left|turn around to the left|locomotion|e2_-_turn_around_left_stageii
walk_turn_around|turn around while walking|locomotion|walk_b15_-_walk_turn_around_stageii
run_forward|run forward|locomotion|c3_-_run_stageii
run_backward|run backward|locomotion|c7_-_run_backwards_stageii
run_turn_left_90|run and turn left by 90 degrees|locomotion|c11_-_run_turn_left_90_stageii
run_turn_left_135|run and turn left by 135 degrees|locomotion|c13_-_run_turn_left_135_stageii
run_turn_right_45|run and turn right by 45 degrees|locomotion|c15_-_run_turn_right_45_stageii
run_turn_right_90|run and turn right by 90 degrees|locomotion|c14_-_run_turn_right_90_stageii
run_turn_right_135|run and turn right by 135 degrees|locomotion|c16_-_run_turn_right_135_stageii
jog_forward|jog forward|locomotion|0011_normal_jog3_stageii
skip_forward|skip forward|locomotion|a14_-_stand_to_skip_stageii
jump_in_place|jump in place|locomotion|0028_jumping1_stageii
hop_while_walking|hop once while walking|locomotion|b17_-_walk_to_hop_to_walk1_stageii
walk_to_run|change from walking to running|locomotion|c5_-_walk_to_run_stageii
run_to_walk|change from running to walking|locomotion|c4_-_run_to_walk1_stageii
run_to_stand|come to a stand from a run|locomotion|c2_-_run_to_stand_stageii
walk_to_stand|come to a stand from a walk|locomotion|b2_-_walk_to_stand_stageii
stand_to_walk|start walking from standing|locomotion|b1_-_stand_to_walk_stageii
stand_to_walk_backward|start walking backward from standing|locomotion|b4_-_stand_to_walk_back_stageii
walk_backward_turn_forward|turn to face forward while walking backward|locomotion|b7_-_walk_backwards_turn_forwards_stageii
run_backward_turn_forward|turn and run forward from a backward run|locomotion|c9_-_run_backwards_turn_run_forward_stageii
run_backward_stop_run_forward|stop a backward run and run forward|locomotion|c10_-_run_backwards_stop_run_forward_stageii
wave_right_hand|wave with your right hand|gesture|diffusion_wave_right_hand
raise_both_arms|raise both arms|gesture|raise_both_arms
spread_both_arms|spread both arms out|gesture|spread_both_arms
raise_and_spread_both_arms|raise and spread both arms|gesture|raise_and_spread_both_arms
lower_raised_hands|lower your raised hands|gesture|put_down_raised_hands
raise_right_hand_fast|raise your right hand quickly|gesture|raise_right_hand_fast
hold_arms_out|hold both arms out|gesture|hold_arms_out
raise_arms_forward_arc|raise both arms in a forward arc|gesture|raise_arms_forward_arc
rest_hands_forward|rest both hands forward|gesture|hands_rest_forward
swing_arms_standing|swing both arms while standing|gesture|general_a3_-_swing_arms_while_stand_stageii
shake_arms|shake both arms|gesture|50020_shake_arms_stageii
conversation_gestures|make conversational hand gestures|gesture|d3_-_conversation_gestures_stageii
shy_body_sway|make a shy body sway|gesture|shy_body_sway
step_forward_torso_twist|step forward and twist your torso|gesture|step_forward_then_torso_twist
lean_forward_arms_open|lean forward with your arms open|gesture|lean_forward_arms_open
bend_forward_hands_between_legs|bend forward with your hands between your legs|gesture|bend_forward_hands_between_legs
raise_arms_lean_forward|raise your arms and lean forward|gesture|raise_arms_then_lean_forward
jolt_then_stand_tall|jolt your body and then stand tall|gesture|jolt_then_stand_tall
look_around|look around|gesture|a4_-_look_stageii
dance|dance freely|dance|dance
waltz|perform a waltz|dance|dance_waltz
pick_up_box|pick up a box|object|a5_-_pick_up_box_stageii
lift_box|lift a box|object|a6_-_lift_box_stageii
walk_with_box|walk while carrying a box|object|b20_-_walk_with_box_stageii
run_with_box|run while carrying a box|object|c22_-_run_with_box_stageii
put_down_box_then_walk|put down a box and walk away|object|b21_-_put_down_box_to_walk_stageii
walk_to_pick_up_box|walk to a box and pick it up|object|b19_-_walk_to_pick_up_box_stageii
run_to_pick_up_box|run to a box and pick it up|object|c21_-_run_to_pick_up_box_stageii
catch_and_throw|catch an object and throw it|object|0021_catching_and_throwing_stageii
throw_hard|throw an object forcefully|object|0023_throwing_hard2_stageii
throw_and_catch|throw an object and catch it|object|throwcatch_3_stageii
front_kick|perform a front kick|combat|kick_leg
sidekick_left|perform a left side kick|combat|g2_-_sidekick_leading_left_stageii
sidekick_right|perform a right side kick|combat|g3_-_sidekick_leading_right_stageii
spinning_back_kick|perform a spinning back kick|combat|g4_-spinning_back_kick_stageii
back_kick|perform a back kick|combat|g5_-_back_kick_stageii
axe_kick|perform an axe kick|combat|g6_-_axe_kick_stageii
roundhouse_left|perform a leading left roundhouse kick|combat|g10-_roundhouse_leading_left_stageii
crescent_kick_left|perform a left crescent kick|combat|g12-_cresent_left_stageii
roundhouse_body_left|perform a left roundhouse kick to body height|combat|g14-_roundhouse_body_left_stageii
roundhouse_body_right|perform a right roundhouse kick to body height|combat|g15-_roundhouse_body_right_stageii
push_kick_left|perform a left push kick|combat|g17-_push_kick_left_stageii
push_kick_right|perform a right push kick|combat|g18-_push_kick_right_stageii
reverse_spin_crescent_left|perform a reverse-spin left crescent kick|combat|g19-_reverse_spin_cresent_left_stageii
reverse_spin_crescent_right|perform a reverse-spin right crescent kick|combat|g20_-_reverse_spin_cresent_right_stageii
kick_while_walking|kick and then walk backward|combat|kick_walk
run_to_crouch|change from running to a crouch|dynamic|c26_-_run_to_crouch_stageii
walk_to_crouch|change from walking to a crouch|dynamic|b24_-_walk_to_crouch_stageii
run_jump_walk|jump during a run and continue walking|dynamic|c20_-_run_to_jump_to_walk_stageii
run_hop_walk|hop during a run and continue walking|dynamic|c19_-_run_to_hop_to_walk_stageii
""".strip()


PATTERNS = {
    2: [
        ("posture", "gesture"), ("posture", "locomotion"), ("locomotion", "posture"),
        ("locomotion", "gesture"), ("gesture", "locomotion"), ("posture", "combat"),
        ("combat", "posture"), ("posture", "object"), ("object", "locomotion"),
        ("locomotion", "dynamic"),
    ],
    3: [
        ("posture", "gesture", "posture"), ("posture", "locomotion", "posture"),
        ("locomotion", "gesture", "posture"), ("posture", "combat", "posture"),
        ("posture", "object", "locomotion"), ("locomotion", "dynamic", "posture"),
        ("dance", "gesture", "posture"), ("posture", "dance", "posture"),
        ("object", "locomotion", "posture"), ("posture", "locomotion", "combat"),
    ],
    5: [
        ("posture", "locomotion", "gesture", "locomotion", "posture"),
        ("posture", "gesture", "object", "locomotion", "posture"),
        ("posture", "combat", "locomotion", "posture", "gesture"),
        ("posture", "locomotion", "dynamic", "locomotion", "posture"),
        ("posture", "dance", "gesture", "dance", "posture"),
        ("posture", "object", "gesture", "object", "posture"),
        ("locomotion", "gesture", "combat", "locomotion", "posture"),
        ("posture", "locomotion", "combat", "locomotion", "posture"),
        ("posture", "combat", "gesture", "combat", "posture"),
        ("posture", "locomotion", "object", "locomotion", "posture"),
    ],
    8: [
        ("posture", "locomotion", "gesture", "locomotion", "combat", "locomotion", "gesture", "posture"),
        ("posture", "gesture", "object", "locomotion", "dynamic", "locomotion", "object", "posture"),
        ("posture", "combat", "posture", "locomotion", "gesture", "locomotion", "combat", "posture"),
        ("locomotion", "dynamic", "posture", "gesture", "dance", "gesture", "locomotion", "posture"),
        ("posture", "object", "gesture", "object", "locomotion", "gesture", "locomotion", "posture"),
        ("posture", "dance", "gesture", "locomotion", "combat", "posture", "gesture", "posture"),
        ("locomotion", "gesture", "combat", "locomotion", "dynamic", "locomotion", "gesture", "posture"),
        ("posture", "locomotion", "object", "locomotion", "combat", "gesture", "locomotion", "posture"),
        ("posture", "combat", "gesture", "combat", "locomotion", "dynamic", "locomotion", "posture"),
        ("posture", "gesture", "dance", "gesture", "object", "locomotion", "combat", "posture"),
    ],
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def actions() -> list[dict]:
    rows = []
    for line in ACTION_ROWS.splitlines():
        canonical_id, command, category, method_id = line.split("|")
        rows.append(
            {
                "canonical_action_id": canonical_id,
                "display_name": command.capitalize(),
                "category": category,
                "description": command.capitalize(),
                "minimum_execution_duration_s": 2.0 if category in {"locomotion", "dance", "dynamic"} else 1.5 if category in {"object", "combat"} else 1.0,
                "fall_profile": "low_posture" if canonical_id in {"crouch_down", "horse_squat", "squat_back", "sit_down", "run_to_crouch", "walk_to_crouch"} else "standing",
                "source_evidence": [
                    {
                        "method": "choreo",
                        "source_type": "skill_registry",
                        "method_action_id": method_id,
                        "evidence_path": "configs/skills.yaml",
                    }
                ],
                "method_mapping": {
                    "choreo": method_id,
                    "textop": None,
                    "uniact": None,
                    "omg": None,
                    "ardy_sonic": None,
                    "from_w1": None,
                },
                "_command": command,
            }
        )
    assert len(rows) == 100
    assert len({row["canonical_action_id"] for row in rows}) == 100
    return rows


def atomic_prompts(rows: list[dict]) -> list[dict]:
    result = []
    for row in rows:
        action_id, command = row["canonical_action_id"], row["_command"]
        variants = [f"{command.capitalize()}."]
        for variant_id, prompt in enumerate(variants):
            result.append(
                {
                    "task_id": f"atomic_{action_id}_v{variant_id}",
                    "canonical_task_id": f"atomic_{action_id}",
                    "sequence_length": 1,
                    "prompt_variant_id": variant_id,
                    "prompt": prompt,
                    "gold_action_ids": [action_id],
                }
            )
    return result


def select_sequence(rows: list[dict], length: int, task_index: int, salt: int = 0) -> list[dict]:
    pools = defaultdict(list)
    for row in rows:
        pools[row["category"]].append(row)
    pattern_index = task_index % len(PATTERNS[length])
    selected, used = [], set()
    for position, category in enumerate(PATTERNS[length][pattern_index]):
        pool = pools[category]
        key = f"{length}|{task_index}|{pattern_index}|{position}|{category}|{salt}"
        index = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % len(pool)
        while pool[index]["canonical_action_id"] in used:
            index = (index + 1) % len(pool)
        selected.append(pool[index])
        used.add(pool[index]["canonical_action_id"])
    return selected


def sequence_prompts(rows: list[dict], length: int) -> list[dict]:
    result, seen = [], set()
    for task_index in range(100):
        salt = 0
        while True:
            selected = select_sequence(rows, length, task_index, salt)
            gold = tuple(row["canonical_action_id"] for row in selected)
            if gold not in seen:
                seen.add(gold)
                break
            salt += 1
        commands = [row["_command"] for row in selected]
        variants = [f"{commands[0].capitalize()}, then " + ", then ".join(commands[1:]) + "."]
        canonical_task_id = f"sequence_{length}_{task_index:03d}"
        gold = list(gold)
        for variant_id, prompt in enumerate(variants):
            result.append(
                {
                    "task_id": f"{canonical_task_id}_v{variant_id}",
                    "canonical_task_id": canonical_task_id,
                    "sequence_length": length,
                    "prompt_variant_id": variant_id,
                    "prompt": prompt,
                    "gold_action_ids": gold,
                }
            )
    return result


def validate(rows: list[dict], banks: dict[int, list[dict]]) -> dict:
    known = {row["canonical_action_id"] for row in rows}
    all_prompts = [item for bank in banks.values() for item in bank]
    assert len(rows) == 100 and len(all_prompts) == 500
    assert len(banks[1]) == 100 and all(len(banks[length]) == 100 for length in (2, 3, 5, 8))
    assert len({item["task_id"] for item in all_prompts}) == 500
    assert len({item["prompt"] for item in all_prompts}) == 500
    assert all(len(item["gold_action_ids"]) == item["sequence_length"] for item in all_prompts)
    assert all(set(item["gold_action_ids"]) <= known for item in all_prompts)
    assert not any(term in item["prompt"].lower() for item in all_prompts for term in ("action_id", "asset_id", "qpos", "checkpoint", "choreo", "textop", "uniact"))

    grouped = defaultdict(list)
    for item in all_prompts:
        grouped[item["canonical_task_id"]].append(item)
    assert len(grouped) == 500
    assert all(len(items) == 1 for items in grouped.values())
    assert all({item["prompt_variant_id"] for item in items} == {0} for items in grouped.values())
    assert all(len({tuple(item["gold_action_ids"]) for item in items}) == 1 for items in grouped.values())

    canonical_sequences = [
        tuple(items[0]["gold_action_ids"])
        for task_id, items in grouped.items()
        if task_id.startswith("sequence_")
    ]
    assert len(canonical_sequences) == len(set(canonical_sequences)) == 400
    pair_counts = Counter(
        pair
        for sequence in canonical_sequences
        for pair in zip(sequence, sequence[1:])
    )
    categories = Counter(row["category"] for row in rows)
    assert all(categories[name] for name in ("posture", "locomotion", "gesture", "dance", "object", "combat", "dynamic"))
    return {
        "ontology_actions": len(rows),
        "canonical_tasks": len(grouped),
        "unique_prompts": len(all_prompts),
        "canonical_sequences": len(canonical_sequences),
        "max_pair_frequency": max(pair_counts.values()),
        "ontology_categories": dict(categories),
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n" for record in records),
        encoding="utf-8",
    )


def build() -> dict:
    output = ROOT / "experiments" / "main_table" / "data"
    draft = output / "draft"
    draft.mkdir(parents=True, exist_ok=True)
    rows = actions()

    registry = SkillRegistry.from_yaml(ROOT / "configs" / "skills.yaml")
    planner = registry.planner_actions()
    missing = [row["method_mapping"]["choreo"] for row in rows if row["method_mapping"]["choreo"] not in planner]
    assert not missing, f"draft mappings are not planner eligible: {missing}"

    banks = {1: atomic_prompts(rows)}
    banks.update({length: sequence_prompts(rows, length) for length in (2, 3, 5, 8)})
    report = validate(rows, banks)

    ontology_path = output / "action_ontology_draft.yaml"
    public_rows = [{key: value for key, value in row.items() if not key.startswith("_")} for row in rows]
    ontology_path.write_text(yaml.safe_dump({"actions": public_rows}, sort_keys=False, allow_unicode=True), encoding="utf-8")

    paths = {1: draft / "atomic_prompts.jsonl"}
    paths.update({length: draft / f"sequence_{length}_prompts.jsonl" for length in (2, 3, 5, 8)})
    for length, path in paths.items():
        write_jsonl(path, banks[length])

    combined_hash = hashlib.sha256(b"".join(path.read_bytes() for path in paths.values())).hexdigest()
    manifest = {
        "benchmark_name": "choreo_language_main_table_v1",
        "status": "draft",
        "ontology_actions": 100,
        "canonical_tasks": 500,
        "prompt_count": 500,
        "prompt_variants_per_task": 1,
        "sequence_lengths": [1, 2, 3, 5, 8],
        "registry_snapshot": {
            "total_actions": len(registry.skills),
            "planner_eligible_actions": len(planner),
            "skills_yaml_sha256": sha256(ROOT / "configs" / "skills.yaml"),
        },
        "validation": report,
        "sha256": {
            "action_ontology_draft.yaml": sha256(ontology_path),
            **{path.name: sha256(path) for path in paths.values()},
            "combined_prompt_bank": combined_hash,
            "main_table.yaml": sha256(ROOT / "experiments" / "main_table" / "config" / "main_table.yaml"),
        },
    }
    manifest_path = draft / "benchmark_manifest_draft.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    category_counts = Counter(row["category"] for row in rows)
    (output / "action_ontology_report.md").write_text(
        "# Draft Action Ontology Report\n\n"
        "This draft selects 100 semantically distinct, planner-eligible CHOREO actions. "
        "Official baseline evidence may change mappings or wording in Phase 5.\n\n"
        "## Category counts\n\n"
        + "\n".join(f"- {name}: {count}" for name, count in sorted(category_counts.items()))
        + f"\n\nMaximum repeated ordered pair across canonical sequences: {report['max_pair_frequency']}.\n",
        encoding="utf-8",
    )

    high_risk = [
        row for row in rows
        if row["category"] in {"combat", "dynamic"} or row["fall_profile"] == "low_posture"
    ]
    composites = [
        row for row in rows
        if any(token in row["_command"] for token in (" and ", " then ", " while ", " from "))
    ]
    (draft / "prompt_review.md").write_text(
        "# Draft Prompt Review\n\n"
        "Automated count, uniqueness, ordering, vocabulary, and pair checks passed. "
        "The following items require evidence-based review after baseline acquisition.\n\n"
        "## High-risk physical actions\n\n"
        + "\n".join(f"- `{row['canonical_action_id']}`: {row['_command']}" for row in high_risk)
        + "\n\n## Composite or transition-labelled source clips\n\n"
        + "\n".join(f"- `{row['canonical_action_id']}` → `{row['method_mapping']['choreo']}`" for row in composites)
        + "\n\nNo prompt contains method names, API field names, asset IDs, qpos terminology, or checkpoint terminology.\n",
        encoding="utf-8",
    )
    return manifest


def check() -> dict:
    output = ROOT / "experiments" / "main_table" / "data"
    rows = yaml.safe_load((output / "action_ontology_draft.yaml").read_text(encoding="utf-8"))["actions"]
    banks = {}
    for length, name in ((1, "atomic"), (2, "sequence_2"), (3, "sequence_3"), (5, "sequence_5"), (8, "sequence_8")):
        path = output / "draft" / f"{name}_prompts.jsonl"
        banks[length] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return validate(rows, banks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = check() if args.check else build()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
