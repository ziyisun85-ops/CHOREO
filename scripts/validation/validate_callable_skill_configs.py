"""Validate the authoritative final callable/planner skill configs.

Checks that:
- `configs/final_callable_skills.yaml` and `configs/final_planner_skills.yaml`
  exist and parse;
- every listed skill's SkillMotion entry lives in `skillmotion_library/` and
  loads (schema + finite arrays);
- no stand-transition-failed skill leaks into the planner config;
- the core LLM planner primitives are all present.

Fast, MuJoCo-free structural check. The superseded `validated_*` configs were
archived under archive/superseded_after_final_configs/ once the runtime moved to
the final_* pair as the single source of truth.
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from middle_architecture.skill_motion import load_skillmotion  # noqa: E402

FINAL_CALLABLE_YAML = REPO_ROOT / "configs" / "final_callable_skills.yaml"
FINAL_PLANNER_YAML = REPO_ROOT / "configs" / "final_planner_skills.yaml"
ST_DIR = REPO_ROOT / "outputs" / "stand_transition_validation"

LLM_CORE_PRIMITIVES = [
    "walk_forward",
    "rl_stabilize_stand",
    "diffusion_mdm_wave_right_hand",
    "stable_stand_bridge",
]


def _check_entry(library_root, library_entry):
    motion = load_skillmotion(library_root, library_entry)
    for label, arr in (("qpos", motion.qpos), ("qvel", motion.qvel)):
        if not np.all(np.isfinite(np.asarray(arr))):
            raise AssertionError(f"{library_entry}: non-finite {label}")
    return motion


def main():
    assert FINAL_CALLABLE_YAML.exists(), f"missing {FINAL_CALLABLE_YAML}"
    assert FINAL_PLANNER_YAML.exists(), f"missing {FINAL_PLANNER_YAML}"

    st_summary = json.loads(
        (ST_DIR / "stand_transition_summary.json").read_text(encoding="utf-8")
    )
    st_failed = set(st_summary["failed_skill_ids"])

    fc = yaml.safe_load(FINAL_CALLABLE_YAML.read_text(encoding="utf-8"))
    fp = yaml.safe_load(FINAL_PLANNER_YAML.read_text(encoding="utf-8"))

    fc_skills = fc.get("skills") or {}
    assert fc_skills, "final_callable_skills.yaml has no skills"
    for sid, spec in fc_skills.items():
        assert spec["library_root"] == "skillmotion_library", (
            f"final callable {sid} not in skillmotion_library"
        )
        _check_entry("skillmotion_library", spec["library_entry"])

    fcore = fp.get("core_planner_skills") or {}
    fsem = fp.get("semantic_planner_skills") or {}
    assert fcore, "final_planner_skills.yaml has no core planner skills"
    for sid, spec in {**fcore, **fsem}.items():
        assert sid not in st_failed, f"stand-transition-failed skill in planner: {sid}"
        assert spec["library_root"] == "skillmotion_library", (
            f"final planner {sid} not in skillmotion_library"
        )
        _check_entry("skillmotion_library", spec["library_entry"])

    for name in LLM_CORE_PRIMITIVES:
        assert name in fcore, f"core planner primitive missing from final planner: {name}"

    print(
        f"final_callable_skills.yaml: {len(fc_skills)} skills load + finite OK "
        "(all in skillmotion_library)"
    )
    print(
        f"final_planner_skills.yaml: {len(fcore)} core + {len(fsem)} semantic OK; "
        "no stand-transition-failed skill leaked; core planner primitives present"
    )
    print("Callable skill config validation passed.")


if __name__ == "__main__":
    main()
