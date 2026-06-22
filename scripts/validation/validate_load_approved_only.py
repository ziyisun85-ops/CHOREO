"""Validate curated+generated skill config loading ignores pending/rejected."""
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml

from task_plan.skill_registry import load_active_planner_skills


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        curated = root / "curated.yaml"
        generated = root / "generated.yaml"
        (root / "generated_motions" / "pending" / "pending_skill").mkdir(parents=True)
        curated.write_text(
            yaml.safe_dump(
                {
                    "library_root": "skillmotion_library",
                    "core_planner_skills": {
                        "curated_skill": {"library_entry": "curated_entry", "fps": 30.0}
                    },
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        generated.write_text(
            yaml.safe_dump(
                {
                    "library_root": str(root / "approved"),
                    "skills": {
                        "generated_skill": {
                            "library_entry": "generated_skill",
                            "library_root": str(root / "approved"),
                            "fps": 50.0,
                        }
                    },
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        registry = load_active_planner_skills(curated, generated)
        assert registry.has("curated_skill")
        assert registry.has("generated_skill")
        assert not registry.has("pending_skill")
        assert registry.get("generated_skill").library_root == str(root / "approved")
    print("Approved-only loader validation passed.")


if __name__ == "__main__":
    main()
