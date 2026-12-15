# HumaSkill tools

Operational and research utilities live here so `scripts/validation/` contains
only checks called by the project validation suites.

These tools cover asset download/import, Qpos admission, Tracker review,
benchmarking, and transition comparison. They are not run by
`scripts/validate_project.py` and may require external models or datasets.

The current G1 library review page runs locally with:

```bash
MUJOCO_GL=egl third_party/GMR/.venv/bin/python scripts/tools/review_g1_skill_library.py --port 8768
```

It reads every current G1 asset directly from `assets/actions/skills/`, without
grouping by source human or using a frozen asset list. Refresh the library from
the page after new assets arrive. Reference and matching saved GMT poses play
side by side; this performs forward kinematics only, with no policy or physics
rollout. The historical baseline input/trace hashes and checkpoint/model are
checked before showing a trace. Missing or changed evidence stays unverified.

Semantic alignment, tracking fidelity and physical behavior are saved separately
in `outputs/g1_skill_review_current_v1/reviews.jsonl`. Descriptions entered in
the page are review overlays; source assets and admission/registry state remain
unchanged. Previous review history and its Word report remain under
`outputs/unitree_g1_skill_review_v1/`; its verdicts are not imported into this
new review. The page exports current decisions as JSONL and a short issue list.
