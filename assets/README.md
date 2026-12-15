# Digital assets

- `actions/skills/<asset_id>/`: SkillMotion assets. 150 ship with their motion payloads. For the
  2,967 assets derived from AMASS, LAFAN1, the AMASS-retargeted GMT motion library, or restricted/copyleft sources, only
  `metadata.yaml`, `validation_report.json`, `tracker_audit.json` and `admission_report.json`
  ship; their motion payloads are withheld because the dataset licences do not permit
  redistribution.
- `actions/release_manifest.json`: one record per asset (3,217) with its distribution status
  (`public`, `withheld`, `not_in_release`), source, licence basis and the SHA-256 of every
  withheld payload file.
- `robots/g1/`: the Unitree G1 MuJoCo description shared by actions and trackers. Its licence
  terms are unverified; see `THIRD_PARTY_LICENSES`, section A.1.
- `trackers/`: tracker metadata, the compatibility matrix and frozen single-action validation
  evidence. No tracker weights are distributed. Each `configs/trackers/<id>.yaml` names its
  `checkpoint` path and `checkpoint_sha256`; for GMT see `trackers/gmt_g1/README.md`.
- `validation/validate.py`: the asset checks used by `scripts/validate_project.py`.

Every asset records its opaque `asset_id` and planner-facing `action_id` in `metadata.yaml`.
`configs/skills.yaml` is the only action-to-asset registry. The regeneration script described in
the root README (`python scripts/tools/regenerate_withheld_assets.py`) rebuilds withheld payloads
from the original datasets; the README says which recipes were tested and which assets have none.
