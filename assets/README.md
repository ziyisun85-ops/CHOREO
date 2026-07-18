# Digital assets

- `actions/`: trackable Skill assets, raw inputs, candidates, and action-generation models.
- `robots/`: robot descriptions shared by actions and trackers.
- `trackers/`: tracker checkpoints only; robot XML and meshes are not duplicated here.

Every formal action asset lives at `actions/skills/<asset_id>/` and records both its opaque
`asset_id` and planner-facing `action_id` in `metadata.yaml`. `configs/skills.yaml` is the
only action-to-source registry.
