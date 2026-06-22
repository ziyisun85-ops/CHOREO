# External Policies (downloaded model checkpoints)

Landing area for **downloaded** external policy checkpoints that CHOREO rolls
out into SkillMotion. As of the 2026-06-13 discovery pass this is empty — see
[`manifest.yaml`](manifest.yaml) and the full discovery record in
[`../../external/motion_sources/`](../../external/motion_sources/).

Distinction from `external/motion_sources/`:

- `external/motion_sources/` — the discovery record (manifest + README) and the
  download landing area for source repos/datasets.
- `assets/external_policies/` — downloaded *policy checkpoints* specifically,
  kept next to the existing vendored policy (`assets/pretrained_checkpoints/`).

Checkpoint **binaries are gitignored** (see repo `.gitignore`); only this README
and `manifest.yaml` are tracked. Use
`scripts/download_external_motion_sources.py` to fetch, and record every
downloaded file in `manifest.yaml`.

The GMT policy CHOREO already uses is intentionally *not* here — it predates this
layout and lives at `assets/pretrained_checkpoints/pretrained.pt`.
