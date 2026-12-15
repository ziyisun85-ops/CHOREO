# Third-party license archive

This directory contains license texts downloaded from official upstream
repositories or official license publishers (`standard/`, `upstream/`). It is
an audit archive. It is not a license grant, and it does not mean that any
checkpoint, dataset, robot model, or generated asset may be redistributed.

The source URL, pinned revision where available, download date, and SHA-256 of
each file are recorded in [`manifest.json`](manifest.json).

## Important limits

- The CHOREO code is released under the MIT License in the root `LICENSE`. That
  license covers CHOREO's own code only, not the third-party material whose
  terms are archived here.
- UniAct has no license declaration in its official repository and therefore
  remains unlicensed/unconfirmed.
- Llama, SMPL/SMPL-X/SMPL-H/MANO, HumanML3D, AMASS, ACCAD, LAFAN1, Kungfu,
  Unitree G1, HoloMotion, and other model/data assets may have terms separate
  from their code. Their presence in this archive does not clear those terms.
- AMASS and LAFAN1 license texts are not archived here; obtain them from the
  dataset providers. Motion payloads derived from them are withheld from this
  release (see `assets/actions/release_manifest.json`).
- NVIDIA Open Model and Llama license pages were archived as HTML because the
  official publishers did not expose a plain-text license file at the source
  URL used here.
- In `standard/Llama-3.1-Community-License.html`, three session values captured
  with the page (the `LSD` token, the `MDCAutoLogging` `sessionId` and the
  `ServerNonce`) were replaced with `REDACTED`. The license text is unchanged,
  but the file no longer matches the SHA-256 recorded in `manifest.json`
  (`29cf64ff…` before redaction).

Do not package gated or non-redistributable assets merely because a matching
license text exists here.
