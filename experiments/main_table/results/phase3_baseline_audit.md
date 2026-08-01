# Phase 3 Baseline Audit

Audit date: 2026-07-26 +09:00

| Method | Official owner/repository | Pinned source | Public release |
|---|---|---|---|
| TextOp | TeleHuman/TextOp | `ef6555fb174c9b5c44945a62c7ffc77b5ddbbf22` | `Yochish/TextOp-Data@bb9604ce36ad4c0a77b5cccde89ebbb7c3ca93c9` |
| UniAct | jnnan/uniact-code | `00bf400b236705f7bb3a1a6c65a9da69967dd3fb` | Google Drive folder `1sh1IQdIjvnxx2s2did0vvZVP9DuCpoGE` |
| OMG | Tsinghua-MARS-Lab/OMG | `61e196010b332acbace223b2c449e25f454ea0a3` | `THU-MARS/OMG@0dd88abd8367d3e20f4cc1c569c2b3be146240d1` |
| ARDY | nv-tlabs/ardy | `693f74d13b3d04a0a22ce127ee79c929dd89756b` | `nvidia/ARDY-G1-RP-25FPS-Horizon8@334a8a9cdbafc962dcd304c26f31e6b17a869355` |
| SONIC | NVlabs/GR00T-WholeBodyControl | `4141c34280abb67c82e115342a8720f4a83d750d` | `nvidia/GEAR-SONIC@7c90a56cfe04788c4f041daeef5b1e12930675ad` |
| FRoM-W1 | OpenMOSS/FRoM-W1 | `457d84d44e638c1070473dd48cedde19752cad09` | `OpenMOSS-Team/FRoM-W1@c3c162263f52db7466841b6194695d7bd1c50478` |

SONIC was restored from the exact GitHub commit archive because its 500 MiB
repository repeatedly failed during Git transport. The preserved archive hash
is `4586d219a8f440a9240e50feab4981cce340aaf4f8707791fdbe0843ce2d6ab8`.
Four Linux shared-library symlinks could not be materialized as Windows paths;
the archive remains the authoritative complete source.

## Capability evidence

- TextOp: native text-to-G1 motion plus a frozen 50 Hz G1 tracker. Upstream
  requires Ubuntu 20.04, ROS2 Foxy, IsaacLab, and two environments.
- UniAct: native language-conditioned generator, decoder, and G1 tracker. The
  three checkpoints are only published in the official Google Drive folder.
- OMG: text/audio/human-reference conditions produce reference motion, followed
  by the official HoloMotion G1 tracker. GPU execution targets CUDA Linux.
- ARDY + SONIC: ARDY generates G1 motion at 25 Hz; SONIC is the fixed 50 Hz G1
  whole-body controller used by this benchmark setting.
- FRoM-W1: H-GPT++ text generation, SMPL-X-to-G1 retargeting, and released G1
  H-ACT student policy.

## Integration blockers

- The host cannot reach the official UniAct Google Drive checkpoint folder and
  the repository contains no license declaration.
- ARDY needs gated `Meta-Llama-3-8B-Instruct`; FRoM-W1 needs gated
  `Llama-3.1-8B` plus separately licensed SMPL-family and MANO assets. No
  Hugging Face token or body-model credentials are configured.
- TextOp, OMG, and SONIC document Linux-only system stacks not available on the
  Windows host.
- The protected motion-library workers leave too little virtual memory for
  baseline environment installation; official demo attempts are retained as
  integration failures, not benchmark failures.

Per-method machine-readable evidence, commands, hashes, environment records,
demo logs, and blockers are in `baseline_manifests/`,
`baseline_readiness.json`, `external_baselines/environments/`, and
`logs/official_demos/`.
