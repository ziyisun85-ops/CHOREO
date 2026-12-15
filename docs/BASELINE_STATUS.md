# Baseline status for anonymous review

All comparison methods use pinned official releases. This file contains no
machine-local paths or credentials.

| Method | Official source revision | Artifact status |
| --- | --- | --- |
| TextOp | `ef6555fb174c9b5c44945a62c7ffc77b5ddbbf22` | N/A by the preregistered operator decision; the official release requires a separate Ubuntu 20.04/ROS2 Foxy stack |
| UniAct | `00bf400b236705f7bb3a1a6c65a9da69967dd3fb` | N/A; two referenced official motion-generator shards were absent from the public release |
| OMG | `61e196010b332acbace223b2c449e25f454ea0a3` | Integrated; 500 local prompt-to-execution trials are included |
| ARDY + SONIC | ARDY `693f74d13b3d04a0a22ce127ee79c929dd89756b`; SONIC `4141c34280abb67c82e115342a8720f4a83d750d` | N/A end-to-end because the ARDY language model is gated; the released SONIC tracker was evaluated separately |
| FRoM-W1 | `457d84d44e638c1070473dd48cedde19752cad09` | N/A end-to-end because released execution requires gated language weights, separately licensed body assets, and unpublished normalization arrays |

N/A is not scored as zero. Component-only measurements are kept separate from
the unified language-conditioned Table 1 result.

Frozen checkpoint evidence used by included component results:

```text
GMT      bf965da77571a5bb0dbb291b349b387a258c1b34cb86173cc7502f9ec2015755
UniAct   4fa3ee1475f084274888dd09651d7ddfbe5fbf5471086a923b4c8bc66b34a840
SONIC encoder 013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3
SONIC decoder c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed
FRoM-W1 H-ACT 89ae4c2c1ecaf58e4caed6b0155c56de9df5fd28e312b162015f90b6339cf974
```
