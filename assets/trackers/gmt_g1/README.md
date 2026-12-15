# GMT checkpoint (not distributed)

CHOREO does not redistribute the GMT policy weights. Obtain `pretrained.pt`
from the official GMT release
(https://github.com/zixuan417/humanoid-general-motion-tracking,
`assets/pretrained_checkpoints/pretrained.pt`) under its own license, place it
in this directory, and verify the hash recorded for all paper evidence:

```bash
shasum -a 256 assets/trackers/gmt_g1/pretrained.pt   # or: sha256sum
# bf965da77571a5bb0dbb291b349b387a258c1b34cb86173cc7502f9ec2015755
```

The same path and hash are recorded in `configs/trackers/gmt_g1.yaml`
(`checkpoint`, `checkpoint_sha256`) and in `metadata.yaml` here.

GMT is the historical 23-DOF tracker. The paper's CHOREO results use the eight
29-DOF trackers listed in `configs/harness.yaml`; GMT is excluded from normal
Runtime selection, so the default pipeline does not need this file. The
historical GMT-based runners and some validators do load it.
