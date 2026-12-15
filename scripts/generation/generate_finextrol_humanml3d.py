"""Run the official FineXtrol sampler for text-only HumanML3D inference.

The upstream sampler initializes a training dataset and SMPL even though its
text-prompt path only needs HumanML3D normalization and returns XYZ directly.
This wrapper skips those unused assets without changing the model or sampling.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> None:
    if "--repo" in sys.argv:
        index = sys.argv.index("--repo")
        repo = Path(sys.argv[index + 1]).resolve()
        del sys.argv[index : index + 2]
    else:
        repo = Path(os.environ["FINEXTROL_REPO"]).resolve()
    if not (repo / "sample" / "generate.py").is_file():
        raise FileNotFoundError(f"FineXtrol source missing: {repo}")
    if "--output_dir" not in sys.argv:
        raise ValueError("--output_dir is required")
    output_dir = Path(sys.argv[sys.argv.index("--output_dir") + 1])
    if not output_dir.is_absolute():
        raise ValueError("--output_dir must be absolute")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Refusing to overwrite sample output: {output_dir}")

    os.chdir(repo)
    sys.path.insert(0, str(repo))
    import numpy as np
    import torch

    # Upstream targets NumPy 1.x; these removed aliases retain their old values.
    np.float = float
    np.int = int

    from model import cmdm
    from sample import generate

    torch.set_grad_enabled(False)

    class UnusedSMPL:
        def _apply(self, fn):
            return self

        def train(self, *args, **kwargs):
            return self

    class XYZOnly:
        def __init__(self, *args, **kwargs):
            self.smpl_model = UnusedSMPL()

        def __call__(self, x, *, pose_rep, **kwargs):
            if pose_rep != "xyz":
                raise ValueError("This wrapper only supports HumanML3D XYZ output")
            return x

    original_loader = generate.get_dataset_loader

    def text_only_loader(*args, **kwargs):
        if kwargs.get("name") != "detailed_text":
            raise ValueError("This wrapper requires --dataset detailed_text")
        kwargs["hml_mode"] = "text_only"
        return original_loader(*args, **kwargs)

    cmdm.Rotation2xyz = XYZOnly
    generate.get_dataset_loader = text_only_loader
    # The upstream matplotlib renderer uses an obsolete grid keyword. Keep the
    # raw XYZ result and render audited CHOREO execution separately.
    generate.plot_3d_motion = lambda *args, **kwargs: None

    def skip_video_compositing(*args):
        return args[-2]  # Upstream sample_files parameter.

    generate.save_multiple_samples = skip_video_compositing
    print("FineXtrol raw XYZ inference; video rendering follows CHOREO audit")
    generate.main()


if __name__ == "__main__":
    main()
