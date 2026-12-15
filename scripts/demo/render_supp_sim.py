#!/usr/bin/env python
"""Render the supplementary-video simulation clips (SIM-01 ... SIM-07) from logged rollouts.

Every frame replays logged control steps of the paper runs (no re-simulation); transitions,
afterimages and ghosts come from references CHOREO saved at run time.

  render   --clips sim02 sim03 ...   write videos to <root>/supp_video/assets/sim and facts to <root>/facts
  stills   --clip sim02 --frames ... write preview PNGs to <root>/previews
  assemble                           sim_backfill.json, DATA-H.json, ffprobe checks, contact sheet

Use the choreo conda env; EGL picks the GPU from MUJOCO_EGL_DEVICE_ID.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
import os as _os
_CHOREO_OUTPUTS = Path(_os.environ.get("CHOREO_OUTPUTS") or Path(__file__).resolve().parents[3] / "outputs")

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # shared host: stay small
    os.environ.setdefault(_var, "2")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_OUT = (_CHOREO_OUTPUTS / "supp_video_sim_20261120_v1")
CLIPS = ("sim01", "sim02", "sim03", "sim04", "sim05a", "sim05b", "sim06", "sim07")


def _jsonable(value):
    import numpy as np
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def render(args):
    from supp_sim import clips, scene
    sim_dir = args.out / "supp_video/assets/sim"
    facts_dir = args.out / "facts"
    sim_dir.mkdir(parents=True, exist_ok=True)
    facts_dir.mkdir(parents=True, exist_ok=True)
    r = scene.G1Renderer()
    try:
        for name in args.clips:
            start = time.time()
            kwargs = {"only": set(args.only)} if name == "sim01" and args.only else {}
            facts = getattr(clips, name)(r, sim_dir, **kwargs)
            facts["render_wall_s"] = round(time.time() - start, 1)
            target = facts_dir / (f"{name}_{'_'.join(map(str, args.only))}.json" if kwargs else f"{name}.json")
            target.write_text(json.dumps(_jsonable(facts), indent=1, ensure_ascii=False))
            print(f"{name}: {facts['render_wall_s']} s", flush=True)
    finally:
        r.close()


def stills(args):
    import cv2
    import numpy as np
    from supp_sim import clips, scene
    prev = args.out / "previews"
    prev.mkdir(parents=True, exist_ok=True)
    want = {i: None for i in args.frames}
    if args.clip == "sim04":
        want = {"left": dict(want), "right": dict(want)}
    elif args.clip == "sim06":
        want = {m: dict(want) for m, _ in clips.RACE}
    elif args.clip == "sim01":
        want = {i: {f: None for f in args.frames} for i in (args.only or range(1, 13))}
    r = scene.G1Renderer()
    try:
        kwargs = {"only": set(args.only)} if args.clip == "sim01" and args.only else {}
        facts = getattr(clips, args.clip)(r, prev, stills=want, **kwargs)
    finally:
        r.close()
    nested = isinstance(next(iter(want.values())), dict)
    groups = want.items() if nested else [("", want)]
    for key, frames in groups:
        for i, img in frames.items():
            if img is not None:
                path = prev / f"{args.clip}{'_' + str(key) if key != '' else ''}_f{i:03d}.png"
                cv2.imwrite(str(path), cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
    (prev / f"{args.clip}_facts.json").write_text(json.dumps(_jsonable(facts), indent=1, ensure_ascii=False))
    print(json.dumps(_jsonable(facts), indent=1, ensure_ascii=False)[:3000])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("render", "stills", "assemble"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--clips", nargs="+", default=list(CLIPS), choices=CLIPS)
    parser.add_argument("--clip", choices=CLIPS)
    parser.add_argument("--frames", nargs="+", type=int, default=[0])
    parser.add_argument("--only", nargs="+", type=int, help="SIM-01 tile numbers")
    args = parser.parse_args()
    if args.command == "render":
        render(args)
    elif args.command == "stills":
        stills(args)
    else:
        from supp_sim import assemble
        assemble.main(args.out)


if __name__ == "__main__":
    main()
