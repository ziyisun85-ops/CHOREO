#!/usr/bin/env python3
"""Appendix figure: source-to-source transitions executed in long-horizon runs.

Reads ``summary.json`` written by ``scripts/tools/analyze_source_coverage.py`` and
draws a 3x3 heatmap, preceding action source x next action source. Cell colour is
the number of transitions executed (boundaries reached, log scale); the label gives
that count and the share that transitioned successfully. Source pairs that no
instruction contains are drawn as neutral cells marked with a dash.

Usage
-----
    python scripts/tools/plot_cross_source_heatmap.py \
        --summary $CHOREO_OUTPUTS/source_coverage_20261115_v1/summary.json \
        --group 'table4|choreo' --out-dir docs/paper/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from plot_mainline400_ablation import (  # noqa: E402  (shared paper style)
    C_INK,
    C_MUTED,
    C_SECOND,
    C_SURFACE,
    SHARED_FONT_DIR,
    save,
    setup_style,
)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

SOURCES = (("motion", "Motion"), ("rl", "RL Rollout"), ("generate", "Generate"))
# Sequential encoding: one blue hue, light -> dark (dataviz default ramp, steps 100-700).
BLUE_RAMP = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
    "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
]
C_ABSENT = "#F4F4F1"
COUNT_TICKS = (1, 10, 100, 1_000, 10_000)


def matrices(group: dict) -> tuple[np.ndarray, np.ndarray]:
    reached = np.zeros((len(SOURCES), len(SOURCES)))
    success = np.zeros_like(reached)
    for i, (before, _) in enumerate(SOURCES):
        for j, (after, _) in enumerate(SOURCES):
            _, reached[i, j], success[i, j] = group["boundary_pairs"].get(f"{before}->{after}", [0, 0, 0])
    return reached, success


def draw(reached: np.ndarray, success: np.ndarray, out_dir: Path, stem: str) -> None:
    cmap = LinearSegmentedColormap.from_list("choreo_sequential_blue", BLUE_RAMP)
    norm = LogNorm(vmin=COUNT_TICKS[0], vmax=COUNT_TICKS[-1])
    if reached.max() > COUNT_TICKS[-1]:
        raise SystemExit("count exceeds the colour scale; extend COUNT_TICKS")

    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    fig.subplots_adjust(left=0.24, right=0.79, top=0.97, bottom=0.17)
    n = len(SOURCES)
    inset = 0.03  # ~2 px surface gap between neighbouring cells
    for i in range(n):
        for j in range(n):
            face = C_ABSENT if reached[i, j] == 0 else cmap(norm(reached[i, j]))
            ax.add_patch(Rectangle((j - 0.5 + inset, i - 0.5 + inset), 1 - 2 * inset, 1 - 2 * inset,
                                   facecolor=face, edgecolor="none"))
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_facecolor(C_SURFACE)

    for i in range(n):
        for j in range(n):
            if reached[i, j] == 0:
                ax.text(j, i, "—", ha="center", va="center", fontsize=9, color=C_MUTED)
                continue
            rgba = cmap(norm(reached[i, j]))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            ink = "white" if luminance < 0.52 else C_INK
            rate = 100.0 * success[i, j] / reached[i, j]
            ax.text(j, i - 0.14, f"{int(reached[i, j]):,}", ha="center", va="center",
                    fontsize=9.5, fontweight="bold", color=ink)
            ax.text(j, i + 0.2, f"{rate:.1f}%", ha="center", va="center", fontsize=8, color=ink)

    labels = [label for _, label in SOURCES]
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Next action source")
    ax.set_ylabel("Preceding action source")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=4, colors=C_SECOND)

    scale = ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(scale, ax=ax, fraction=0.05, pad=0.04, ticks=COUNT_TICKS)
    cbar.ax.set_yticklabels([f"{tick:,}" for tick in COUNT_TICKS])
    cbar.set_label("Transitions executed (log scale)", fontsize=8.5)
    cbar.outline.set_visible(False)
    cbar.ax.minorticks_off()
    cbar.ax.tick_params(labelsize=8, length=0, pad=3, colors=C_SECOND)

    # Counts, success definition and the dash convention are explained in the caption.
    save(fig, out_dir, stem)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--group", default="table4|choreo", help="RUN|METHOD key in summary.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stem", default="figA_cross_source_heatmap")
    parser.add_argument("--font-dir", type=Path, default=SHARED_FONT_DIR)
    parser.add_argument("--font-family", default="Comic Neue")
    args = parser.parse_args()

    group = json.loads(args.summary.read_text())["groups"][args.group]
    reached, success = matrices(group)
    setup_style(args.font_dir, args.font_family)
    draw(reached, success, args.out_dir, args.stem)
    for i, (before, _) in enumerate(SOURCES):
        for j, (after, _) in enumerate(SOURCES):
            print(f"{before}->{after}: {int(success[i, j])}/{int(reached[i, j])}")


if __name__ == "__main__":
    main()
