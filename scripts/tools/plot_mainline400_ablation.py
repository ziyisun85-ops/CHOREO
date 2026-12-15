#!/usr/bin/env python3
"""Paper figures for the CHOREO v3 ablation and robustness run.

Reads ``results/summary.json`` written by
``scripts/tools/analyze_mainline400_ablation.py`` and writes vector PDFs plus
300-dpi PNGs.  The figures are deliberately built from the analyzer output so
that no number is retyped by hand.

Usage
-----
    python scripts/tools/plot_mainline400_ablation.py \
        --run-root $CHOREO_OUTPUTS/mainline400_choreov3_ablation_robustness_20261113_v1 \
        --out-dir docs/paper/figures
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # noqa: E401,E402
from choreo_paths import OUTPUTS  # noqa: E402

# ---------------------------------------------------------------------------
# Palette: Okabe-Ito, a journal-standard colour-blind-safe set.  Validated
# with the dataviz palette checker on a white surface:
#   CVD worst adjacent dE 11.0 (deutan), normal-vision worst 24.2.
#   #E69F00 is below 3:1 on white, so every figure also carries direct labels
#   and a legend (the relief channel); the full table is in results/.
# ---------------------------------------------------------------------------
C_FULL = "#0072B2"   # blue
C_ABL = "#E69F00"    # orange
C_GREEN = "#009E73"  # bluish green
C_VERM = "#D55E00"   # vermillion
C_INK = "#1A1A1A"
C_SECOND = "#4D4D4D"
C_MUTED = "#8A8A8A"
C_GRID = "#E6E6E6"
C_AXIS = "#B0B0B0"
C_SURFACE = "#FFFFFF"

ABL_ROWS = [
    ("Full", "Full model"),
    ("B1a", "w/o nominal-state"),
    ("B1b", "w/o bridge search"),
    ("B1c", "w/o adaptive decision"),
    ("B1d", "w/o stand fallback"),
    ("wo_compat", "w/o entry matching"),
    ("wo_continuity", "w/o continuity"),
]

ROBUST_METHODS = [
    ("choreo", "Full model", C_FULL, "o"),
    ("B1a", "w/o nominal-state planning", C_ABL, "s"),
    ("fixed_stand_bridge", "Fixed stand bridge", C_GREEN, "^"),
    ("fixed_hermite", "Fixed Hermite", C_VERM, "D"),
]

INTENSITIES = (0.0, 0.3, 0.6, 0.9)
SHARED_FONT_DIR = OUTPUTS / "mainline400_choreov3_ablation_robustness_20261113_v1/results/fonts"


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (100.0 * (centre - half), 100.0 * (centre + half))


def stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def setup_style(font_dir: Path, family: str = "Comic Neue") -> None:
    for font in sorted(font_dir.glob("*.ttf")) + sorted(font_dir.glob("*.otf")):
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9.5,
            "axes.labelcolor": C_INK,
            "axes.edgecolor": C_AXIS,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.color": C_SECOND,
            "ytick.color": C_SECOND,
            "text.color": C_INK,
            "legend.fontsize": 8,
            "figure.facecolor": C_SURFACE,
            "axes.facecolor": C_SURFACE,
            "savefig.facecolor": C_SURFACE,
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axes(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_color(C_AXIS)
    ax.tick_params(width=0.8, length=3, colors=C_SECOND)
    ax.grid(axis=grid_axis, color=C_GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}.{suffix}")
    plt.close(fig)


def figure_ablation(summary: dict, out_dir: Path) -> None:
    ablation = summary["ablation"]
    rows = ABL_ROWS

    fig = plt.figure(figsize=(7.2, 3.3))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.02, 0.98], wspace=0.95,
        left=0.215, right=0.985, top=0.90, bottom=0.16,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # ---- (a) overall success rate -------------------------------------
    ys = np.arange(len(rows))[::-1]
    full_sr = None
    bounds_a = [wilson(ablation["rows"][k]["successes"], ablation["rows"][k]["executable"])
                for k, _ in rows]
    xa_lo = 2.0 * math.floor((min(b[0] for b in bounds_a) - 0.5) / 2.0)
    xa_hi = min(100.0, max(b[1] for b in bounds_a)) + 2.2
    for y, (key, label) in zip(ys, rows):
        row = ablation["rows"][key]
        sr = row["sr_percent"]
        lo, hi = wilson(row["successes"], row["executable"])
        colour = C_FULL if key == "Full" else C_ABL
        if key == "Full":
            full_sr = sr
        ax_a.errorbar(
            sr,
            y,
            xerr=[[sr - lo], [hi - sr]],
            fmt="o",
            ms=6.5,
            mfc=colour,
            mec="white",
            mew=1.2,
            ecolor=colour,
            elinewidth=1.2,
            capsize=3,
            capthick=1.2,
            zorder=3,
        )
        ax_a.text(xa_hi - 0.15, y, f"{sr:.1f}", ha="right", va="center",
                  fontsize=8.5, color=C_SECOND)

    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([label for _, label in rows])
    ax_a.set_ylim(-0.65, len(rows) - 0.35)
    ax_a.set_xlim(xa_lo, xa_hi)
    ax_a.set_xticks(np.arange(xa_lo, min(100.0, xa_hi - 1.0) + 0.01, 2.0))
    ax_a.set_xlabel("Success rate (%)")
    ax_a.set_title("(a)", loc="left", fontweight="bold", pad=6)
    style_axes(ax_a, grid_axis="x")
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=C_FULL,
               markeredgecolor="white", markeredgewidth=1.0, markersize=6,
               label="Full model"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=C_ABL,
               markeredgecolor="white", markeredgewidth=1.0, markersize=6,
               label="Ablated model"),
    ]
    ax_a.legend(handles=handles, loc="upper left", frameon=False,
                handletextpad=0.4, borderaxespad=0.2, labelspacing=0.3)

    # ---- (b) paired change from Full ----------------------------------
    abl_only = rows[1:]
    ys_b = np.arange(len(abl_only))[::-1]
    cis_b = [ablation["contrasts"][k]["ci95_pp"] for k, _ in abl_only]
    xb_lo = 3.0 * math.floor((min(c[0] for c in cis_b) - 0.8) / 3.0)
    xb_hi = max(0.0, max(c[1] for c in cis_b)) + 2.6
    for y, (key, label) in zip(ys_b, abl_only):
        con = ablation["contrasts"][key]
        delta = con["delta_pp"]
        lo, hi = con["ci95_pp"]
        sig = con["holm_p"] < 0.05
        ax_b.errorbar(
            delta,
            y,
            xerr=[[delta - lo], [hi - delta]],
            fmt="o",
            ms=6.5,
            mfc=C_ABL if sig else "white",
            mec=C_ABL if sig else C_MUTED,
            mew=1.2,
            ecolor=C_ABL,
            elinewidth=1.2,
            capsize=3,
            capthick=1.2,
            zorder=3,
        )
        mark = stars(con["holm_p"]) or "n.s."
        ax_b.text(xb_hi - 0.1, y, f"{delta:+.1f} {mark}",
                  ha="right", va="center", fontsize=8.2, color=C_SECOND)

    ax_b.axvline(0.0, color=C_AXIS, linewidth=0.9, zorder=1)
    ax_b.set_yticks(ys_b)
    ax_b.set_yticklabels([label for _, label in abl_only])
    ax_b.set_ylim(-0.65, len(abl_only) - 0.35)
    ax_b.set_xlim(xb_lo, xb_hi)
    ax_b.set_xticks(np.arange(xb_lo, 0.01, 3.0))
    ax_b.set_xlabel("Change in success rate (pp)")
    ax_b.set_title("(b)", loc="left", fontweight="bold", pad=6)
    style_axes(ax_b, grid_axis="x")
    # Statistical details (sample size, CI method, significance rule) belong in
    # the paper caption, not inside the figure.
    save(fig, out_dir, "fig1_ablation_overall")


def figure_ablation_by_length(summary: dict, out_dir: Path) -> None:
    ablation = summary["ablation"]
    labels = [label for key, label in ABL_ROWS[1:]]
    keys = [key for key, _ in ABL_ROWS[1:]]
    lengths = ["2", "3", "5", "8"]

    data = np.array(
        [[ablation["contrasts"][key]["by_length"][length]["delta_pp"] for length in lengths]
         for key in keys]
    )
    pvals = np.array(
        [[ablation["contrasts"][key]["by_length"][length]["mcnemar_exact_p"] for length in lengths]
         for key in keys]
    )

    cmap = LinearSegmentedColormap.from_list(
        "choreo_change", [C_VERM, "#F4F4F1", C_FULL]
    )
    v_lo = min(-3.0, math.floor(float(data.min())) - 1.0)
    v_hi = max(1.0, math.ceil(float(data.max())) + 1.0)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=v_lo, vmax=v_hi)
    cbar_ticks = np.arange(2.0 * math.ceil(v_lo / 2.0), v_hi + 0.01, 2.0)

    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    fig.subplots_adjust(left=0.20, right=0.88, top=0.97, bottom=0.17)
    image = ax.imshow(data, cmap=cmap, norm=norm, aspect="auto")

    # 2 px surface gaps between cells, as in the mark spec.
    ax.set_xticks(np.arange(len(lengths) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(keys) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color=C_SURFACE, linewidth=2.4)
    ax.tick_params(which="minor", length=0)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            rgba = image.cmap(image.norm(value))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            ink = "white" if luminance < 0.52 else C_INK
            mark = stars(pvals[i, j])
            cell_label = f"{value:+.1f}" + (f" {mark}" if mark else "")
            ax.text(j, i, cell_label, ha="center", va="center",
                    fontsize=8.6, color=ink)

    ax.set_xticks(range(len(lengths)))
    ax.set_xticklabels(lengths)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Sequence length (actions)")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(width=0.8, length=3, colors=C_SECOND)

    cbar = fig.colorbar(image, ax=ax, fraction=0.032, pad=0.02, ticks=cbar_ticks)
    cbar.set_label("Change in success rate (pp)", fontsize=8.5)
    cbar.outline.set_visible(False)
    cbar.ax.yaxis.set_ticks_position("right")
    cbar.ax.yaxis.set_label_position("right")
    cbar.ax.tick_params(labelsize=8, width=0.6, length=2, colors=C_SECOND)

    # Significance markers and the change definition are explained in the
    # paper caption.
    save(fig, out_dir, "fig2_ablation_by_length")


def figure_robustness(summary: dict, out_dir: Path) -> None:
    robustness = summary["robustness"]

    fig = plt.figure(figsize=(7.2, 3.5))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.08, 0.92], wspace=0.55,
        left=0.105, right=0.985, top=0.90, bottom=0.16,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # ---- (a) success-rate curves --------------------------------------
    for method, label, colour, marker in ROBUST_METHODS:
        sr = []
        lo = []
        hi = []
        for intensity in INTENSITIES:
            cell = robustness["cells"][f"{method}@{intensity}"]
            sr.append(cell["sr_percent"])
            a, b = wilson(cell["successes"], cell["executable"])
            lo.append(a)
            hi.append(b)
        ax_a.fill_between(INTENSITIES, lo, hi, color=colour, alpha=0.10,
                          linewidth=0, zorder=1)
        ax_a.plot(INTENSITIES, sr, color=colour, linewidth=1.8, marker=marker,
                  markersize=6.5, markerfacecolor=colour, markeredgecolor="white",
                  markeredgewidth=1.2, zorder=3, label=label)

    # Axis range from the data (Wilson bounds), so a rerun never clips.
    bounds = [
        wilson(robustness["cells"][f"{m}@{i}"]["successes"],
               robustness["cells"][f"{m}@{i}"]["executable"])
        for m, *_ in ROBUST_METHODS for i in INTENSITIES
    ]
    y_lo = 5.0 * math.floor((min(b[0] for b in bounds) - 3.0) / 5.0)
    y_hi = min(100.0, 5.0 * math.ceil((max(b[1] for b in bounds) + 1.0) / 5.0))
    y_step = 5.0 if y_hi - y_lo <= 35.0 else 10.0

    # Right-edge labels: keep each near its endpoint, spread just enough to
    # avoid overlap (leader lines keep the label attached to its line).
    gap = 0.055 * (y_hi - y_lo)
    ends = sorted(
        (robustness["cells"][f"{m}@0.9"]["sr_percent"], m) for m, *_ in ROBUST_METHODS
    )
    label_y, previous = {}, -math.inf
    for value, method in ends:
        previous = max(value, previous + gap)
        label_y[method] = previous
    overflow = max(label_y.values()) - (y_hi - 0.5 * gap)
    if overflow > 0:
        label_y = {m: y - overflow for m, y in label_y.items()}
    for method, label, colour, marker in ROBUST_METHODS:
        cell = robustness["cells"][f"{method}@0.9"]
        ax_a.annotate(
            f"{cell['sr_percent']:.1f}",
            xy=(0.9, cell["sr_percent"]),
            xytext=(1.05, label_y[method]),
            textcoords="data",
            ha="left",
            va="center",
            fontsize=8.5,
            color=C_SECOND,
            arrowprops=dict(arrowstyle="-", color=colour, linewidth=0.8,
                            shrinkA=0, shrinkB=3),
        )

    ax_a.set_xlim(-0.03, 1.19)
    ax_a.set_xticks(list(INTENSITIES))
    ax_a.set_ylim(y_lo, y_hi)
    ax_a.set_yticks(np.arange(y_lo, y_hi + 0.1, y_step))
    ax_a.set_xlabel("Impulse magnitude (m/s)")
    ax_a.set_ylabel("Success rate (%)")
    ax_a.set_title("(a)", loc="left", fontweight="bold", pad=6)
    style_axes(ax_a, grid_axis="y")
    ax_a.legend(loc="lower left", frameon=False, handletextpad=0.5,
                borderaxespad=0.3, labelspacing=0.35)

    # ---- (b) paired difference from CHOREO ----------------------------
    methods_b = ROBUST_METHODS[1:]
    for group, intensity in enumerate(INTENSITIES):
        for offset, (method, label, colour, marker) in zip((0.22, 0.0, -0.22), methods_b):
            con = robustness["contrasts"][f"{method}@{intensity}"]
            delta = con["delta_pp"]
            lo, hi = con["ci95_pp"]
            sig = con["holm_p"] < 0.05
            ax_b.errorbar(
                delta,
                group + offset,
                xerr=[[delta - lo], [hi - delta]],
                fmt=marker,
                ms=5.8,
                mfc=colour if sig else "white",
                mec=colour if sig else C_MUTED,
                mew=1.1,
                ecolor=colour,
                elinewidth=1.1,
                capsize=2.5,
                capthick=1.1,
                zorder=3,
            )

    for group in (0.5, 1.5, 2.5):
        ax_b.axhline(group, color=C_GRID, linewidth=0.6, zorder=0)
    ax_b.axvline(0.0, color=C_AXIS, linewidth=0.9, zorder=1)
    ax_b.set_yticks(range(len(INTENSITIES)))
    ax_b.set_yticklabels([f"{x:.1f}" for x in INTENSITIES])
    ax_b.set_ylim(-0.5, len(INTENSITIES) - 0.5)
    cis = [
        robustness["contrasts"][f"{m}@{i}"]["ci95_pp"]
        for m, *_ in methods_b for i in INTENSITIES
    ]
    x_lo = min(-1.0, min(c[0] for c in cis)) - 1.5
    x_hi = max(1.0, max(c[1] for c in cis)) + 1.5
    x_step = 5.0 if x_hi - x_lo > 12.0 else 2.0
    ax_b.set_xlim(x_lo, x_hi)
    ax_b.set_xticks(np.arange(x_step * math.ceil(x_lo / x_step), x_hi + 0.01, x_step))
    ax_b.set_xlabel("Change in success rate (pp)")
    ax_b.set_ylabel("Impulse magnitude (m/s)")
    ax_b.set_title("(b)", loc="left", fontweight="bold", pad=6)
    style_axes(ax_b, grid_axis="x")

    # Panel (a)'s legend defines the colours and marker shapes for all four
    # methods; panel (b) reuses the same encodings and needs no second legend.
    # Sample size, CI construction and the filled/open rule belong in the
    # paper caption.
    save(fig, out_dir, "fig3_robustness")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-root",
        type=Path,
        default=OUTPUTS / "mainline400_choreo_routing_ablation_robustness_20261114_v1",
    )
    parser.add_argument(
        "--font-dir",
        type=Path,
        default=None,
        help="directory containing font files (default: RUN_ROOT/results/fonts)",
    )
    parser.add_argument(
        "--font-family",
        default="Comic Neue",
        help="installed font family to use (default: Comic Neue, the open Comic Sans equivalent)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs/paper/figures"),
        help="where PDF/PNG figures are written",
    )
    args = parser.parse_args()

    run_root = args.run_root.resolve()
    if args.font_dir is not None:
        font_dir = args.font_dir.resolve()
    else:
        # The Comic Neue files were downloaded once, into the earlier run's
        # results/fonts; reuse them when this run root has none of its own.
        candidates = [run_root / "results" / "fonts", SHARED_FONT_DIR]
        font_dir = next((c for c in candidates if c.is_dir()), candidates[0]).resolve()
    out_dir = args.out_dir.resolve()

    summary_path = run_root / "results" / "summary.json"
    if not summary_path.is_file():
        raise SystemExit(
            f"missing {summary_path}; run scripts/tools/analyze_mainline400_ablation.py first"
        )
    if not font_dir.is_dir():
        raise SystemExit(f"missing font directory {font_dir}")

    summary = json.loads(summary_path.read_text())
    if not summary.get("complete"):
        raise SystemExit("summary.json is not marked complete; refusing to plot partial results")

    setup_style(font_dir, args.font_family)
    figure_ablation(summary, out_dir)
    figure_ablation_by_length(summary, out_dir)
    figure_robustness(summary, out_dir)
    print(f"wrote figures to {out_dir}")


if __name__ == "__main__":
    main()
