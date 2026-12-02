"""Redraw the four aggregate research figures without model weights or meteorological rasters."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("gpm", "era5", "station")
DIRECTIONS = ("forward", "backcast")
LABELS = {"gpm": "GPM IMERG", "era5": "ERA5", "station": "Stations"}
RUN_LABELS = {
    "forward": "Forward (test 2010–2019)",
    "backcast": "Backcast (test 2000–2009)",
}
COLORS = {"forward": "#266184", "backcast": "#be612e"}
FEATURES = ("t2m", "tcwv", "d2m", "omega500", "sh850", "msl", "rh850", "u850")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def axes_style(ax, axis="x"):
    ax.grid(axis=axis, color="#d9e1e5", lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(axis="both", length=3, color="#8496a0")


def save(fig, folder, name):
    fig.savefig(folder / (name + ".png"), dpi=190, facecolor="white")
    plt.close(fig)


def score_plot(records, out):
    data = {(r["product"], r["direction"]): r for r in records}
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.9))
    fig.subplots_adjust(left=0.14, bottom=0.23, right=0.96, top=0.76, wspace=0.44)
    fig.suptitle(
        "Test performance across precipitation targets",
        fontsize=17,
        fontweight="bold",
        y=0.96,
    )
    for ax, (col, title) in zip(
        axes, [("r2", "Test R²"), ("rmse_mm", "RMSE (mm per month)")]
    ):
        for k, target in enumerate(TARGETS):
            for y, direction in [(k - 0.13, "forward"), (k + 0.13, "backcast")]:
                val = float(data[target, direction][col])
                ax.scatter(val, y, s=53, color=COLORS[direction], zorder=3)
                ax.annotate(
                    f"{val:.3f}" if col == "r2" else f"{val:.1f}",
                    (val, y),
                    xytext=(6, 0),
                    textcoords="offset points",
                    fontsize=9,
                    va="center",
                )
        ax.set_yticks(range(3), [LABELS[t] for t in TARGETS])
        ax.set_ylim(2.55, -0.55)
        ax.set_xlim((0.59, 0.94) if col == "r2" else (27, 64))
        ax.set_xlabel(title)
        axes_style(ax)
    handles = [
        Line2D([], [], ls="", marker="o", color=COLORS[d], label=RUN_LABELS[d])
        for d in DIRECTIONS
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.035),
    )
    save(fig, out, "test-performance")


def ratio_plot(records, out):
    data = {(r["product"], r["direction"]): r for r in records}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.12, right=0.982, bottom=0.25, top=0.77, wspace=0.12)
    fig.suptitle(
        "Column water vapour / near-surface dew point",
        fontsize=17,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.875,
        "Ratio of design-weighted mean absolute attribution; the dashed line marks equal amplitude.",
        ha="center",
        fontsize=10,
    )
    methods = [
        ("current", "Target month", "#c06334", "s"),
        ("gross", "Sum of step magnitudes", "#65758a", "^"),
        ("net", "Net over 13 months", "#137e72", "o"),
    ]
    for ax, direction in zip(axes, DIRECTIONS):
        ax.axvline(1, color="#435565", ls="--", lw=1)
        for k, target in enumerate(TARGETS):
            for offset, (method, label, color, marker) in zip(
                [-0.23, 0, 0.23], methods
            ):
                value = float(data[target, direction][method + "_ratio"])
                y = k + offset
                ax.scatter(value, y, marker=marker, color=color, s=44, zorder=3)
                ax.annotate(
                    f"{value:.2f}",
                    (value, y),
                    xytext=(6, 0),
                    textcoords="offset points",
                    fontsize=8.5,
                    va="center",
                    color=color,
                )
        ax.set_yticks(range(3), [LABELS[t] for t in TARGETS])
        ax.set_ylim(2.57, -0.57)
        ax.set_xlim(0.1, 2.47)
        ax.set_title(RUN_LABELS[direction], fontsize=11)
        ax.set_xlabel("tcwv / d2m")
        axes_style(ax)
    handles = [
        Line2D([], [], marker=m, ls="", color=c, label=label)
        for _, label, c, m in methods
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=3,
        frameon=False,
    )
    save(fig, out, "moisture-ratios")


def importance_plot(records, out):
    index = {
        (r["product"], r["direction"], r["feature"]): float(r["core8_share_pct"])
        for r in records
    }
    runs = [(t, d) for t in TARGETS for d in DIRECTIONS]
    data = np.array([[index[t, d, v] for v in FEATURES] for t, d in runs])
    fig, ax = plt.subplots(figsize=(11, 5.2))
    fig.subplots_adjust(left=0.21, right=0.9, top=0.79, bottom=0.16)
    fig.suptitle(
        "Relative importance of the eight shared weather predictors",
        fontsize=16,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.50,
        0.87,
        "Each row sums to 100% of the eight-variable net importance.",
        ha="center",
        fontsize=10,
    )
    im = ax.imshow(data, aspect="auto", cmap="YlGnBu", vmin=0, vmax=40)
    for (i, j), val in np.ndenumerate(data):
        ax.text(
            j,
            i,
            f"{val:.1f}%",
            ha="center",
            va="center",
            fontsize=9.8,
            color="white" if val >= 24 else "#1c343b",
        )
    ax.set_xticks(range(8), FEATURES)
    ax.set_yticks(range(6), [f"{LABELS[t]}  ·  {d}" for t, d in runs])
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.025, aspect=22)
    cb.set_label("Share (%)")
    cb.outline.set_visible(False)
    save(fig, out, "net-feature-shares")


def interaction_plot(records, out):
    pairs = sorted({(r["feature1"], r["feature2"]) for r in records})
    values = {
        (r["direction"], (r["feature1"], r["feature2"])): float(r["mean_abs_pair_mm"])
        for r in records
    }
    top = sorted(pairs, key=lambda k: -sum(values[d, k] for d in DIRECTIONS))[:5]
    fig, ax = plt.subplots(figsize=(9.2, 5.1))
    fig.subplots_adjust(left=0.22, right=0.96, top=0.77, bottom=0.22)
    fig.suptitle(
        "Leading target-month interactions in the GPM models",
        fontsize=16,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.863,
        "Five pairs ranked by their average strength across the two experiments.",
        ha="center",
        fontsize=10,
    )
    for off, d in zip([-0.16, 0.16], DIRECTIONS):
        y = np.arange(5) + off
        xx = np.array([values[d, k] for k in top])
        ax.barh(y, xx, height=0.26, color=COLORS[d], label=RUN_LABELS[d])
        for j, v in zip(y, xx):
            ax.text(v + 0.4, j, f"{v:.1f}", va="center", fontsize=9)
    ax.set_yticks(range(5), [f"{i} × {j}" for i, j in top])
    ax.invert_yaxis()
    ax.set_xlim(0, 47)
    ax.set_xlabel("Mean absolute full pair contribution, |2Φij| (mm)")
    axes_style(ax)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
        frameon=False,
    )
    save(fig, out, "gpm-pair-interactions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelcolor": "#233946",
            "text.color": "#233946",
        }
    )
    for file, fn in [
        ("test_metrics", score_plot),
        ("moisture_ratios", ratio_plot),
        ("feature_importance", importance_plot),
        ("gpm_interactions", interaction_plot),
    ]:
        fn(read(args.results / (file + ".csv")), args.output)


if __name__ == "__main__":
    main()
