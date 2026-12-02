"""Draw the original and controlled SHAP contrasts from the saved statistics."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parent
FONT = Path("C:/Windows/Fonts/msyh.ttc")
TEAL = "#147589"
GRAY = "#79838D"
INK = "#203647"


def draw(ax, rows, xlabel, title):
    for i, (name, old, controlled, low, high) in enumerate(rows):
        if i % 2 == 0:
            ax.axhspan(i - 0.48, i + 0.48, color="#F2F6F7", zorder=0)
        ax.scatter(old, i - 0.13, marker="D", s=29, facecolor="white", edgecolor=GRAY, linewidth=1.3, zorder=4)
        ax.errorbar(controlled, i + 0.13, xerr=[[controlled - low], [high - controlled]], color=TEAL,
                    marker="o", markersize=5.5, linewidth=1.65, capsize=3, zorder=5)
    ax.axvline(0, color="#8D9CA6", linewidth=0.9, zorder=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK)
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.set_xlabel(xlabel, labelpad=9, color=INK)
    ax.set_title(title, loc="left", pad=13, color=INK, fontsize=13, fontweight="bold")
    ax.tick_params(axis="y", length=0, pad=10)
    ax.tick_params(axis="x", color=GRAY, labelcolor=INK)
    ax.xaxis.grid(True, color="#DCE4E7", linewidth=0.8)
    ax.set_axisbelow(True)
    for edge in ("top", "left", "right"):
        ax.spines[edge].set_visible(False)
    ax.spines["bottom"].set_color("#A4B0B8")


def row(label, original, controlled, sign=1):
    low, high = sorted(sign * v for v in controlled["seed_range"])
    return label, sign * original, sign * controlled["mean"], low, high


def main():
    if FONT.exists():
        font_manager.fontManager.addfont(str(FONT))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(FONT)).get_name()
    plt.rcParams.update({"font.size": 10.5, "axes.unicode_minus": False, "figure.facecolor": "white"})
    data = json.loads((ROOT / "comparison.json").read_text(encoding="utf-8"))["directions"]
    direction_labels = {"forward": "正向", "backcast": "回溯"}
    ratio_rows, share_rows = [], []
    for label, pair, sign in [("GPM − ERA5", "gpm-era5", 1), ("GPM − 站点", "gpm-station", 1),
                              ("站点 − ERA5", "era5-station", -1)]:
        for direction in direction_labels:
            contrast = data[direction]["comparisons"][pair]
            ratio_rows.append(row(f"{label}  {direction_labels[direction]}", contrast["original_ratio_gap"],
                                  contrast["controlled_ratio_gap"]["net"], sign))
    for label, pair, feature, sign in [("tcwv  GPM − ERA5", "gpm-era5", "tcwv", 1),
                                       ("d2m  ERA5 − GPM", "gpm-era5", "d2m", -1),
                                       ("ω500  站点 − GPM", "gpm-station", "omega500", -1)]:
        for direction in direction_labels:
            contrast = data[direction]["comparisons"][pair]
            share_rows.append(row(f"{label}  {direction_labels[direction]}", contrast["original_share_gap_pp"][feature],
                                  contrast["controlled_share_gap_pp"][feature], sign))
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6))
    fig.subplots_adjust(left=0.137, right=0.965, bottom=0.19, top=0.78, wspace=0.60)
    draw(axes[0], ratio_rows, "tcwv/d2m 比值差", "第 8 页的水汽与露点贡献比")
    draw(axes[1], share_rows, "八变量内份额差（百分点）", "第 2 页的变量贡献份额")
    axes[0].set_xticks(np.arange(0, 2.3, 0.5))
    axes[0].set_xlim(-0.06, 2.24)
    axes[1].set_xticks([-4, 0, 4, 8, 12, 16, 20])
    axes[1].set_xlim(-4, 19)
    fig.text(0.06, 0.93, "只更换降水目标后，SHAP 差异保留多少", fontsize=19, color=INK, weight="bold")
    fig.legend(handles=[Line2D([0], [0], marker="D", markerfacecolor="white", markeredgecolor=GRAY,
                               color=GRAY, linestyle="none", label="原 PPT 差值"),
                        Line2D([0], [0], marker="o", color=TEAL, label="共同设定下只更换降水目标")],
               loc="upper right", bbox_to_anchor=(0.965, 0.90), frameon=False, ncol=2)
    fig.text(0.06, 0.07, "圆点为 3 个配对随机种子的平均值，横线为最小至最大值。正向和回溯分别在 2010–2019 年和 2000–2009 年测试。",
             color="#526779", fontsize=10)
    fig.savefig(ROOT / "降水目标对照_SHAP差异.png", dpi=230)
    plt.close(fig)


if __name__ == "__main__":
    main()
