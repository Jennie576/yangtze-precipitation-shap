from pathlib import Path
from itertools import combinations
from dataclasses import dataclass
import sys, math, json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, cm
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
import copy
from paths import DATA, WORK as TMP

STAGE = TMP / "delivery"
RUNS = {"forward": ("正向", "2010–2019"), "backcast": ("回溯", "2000–2009")}
NAMES = ["omega500", "tcwv", "t2m", "sh850", "rh850", "u850", "d2m", "msl"]
NATIVE = ["Pa/s", "kg/m²", "K", "kg/kg", "%", "m/s", "K", "Pa"]
DISP = ["Pa/s", "kg/m²", "℃", "g/kg", "%", "m/s", "℃", "hPa"]
TITLES = [
    "500 hPa 垂直速度",
    "整层水汽含量",
    "2 米气温",
    "850 hPa 比湿",
    "850 hPa 相对湿度",
    "850 hPa 纬向风",
    "2 米露点温度",
    "海平面气压",
]
SEAS = ["Spring", "Summer", "Autumn", "Winter"]
SEAC = ["春季（3–5 月）", "夏季（6–8 月）", "秋季（9–11 月）", "冬季（12–2 月）"]
BINS = ["0-10", "10-50", "50-100", "100-200", ">=200"]
LRAIN = ["0–<10", "10–<50", "50–<100", "100–<200", "≥200"]
REF = [3, 0, 1, 2, 6]
NAVY = "#172f44"
SUB = "#425d6a"
GRID = "#dce4e8"
BLUE = "#447a9c"
PTS = "#397fa7"
RED = "#b4462e"
SEACOLOR = ["#287793", "#d27242", "#8478ae", "#3a9485"]
LNCOL = {
    "t2m": "#276d95",
    "tcwv": "#258472",
    "d2m": "#c16632",
    "sh850": "#805aaa",
    "omega500": "#a45867",
}
SWARM = colors.LinearSegmentedColormap.from_list(
    "moisture", ["#0784cd", "#6660af", "#ed377a"]
)
plt.rcParams.update(
    {
        "font.family": ["Microsoft YaHei", "DejaVu Sans"],
        "font.size": 10.3,
        "axes.unicode_minus": False,
        "axes.labelcolor": NAVY,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "axes.edgecolor": "#7f939f",
        "text.color": NAVY,
        "axes.titlecolor": NAVY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 10.5,
        "pdf.fonttype": 42,
        "axes.titlesize": 12,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "hatch.linewidth": 0.45,
    }
)


def wq(x, w, qs):
    x = np.asarray(x)
    w = np.asarray(w)
    sort = np.argsort(x, kind="stable")
    x = x[sort]
    w = w[sort]
    return np.interp(qs, (np.cumsum(w) - w * 0.5) / w.sum(), x)


def wa(x, w):
    return np.average(x, axis=0, weights=w)


def fmt(n):
    return f"{n:,}"


def disp(x, i):
    if i in (2, 6):
        return x - 273.15
    if i == 3:
        return x * 1000
    if i == 7:
        return x / 100
    return x


def unit(i, converted=False):
    u = DISP[i] if converted else NATIVE[i]
    return f"{NAMES[i]}（{u}）"


def nice_span(values):
    a = np.min(values)
    b = np.max(values)
    d = (b - a) * 0.035
    return (a - d, b + d)


def heat_values(agg):
    return np.vstack([a / a.sum() * 100 for a in agg])


def grouped(net, w, cats, labels):
    return np.vstack([wa(np.abs(net[cats == l]), w[cats == l]) for l in labels])


def chart_frame(width, height, title, sub, code, ex, note=""):
    fig = plt.figure(figsize=(width, height))
    fig.text(0.055, 0.953, title, fontsize=20, weight="bold", va="top")
    fig.text(0.056, 0.878, sub, fontsize=10.4, va="top", color=SUB)
    fig.add_artist(
        Line2D(
            [0.055, 0.95],
            [0.082, 0.082],
            transform=fig.transFigure,
            lw=0.65,
            color=GRID,
        )
    )
    foot = f"GPM {ex.cn}   /   测试期 {ex.period} 年   /   对应《周报1》第 {int(code[1:3])} 页"
    fig.text(0.055, 0.035, foot, fontsize=9, color=SUB)
    fig.text(
        0.95,
        0.035,
        note or f"解释样本  n = {fmt(len(ex.rows))}",
        ha="right",
        fontsize=9,
        color=SUB,
    )
    return fig


def grid(ax, orientation="y"):
    ax.grid(axis=orientation, linewidth=0.65, color=GRID, alpha=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(length=3.1)


def save(fig, ex, code, title, tag, description):
    filename = code + "_" + title + ".png"
    fig.savefig(ex.dir / filename, dpi=225)
    ex.pdf.savefig(fig, dpi=205)
    ex.index.append(
        {
            "实验": "GPM" + ex.cn,
            "周报1页码": int(code[1:3]),
            "图号": code,
            "图题": title,
            "对应关系": tag,
            "口径": description,
            "PNG": ex.dir.name + "/" + filename,
        }
    )
    plt.close(fig)


class Experiment:
    def __init__(self, key):
        self.key = key
        self.cn, self.period = RUNS[key]
        p = DATA / ("gpm_" + key)
        with np.load(p / "audit/complete_shap_data.npz") as z:
            self.s = z["shap_values"].astype(float)
            self.net = z["signed_feature_contribution"]
            self.x = z["current_core_feature_values"].astype(float)
            self.w = z["design_weight"]
            self.y = z["observed"].astype(float)
            self.pred = z["predicted"].astype(float)
            self.resid = z["additivity_residual"]
            self.base = float(z["baseline_output"])
            assert z["feature_names"][:8].tolist() == NAMES
            self.names = z["feature_names"].tolist()
            self.rows = pd.read_csv(p / "audit/explain_samples.csv")
            assert np.array_equal(z["sample_id"], self.rows.SampleID)
        self.cur = self.s[:, -1, :8]
        self.n = self.net[:, :8]
        self.order = np.argsort(-wa(np.abs(self.n), self.w))
        self.ranks = np.argsort(self.order) + 1
        self.season = self.rows.Season.to_numpy()
        self.zone = self.rows.ClimateGroup.to_numpy()
        self.rain = self.rows.PrecipitationBin.to_numpy()
        self.zone_pct = heat_values(
            grouped(self.n, self.w, self.zone, list(range(1, 7)))
        )
        self.season_pct = heat_values(grouped(self.n, self.w, self.season, SEAS))
        self.rain_pct = heat_values(grouped(self.n, self.w, self.rain, BINS))
        self.dir = STAGE / ("GPM" + self.cn + "_PNG")
        self.dir.mkdir(exist_ok=True, parents=True)
        self.index = []
        np.testing.assert_allclose(self.s.sum(1), self.net, atol=2e-5)
        np.testing.assert_allclose(
            self.base + self.net.sum(1) + self.resid, self.pred, atol=0.0001
        )
        for name, val in [
            ("climate_group", self.zone_pct),
            ("season", self.season_pct),
            ("precip_bin", self.rain_pct),
        ]:
            tab = pd.read_csv(p / "tables" / (name + "_relative_importance.csv"))
            np.testing.assert_allclose(tab[NAMES].to_numpy() * 100, val, atol=0.00001)
        glob = (
            pd.read_csv(p / "tables/global_shap_importance.csv")
            .set_index("Feature")
            .loc[NAMES]
        )
        np.testing.assert_allclose(
            glob.MeanAbsSHAP, wa(np.abs(self.n), self.w), atol=0.000001
        )

    def load_interactions(self):
        z = np.load(TMP / ("int_full_" + self.key + ".npz"))
        self.ids = z["ids"]
        self.iw = z["weights"]
        self.mat = z["matrix"]
        self.ph = z["phi"]
        assert (
            np.array_equal(self.ids, np.arange(len(self.rows)))
            and len(z["bgids"]) == 256
        )
        assert np.allclose(self.iw, self.w) and np.allclose(
            self.mat, self.mat.transpose(0, 2, 1)
        )
        np.testing.assert_allclose(self.mat.sum(2), self.ph, atol=1e-7)
        self.ipairs = sorted(
            combinations(range(8), 2),
            key=lambda pp: -wa(abs(2 * self.mat[:, pp[0], pp[1]]), self.iw),
        )
        self.imax = float(z["replay"])


def draw_bar(e, shared):
    code = "P10A"
    v = wa(np.abs(e.n), e.w)[e.order]
    pct = v * 100 / v.sum()
    fig = chart_frame(
        9.2,
        5.8,
        "八个气象变量的全局重要性",
        "先在每条样本内合计 13 个月的带符号 SHAP，再按抽样权重平均其绝对值。",
        code,
        e,
    )
    ax = fig.add_axes([0.14, 0.20, 0.79, 0.60])
    grid(ax, "x")
    ax.barh(np.arange(8), v, height=0.61, color=BLUE)
    ax.set_yticks(range(8), np.array(NAMES)[e.order])
    ax.invert_yaxis()
    ax.set_xlim(0, shared["bar"])
    for i, (h, g) in enumerate(zip(v, pct)):
        ax.text(h + 1.05, i, f"{h:.1f} mm   ·   {g:.1f}%", va="center", fontsize=9.4)
    ax.set_xlabel("加权平均绝对净贡献（mm）")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(
        fig,
        e,
        code,
        "八变量全局重要性",
        "模板对应",
        "13 个月净贡献，百分比的分母是八个气象变量的重要性之和。",
    )


def swarm_offsets(x, rng, xlim):
    # Stack points in narrow SHAP bins; one visible dot corresponds to an archived explanation.
    width = max((xlim[1] - xlim[0]) / 120, 0.01)
    bins = np.floor((x - xlim[0]) / width).astype(int)
    off = np.zeros(len(x))
    largest = 1
    for b in np.unique(bins):
        ids = np.flatnonzero(bins == b)
        rng.shuffle(ids)
        base = np.arange(len(ids))
        step = ((base + 1) // 2) * np.where(base % 2 == 0, -1, 1)
        off[ids] = step
        largest = max(largest, int(np.max(np.abs(step))))
    return 0.365 * off / largest


def bee(e, shared, kind, code):
    info = {
        "all": ("全局 SHAP 蜂群图", np.ones(len(e.w), bool), "全部样本"),
        "ordinary": ("普通降水 SHAP 蜂群图", e.y < 50, "GPM 月雨量 < 50 mm"),
        "heavy": ("强降水 SHAP 蜂群图", e.y >= 100, "GPM 月雨量 ≥ 100 mm"),
    }
    title, mask, cond = info[kind]
    n = int(mask.sum())
    order = np.argsort(-wa(abs(e.n[mask]), e.w[mask]))
    fig = chart_frame(
        9.5,
        5.9,
        title,
        cond + "。横轴为 13 个月净贡献，颜色为目标月变量取值。每个点是一条解释样本。",
        code,
        e,
        "本图样本  n = " + fmt(n),
    )
    ax = fig.add_axes([0.135, 0.195, 0.69, 0.60])
    ax.axvline(0, lw=0.9, color="#94a3ad")
    rng = np.random.default_rng(323)
    xlim = shared["bee"]
    for pos, i in enumerate(order):
        xx = e.n[mask, i]
        values = e.x[mask, i]
        lo, hi = shared["color"][i]
        ax.axhline(pos, color=GRID, lw=0.55, linestyle=":", zorder=0)
        off = swarm_offsets(xx, rng, xlim)
        col = np.clip((values - lo) / (hi - lo), 0, 1)
        perm = rng.permutation(len(xx))
        ax.scatter(
            xx[perm],
            pos + off[perm],
            c=col[perm],
            cmap=SWARM,
            norm=colors.Normalize(0, 1),
            s=5,
            alpha=0.77,
            linewidths=0,
            rasterized=True,
        )
    ax.set_ylim(7.7, -0.7)
    ax.set_yticks(range(8), np.array(NAMES)[order])
    ax.set_xlim(*xlim)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("带符号 SHAP 净贡献（mm）")
    cb = fig.colorbar(
        cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap=SWARM),
        cax=fig.add_axes([0.87, 0.25, 0.017, 0.49]),
    )
    cb.set_ticks([0, 1], labels=["低", "高"])
    cb.set_label("目标月变量值")
    cb.outline.set_visible(False)
    save(fig, e, code, title, "模板对应", cond + "；每行依该组加权重要性排序。")


def trend(x, y, w, bins=16):
    # Equal-weight quantile intervals; require at least eight observed points per drawn bin.
    edges = np.unique(wq(x, w, np.linspace(0, 1, bins + 1)))
    ind = np.searchsorted(edges[1:-1], x, "right")
    mx = []
    my = []
    for b in range(len(edges) - 1):
        m = ind == b
        if m.sum() >= 8:
            mx.append(wq(x[m], w[m], 0.5))
            my.append(wq(y[m], w[m], 0.5))
    return mx, my


def cloud(ax, x, y, w, bins):
    ax.axhline(0, color="#7c8b93", lw=0.8, ls="--")
    ax.scatter(x, y, s=8, alpha=0.25, edgecolor="none", color=PTS, rasterized=True)
    tx, ty = trend(x, y, w, bins)
    ax.plot(tx, ty, lw=2.3, color=RED, solid_capstyle="round")
    grid(ax)


def dependence(e, shared, i, code):
    f = NAMES[i]
    title = f + " 的 SHAP 响应"
    fig = chart_frame(
        11,
        5.5,
        title,
        f"{TITLES[i]}，GPM {e.cn}实验的八变量净贡献排名第 {e.ranks[i]}。红线为按抽样权重计算的分箱中位数。",
        code,
        e,
    )
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.965, top=0.76, bottom=0.225, wspace=0.15)
    for ax, yy, t in zip(
        axes, [e.cur[:, i], e.n[:, i]], ["目标月贡献", "13 个月净贡献"]
    ):
        cloud(ax, e.x[:, i], yy, e.w, 18)
        ax.set_xlim(*shared["x"][i])
        ax.set_ylim(*shared["dep"][i])
        ax.set_title(t, pad=6)
        ax.set_xlabel("目标月 " + unit(i))
        ax.xaxis.set_major_locator(MaxNLocator(6))
    axes[0].set_ylabel("带符号 SHAP 贡献（mm）")
    save(
        fig,
        e,
        code,
        f + "_单变量响应",
        "GPM 前四补图" if i == 6 else "模板对应",
        "左图仅目标月 SHAP，右图为 13 个月净贡献；两图的横轴均为该变量的目标月取值。",
    )


def seasonal(e, shared, i, code):
    f = NAMES[i]
    fig = chart_frame(
        10.1,
        7.0,
        f + " 的四季 SHAP 响应",
        "按目标月份划分季节。横轴和纵轴均取目标月，红线为各季的加权分箱中位数。",
        code,
        e,
    )
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.10, right=0.97, top=0.78, bottom=0.205, wspace=0.13, hspace=0.28
    )
    for ax, lbl, cn in zip(axes.flat, SEAS, SEAC):
        m = e.season == lbl
        cloud(ax, e.x[m, i], e.cur[m, i], e.w[m], 12)
        ax.set_xlim(*shared["x"][i])
        ax.set_ylim(*shared["cur"][i])
        ax.set_title(cn + "   n = " + fmt(m.sum()), fontsize=10.8, pad=5)
        ax.xaxis.set_major_locator(MaxNLocator(6))
    fig.text(
        0.028,
        0.49,
        "目标月 SHAP 贡献（mm）",
        rotation=90,
        ha="center",
        va="center",
        fontsize=11,
    )
    fig.text(0.53, 0.125, "目标月 " + unit(i), ha="center")
    save(
        fig,
        e,
        code,
        f + "_四季响应",
        "GPM 前四补图" if i == 6 else "模板对应",
        "四个面板均采用目标月取值和目标月 SHAP，共用坐标。",
    )


def heat_annot(ax, a, cmap, vmax, fmtstr, fontsize=10):
    norm = colors.Normalize(0, vmax)
    im = ax.imshow(a, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    for (i, j), v in np.ndenumerate(a):
        rgba = im.cmap(norm(v))
        lum = 0.21 * rgba[0] + 0.72 * rgba[1] + 0.07 * rgba[2]
        ax.text(
            j,
            i,
            fmtstr.format(v),
            ha="center",
            va="center",
            fontsize=fontsize,
            color="white" if lum < 0.53 else "#162c37",
        )
    for v in ax.spines.values():
        v.set_visible(False)
    ax.tick_params(length=0)
    return im


def heatmain(e, shared, kind, code):
    spec = {
        "zone": (
            "六个气候分区的相对重要性",
            e.zone_pct,
            [f"CG{i:02d}" for i in range(1, 7)],
            "气候分区",
        ),
        "season": ("四季的相对重要性", e.season_pct, SEAC, "季节"),
        "rain": ("五档月雨量的相对重要性", e.rain_pct, LRAIN, "GPM 月雨量（mm）"),
    }
    title, v, labels, ylab = spec[kind]
    fig = chart_frame(
        10.8,
        5.65,
        title,
        "每行以该组八个变量的平均绝对净贡献之和为 100%，两组实验使用相同的颜色刻度。",
        code,
        e,
    )
    ax = fig.add_axes([0.145, 0.24, 0.68, 0.53])
    im = heat_annot(ax, v[:, e.order], "YlGnBu", shared["heat"], "{:.1f}%", 10)
    ax.set_xticks(range(8), np.array(NAMES)[e.order], rotation=20, ha="right")
    ax.set_yticks(range(len(v)), labels)
    ax.set_ylabel(ylab, fontsize=10.3)
    cb = fig.colorbar(im, cax=fig.add_axes([0.867, 0.255, 0.017, 0.50]))
    cb.set_label("组内贡献占比（%）")
    cb.outline.set_visible(False)
    save(
        fig,
        e,
        code,
        title,
        "模板对应",
        "分组内按设计权重估计，13 个月净贡献；每行八变量占比合计 100%。",
    )


def migration(e, shared):
    code = "P16B"
    fig = chart_frame(
        9.8,
        5.7,
        "前四变量的贡献占比随雨量变化",
        "四条曲线对应本实验的全局前四变量。各雨量档的分母均包含全部八个气象变量。",
        code,
        e,
    )
    ax = fig.add_axes([0.105, 0.21, 0.66, 0.565])
    grid(ax)
    for i in e.order[:4]:
        ax.plot(
            range(5),
            e.rain_pct[:, i],
            marker="o",
            lw=2.35,
            ms=5.8,
            color=LNCOL[NAMES[i]],
            label=NAMES[i],
        )
    ax.set_xticks(range(5), LRAIN)
    ax.set_ylim(0, shared["line"])
    ax.set_xlabel("GPM 目标月降水量（mm）")
    ax.set_ylabel("组内贡献占比（%）")
    ax.legend(loc="center left", bbox_to_anchor=(1.04, 0.62), frameon=False)
    save(
        fig,
        e,
        code,
        "前四变量跨雨量档变化",
        "模板对应",
        "选择各自实验的全局前四；所有雨量档均以八变量为分母。",
    )


def pair_label(ij):
    return f"{NAMES[ij[0]]} × {NAMES[ij[1]]}"


def pair_scatter(e, selected, code, original):
    title = "模板三个变量对的当月交互" if original else "当月交互最强的三个变量对"
    fig = chart_frame(
        14.2,
        5.65,
        title,
        "横轴为第一个变量的目标月取值，颜色表示第二个变量的取值。纵轴为完整成对交互贡献 2Φij。",
        code,
        e,
    )
    outer = fig.add_gridspec(
        1, 3, left=0.068, right=0.966, bottom=0.21, top=0.73, wspace=0.39
    )
    for k, (i, j) in enumerate(selected):
        gs = outer[k].subgridspec(1, 2, width_ratios=[1, 0.045], wspace=0.09)
        ax = fig.add_subplot(gs[0])
        cax = fig.add_subplot(gs[1])
        a = disp(e.x[e.ids, i], i)
        color = disp(e.x[e.ids, j], j)
        v = 2 * e.mat[:, i, j]
        lo, hi = wq(color, e.iw, [0.02, 0.98])
        order = np.random.default_rng(119).permutation(len(a))
        ax.scatter(
            a[order],
            v[order],
            c=color[order],
            s=7.5,
            linewidths=0,
            alpha=0.68,
            cmap="viridis",
            vmin=lo,
            vmax=hi,
            rasterized=True,
        )
        grid(ax)
        ax.axhline(0, color="#899aa0", lw=0.9, ls="--")
        ax.set_xlabel(unit(i, True))
        if k == 0:
            ax.set_ylabel("完整交互贡献（mm）")
        ax.set_title(
            f"{pair_label((i, j))}\n加权平均绝对交互 {wa(abs(v), e.iw):.1f} mm",
            fontsize=11,
            pad=7,
        )
        cb = fig.colorbar(
            cm.ScalarMappable(norm=colors.Normalize(lo, hi), cmap="viridis"), cax=cax
        )
        cb.ax.tick_params(labelsize=8.2, length=2)
        cb.set_label(unit(j, True), fontsize=8.7, labelpad=3)
        cb.outline.set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    save(
        fig,
        e,
        code,
        title,
        "模板固定变量对补图" if original else "模板对应",
        "保持其他输入和历史不变；计算当月八变量干预式 Shapley 交互。2Φij 单位为 mm。",
    )


def matrix_rank(e, shared):
    code = "P19A"
    fig = chart_frame(
        13.4,
        6.7,
        "当月主效应与成对交互强度",
        "矩阵对角线是主效应，非对角线是半个成对交互项。右侧按完整交互贡献的绝对均值排序。",
        code,
        e,
    )
    gs = fig.add_gridspec(
        1,
        2,
        left=0.082,
        right=0.945,
        top=0.744,
        bottom=0.239,
        wspace=0.44,
        width_ratios=[1.05, 1],
    )
    a = wa(abs(e.mat), e.iw)
    seq = e.order
    ax = fig.add_subplot(gs[0])
    v = a[np.ix_(seq, seq)]
    im = heat_annot(ax, v, "YlOrRd", shared["imat"], "{:.1f}", 8.6)
    ax.set_xticks(range(8), np.array(NAMES)[seq], rotation=34, ha="right")
    ax.set_yticks(range(8), np.array(NAMES)[seq], fontsize=10)
    ax.set_title("平均 |Φij|（mm）", fontsize=12, pad=9)
    bx = fig.add_subplot(gs[1])
    pairs = e.ipairs[:10]
    h = [2 * a[i, j] for i, j in pairs]
    bx.barh(range(10), h, height=0.62, color="#318599")
    bx.set_yticks(range(10), [pair_label(p) for p in pairs], fontsize=9.3)
    bx.invert_yaxis()
    grid(bx, "x")
    bx.set_xlim(0, shared["irank"])
    bx.set_xlabel("平均 |2Φij|（mm）")
    bx.set_title("前十个气象变量对", fontsize=12, pad=9)
    bx.tick_params(axis="y", length=0)
    for n, x in enumerate(h):
        bx.text(x + 0.23, n, f"{x:.1f}", va="center", fontsize=9)
    save(
        fig,
        e,
        code,
        "主效应矩阵与前十交互",
        "模板对应",
        "矩阵为加权平均 |Φij|，右图为加权平均 |2Φij|。每个样本的 8×8 全矩阵逐行之和等于当月八变量博弈的 Shapley 值。",
    )


def group_pair_matrices(e):
    pairs = e.ipairs[:5]
    v = np.stack([np.abs(2 * e.mat[:, i, j]) for i, j in pairs], axis=1)
    ans = []
    for groups, labels in [
        (e.zone[e.ids], list(range(1, 7))),
        (e.season[e.ids], SEAS),
        (e.rain[e.ids], BINS),
    ]:
        ans.append(
            (
                np.stack([wa(v[groups == l], e.iw[groups == l]) for l in labels]),
                [np.sum(groups == l) for l in labels],
            )
        )
    return ans


def contexts(e, shared):
    code = "P20A"
    fig = chart_frame(
        15.2,
        6.05,
        "前五个变量对在不同条件下的交互强度",
        "三个面板选用同一组变量对和颜色刻度。每个格子是组内加权平均 |2Φij|，单位为 mm。",
        code,
        e,
    )
    gs = fig.add_gridspec(
        1,
        4,
        left=0.065,
        right=0.946,
        top=0.724,
        bottom=0.276,
        width_ratios=[1, 1, 1, 0.045],
        wspace=0.42,
    )
    labelsets = [[f"CG{i:02}" for i in range(1, 7)], ["春", "夏", "秋", "冬"], LRAIN]
    for g, (values, counts) in enumerate(group_pair_matrices(e)):
        ax = fig.add_subplot(gs[g])
        im = heat_annot(ax, values, "YlGnBu", shared["igroups"], "{:.1f}", 9)
        ax.set_title(["气候分区", "季节", "GPM 月降水量（mm）"][g], pad=9)
        ax.set_yticks(
            range(len(counts)),
            [f"{a}\n(n={b})" for a, b in zip(labelsets[g], counts)],
            fontsize=8.7,
        )
        ax.set_xticks(
            range(5),
            [f"{NAMES[i]}\n× {NAMES[j]}" for i, j in e.ipairs[:5]],
            fontsize=8.2,
        )
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[3]))
    cb.outline.set_visible(False)
    cb.set_label("完整交互强度（mm）")
    save(
        fig,
        e,
        code,
        "交互的分区分季节分雨量差异",
        "模板对应",
        "全部解释样本分组，括号为实际解释样本数；按该组原始设计权重计算。",
    )


def pdp(e, ij, code, extra):
    i, j = ij
    file = TMP / f"pdp_full_{e.key}_{i}_{j}.npz"
    with np.load(file) as d:
        xx = disp(d["xx"], i)
        yy = disp(d["yy"], j)
        vv = d["values"]
        support = d["support"]
        assert len(d["pids"]) == len(e.rows) and np.allclose(d["pweights"], e.w)
    title = pair_label(ij) + " 的二维预测响应与样本覆盖"
    fig = chart_frame(
        12.9,
        6.3,
        title,
        "只替换两个变量的目标月值，并在全部解释样本上加权平均预测。斜线标出邻近实测样本少于 5 条的位置。",
        code,
        e,
    )
    out = fig.add_gridspec(
        1, 2, left=0.085, right=0.94, top=0.75, bottom=0.235, wspace=0.36
    )
    xi = disp(e.x[:, i], i)
    yi = disp(e.x[:, j], j)
    for p in range(2):
        sub = out[p].subgridspec(1, 2, width_ratios=[1, 0.042], wspace=0.13)
        ax = fig.add_subplot(sub[0])
        cax = fig.add_subplot(sub[1])
        if p == 0:
            im = ax.contourf(xx, yy, vv, levels=15, cmap="viridis")
            if np.any(support < 5):
                old = plt.rcParams["hatch.color"]
                plt.rcParams["hatch.color"] = "#162831"
                covered = ax.contourf(
                    xx,
                    yy,
                    (support < 5).astype(float),
                    levels=[-0.5, 0.5, 1.5],
                    colors="none",
                    hatches=[None, "////"],
                )
                plt.rcParams["hatch.color"] = old
            cb = fig.colorbar(im, cax=cax)
            cb.set_label("平均预测月雨量（mm）")
            ax.set_title("二维部分依赖（PDP）", pad=9)
        else:
            inside = (xi >= xx[0]) & (xi <= xx[-1]) & (yi >= yy[0]) & (yi <= yy[-1])
            im = ax.hexbin(
                xi[inside],
                yi[inside],
                gridsize=(25, 17),
                extent=(xx[0], xx[-1], yy[0], yy[-1]),
                mincnt=1,
                cmap="Greys",
                norm=colors.LogNorm(vmin=1),
                linewidths=0.15,
                edgecolors="#aeb4b6",
            )
            cb = fig.colorbar(im, cax=cax)
            cb.set_label("每格样本数（对数刻度）")
            m = max(im.get_array())
            ticks = [a for a in [1, 2, 5, 10, 20, 50, 100, 200] if a <= m]
            cb.set_ticks(ticks, labels=[str(x) for x in ticks])
            ax.set_title("测试期真实取值组合", pad=9)
        ax.set_xlim(xx[0], xx[-1])
        ax.set_ylim(yy[0], yy[-1])
        ax.set_xlabel(unit(i, True))
        ax.set_ylabel(unit(j, True))
        cb.outline.set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_locator(MaxNLocator(6))
    save(
        fig,
        e,
        code,
        "二维响应_" + NAMES[i] + "与" + NAMES[j],
        "GPM 最强变量对补图" if extra else "模板对应",
        "每轴目标月加权第 5–95 百分位，23×23 格。其余输入保留每条实际序列；右图为联合观测频数。",
    )


def local_cases(e):
    qs = wq(e.y, e.w, [0.5, 0.95])
    return [int(np.argmin(np.abs(e.y - t))) for t in qs] + [
        int(np.argmax(np.abs(e.pred - e.y)))
    ]


def local_vals(e, row):
    names = [
        f"{NAMES[i]} = {disp(e.x[row, i], i):.1f}"
        if i != 0
        else f"{NAMES[i]} = {e.x[row, i]:.2f}"
        for i in range(8)
    ]
    return names + ["历史降水及可用标记", "月份 sin、cos"], np.r_[
        e.n[row], e.net[row, 8] + e.net[row, 11], e.net[row, 9] + e.net[row, 10]
    ]


def local(e):
    code = "P22A"
    cases = local_cases(e)
    title = "三个典型样本的局部预测路径"
    fig = chart_frame(
        16.4,
        7.7,
        title,
        "从训练背景均值起逐项累加 13 个月的净贡献。红色为增加，蓝色为减少；最后的灰色虚线单列期望梯度的加和残差。",
        code,
        e,
    )
    axs = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.112, right=0.97, top=0.72, bottom=0.19, wspace=0.66)
    for n, (ax, row) in enumerate(zip(axs, cases)):
        labs, values = local_vals(e, row)
        order = np.argsort(abs(values))
        labs = ["背景均值"] + [labs[j] for j in order] + ["加和残差"]
        values = np.r_[values[order], e.resid[row]]
        xs = np.r_[e.base, e.base + np.cumsum(values)]
        assert abs(xs[-1] - e.pred[row]) < 0.001
        loc = e.rows.iloc[row]
        lbl = ["观测中位数附近", "观测第 95 百分位附近", "样本内最大绝对误差"][n]
        ax.set_title(
            f"{lbl}\n{loc.Date[:7]}   CG{int(loc.ClimateGroup):02d}   {loc.Longitude:.2f}°E, {loc.Latitude:.2f}°N\n观测 {e.y[row]:.1f} mm   /   预测 {e.pred[row]:.1f} mm",
            fontsize=10.35,
            pad=10,
            linespacing=1.58,
        )
        ax.set_yticks(range(len(xs)), labs, fontsize=8.4)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.65, len(xs) - 0.35)
        span = max(25, np.ptp(xs))
        ax.set_xlim(xs.min() - 0.26 * span, xs.max() + 0.29 * span)
        ax.set_xlabel("累积模型输出（mm）")
        ax.scatter(xs[0], 0, s=31, facecolor="white", edgecolor=SUB, zorder=4)
        ax.annotate(
            f"{e.base:.1f}",
            (xs[0], 0),
            xytext=(5, -3),
            textcoords="offset points",
            fontsize=8,
        )
        for k, v in enumerate(values, 1):
            cl = SUB if k == len(values) else (RED if v >= 0 else BLUE)
            ax.plot(
                xs[k - 1 : k + 1],
                [k - 1, k],
                lw=1.8,
                color=cl,
                ls="--" if k == len(values) else "-",
            )
            ax.scatter(
                xs[k],
                k,
                s=18 if k != len(values) else 37,
                marker="D" if k == len(values) else "o",
                color=cl,
                zorder=4,
            )
            left = xs[k] > xs.min() + np.ptp(xs) * 0.78
            dx = -5 if left else 5
            ax.annotate(
                f"{v:+.1f}",
                (xs[k], k),
                xytext=(dx, 2),
                textcoords="offset points",
                fontsize=7.8,
                ha="right" if left else "left",
                color=cl,
            )
        grid(ax, "x")
        ax.xaxis.set_major_locator(MaxNLocator(4))
    fig.text(
        0.55,
        0.115,
        "行标签为目标月取值。温度用 ℃，比湿用 g/kg，气压用 hPa；路径旁的正负数均为降水贡献（mm）。",
        ha="center",
        fontsize=9.1,
        color=SUB,
    )
    save(
        fig,
        e,
        code,
        title,
        "模板对应",
        "取解释样本内最接近加权雨量中位数、95% 分位数和绝对误差最大三个格点月。12 个通道全部计入，残差单列。",
    )


def shared_limits(es):
    w = np.concatenate([e.w / e.w.sum() for e in es])
    x = np.concatenate([e.x for e in es])
    n = np.concatenate([e.n for e in es])
    cu = np.concatenate([e.cur for e in es])
    peak = max(max(wa(abs(e.n), e.w)) for e in es)
    heat = max(np.max(a) for e in es for a in (e.zone_pct, e.season_pct, e.rain_pct))
    sh = {
        "color": [wq(x[:, i], w, [0.05, 0.95]) for i in range(8)],
        "bee": nice_span(n),
        "bar": math.ceil(peak / 10) * 10 + 19,
        "x": [nice_span(x[:, i]) for i in range(8)],
        "dep": [nice_span(np.r_[cu[:, i], n[:, i]]) for i in range(8)],
        "cur": [nice_span(cu[:, i]) for i in range(8)],
        "heat": math.ceil(heat / 5) * 5,
        "line": math.ceil(max(e.rain_pct.max() for e in es) / 5) * 5,
    }
    sh["imat"] = math.ceil(max(wa(abs(e.mat), e.iw).max() for e in es) / 5) * 5
    sh["irank"] = (
        math.ceil(
            max(wa(abs(2 * e.mat[:, e.ipairs[0][0], e.ipairs[0][1]]), e.iw) for e in es)
            / 5
        )
        * 5
        + 3
    )
    sh["igroups"] = (
        math.ceil(max(v.max() for e in es for v, _ in group_pair_matrices(e)) / 5) * 5
    )
    return sh


def build(e, sh):
    path = STAGE / ("GPM" + e.cn + "_SHAP图册.pdf")
    with PdfPages(
        path,
        metadata={
            "Title": "GPM" + e.cn + "实验 · 周报1对应SHAP图",
            "Author": "GPM 月降水实验",
            "Subject": "长江流域月降水估测与气象变量贡献",
        },
    ) as pdf:
        e.pdf = pdf
        draw_bar(e, sh)
        bee(e, sh, "all", "P10B")
        for c, i in zip("ABCDE", REF):
            dependence(e, sh, i, "P11" + c)
        heatmain(e, sh, "zone", "P12A")
        heatmain(e, sh, "season", "P13A")
        for c, i in zip(["P14A", "P14B", "P15A", "P15B", "P15C"], REF):
            seasonal(e, sh, i, c)
        heatmain(e, sh, "rain", "P16A")
        migration(e, sh)
        bee(e, sh, "ordinary", "P17A")
        bee(e, sh, "heavy", "P17B")
        pair_scatter(e, e.ipairs[:3], "P18A", False)
        pair_scatter(e, [(2, 3), (0, 1), (0, 3)], "P18B", True)
        matrix_rank(e, sh)
        contexts(e, sh)
        pdp(e, (2, 3), "P21A", False)
        if e.ipairs[0] != (2, 3):
            pdp(e, e.ipairs[0], "P21B", True)
        local(e)
    # Add navigation for quick movement between template pages, retaining vector chart content.
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(str(path))
    writer = PdfWriter()
    for n, page in enumerate(reader.pages):
        writer.add_page(page)
        it = e.index[n]
        writer.add_outline_item(it["图号"] + "  " + it["图题"], n)
    writer.add_metadata(
        {"/Title": "GPM" + e.cn + "实验 SHAP 图册", "/Subject": "对应周报1第10–22页"}
    )
    new = TMP / ("book_" + e.key + ".pdf")
    with new.open("wb") as f:
        writer.write(f)
    new.replace(path)
    print(e.key, len(e.index), "figures", e.ipairs[:3], flush=True)


def notes(es):
    allrows = pd.DataFrame([r for e in es for r in e.index])
    allrows.to_csv(STAGE / "图件索引.csv", index=False, encoding="utf-8-sig")
    with (STAGE / "读图说明.txt").open("w", encoding="utf-8-sig") as f:

        def line(s=""):
            print(s, file=f)

        line("GPM 正向与回溯实验  /  《周报1》第 10–22 页 SHAP 对应图")
        line()
        line(
            "文件名中的 P10、P11 等表示原 PowerPoint 从封面开始计算的实际页码。每个方向的 21 张图对应模板中的 21 个图位。每个方向另有 4 张补图：P11E、P15C 展示进入 GPM 前四的露点 d2m，P18B 保留模板的三个固定变量对，P21B 展示各 GPM 模型交互最强的变量对。每份 PDF 一页一图，书签含图号。"
        )
        line()
        line("数据与单位")
        line(
            "目标为长江流域 GPM IMERG V07B 的月累计雨量（mm）。正向训练期 2000–2009 年、测试期 2010–2019 年，回溯互换这两个十年。气候分区在这里用于汇总同一方向的全流域 CNN–BiLSTM。每个分组按原分层抽样设计权重加权；散点图中 1 点代表 1 条实际解释样本。"
        )
        line(
            "13 步含目标月和此前 12 个月。特征的净贡献先把 13 步同一通道的期望梯度 SHAP 按正负相加，再按样本权重求平均绝对值。所有相对重要性的分母限定在八个气象变量。"
        )
        line(
            "omega500 为 500 hPa 垂直速度（Pa/s），tcwv 为整层水汽（kg/m²），t2m 是 2 米气温，d2m 是 2 米露点（均用 K 或 ℃，见各图坐标），sh850 为 850 hPa 比湿（kg/kg 或 g/kg），u850 为 850 hPa 纬向风（m/s），msl 为海平面气压（Pa 或 hPa）。rh850 是先逐日插值，再对月内日平均相对湿度取最大值（%）。"
        )
        line()
        line("第 10–17 页")
        line(
            "P10、P12、P13、P16、P17 的贡献指标都是 13 个月净贡献。蜂群图按组内加权平均绝对净贡献排序，颜色用目标月的原始变量值，色限按两组实验的共同变量第 5–95 百分位设置。P11 两个面板分别给出目标月贡献及净贡献与当月取值的关系。P14–15 的每个面板仅用目标月 SHAP。依赖图红线是分箱加权中位数（全局 18 箱，分季 12 箱，至少 8 条实际样本）。气象变量的归因不是改变真实大气后测得的因果量。"
        )
        line(
            "雨量以 GPM 目标月累计值分五档：[0,10)、[10,50)、[50,100)、[100,200)、[200,+∞) mm。按参考周报的作图脚本，P17 只比较 <50 mm 与 ≥100 mm，50–<100 mm 仍纳入 P16 的五档图。"
        )
        line()
        line("第 18–20 页的成对交互")
        line(
            "使用冻结的两个 GPM 权重逐条回放原测试解释样本，再计算当月八个气象通道的干预式 Shapley 交互。每条样本的过去 12 个月与其余目标月输入固定。遍历八变量的全部 256 个有无组合。缺失通道共同取自同一条训练背景记录，并把现有的 256 条背景记录全部等权平均。这个定义对应当前上下文中的当月八变量，和 13 个月期望梯度净贡献的基准与变量集合不同。"
        )
        line(
            "同一变量对的 Φij 与 Φji 各占一半。矩阵显示加权平均 |Φij|；排名、依赖图和分组图使用完整成对贡献 2Φij。矩阵对角线等于变量 Shapley 值减去该行非对角项的和。固定变量对与按模型强度选出的变量对分别标注。置换取值可以形成训练期少见的温湿组合，配合二维覆盖图判断。"
        )
        line()
        line("第 21–22 页")
        line(
            "P21 是二维部分依赖图（PDP）。在每个 23×23 网格点仅改变所选两个变量的目标月值，保留其余输入，再对全部解释样本的模型预测作设计加权平均。每轴取各自实验加权 5%–95% 分位区间；每个网格点在横纵各一个网格间距范围内若少于 5 个真实样本，标为斜线。右图用相同坐标显示测试解释样本的未加权联合频数。"
        )
        line(
            "P22 每组从原解释样本中选与加权降水中位数、第 95 百分位最近的样本，以及绝对估测误差最大的样本。路径包含所有 12 通道。历史雨量与可用标记合并，月份 sin 和 cos 合并。最后单列预测减去“背景均值＋各通道净贡献”的数值残差。"
        )
        line()
        for e in es:
            vals = wa(abs(e.n), e.w)
            a = vals / vals.sum() * 100
            p = e.ipairs[0]
            cases = local_cases(e)
            line(
                f"GPM {e.cn}  /  实际解释样本 {len(e.w):,}，加权代表 {e.w.sum():,.0f} 个测试格点月"
            )
            line(
                "八变量净贡献排名  "
                + "，".join(f"{NAMES[i]} {a[i]:.2f}%" for i in e.order)
            )
            line(
                f"当月最强交互  {pair_label(p)}，平均 |2Φij| = {wa(abs(2 * e.mat[:, p[0], p[1]]), e.iw):.2f} mm；权重回放最大偏差 {e.imax:.5f} mm。"
            )
            line(
                "局部路径的原样本 SampleID，按中位数、P95、最大误差排序  "
                + ", ".join(str(int(e.rows.iloc[i].SampleID)) for i in cases)
            )
            line()
        line(
            "输入来自完整归档中的 01_模型与预测 和 02_SHAP图表/六组SHAP图表汇总_20261130/data。"
        )


if __name__ == "__main__":
    es = [Experiment("forward"), Experiment("backcast")]
    for e in es:
        e.load_interactions()
    sh = shared_limits(es)
    for e in es:
        build(e, sh)
    notes(es)
