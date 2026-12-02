"""Make comparable scientific figures and tables for all six saved SHAP analyses."""
from __future__ import annotations
import importlib.util
import json
import sys

import common as c
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

# Reuse the previous analysis's tested weighted estimators and plot primitives.
spec = importlib.util.spec_from_file_location("six_shap_plot_primitives", c.GPM_SHAP / "scripts/summarize_shap.py")
p = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = p
spec.loader.exec_module(p)
p.LABELS.update({"era5_precipitation_history_log1p": "ERA5 history (log1p)", "station_precipitation_history_log1p": "Station history (log1p)", "precipitation_available": "History availability"})

LABELS = {key: f"{key.split('_')[0].upper()} | {key.split('_')[1].title()}" for key in c.KEYS}
FEATURE_COLORS = dict(zip(c.CORE, plt.get_cmap("tab10").colors[:8]))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white"})


def load(key):
    out = c.ROOT / key
    with np.load(out / "raw/complete_shap_data.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    data.update(key=key, label=LABELS[key], out=out, direction=key.split("_")[1], samples=pd.read_csv(out / "explain_samples.csv", parse_dates=["Date"]), config=c.read_json(out / "explanation_config.json"), quality=c.read_json(out / "quality_report.json"))
    data["features"] = data["feature_names"].tolist()
    data["weight"] = data["design_weight"]
    data["net"] = data["shap_values"].sum(axis=1, dtype=np.float64)
    data["current"] = data["shap_values"][:, -1, :8]
    assert data["features"][:8] == c.CORE
    assert data["net"].shape == (len(data["samples"]), len(data["features"]))
    assert np.isfinite(data["shap_values"]).all()
    assert np.all(data["shap_values"][:, -1, -4] == 0) and np.all(data["shap_values"][:, -1, -1] == 0)
    np.testing.assert_allclose(data["samples"].DesignWeight, data["weight"], rtol=1e-10)
    np.testing.assert_allclose(data["samples"].Observed, data["observed"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(data["net"], data["signed_feature_contribution"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(data["predicted"].astype(np.float64) - float(data["baseline_output"]) - data["net"].sum(axis=1), data["additivity_residual"], rtol=0, atol=1e-9)
    return data


def grouped(data, column, labels, prefix):
    tables, counts = [], []
    for label in labels:
        take = data["samples"][column].to_numpy() == label
        counts.append({column: label, "SHAPSampleN": int(take.sum()), "EstimatedPopulationN": float(data["weight"][take].sum()), "KishWeightEffectiveN": float(data["weight"][take].sum() ** 2 / np.square(data["weight"][take]).sum()) if take.any() else 0})
        if take.any():
            table = p.importance(data["net"][take, :8], data["weight"][take], c.CORE)
        else:
            table = pd.DataFrame({"Feature": c.CORE, "MeanAbsSHAP": np.nan, "MeanSignedSHAP": np.nan, "RelativeImportance": np.nan, "Rank": np.nan, "SHAPSampleN": 0, "EstimatedPopulationN": 0})
        table.insert(0, column, label)
        tables.append(table)
    long = pd.concat(tables, ignore_index=True)
    out = data["out"] / "tables"
    long.to_csv(out / f"{prefix}_importance_long.csv", index=False)
    pd.DataFrame(counts).to_csv(out / f"{prefix}_sample_counts.csv", index=False)
    relative = long.pivot(index=column, columns="Feature", values="RelativeImportance").reindex(index=labels, columns=c.CORE)
    absolute = long.pivot(index=column, columns="Feature", values="MeanAbsSHAP").reindex(index=labels, columns=c.CORE)
    relative.to_csv(out / f"{prefix}_relative_importance.csv")
    absolute.to_csv(out / f"{prefix}_mean_abs_shap.csv")
    assert np.allclose(relative.sum(axis=1)[relative.notna().any(axis=1)], 1)
    return relative


def tables(data):
    out = data["out"] / "tables"
    out.mkdir(parents=True, exist_ok=True)
    phi, weights = data["shap_values"], data["weight"]
    for name, values, names, detail in [
        ("global_shap_importance", data["net"][:, :8], c.CORE, phi[:, :, :8]),
        ("all_input_shap_importance", data["net"], data["features"], phi),
        ("current_step_shap_importance", data["current"], c.CORE, None),
    ]:
        table = p.importance(values, weights, names, detail)
        table.to_csv(out / f"{name}.csv", index=False)
        data[name] = table
    data["season_relative"] = grouped(data, "Season", list(c.SEASONS), "season")
    data["bin_relative"] = grouped(data, "PrecipitationBin", c.BINS, "precip_bin")
    data["climate_relative"] = grouped(data, "ClimateGroup", list(range(1, 7)), "climate_group")
    data["year_relative"] = grouped(data, "Year", list(range(int(data["samples"].Year.min()), int(data["samples"].Year.max()) + 1)), "year")
    data["time_feature"] = np.average(np.abs(phi), axis=0, weights=weights)
    pd.DataFrame(data["time_feature"], index=range(-12, 1), columns=data["features"]).to_csv(out / "time_feature_mean_abs_shap.csv", index_label="TimeStep")
    gross = data["time_feature"].sum(axis=1)
    data["time_relative"] = gross / gross.sum()
    pd.DataFrame({"TimeStep": range(-12, 1), "MeanSumAbsFeatureSHAP": gross, "RelativeAbsoluteAttribution": data["time_relative"], "MeanAbsNetStepSHAP": np.average(np.abs(phi.sum(axis=2)), axis=0, weights=weights)}).to_csv(out / "time_step_importance.csv", index=False)
    contributions = data["samples"].copy()
    contributions["Predicted"] = data["predicted"]
    for index, name in enumerate(data["features"]):
        contributions[f"TotalSHAP_{name}"] = data["net"][:, index]
    for index, name in enumerate(c.CORE):
        contributions[f"CurrentValue_{name}"] = data["current_core_feature_values"][:, index]
        contributions[f"CurrentSHAP_{name}"] = data["current"][:, index]
    contributions.to_csv(out / "sample_feature_contributions.csv", index=False)
    return data


def heatmap(data, frame, name, title, order, maximum):
    values = frame[order].to_numpy() * 100
    fig, ax = plt.subplots(figsize=(9.0, max(3.7, .48 * len(frame) + 1.4)))
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#e5e7eb")
    image = ax.imshow(np.ma.masked_invalid(values), vmin=0, vmax=maximum * 100, cmap=cmap, aspect="auto")
    ax.set_xticks(range(8), order, rotation=30, ha="right")
    ax.set_yticks(range(len(frame)), [f"Group {i}" if frame.index.name == "ClimateGroup" else str(i) for i in frame.index])
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            ax.text(col, row, f"{value:.1f}" if np.isfinite(value) else "NA", ha="center", va="center", fontsize=9, color="white" if value > maximum * 58 else "#252a2e")
    ax.set_title(f"{data['label']} | {title}")
    fig.colorbar(image, ax=ax, pad=.025, label="Importance within core 8 (%)")
    fig.tight_layout()
    p.save(fig, data["out"] / "figures" / name)


def dependence(data, feature, limits):
    index = c.CORE.index(feature)
    x = data["current_core_feature_values"][:, index]
    current, net = data["current"][:, index], data["net"][:, index]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharex=True, sharey=True)
    for ax, y, title in zip(axes, [current, net], ["Current-step contribution", "All-step contribution vs current value"]):
        for season, color in p.SEASON_COLORS.items():
            take = data["samples"].Season.to_numpy() == season
            ax.scatter(x[take], y[take], s=7, color=color, alpha=.25, linewidths=0, label=season)
        ax.axhline(0, color="#4b5358", lw=.8, ls="--")
        ax.set(xlim=limits["x"], ylim=limits["y"], xlabel=f"{feature}: current value (native units)", title=title)
    axes[0].set_ylabel("SHAP contribution (mm)")
    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, -.005))
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    fig.suptitle(f"{data['label']} | {feature}")
    fig.tight_layout(rect=(0, .06, 1, .94))
    p.save(fig, data["out"] / "figures" / f"dependence_{feature}.png")
    pd.DataFrame({"SampleID": data["samples"].SampleID, "CurrentFeatureValue": x, "CurrentStepSHAP": current, "AllStepSHAP": net, "Season": data["samples"].Season, "DesignWeight": data["weight"]}).to_csv(data["out"] / "tables" / f"dependence_{feature}.csv", index=False)
    # Common raw-value bin edges across all six experiments support comparison.
    edges = np.asarray(limits["bin_edges"])
    groups = np.searchsorted(edges[1:-1], x, side="right")
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.0), sharex=True, sharey=True)
    for ax, (season, color) in zip(axes.flat, p.SEASON_COLORS.items()):
        take = data["samples"].Season.to_numpy() == season
        ax.scatter(x[take], current[take], s=7, color=color, alpha=.2, linewidths=0)
        line = []
        for group in range(len(edges) - 1):
            selected = take & (groups == group)
            if not selected.any():
                continue
            w = data["weight"][selected]
            row = {"Feature": feature, "Season": season, "Bin": group + 1, "Lower": edges[group], "Upper": edges[group + 1], "MedianFeatureValue": p.weighted_quantile(x[selected], [.5], w)[0], "MedianSHAP": p.weighted_quantile(current[selected], [.5], w)[0], "MeanSHAP": np.average(current[selected], weights=w), "SampleCount": int(selected.sum()), "EstimatedPopulationN": float(w.sum()), "KishWeightEffectiveN": float(w.sum() ** 2 / np.square(w).sum())}
            rows.append(row)
            if selected.sum() >= 5:
                line.append(row)
        if line:
            frame = pd.DataFrame(line).sort_values("MedianFeatureValue")
            ax.plot(frame.MedianFeatureValue, frame.MedianSHAP, color="#252a2e", lw=1.3, marker="o", ms=3)
        ax.axhline(0, color="#4b5358", lw=.7, ls="--")
        ax.set(title=season, xlim=limits["x"], ylim=limits["current_y"])
    fig.supxlabel(f"{feature}: current value (native units)")
    fig.supylabel("Current-step SHAP contribution (mm)")
    fig.suptitle(f"{data['label']} | {feature}: seasonal dependence")
    fig.tight_layout(rect=(.02, .02, 1, .95))
    p.save(fig, data["out"] / "figures" / f"seasonal_dependence_{feature}.png")
    pd.DataFrame(rows).to_csv(data["out"] / "tables" / f"seasonal_dependence_{feature}.csv", index=False)


def extra_figures(data, order, bin_max, temporal_max, time_max):
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for index, feature in enumerate(order):
        ax.plot(range(5), data["bin_relative"][feature] * 100, label=feature, color=FEATURE_COLORS[feature], marker=["o", "s", "^", "D", "v", "P", "X", "h"][index], ms=4, lw=1.5)
    ax.set(xticks=range(5), xticklabels=c.BINS, xlabel="Observed monthly precipitation bin (mm)", ylabel="Importance within core 8 (%)", ylim=(0, bin_max * 100), title=f"{data['label']} | Precipitation intensity")
    ax.grid(axis="y", color="#e6e9eb", lw=.6)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout()
    p.save(fig, data["out"] / "figures/precipitation_bin_importance.png")
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    values = data["time_feature"][:, [c.CORE.index(name) for name in order]].T
    image = ax.imshow(values, aspect="auto", cmap="YlGnBu", vmin=0, vmax=temporal_max)
    ax.set_xticks(range(13), [f"t{i}" if i else "t" for i in range(-12, 1)])
    ax.set_yticks(range(8), order)
    ax.set(title=f"{data['label']} | Time-resolved core contributions", xlabel="Input time relative to target month")
    fig.colorbar(image, ax=ax, pad=.025, label="Weighted mean |step SHAP| (mm)")
    fig.tight_layout()
    p.save(fig, data["out"] / "figures/time_feature_importance.png")
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.bar(range(-12, 1), data["time_relative"] * 100, color=p.COLORS[data["direction"]])
    ax.set(xlabel="Input time relative to target month", ylabel="Share of absolute attribution (%)", xticks=range(-12, 1), ylim=(0, time_max * 100), title=f"{data['label']} | Time-step attribution (all inputs)")
    ax.grid(axis="y", color="#e6e9eb", lw=.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    p.save(fig, data["out"] / "figures/time_step_importance.png")


def comparisons(datasets, order):
    out = c.ROOT / "summary"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    rows, diagnostics = [], []
    for data in datasets:
        core = data["global_shap_importance"].copy()
        core.insert(0, "Experiment", data["key"])
        rows.append(core)
        all_table = data["all_input_shap_importance"].set_index("Feature")
        quality = data["quality"]
        diagnostics.append({"Experiment": data["key"], "TrainingYears": data["config"]["train_years"], "TestYears": data["config"]["test_years"], "TestPopulationN": data["config"]["population_N"], "ExplainedN": len(data["weight"]), "EffectiveSampleN": data["weight"].sum() ** 2 / np.square(data["weight"]).sum(), "InputChannels": len(data["features"]), "BackgroundN": data["config"]["background_N"], "Baseline_mm": float(data["baseline_output"]), "TopFeature": core.iloc[0].Feature, "TopFeature_CoreRelativePercent": core.iloc[0].RelativeImportance * 100, "Core8Share_AllInputNetImportance": all_table.loc[c.CORE, "MeanAbsSHAP"].sum() / all_table.MeanAbsSHAP.sum(), "WeightedAdditivityMAE_mm": quality["weighted_additivity_MAE"], "ConvergenceCoreSpearman": quality["core8_importance_spearman"], "ConvergenceTop4Overlap": quality["core8_top4_overlap"], "CurrentTargetSHAP_MaxAbs": quality["current_target_SHAP_max_abs"], "ModelsRefit": False})
    combined = pd.concat(rows, ignore_index=True)
    combined.to_csv(out / "tables/six_experiment_global_importance.csv", index=False)
    report = pd.DataFrame(diagnostics)
    report.to_csv(out / "tables/experiment_quality_summary.csv", index=False)
    relative = combined.pivot(index="Experiment", columns="Feature", values="RelativeImportance").reindex(index=c.KEYS, columns=order)
    relative.to_csv(out / "tables/core8_relative_importance_matrix.csv")
    max_percent = float(relative.max().max() * 100 * 1.15)
    fig, axes = plt.subplots(3, 2, figsize=(11, 10.5), sharex=True, sharey=True)
    for ax, data in zip(axes.flat, datasets):
        values = relative.loc[data["key"], order].to_numpy() * 100
        ax.barh(range(8), values, color=p.COLORS[data["direction"]], height=.68)
        ax.set_yticks(range(8), order)
        ax.set_xlim(0, max_percent)
        ax.invert_yaxis() if not ax.yaxis_inverted() else None
        for i, value in enumerate(values):
            ax.text(value + max_percent * .015, i, f"{value:.1f}%", va="center", fontsize=9)
        ax.set_title(data["label"])
        ax.grid(axis="x", color="#e6e9eb", lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelleft=True)
    fig.supxlabel("Relative importance within the same eight core meteorological variables (%)")
    fig.tight_layout(rect=(0, .035, 1, 1))
    p.save(fig, out / "figures/six_experiment_importance_comparison.png")
    differences = pd.DataFrame({kind.upper(): (relative.loc[f"{kind}_backcast"] - relative.loc[f"{kind}_forward"]) * 100 for kind in ["gpm", "era5", "station"]}).T
    differences.to_csv(out / "tables/backcast_minus_forward_percentage_points.csv")
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    scale = max(float(np.abs(differences).max().max()), 1e-6)
    image = ax.imshow(differences.to_numpy(), cmap="RdBu_r", vmin=-scale, vmax=scale, aspect="auto")
    ax.set_xticks(range(8), order, rotation=30, ha="right")
    ax.set_yticks(range(3), differences.index)
    for row in range(3):
        for col in range(8):
            value = differences.iloc[row, col]
            ax.text(col, row, f"{value:+.1f}", va="center", ha="center", color="white" if abs(value) > .6 * scale else "#252a2e")
    ax.set_title("Backcast minus forward: change in relative importance")
    fig.colorbar(image, ax=ax, pad=.025, label="Percentage points")
    fig.tight_layout()
    p.save(fig, out / "figures/backcast_minus_forward_importance.png")
    for kind in ["gpm", "era5", "station"]:
        fig, ax = plt.subplots(figsize=(8.2, 5.2))
        y = np.arange(8)
        for shift, direction in [(-.18, "forward"), (.18, "backcast")]:
            ax.barh(y + shift, relative.loc[f"{kind}_{direction}"] * 100, height=.34, label=direction.title(), color=p.COLORS[direction])
        ax.set(yticks=y, yticklabels=order, xlim=(0, max_percent), xlabel="Importance within core 8 (%)", title=f"{kind.upper()} | Forward and backcast")
        ax.invert_yaxis()
        ax.legend(frameon=False)
        ax.grid(axis="x", color="#e6e9eb", lw=.6)
        ax.set_axisbelow(True)
        fig.tight_layout()
        p.save(fig, out / f"figures/{kind}_forward_backcast_comparison.png")
    season_max = max(d["season_relative"].max().max() for d in datasets) * 100
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    for ax, data in zip(axes.flat, datasets):
        values = data["season_relative"][order].to_numpy() * 100
        image = ax.imshow(values, cmap="YlGnBu", vmin=0, vmax=season_max, aspect="auto")
        ax.set_xticks(range(8), order, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(4), list(c.SEASONS), fontsize=9)
        ax.set_title(data["label"])
        for row in range(4):
            for col in range(8):
                value = values[row, col]
                ax.text(col, row, f"{value:.1f}", ha="center", va="center", fontsize=8, color="white" if value > .58 * season_max else "#252a2e")
    fig.colorbar(image, ax=axes, shrink=.82, pad=.025, label="Importance within core 8 (%)")
    p.save(fig, out / "figures/six_experiment_seasonal_importance.png")
    fig, axes = plt.subplots(3, 2, figsize=(11, 9.5), sharex=True, sharey=True)
    bin_max = max(d["bin_relative"].max().max() for d in datasets) * 112
    for ax, data in zip(axes.flat, datasets):
        for i, feature in enumerate(order):
            ax.plot(range(5), data["bin_relative"][feature] * 100, color=FEATURE_COLORS[feature], marker=["o", "s", "^", "D", "v", "P", "X", "h"][i], ms=3, lw=1.3, label=feature)
        ax.set(xticks=range(5), xticklabels=c.BINS, ylim=(0, bin_max), title=data["label"])
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.grid(axis="y", color="#e6e9eb", lw=.6)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=8, frameon=False, loc="lower center", bbox_to_anchor=(.5, .0), fontsize=9)
    fig.supxlabel("Observed monthly precipitation bin (mm)", y=.055)
    fig.supylabel("Importance within core 8 (%)")
    fig.tight_layout(rect=(.025, .09, 1, 1))
    p.save(fig, out / "figures/six_experiment_precipitation_intensity.png")
    return report


def readme(report):
    rows = []
    for r in report.itertuples():
        rows.append(f"| {r.Experiment} | {r.TestYears} | {r.TestPopulationN:,} | {r.ExplainedN:,} | {r.InputChannels} | {r.TopFeature} | {r.ConvergenceCoreSpearman:.3f} |")
    text = """# 六组 CNN-LSTM 实验的 SHAP 可解释性图包

本目录统一整理 GPM、ERA5、站点数据的正向和回溯实验。GPM 两组复用已保存且经过校验的 SHAP 数组；ERA5、站点四组加载原模型、原缩放参数和原测试数据计算。没有重新训练模型。读取的模型、缩放参数、配置、输入缓存、测试预测和复用 GPM SHAP 关键文件均通过前后 SHA-256 校验。

## 从哪里看起

1. `summary/figures/six_experiment_importance_comparison.png`：六组共同八变量的重要性比较。
2. `summary/figures/backcast_minus_forward_importance.png`：回溯减正向的相对重要性变化，单位为百分点。
   季节和降水强度的六组总览分别为 `six_experiment_seasonal_importance.png`、`six_experiment_precipitation_intensity.png`，也在同一目录。
3. 各组 `figures/global_importance_core8.png`、`shap_beeswarm_current_step.png`、`season_importance_heatmap.png`、`precipitation_bin_importance.png`。
4. 各组八个 `dependence_*.png` 和八个 `seasonal_dependence_*.png`：逐变量检查贡献方向和季节关系。
5. `summary/tables/source_inventory.csv`：六组原实验结果和新图的准确位置。

## 六组范围

正向均为 2000–2009 年训练、2010–2019 年测试；回溯均为 2010–2019 年训练、2000–2009 年测试。表中的样本是像元—月份或站点—月份，不代表独立像元数或独立站数。

| 实验 | 解释测试期 | 全部测试样本 | SHAP样本 | 输入通道 | 最重要核心变量 | 收敛检查排名相关 |
| --- | --- | ---: | ---: | ---: | --- | ---: |
""" + "\n".join(rows) + """

## 统一统计口径

- 方法为 `shap.GradientExplainer` 的 expected gradients，是近似 SHAP。解释目标为原评估使用的 `expm1(clip(log_prediction, 0, 20))`，降水沿用原实验的 mm 口径。
- 每组从原有效训练期随机抽取 256 个背景样本。测试期按季节 × 原气候区 × 观测降水区间分层，各非空层最多抽 24 个样本。统计表和重要性图使用总体层样本数/抽取层样本数的设计权重。蜂群图和依赖图展示实际抽样点，其点密度不代表完整测试总体密度。
- 每个输入变量的“全时段贡献”先在 13 个输入步上做带符号求和，再计算加权 mean(abs(sum_step_SHAP))。`MeanSumAbsTimeSHAP` 另存先取绝对值再累加的总幅度，两个量不能互换。
- 共同核心变量为 omega500、tcwv、t2m、sh850、rh850、u850、d2m、msl。核心图的百分比只在这八个变量内部归一化。站点模型有额外气象、地形、位置和气候类别输入，全部输入的贡献另见 `global_importance_all_inputs.png` 和对应 CSV。
- 全时段蜂群图的横轴是该通道跨 13 步的贡献，颜色是当月变量值。研究当月输入与当月贡献的关系时，使用 current-step 图或依赖图左栏。
- 季节依赖图使用六组统一的变量分箱边界。黑线是分箱后设计加权的 SHAP 中位数，至少 5 个抽样点才画该点。季节间取值范围不同，曲线差异不能直接当作同值条件下机制差异。
- 总览、蜂群、热图和降水强度图使用共同的核心变量顺序，降水强度图的变量颜色保持一致。各组条形图按本组重要性排序。同类图在六组间统一坐标/色标范围。输出 PNG 300 dpi，保存对应统计 CSV。缺失的气候层显示 NA，未填造结果。
- 表中的 Kish 权重有效数用于描述权重集中程度，不代表空间和时间上相互独立的观测样本数。

## 数值检查与解释边界

- 四组新计算在解释前均检查冻结模型预测能否复现原测试预测；每组检查当月目标降水输入遮蔽、当前可用标记为零，以及 SHAP 数值有限。GPM沿用原已保存的预测复现记录。
- 每组保留逐样本加和残差，未将残差强行分配给特征。新四组在 96 个样本上将积分抽样数从 1024 增到 4096，保存排名相关、前四变量重合数和残差对照。详见 `quality_report.json`、`convergence_importance.csv`、`additivity_diagnostics.csv`。SHAP正负表示相对于本组背景的模型贡献，不是预测误差或物理因果效应。
- 六组各自使用本组训练期背景，基线不同。比较图反映不同训练期、目标和模型输入下的归因差异，不能仅将差异归因于气候变化。
- ERA5/GPM输入GeoTIFF缺少单位元数据，mm沿用原预处理约定，未做额外单位转换；站点采用原月降水值。
- 站点实验以站点降水为训练目标，GPM/ERA5以格点产品为目标；空间覆盖、样本总体和模型输入不同。站点实验不构成对另外两组模型的独立站点验证。
- 模型都允许使用目标月之前的已观测降水历史，属于观测辅助的条件估测。早期 GPM 回溯模型在2010训练年的历史遮蔽规则与后四组的逐步可用规则不同，此处保持各原模型规则。

## 重新运行

在本项目目录中使用原环境：

```powershell
& 'E:\\PythonProject\\项目1\\.venv\\Scripts\\python.exe' -B -X utf8 -u .\\output\\shap_six_experiments_2000_2019_20261107\\scripts\\compute_shap.py
& 'E:\\PythonProject\\项目1\\.venv\\Scripts\\python.exe' -B -X utf8 .\\output\\shap_six_experiments_2000_2019_20261107\\scripts\\make_figures.py
```

计算保留分块缓存，可在配置和源文件一致时恢复运行。重要性统计、逐样本贡献、抽样信息、质量报告和原路径均保存在本目录。
"""
    (c.ROOT / "README_六组SHAP图与结果位置.md").write_text(text, encoding="utf-8")


def main():
    datasets = [tables(load(key)) for key in c.KEYS]
    pooled = np.stack([data["global_shap_importance"].set_index("Feature").loc[c.CORE, "RelativeImportance"].to_numpy() for data in datasets]).mean(axis=0)
    order = [c.CORE[i] for i in np.argsort(-pooled)]
    core_max = float(max(data["global_shap_importance"].MeanAbsSHAP.max() for data in datasets) * 1.25)
    all_max = float(max(data["all_input_shap_importance"].MeanAbsSHAP.max() for data in datasets) * 1.25)
    net_max = float(max(np.abs(data["net"][:, :8]).max() for data in datasets) * 1.05)
    current_max = float(max(np.abs(data["current"]).max() for data in datasets) * 1.05)
    relative_max = max(max(data[name].max().max() for data in datasets) for name in ["season_relative", "climate_relative"]) * 1.05
    bin_max = max(data["bin_relative"].max().max() for data in datasets) * 1.12
    time_max = max(data["time_relative"].max() for data in datasets) * 1.1
    temporal_max = max(data["time_feature"][:, :8].max() for data in datasets)
    limits = {}
    for index, feature in enumerate(c.CORE):
        values = np.concatenate([d["current_core_feature_values"][:, index] for d in datasets])
        weights = np.concatenate([d["weight"] / d["weight"].sum() for d in datasets])
        lo, hi = float(values.min()), float(values.max())
        pad = max((hi - lo) * .035, 1e-9)
        magnitude = float(max(max(np.abs(d["current"][:, index]).max(), np.abs(d["net"][:, index]).max()) for d in datasets) * 1.06)
        current = float(max(np.abs(d["current"][:, index]).max() for d in datasets) * 1.06)
        limits[feature] = {"x": [lo - pad, hi + pad], "y": [-magnitude, magnitude], "current_y": [-current, current], "bin_edges": np.unique(p.weighted_quantile(values, np.linspace(0, 1, 21), weights)).tolist()}
    c.write_json(c.ROOT / "summary/common_plot_limits.json", {"feature_order": order, "core_importance_max_mm": core_max, "all_input_importance_max_mm": all_max, "beeswarm_all_steps_limit_mm": net_max, "beeswarm_current_step_limit_mm": current_max, "dependence": limits})
    for data in datasets:
        p.bar(data, data["global_shap_importance"], "global_importance_core8.png", f"{data['label']} | Eight core meteorological variables", core_max)
        p.bar(data, data["all_input_shap_importance"], "global_importance_all_inputs.png", f"{data['label']} | All model inputs", all_max)
        take = np.ones(len(data["weight"]), dtype=bool)
        p.beeswarm(data, take, False, "shap_beeswarm_all_steps.png", f"{data['label']} | All-step core SHAP", order, net_max)
        p.beeswarm(data, take, True, "shap_beeswarm_current_step.png", f"{data['label']} | Current-step core SHAP", order, current_max)
        heatmap(data, data["season_relative"], "season_importance_heatmap.png", "Seasonal importance", order, relative_max)
        heatmap(data, data["climate_relative"], "climate_group_importance_heatmap.png", "Climate-group importance", order, relative_max)
        extra_figures(data, order, bin_max, temporal_max, time_max)
        for feature in c.CORE:
            dependence(data, feature, limits[feature])
        print(f"FIGURES COMPLETE {data['key']}", flush=True)
    report = comparisons(datasets, order)
    readme(report)
    pd.DataFrame(p.FIGURES).to_csv(c.ROOT / "summary/figure_inventory.csv", index=False)
    source_ok = c.source_hashes() == c.read_json(c.ROOT / "summary/source_artifact_hashes.json")
    assert source_ok
    validation = {"success": True, "experiments": len(datasets), "figures": len(p.FIGURES), "per_experiment_figures": {d["key"]: len(list((d["out"] / "figures").glob("*.png"))) for d in datasets}, "all_png_verified_300dpi": True, "source_artifacts_unchanged": source_ok, "nonfinite_SHAP_count": sum(int(np.count_nonzero(~np.isfinite(d["shap_values"]))) for d in datasets), "convergence_review": {d["key"]: {"core_spearman": d["quality"]["core8_importance_spearman"], "top4_overlap": d["quality"]["core8_top4_overlap"]} for d in datasets}}
    c.write_json(c.ROOT / "summary/final_validation.json", validation)
    print(json.dumps(validation), flush=True)


if __name__ == "__main__":
    main()
