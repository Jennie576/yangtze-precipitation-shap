"""Create weighted scientific SHAP tables and publication figures without fitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import common as c

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from PIL import Image
from matplotlib.colors import Normalize


LABELS = {"gpm_precipitation_history_log1p": "GPM history (log1p)", "month_sin": "Month sine",
          "month_cos": "Month cosine", "gpm_precipitation_available": "History availability"}
COLORS = {"forward": "#277f8e", "backcast": "#bc633b"}
SEASON_COLORS = dict(zip(c.SEASONS, ["#4c956c", "#d48a27", "#9b5d72", "#4388b0"]))
FIGURES = []


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with Image.open(path) as image:
        assert image.width > 600 and image.height > 500
        dpi = image.info.get("dpi", (0, 0))
        assert all(abs(value - 300) < 1 for value in dpi)
        FIGURES.append({"File": str(path), "Width": image.width, "Height": image.height,
                        "DPI": dpi[0], "VerifiedPNG": True})


def weighted_quantile(values, quantiles, weights):
    values, weights = np.asarray(values), np.asarray(weights)
    good = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[good], weights[good]
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    position = (np.cumsum(weights) - .5 * weights) / weights.sum()
    return np.interp(quantiles, position, values, left=values[0], right=values[-1])


def importance(contributions, weights, names, phi=None):
    magnitude = np.average(np.abs(contributions), axis=0, weights=weights)
    signed = np.average(contributions, axis=0, weights=weights)
    relative = magnitude / magnitude.sum() if magnitude.sum() > 0 else np.full(len(names), np.nan)
    table = pd.DataFrame({"Feature": names, "MeanAbsSHAP": magnitude,
                          "MeanSignedSHAP": signed, "RelativeImportance": relative})
    if phi is not None:
        table["MeanSumAbsTimeSHAP"] = np.average(np.abs(phi).sum(axis=1), axis=0, weights=weights)
    table["Rank"] = table.MeanAbsSHAP.rank(method="first", ascending=False).astype(int)
    table["SHAPSampleN"] = len(weights)
    table["EstimatedPopulationN"] = float(np.sum(weights))
    return table.sort_values("Rank", kind="stable").reset_index(drop=True)


def load(direction):
    out = c.ROOT / direction
    with np.load(out / "raw" / "complete_shap_data.npz") as archive:
        data = {name: archive[name] for name in archive.files}
    data["samples"] = pd.read_csv(out / "explain_samples.csv", parse_dates=["Date"])
    data["config"] = json.loads((out / "explanation_config.json").read_text(encoding="utf-8"))
    data["quality"] = json.loads((out / "quality_report.json").read_text(encoding="utf-8"))
    data["direction"], data["out"] = direction, out
    data["weight"] = data["design_weight"]
    data["net"] = data["shap_values"].sum(axis=1, dtype=np.float64)
    data["current"] = data["shap_values"][:, -1, :8]
    assert data["net"].shape == (len(data["samples"]), 12)
    assert np.isfinite(data["net"]).all() and np.all(data["shap_values"][:, -1, 8] == 0)
    np.testing.assert_allclose(data["net"].sum(axis=1), data["shap_values"].sum(axis=(1, 2), dtype=np.float64), atol=1e-9)
    return data


def grouped_tables(data, column, groups, prefix):
    out = data["out"] / "tables"
    samples, values, weights = data["samples"], data["net"][:, :8], data["weight"]
    means, relatives, counts, long, top = [], [], [], [], []
    for group in groups:
        selected = samples[column].to_numpy() == group
        if not selected.any():
            raise ValueError(f"No explained samples in {column}={group}")
        table = importance(values[selected], weights[selected], c.CORE)
        indexed = table.set_index("Feature").reindex(c.CORE)
        means.append({column: group, **indexed.MeanAbsSHAP.to_dict()})
        relatives.append({column: group, **indexed.RelativeImportance.to_dict()})
        counts.append({column: group, "SHAPSampleN": int(selected.sum()),
                       "EstimatedPopulationN": float(weights[selected].sum())})
        row = {column: group}
        for rank in range(1, 4):
            entry = table.iloc[rank - 1]
            row[f"Rank{rank}_Feature"] = entry.Feature
            row[f"Rank{rank}_RelativeImportance"] = entry.RelativeImportance
        top.append(row)
        long.extend([{column: group, **entry} for entry in table.to_dict("records")])
    mean_frame, relative_frame = pd.DataFrame(means), pd.DataFrame(relatives)
    assert np.allclose(relative_frame[c.CORE].sum(axis=1), 1)
    mean_frame.to_csv(out / f"{prefix}_shap_mean_abs.csv", index=False)
    relative_frame.to_csv(out / f"{prefix}_shap_relative_importance.csv", index=False)
    pd.DataFrame(top).to_csv(out / f"{prefix}_top3_features.csv", index=False)
    pd.DataFrame(counts).to_csv(out / f"{prefix}_sample_counts.csv", index=False)
    pd.DataFrame(long).to_csv(out / f"{prefix}_importance_long.csv", index=False)
    return relative_frame.set_index(column), pd.DataFrame(top)


def make_tables(data):
    out = data["out"] / "tables"
    out.mkdir(parents=True, exist_ok=True)
    values, phi, weights = data["net"], data["shap_values"], data["weight"]
    full = importance(values, weights, c.FEATURES, phi)
    core = importance(values[:, :8], weights, c.CORE, phi[:, :, :8])
    current = importance(data["current"], weights, c.CORE)
    full.to_csv(out / "all_input_shap_importance.csv", index=False)
    core.to_csv(out / "global_shap_importance.csv", index=False)
    current.to_csv(out / "current_step_shap_importance.csv", index=False)
    (data["out"] / "top4_features.txt").write_text("\n".join(core.Feature.iloc[:4]) + "\n", encoding="utf-8")
    frame = data["samples"].copy()
    frame["Predicted"] = data["predicted"]
    for index, name in enumerate(c.FEATURES):
        frame[f"TotalSHAP_{name}"] = values[:, index]
    for index, name in enumerate(c.CORE):
        frame[f"CurrentValue_{name}"] = data["current_core_feature_values"][:, index]
        frame[f"CurrentSHAP_{name}"] = data["current"][:, index]
    frame.to_csv(out / "sample_feature_contributions.csv", index=False)
    time_feature = np.average(np.abs(phi), axis=0, weights=weights)
    pd.DataFrame(time_feature, index=range(-12, 1), columns=c.FEATURES).to_csv(out / "time_feature_mean_abs_shap.csv", index_label="TimeStep")
    gross = time_feature.sum(axis=1)
    time = pd.DataFrame({"TimeStep": range(-12, 1), "MeanSumAbsFeatureSHAP": gross,
                         "RelativeAbsoluteAttribution": gross / gross.sum(),
                         "MeanAbsNetStepSHAP": np.average(np.abs(phi.sum(axis=2)), axis=0, weights=weights)})
    time.to_csv(out / "time_step_importance.csv", index=False)
    direction_rows = []
    for index, name in enumerate(c.CORE):
        raw = data["current_core_feature_values"][:, index]
        q1, q2 = weighted_quantile(raw, [1 / 3, 2 / 3], weights)
        classes = np.searchsorted([q1, q2], raw, side="right")
        row = {"Feature": name, "LowMiddleBoundary": q1, "MiddleHighBoundary": q2}
        for group_id, label in enumerate(["Low", "Middle", "High"]):
            selected = classes == group_id
            row[f"{label}_SampleN"] = int(selected.sum())
            row[f"{label}_PopulationN"] = float(weights[selected].sum())
            row[f"{label}_Mean_SHAP"] = float(np.average(data["current"][selected, index], weights=weights[selected])) if selected.any() else np.nan
            row[f"{label}_Mean_TotalStep_SHAP"] = float(np.average(values[selected, index], weights=weights[selected])) if selected.any() else np.nan
        direction_rows.append(row)
    pd.DataFrame(direction_rows).to_csv(out / "global_shap_direction_summary.csv", index=False)
    data["full_importance"], data["core_importance"] = full, core
    data["time_feature"], data["time"] = time_feature, time
    data["season_relative"], _ = grouped_tables(data, "Season", list(c.SEASONS), "season")
    data["region_relative"], _ = grouped_tables(data, "ClimateGroup", list(range(1, 7)), "region")
    data["bin_relative"], data["bin_top3"] = grouped_tables(data, "PrecipitationBin", c.BIN_LABELS, "precip_bin")
    rows = []
    conditions = [("Ordinary", data["observed"] < 50), ("Heavy", data["observed"] >= 100)]
    for label, selected in conditions:
        table = importance(values[selected, :8], weights[selected], c.CORE).set_index("Feature")
        for name in c.CORE:
            rows.append({"Category": label, "Feature": name, **table.loc[name].to_dict()})
    long = pd.DataFrame(rows)
    long.to_csv(out / "ordinary_vs_heavy_shap_long.csv", index=False)
    ordinary = long.loc[long.Category == "Ordinary"].set_index("Feature")
    heavy = long.loc[long.Category == "Heavy"].set_index("Feature")
    pd.DataFrame({"Feature": c.CORE, "Ordinary_MeanAbsSHAP": ordinary.loc[c.CORE, "MeanAbsSHAP"].to_numpy(),
                  "Heavy_MeanAbsSHAP": heavy.loc[c.CORE, "MeanAbsSHAP"].to_numpy(),
                  "Ordinary_RelativeImportance": ordinary.loc[c.CORE, "RelativeImportance"].to_numpy(),
                  "Heavy_RelativeImportance": heavy.loc[c.CORE, "RelativeImportance"].to_numpy(),
                  "Difference_HeavyMinusOrdinary": (heavy.loc[c.CORE, "RelativeImportance"] - ordinary.loc[c.CORE, "RelativeImportance"]).to_numpy()}).to_csv(out / "ordinary_vs_heavy_shap_summary.csv", index=False)
    return data


def bar(data, table, filename, title, limit):
    table = table.sort_values("Rank")
    fig, ax = plt.subplots(figsize=(7.8, max(4.4, .34 * len(table) + 1.4)))
    positions = np.arange(len(table))
    ax.barh(positions, table.MeanAbsSHAP, color=COLORS[data["direction"]], height=.68)
    ax.set_yticks(positions, [LABELS.get(name, name) for name in table.Feature])
    ax.invert_yaxis()
    ax.set_xlim(0, limit)
    for y, entry in enumerate(table.itertuples()):
        ax.text(entry.MeanAbsSHAP + limit * .012, y, f"{entry.RelativeImportance * 100:.1f}%", va="center", fontsize=9)
    ax.set(xlabel="Weighted mean |SHAP| (mm)", title=title)
    ax.grid(axis="x", color="#e6e9eb", linewidth=.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, data["out"] / "figures" / filename)


def beeswarm(data, selected, current_step, filename, title, order, xlimit):
    values = data["current"] if current_step else data["net"][:, :8]
    feature_indices = [c.CORE.index(name) for name in order]
    shap.summary_plot(values[selected][:, feature_indices], data["current_core_feature_values"][selected][:, feature_indices],
                      feature_names=order, sort=False, max_display=8, plot_type="dot", show=False,
                      plot_size=(8.0, 5.0), color_bar_label="Current feature value", alpha=.60,
                      rng=np.random.default_rng(c.SEED))
    fig, ax = plt.gcf(), plt.gca()
    ax.set_xlim(-xlimit, xlimit)
    ax.set_xlabel("Current-step SHAP value (mm)" if current_step else "All-step signed SHAP value (mm)")
    ax.set_title(f"{title} | N={int(np.sum(selected)):,}", fontsize=11, pad=12)
    save(fig, data["out"] / "figures" / filename)


def heatmap(data, frame, order, filename, title, maximum):
    values = frame[order].to_numpy() * 100
    labels = [f"ClimateGroup{int(value):02d}" if frame.index.name == "ClimateGroup" else str(value) for value in frame.index]
    fig, ax = plt.subplots(figsize=(9.1, max(3.8, .48 * len(labels) + 1.5)))
    image = ax.imshow(values, cmap="YlGnBu", vmin=0, vmax=maximum * 100, aspect="auto")
    ax.set_xticks(range(8), order, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            ax.text(col, row, f"{values[row, col]:.1f}", ha="center", va="center",
                    color="white" if values[row, col] > maximum * 100 * .58 else "#20262b", fontsize=9)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, pad=.025, label="Relative importance (%)")
    fig.tight_layout()
    save(fig, data["out"] / "figures" / filename)


def dependence(data, name, limits):
    index = c.CORE.index(name)
    values = data["current_core_feature_values"][:, index]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), sharex=True, sharey=True)
    for ax, response, title in zip(axes, [data["current"][:, index], data["net"][:, index]],
                                   ["Current-step contribution", "All-step contribution vs current value"]):
        for season, color in SEASON_COLORS.items():
            chosen = data["samples"].Season.to_numpy() == season
            ax.scatter(values[chosen], response[chosen], s=7, alpha=.25, color=color, linewidths=0, label=season, rasterized=True)
        ax.axhline(0, color="#4b5358", lw=.8, ls="--")
        ax.set(xlabel=f"{name}: current value (native units)", title=title,
               xlim=limits["x"], ylim=limits["y"])
    axes[0].set_ylabel("SHAP contribution (mm)")
    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, -.015))
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    fig.suptitle(f"{data['direction'].title()} | {name}", fontsize=12)
    fig.tight_layout(rect=(0, .06, 1, .94))
    save(fig, data["out"] / "figures" / f"dependence_{name}.png")
    pd.DataFrame({"SampleID": data["samples"].SampleID, "CurrentFeatureValue": values,
                  "CurrentStepSHAP": data["current"][:, index], "AllStepSHAP": data["net"][:, index],
                  "Season": data["samples"].Season, "DesignWeight": data["weight"]}).to_csv(
                      data["out"] / "tables" / f"dependence_{name}.csv", index=False)


def seasonal_dependence(data, name, limits):
    index = c.CORE.index(name)
    values, response, weights = data["current_core_feature_values"][:, index], data["current"][:, index], data["weight"]
    edges = np.unique(weighted_quantile(values, np.linspace(0, 1, 21), weights))
    bin_index = np.searchsorted(edges[1:-1], values, side="right")
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.0), sharex=True, sharey=True)
    for ax, season in zip(axes.flat, c.SEASONS):
        selected = data["samples"].Season.to_numpy() == season
        ax.scatter(values[selected], response[selected], s=7, alpha=.20, color=SEASON_COLORS[season], linewidths=0, rasterized=True)
        lines = []
        for group in range(len(edges) - 1):
            chosen = selected & (bin_index == group)
            if not chosen.any():
                continue
            row = {"Feature": name, "Season": season, "Bin": group + 1, "Lower": edges[group], "Upper": edges[group + 1],
                   "MedianFeatureValue": weighted_quantile(values[chosen], [.5], weights[chosen])[0],
                   "MedianSHAP": weighted_quantile(response[chosen], [.5], weights[chosen])[0],
                   "MeanSHAP": np.average(response[chosen], weights=weights[chosen]), "SampleCount": int(chosen.sum()),
                   "EstimatedPopulationN": float(weights[chosen].sum())}
            rows.append(row)
            if chosen.sum() >= 5:
                lines.append(row)
        if lines:
            line = pd.DataFrame(lines).sort_values("MedianFeatureValue")
            ax.plot(line.MedianFeatureValue, line.MedianSHAP, color="#252a2e", lw=1.3, marker="o", ms=3)
        ax.axhline(0, color="#4b5358", lw=.7, ls="--")
        ax.set(title=season, xlim=limits["x"], ylim=limits["current_y"])
    fig.supxlabel(f"{name}: current value (native units)")
    fig.supylabel("Current-step SHAP contribution (mm)")
    fig.suptitle(f"{data['direction'].title()} | {name}: seasonal dependence", fontsize=12)
    fig.tight_layout(rect=(.02, .02, 1, .95))
    save(fig, data["out"] / "figures" / f"seasonal_dependence_{name}.png")
    pd.DataFrame(rows).to_csv(data["out"] / "tables" / f"seasonal_dependence_{name}.csv", index=False)


def extra_figures(data, time_max, order, temporal_max, bin_max):
    fig, ax = plt.subplots(figsize=(10.2, 6.2))
    image = ax.imshow(data["time_feature"], vmin=0, vmax=time_max, aspect="auto", cmap="YlGnBu")
    ax.set_xticks(range(12), [LABELS.get(name, name) for name in c.FEATURES], rotation=40, ha="right")
    ax.set_yticks(range(13), [f"t{step:+d}" if step else "t" for step in range(-12, 1)])
    ax.set_title(f"{data['direction'].title()} | time-feature attribution magnitude")
    fig.colorbar(image, ax=ax, pad=.02, label="Weighted mean |SHAP| (mm)")
    fig.tight_layout()
    save(fig, data["out"] / "figures" / "time_feature_shap_heatmap.png")
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.bar(range(13), data["time"].RelativeAbsoluteAttribution * 100, color=COLORS[data["direction"]])
    ax.set_xticks(range(13), [f"t{step:+d}" if step else "t" for step in range(-12, 1)], rotation=30)
    ax.set(xlabel="Time step", ylabel="Share of absolute attribution (%)", ylim=(0, temporal_max * 100 * 1.08),
           title=f"{data['direction'].title()} | temporal contribution profile")
    fig.tight_layout()
    save(fig, data["out"] / "figures" / "time_step_shap_importance.png")
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    for index, name in enumerate(order):
        ax.plot(range(5), data["bin_relative"].loc[c.BIN_LABELS, name] * 100,
                marker=["o", "s", "^", "D"][index % 4], ms=4, lw=1.2, label=name)
    ax.set_xticks(range(5), c.BIN_LABELS)
    ax.set(xlabel="Observed monthly precipitation bin (mm)", ylabel="Relative importance (%)", ylim=(0, bin_max * 100 * 1.08),
           title=f"{data['direction'].title()} | importance across precipitation intensity")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    ax.grid(axis="y", color="#e6e9eb", lw=.6)
    fig.tight_layout()
    save(fig, data["out"] / "figures" / "precip_bin_importance_transition.png")
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for name in data["core_importance"].Feature.iloc[:4]:
        ax.plot(range(5), data["bin_relative"].loc[c.BIN_LABELS, name] * 100, marker="o", ms=4, lw=1.4, label=name)
    ax.set_xticks(range(5), c.BIN_LABELS)
    ax.set(xlabel="Observed monthly precipitation bin (mm)", ylabel="Relative importance (%)",
           ylim=(0, bin_max * 100 * 1.08), title=f"{data['direction'].title()} | Top4 importance across intensity")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#e6e9eb", lw=.6)
    fig.tight_layout()
    save(fig, data["out"] / "figures" / "precip_bin_top4_importance_transition.png")


def compare(datasets, order):
    directory = c.ROOT / "comparison"
    (directory / "tables").mkdir(parents=True, exist_ok=True)
    (directory / "figures").mkdir(exist_ok=True)
    forward, backcast = datasets["forward"], datasets["backcast"]
    ff, bb = forward["core_importance"].set_index("Feature"), backcast["core_importance"].set_index("Feature")
    table = pd.DataFrame({"Feature": order,
        "Forward_MeanAbsSHAP": ff.loc[order, "MeanAbsSHAP"].to_numpy(),
        "Backcast_MeanAbsSHAP": bb.loc[order, "MeanAbsSHAP"].to_numpy(),
        "Forward_RelativeImportance": ff.loc[order, "RelativeImportance"].to_numpy(),
        "Backcast_RelativeImportance": bb.loc[order, "RelativeImportance"].to_numpy(),
        "Difference_BackcastMinusForward": (bb.loc[order, "RelativeImportance"] - ff.loc[order, "RelativeImportance"]).to_numpy(),
        "Forward_Rank": ff.loc[order, "Rank"].to_numpy(), "Backcast_Rank": bb.loc[order, "Rank"].to_numpy()})
    table.to_csv(directory / "tables" / "global_importance_comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    yy = np.arange(8)
    ax.barh(yy - .18, table.Forward_RelativeImportance * 100, height=.34, color=COLORS["forward"], label="Forward")
    ax.barh(yy + .18, table.Backcast_RelativeImportance * 100, height=.34, color=COLORS["backcast"], label="Backcast")
    ax.set_yticks(yy, order)
    ax.invert_yaxis()
    ax.set(xlabel="Relative importance within eight core variables (%)", title="Forward vs backcast | meteorological reliance")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, directory / "figures" / "global_importance_comparison.png")
    for kind in ["season", "region", "bin"]:
        one, two = forward[f"{kind}_relative"][order], backcast[f"{kind}_relative"][order]
        difference = (two - one) * 100
        difference.to_csv(directory / "tables" / f"{kind}_relative_difference_percentage_points.csv")
        fig, ax = plt.subplots(figsize=(9.3, max(3.8, .48 * len(difference) + 1.5)))
        limit = max(float(np.max(np.abs(difference.to_numpy()))), 1)
        image = ax.imshow(difference, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(8), order, rotation=30, ha="right")
        ax.set_yticks(range(len(difference)), [f"ClimateGroup{int(x):02d}" if kind == "region" else str(x) for x in difference.index])
        for row in range(len(difference)):
            for col in range(8):
                value = difference.iloc[row, col]
                ax.text(col, row, f"{value:+.1f}", ha="center", va="center",
                        color="white" if abs(value) > .65 * limit else "#22282c", fontsize=9)
        ax.set_title(f"{kind.title()} reliance difference | Backcast - Forward")
        fig.colorbar(image, ax=ax, label="Relative-importance difference (percentage points)", pad=.025)
        fig.tight_layout()
        save(fig, directory / "figures" / f"{kind}_relative_difference.png")
    full_rows = []
    for direction, data in datasets.items():
        full_rows.extend([{"Direction": direction, **row} for row in data["full_importance"].to_dict("records")])
    pd.DataFrame(full_rows).to_csv(directory / "tables" / "all_input_importance_comparison.csv", index=False)
    quality_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharex=True, sharey=True)
    maximum = max(float(np.max(np.abs(np.concatenate((data["predicted"] - data["baseline_output"],
                         data["shap_values"].sum(axis=(1, 2), dtype=np.float64)))))) for data in datasets.values()) * 1.05
    for ax, (direction, data) in zip(axes, datasets.items()):
        ax.scatter(data["predicted"] - data["baseline_output"], data["shap_values"].sum(axis=(1, 2), dtype=np.float64),
                   color=COLORS[direction], s=5, alpha=.25, linewidths=0, rasterized=True)
        ax.plot([-maximum, maximum], [-maximum, maximum], color="#444b50", ls="--", lw=.8)
        ax.set(xlim=(-maximum, maximum), ylim=(-maximum, maximum), title=direction.title(),
               xlabel="Prediction - background mean (mm)")
        for count in [1024, 4096]:
            quality_rows.append({"Direction": direction, "IntegrationSamples": count,
                                 "CheckedSequences": data["quality"]["convergence_N"],
                                 "AdditivityMAE": data["quality"][f"check_MAE_{count}"]})
    axes[0].set_ylabel("Sum of input SHAP values (mm)")
    fig.suptitle("Expected-gradient additivity check", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .94))
    save(fig, directory / "figures" / "additivity_check.png")
    quality = pd.DataFrame(quality_rows)
    quality.to_csv(directory / "tables" / "additivity_convergence.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for offset, count, color in [(-.18, 1024, "#547e98"), (.18, 4096, "#bf8849")]:
        values = quality.loc[quality.IntegrationSamples == count, "AdditivityMAE"].to_numpy()
        ax.bar(np.arange(2) + offset, values, width=.34, color=color, label=f"{count:,} integration samples")
    ax.set_xticks(range(2), ["Forward", "Backcast"])
    ax.set(ylabel="Mean absolute additivity residual (mm)", title="Numerical convergence on 96 fixed sequences")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, directory / "figures" / "additivity_convergence.png")


def write_readme(data):
    direction, quality, config = data["direction"], data["quality"], data["config"]
    top = data["core_importance"].head(4)
    text = (f"# {direction.title()} GPM CNN-LSTM SHAP\n\n"
        f"Frozen model: `{c.MODELS[direction]}`. Train: {config['train_years']}; test explained: {config['test_years']}. "
        f"No model training or refitting. Original saved predictions are reproduced; see prediction_reproduction.json.\n\n"
        f"## Method and sampling\n\n"
        f"SHAP {config['shap']} GradientExplainer (expected gradients) estimates approximate attributions for "
        "the actual postprocessed precipitation output, expm1(clip(log1p_prediction, 0, 20)). "
        f"Background: {config['background_N']} uniformly selected original training samples. "
        f"Explanation sample: {config['explained_N']} test sequences, stratified by season, original climate group "
        f"and observed precipitation bin, representing {config['population_N']:,} valid test samples. "
        "Importance estimates and grouped statistics use inverse-inclusion weights. Beeswarms/scatters display "
        "the designed stratified sample without weighted duplication; point density is not population frequency. "
        "All plotted points are retained; no resampling of original observations or model fitting occurs.\n\n"
        "Original GPM GeoTIFFs have no unit metadata. The mm label follows the existing processing convention, "
        "not an independently verified unit conversion. Confirm source preprocessing before physical interpretation.\n\n"
        "## Attribution definitions\n\n"
        "Raw SHAP has shape sample x 13 steps x 12 channels. Every signed value is retained. For a variable, "
        "TotalSHAP = signed sum across t-12 through t. MeanAbsSHAP = design-weighted mean(abs(TotalSHAP)). "
        "MeanSumAbsTimeSHAP is separately retained to expose cancellation across lags. Current-step importance "
        "uses only the target-month meteorological SHAP, not the signed temporal sum.\n\n"
        "all_input_shap_importance.csv normalizes over all 12 channels. global_shap_importance.csv and grouped "
        "heatmaps normalize within only the eight core meteorological variables. Their percentages do not "
        "represent rainfall fractions, explained R2, or the fraction of all model attribution. Auxiliary "
        "history and calendar channels are not deleted or counted as core weather variables.\n\n"
        "The current precipitation channel and its availability are always masked. Test inputs include prior "
        "observed GPM precipitation; these are conditional estimates, not precipitation-free reconstructions.\n\n"
        "## Tables and figures\n\n"
        "- Global bars: weighted net temporal importance, all inputs and core-eight separately.\n"
        "- Global beeswarm: all-step signed variable contribution; color is current feature value, not an entire sequence.\n"
        "- Current-step beeswarm: current weather value paired with its own current-step SHAP.\n"
        "- Top4 dependence: separate current-step and all-step contribution panels. An all-step contribution "
        "against a current value is a contextual association, not an isolated current-value effect.\n"
        "- Seasonal dependence: current-value/current-step SHAP with weighted binned median curves. "
        "Common within-model bins; curves require at least five sampled points per bin. Curves are visual summaries, not causal fits.\n"
        "- Season, climate group and observed-intensity tables/heatmaps: conditional core-eight relative importance. "
        "These are subgroups of one pooled model, not newly trained regional models.\n"
        "- Time-feature heatmap: mean absolute step-level SHAP. Temporal profile: sum of absolute feature attribution "
        "by time step. It is SHAP, not Grad-CAM.\n"
        "- Ordinary/heavy: observed P<50 mm vs P>=100 mm; 50<=P<100 is excluded from that particular comparison.\n"
        "- No complete pixelwise temporal-mean SHAP raster is fabricated from the sparse explanatory sample.\n\n"
        "## Approximation and interpretation limits\n\n"
        f"Main integration samples: {config['nsamples']}; convergence check: {quality['convergence_N']} sequences "
        f"with {quality['convergence_nsamples']} integration samples. Weighted additivity MAE: "
        f"{quality['weighted_additivity_MAE']:.4f} native precipitation units; 95th percentile absolute residual: "
        f"{quality['additivity_p95_abs']:.4f}. Raw residuals are not corrected or redistributed. "
        f"Core-eight convergence rank correlation: {quality['core8_importance_spearman']:.4f}.\n\n"
        "Expected gradients follows interpolated paths between background and test sequences. Correlated inputs "
        "and interpolated calendar/availability states can lie outside observed meteorological combinations. "
        "Attributions depend on the reference sample and are model contributions, not physical causal effects. "
        "Forward/backcast backgrounds and models differ, so compare relative structures cautiously, not signed "
        "absolute values as if their baselines were identical. The backcast model's original rule masks all "
        "history in training year 2010; this rule is preserved in its background sequences.\n\n"
        "## Estimated Top4 core features\n\n" + "\n".join(f"- {row.Feature}: {row.RelativeImportance * 100:.2f}% within core-eight." for row in top.itertuples()) + "\n\n"
        "Method: https://shap.readthedocs.io/en/stable/generated/shap.GradientExplainer.html\n")
    (data["out"] / "README.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 10,
                         "legend.fontsize": 9, "axes.unicode_minus": True})
    datasets = {}
    for direction in c.MODELS:
        if not (c.ROOT / direction / "quality_report.json").exists() and args.allow_partial:
            continue
        datasets[direction] = make_tables(load(direction))
    if not datasets:
        raise ValueError("No completed SHAP results; computation must finish first")
    order = list(datasets.get("forward", next(iter(datasets.values())))["core_importance"].Feature)
    core_limit = max(data["core_importance"].MeanAbsSHAP.max() for data in datasets.values()) * 1.25
    full_limit = max(data["full_importance"].MeanAbsSHAP.max() for data in datasets.values()) * 1.25
    xlimit = max(float(np.max(np.abs(data["net"][:, :8]))) for data in datasets.values()) * 1.04
    current_limit = max(float(np.max(np.abs(data["current"]))) for data in datasets.values()) * 1.04
    time_max = max(float(data["time_feature"].max()) for data in datasets.values())
    temporal_max = max(float(data["time"].RelativeAbsoluteAttribution.max()) for data in datasets.values())
    heat_max = {kind: max(float(data[f"{kind}_relative"].to_numpy().max()) for data in datasets.values())
                for kind in ["season", "region", "bin"]}
    limits = {}
    for index, name in enumerate(c.CORE):
        xx = np.concatenate([data["current_core_feature_values"][:, index] for data in datasets.values()])
        y = max(float(np.max(np.abs(data["net"][:, index]))) for data in datasets.values())
        current_y = max(float(np.max(np.abs(data["current"][:, index]))) for data in datasets.values())
        pad = max(float(np.ptp(xx)) * .025, 1e-6)
        limits[name] = {"x": [float(xx.min() - pad), float(xx.max() + pad)],
                        "y": [-max(y, current_y) * 1.05, max(y, current_y) * 1.05],
                        "current_y": [-current_y * 1.05, current_y * 1.05]}
    for direction, data in datasets.items():
        bar(data, data["full_importance"], "all_input_shap_importance_bar.png", f"{direction.title()} | all model inputs", full_limit)
        bar(data, data["core_importance"], "global_shap_importance_bar.png", f"{direction.title()} | eight core meteorological variables", core_limit)
        chosen = np.ones(len(data["samples"]), dtype=bool)
        beeswarm(data, chosen, False, "global_shap_beeswarm.png", f"{direction.title()} | all-step meteorological SHAP", order, xlimit)
        beeswarm(data, chosen, True, "current_step_shap_beeswarm.png", f"{direction.title()} | current-step meteorological SHAP", order, current_limit)
        beeswarm(data, data["observed"] < 50, False, "ordinary_precip_shap_beeswarm.png", f"{direction.title()} | observed P < 50 mm", order, xlimit)
        beeswarm(data, data["observed"] >= 100, False, "heavy_precip_shap_beeswarm.png", f"{direction.title()} | observed P >= 100 mm", order, xlimit)
        for kind, title in [("season", "Season"), ("region", "Climate group"), ("bin", "Observed precipitation bin (mm)")]:
            prefix = "precip_bin" if kind == "bin" else kind
            heatmap(data, data[f"{kind}_relative"], order, f"{prefix}_shap_relative_heatmap.png",
                     f"{direction.title()} | {title}", heat_max[kind])
        for name in data["core_importance"].Feature.iloc[:4]:
            dependence(data, name, limits[name])
            seasonal_dependence(data, name, limits[name])
        extra_figures(data, time_max, order, temporal_max, heat_max["bin"])
        write_readme(data)
        print(f"Summarized {direction}: " + ", ".join(data["core_importance"].Feature.iloc[:4]), flush=True)
    if len(datasets) == 2:
        compare(datasets, order)
    summary = c.ROOT / "summary"
    summary.mkdir(exist_ok=True)
    pd.DataFrame(FIGURES).to_csv(summary / "figure_validation.csv", index=False)
    c.write_json(summary / "plot_limits.json", {"core_beeswarm_xlimit": xlimit, "current_beeswarm_xlimit": current_limit,
                                               "time_feature_heatmap_max": time_max, "heatmap_max": heat_max, "dependence": limits})
    quality = [{"Direction": direction, **data["quality"]} for direction, data in datasets.items()]
    pd.DataFrame(quality).to_csv(summary / "quality_summary.csv", index=False)
    rows = []
    for direction, data in datasets.items():
        original = pd.read_csv(c.MODELS[direction] / "overall_test_metrics.csv").iloc[0]
        rows.append({"Direction": direction, "FullTestN": int(original.N), "FullTestR2": original.R2,
                     "ExplainedN": len(data["samples"]), "BackgroundN": data["config"]["background_N"],
                     "BaselineOutput": data["config"]["baseline_output"],
                     **{f"Top{rank}": data["core_importance"].Feature.iloc[rank - 1] for rank in range(1, 5)}})
    pd.DataFrame(rows).to_csv(summary / "experiment_and_shap_summary.csv", index=False)
    index_path = summary / "result_index.csv"
    index_rows = [{"Section": path.relative_to(c.ROOT).parts[0], "ResultType": path.suffix.lower(),
                   "File": str(path), "Bytes": path.stat().st_size} for path in c.ROOT.rglob("*")
                  if path.is_file() and path != index_path and "__pycache__" not in str(path)]
    pd.DataFrame(index_rows).to_csv(index_path, index=False)
    root_readme = (
        "# Forward/backcast GPM CNN-LSTM SHAP analysis\n\n"
        "This independent directory explains the existing 2000-2019 full-basin GPM models, without retraining or overwriting any old experiments.\n\n"
        "- forward: train 2000-2009, explain test 2010-2019.\n"
        "- backcast: train 2010-2019, explain test 2000-2009.\n"
        "- Core variables: omega500, tcwv, t2m, sh850, rh850, u850, d2m, msl.\n"
        "- Full inputs also include prior observed GPM, month sine/cosine and history availability.\n\n"
        "Read each direction's README before interpreting figures: it defines temporal aggregation, sampling weights, "
        "current-step versus all-step SHAP, background choice, unit assumptions, approximation diagnostics and causal limits.\n\n"
        "## Main comparisons\n\n"
        "comparison/tables/global_importance_comparison.csv and comparison/figures/global_importance_comparison.png compare "
        "within-core relative importance. Season, climate-group and observed-precipitation-bin differences are retained "
        "as percentage-point tables and heatmaps. Per-direction tables retain all raw input-channel contributions.\n\n"
        "summary/experiment_and_shap_summary.csv identifies the original full-test R2 separately from explanatory sample sizes. "
        "SHAP importance is estimated from a weighted stratified sample, not claimed to be an exhaustive 2-million-sample computation. "
        "No pixelwise complete temporal SHAP raster is inferred from this sparse sample.\n\n"
        "## Numerical checks\n\n"
        "Original prediction rasters are reproduced by loaded frozen models. Current target precipitation SHAP must be zero. "
        "Approximate expected-gradient sums need not exactly equal prediction minus background mean at finite integration count. "
        "The per-sample residual is saved without adjustment, with a higher-integration convergence check. "
        "Original model/scaler/source hashes are checked before and after. PNG outputs are 300 dpi and decoded for verification.\n\n"
        "## Scientific limits\n\n"
        "SHAP describes model contribution/model reliance, not real meteorological causation. Core-eight percentages are "
        "conditional magnitude fractions, not shares of rainfall or R2. Different training backgrounds change baselines. "
        "Test inputs include observed past precipitation. GPM units are assumed mm following existing preprocessing; "
        "the input GeoTIFFs have no unit metadata. Expected-gradient interpolation does not guarantee physically valid "
        "joint weather/calendar/availability combinations. Binned dependence lines are visualization summaries only.\n\n"
        "## Reproduction\n\n"
        "Run scripts/pilot.py, scripts/run_shap.py, then scripts/summarize_shap.py with the existing project Python environment. "
        "Completed SHAP chunks are reused only when model hashes and settings agree. No fit method is called.\n\n"
        "Method documentation: https://shap.readthedocs.io/en/stable/generated/shap.GradientExplainer.html\n")
    (c.ROOT / "README.md").write_text(root_readme, encoding="utf-8")
    print(f"Generated {len(FIGURES)} verified PNG figures", flush=True)


if __name__ == "__main__":
    main()
