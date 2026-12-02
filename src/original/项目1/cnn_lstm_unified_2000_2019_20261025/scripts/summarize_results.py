"""Verify completed experiment files, summarize scores, and draw standard maps."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from PIL import Image
from shapely.geometry import box

import common as c


def style_module():
    path = (c.PROJECT / "cnn_lstm_gpm_full_basin_yangtze_shp_mask_20261019"
            / "paper_figures" / "draw_seasonal_spatial_r2.py")
    spec = importlib.util.spec_from_file_location("existing_paper_map", path)
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    return wrapper, wrapper.load_style_module()


def layers(style):
    basin = gpd.GeoSeries([c.basin_geometry(style.MAP_CRS)], crs=style.MAP_CRS)
    admin = style.read_zipped_shapefile(style.ADMIN_ZIP, style.ADMIN_SHP)
    provinces = admin.loc[admin.adm0_a3.eq("CHN")].to_crs(style.MAP_CRS)
    rivers = style.read_zipped_shapefile(style.RIVER_ZIP, style.RIVER_SHP)
    river = rivers.loc[rivers.name_en.fillna("").str.casefold().eq("yangtze")].to_crs(style.MAP_CRS)
    x0, y0, x1, y1 = basin.iloc[0].bounds
    width, height = x1 - x0, y1 - y0
    extent = (x0 - .07 * width, x1 + .03 * width, y0 - .10 * height, y1 + .035 * height)
    viewport = box(extent[0], extent[2], extent[1], extent[3])
    return basin, provinces.loc[provinces.intersects(viewport)], river.loc[river.intersects(viewport)], extent


def spatial_map(out, wrapper, style, map_layers):
    config = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    kind, direction, split = config["kind"], config["direction"], config["split"]
    years = f"{split['test_start']}-{split['test_end']}"
    basin, provinces, river, extent = map_layers
    if kind == "era5":
        style.SEASONAL_DIR = out / "spatial_evaluation" / "seasonal"
        rasters, raster_extent = style.projected_rasters()
    else:
        sites = pd.read_csv(out / "seasonal_station_metrics.csv", dtype={"StationID": str})
    fig = plt.figure(figsize=(12.6, 8.7), facecolor="white")
    grid = fig.add_gridspec(2, 2, left=.065, right=.975, top=.83, bottom=.16, wspace=.10, hspace=.20)
    image = None
    for index, season in enumerate(c.SEASONS):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        if kind == "era5":
            image = style.draw_panel(ax, season, rasters[season], raster_extent, provinces,
                                      river, extent, index, True)
            image.set_clip_path(wrapper.boundary_clip_path(basin.iloc[0], ax))
        else:
            provinces.boundary.plot(ax=ax, color="#77818a", linewidth=.42, alpha=.82, zorder=3)
            river.plot(ax=ax, color="#126b91", linewidth=.72, zorder=4)
            selected = sites.loc[(sites.Season == season) & sites.MapEligible & np.isfinite(sites.R2)]
            points = gpd.GeoDataFrame(selected, geometry=gpd.points_from_xy(selected.Longitude, selected.Latitude),
                                      crs="EPSG:4326").to_crs(style.MAP_CRS)
            if points.empty:
                raise ValueError(f"No eligible station R2 points: {out.name} {season}")
            image = ax.scatter(points.geometry.x, points.geometry.y, c=points.R2, s=9,
                                cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1),
                                linewidths=.12, edgecolors="#50565c", zorder=5)
            style.draw_graticule(ax, extent)
            style.add_scale_and_north(ax, extent)
            ax.set(xlim=extent[:2], ylim=extent[2:], xticks=[], yticks=[], facecolor="#f7f9fa")
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"({'abcd'[index]}) {season}", loc="left", fontsize=11, fontweight="semibold", pad=5)
        basin.boundary.plot(ax=ax, color="#44494e", linewidth=.6, linestyle=(0, (3, 2)), zorder=6)
    title = "ERA5 precipitation estimates" if kind == "era5" else "station precipitation estimates"
    fig.suptitle(f"Seasonal spatial $R^2$ of CNN-LSTM {title}", fontsize=14, fontweight="semibold", y=.99)
    label = "Forward estimation" if direction == "forward" else "Backcast estimation"
    fig.text(.5, .948, f"{label} | Pooled full-basin model | Test period: {years}",
              ha="center", fontsize=9.5, color="#4e5962")
    handles = [Line2D([0], [0], color="#77818a", lw=.7, label="Province boundary"),
               Line2D([0], [0], color="#126b91", lw=.85, label="Yangtze River"),
               Line2D([0], [0], color="#44494e", lw=.6, ls="--", label="Basin boundary (yangtze.shp)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .91), ncol=3,
               frameon=False, fontsize=7.5)
    cb = fig.colorbar(image, cax=fig.add_axes([.28, .095, .46, .024]), orientation="horizontal",
                      ticks=(-1, -.5, 0, .5, 1), extend="min")
    cb.set_label("Pixel-wise $R^2$" if kind == "era5" else "Station-site $R^2$", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    unit = "pixel" if kind == "era5" else "station site"
    fig.text(.5, .035, f"Each {unit} requires at least 24 of 30 seasonal monthly pairs; no interpolation.",
              ha="center", fontsize=8, color="#59636b")
    directory = out / "paper_figures"
    directory.mkdir(exist_ok=True)
    path = directory / "seasonal_spatial_R2.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with Image.open(path) as check:
        dpi = check.info.get("dpi", (0, 0))
        assert check.width > 1000 and check.height > 1000
        assert all(abs(value - 300) < 1 for value in dpi), dpi
        rgb = np.asarray(check.convert("RGB"), dtype=np.int16)
        assert rgb.std() > 20, "Unexpected near-blank figure"
        validation = {"File": str(path), "Width": check.width, "Height": check.height,
                      "DPI": list(dpi), "PixelStandardDeviation": float(rgb.std()),
                      "SameProjectionAndExtentAcrossExperiments": True,
                      "MapProjection": str(style.MAP_CRS), "MapExtent": list(extent)}
    c.write_json(directory / "figure_validation.json", validation)
    print(f"Map generated: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--no-maps", action="store_true")
    args = parser.parse_args()
    summary = c.ROOT / "summary"
    summary.mkdir(exist_ok=True)
    rows, details, missing = [], [], []
    wrapper = style = map_layers = None
    if not args.no_maps:
        wrapper, style = style_module()
        map_layers = layers(style)
    for kind in ["era5", "station"]:
        for direction in ["forward", "backcast"]:
            out = c.ROOT / f"{kind}_{direction}"
            if not (out / "verification.json").is_file():
                missing.append(out.name)
                continue
            verified = json.loads((out / "verification.json").read_text(encoding="utf-8"))
            if verified.get("success") is not True:
                raise RuntimeError(f"Unverified experiment: {out}")
            config = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
            split = config["split"]
            overall = pd.read_csv(out / "overall_test_metrics.csv").iloc[0]
            seasonal = pd.read_csv(out / "seasonal_test_metrics.csv").set_index("Group")
            epochs = pd.read_csv(out / "training_epoch_summary.csv").iloc[0]
            row = {"Target": kind.upper(), "Direction": direction,
                   "TrainYears": f"{split['train_start']}-{split['train_end']}",
                   "TestYears": f"{split['test_start']}-{split['test_end']}",
                   "N": int(overall.N), "OverallR2": overall.R2, "RMSE_mm": overall.RMSE_mm,
                   "MAE_mm": overall.MAE_mm, "Bias_mm": overall.Bias_mm,
                   **{f"{season}R2": seasonal.loc[season, "R2"] for season in c.SEASONS},
                   **{key: int(epochs[key]) for key in ["SelectionEpochsRun", "SelectedEpoch",
                        "FinalRefitEpochs", "TotalOptimizationEpochs"]},
                   "BestValidationLoss": float(epochs.BestValidationLoss), "OutputDirectory": str(out)}
            rows.append(row)
            if not args.no_maps:
                spatial_map(out, wrapper, style, map_layers)
            details.append(
                f"## {kind.upper()} {direction}\n\n"
                f"- Training: {row['TrainYears']}; internal validation: {split['validation_start']}-{split['validation_end']}.\n"
                f"- Test: {row['TestYears']}; N={row['N']:,}. All valid test samples, no sampling.\n"
                f"- Overall R2={overall.R2:.6f}; RMSE={overall.RMSE_mm:.3f} mm; "
                f"MAE={overall.MAE_mm:.3f} mm; Bias={overall.Bias_mm:.3f} mm.\n"
                f"- Seasonal pooled R2: " + "; ".join(f"{season}={seasonal.loc[season, 'R2']:.6f}" for season in c.SEASONS) + ".\n"
                f"- Epochs: selection {int(epochs.SelectionEpochsRun)}, selected {int(epochs.SelectedEpoch)}, "
                f"final refit {int(epochs.FinalRefitEpochs)}; total optimization epochs {int(epochs.TotalOptimizationEpochs)}.\n"
                f"- Input details: `{out / 'run_config.json'}`; cached input manifest: `{c.ROOT / 'data' / (kind + '_dataset.json')}`.\n"
                f"- Outputs: `{out}`. Saved real observations/predictions and metrics verified in verification.json.\n"
                "- Maps use per-pixel/site temporal R2, not pooled seasonal R2; negative values are retained. "
                "Albers projection, common extent, scale/north/graticule/province/river/basin layers; PNG 300 dpi and PDF.\n")
    pd.DataFrame(rows).to_csv(summary / "experiment_comparison.csv", index=False)
    text = (
        "# Unified 2000-2019 CNN-LSTM experiments\n\n"
        "Two targets (ERA5 grid precipitation and enhanced station precipitation), two temporal directions, "
        "one pooled basin model per experiment. No original scripts or old experiment results were changed. "
        "This station experiment trains on station targets; it is not independent station validation of an ERA5/GPM model.\n\n"
        "## Shared rules\n\n"
        "- Study boundary: E:/Datasets/Yangtze/Vector/yangtze.shp. Grid mask uses pixel centers; station filtering uses actual coordinates.\n"
        "- Existing network, inputs and optimization settings retained for each target. No hyperparameter search on test results.\n"
        "- The last two training years select epochs, followed by refitting on the whole training decade.\n"
        "- Current precipitation is masked. Available within-training history is progressively unmasked; unavailable early steps are flagged.\n"
        "- Scalers use fitting years only. Test-only station sites do not determine scaler statistics.\n"
        "- Earlier observed precipitation is used for test histories: conditional estimation, not a precipitation-free reconstruction.\n"
        "- Compared with old experiments, time, mask, boundary history and scaler fitting range changed; differences are not solely a time-window effect.\n"
        "- Station longitude/latitude are float64 here, versus float32 in the old reader. For 68/969 current site median positions, float32 rounding changes the containing cell; see station_coordinate_precision_comparison.csv. This additional preprocessing difference is shared by both new station directions.\n"
        "- Older GPM backcast masked all history in training year 2010, unlike the progressive rule here; note this limitation in cross-target comparison.\n"
        "- These runs do not recompute SHAP or make physical causal claims.\n\n"
        "- ERA5 GeoTIFFs have no unit metadata. Values are unchanged; mm labels follow the old experiment and need confirmation against original preprocessing. R2 is unaffected by unit labels.\n\n"
        "## Metric definitions\n\n"
        "R2 = 1 - sum((Predicted-Observed)^2)/sum((Observed-mean(Observed))^2). "
        "RMSE = sqrt(mean((Predicted-Observed)^2)); MAE = mean(abs(Predicted-Observed)); "
        "Bias = mean(Predicted-Observed). All precipitation errors are mm.\n\n"
        + "\n".join(details))
    if missing:
        text += "\n## Incomplete experiments\n\n" + "\n".join(f"- {name}" for name in missing) + "\n"
    (summary / "experiment_summary.md").write_text(text, encoding="utf-8")
    files = []
    index_path = summary / "result_index.csv"
    for path in sorted(c.ROOT.rglob("*")):
        if path.is_file() and path != index_path and path.suffix.lower() in {".csv", ".png", ".pdf", ".tif", ".json", ".log", ".md", ".h5"}:
            files.append({"Experiment": path.relative_to(c.ROOT).parts[0],
                          "File": str(path), "Type": path.suffix.lower(), "Bytes": path.stat().st_size})
    pd.DataFrame(files).to_csv(index_path, index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    if missing and not args.allow_partial:
        raise RuntimeError(f"Incomplete experiments: {missing}")


if __name__ == "__main__":
    main()
