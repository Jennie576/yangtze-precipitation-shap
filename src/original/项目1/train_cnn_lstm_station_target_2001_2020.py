"""Train a pooled CNN-LSTM on monthly station precipitation observations."""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import TwoSlopeNorm
from rasterio.transform import array_bounds, rowcol

import train_cnn_lstm_era5_target_2001_2020 as base


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_STATION_DIR = Path(
    r"C:\Users\23688\Desktop\实验数据\初始数据\站点数据月度\站点数据月度"
)
DEFAULT_OUTPUT = PROJECT_DIR / "cnn_lstm_station_target_2001_2020_20261009_run2"
STATION_FILE_RE = re.compile(r"^station((?:19|20)\d{2}(?:0[1-9]|1[0-2]))\.txt$", re.IGNORECASE)
FEATURE_HISTORY_NAMES = base.METEOROLOGICAL_FEATURES + (
    "station_precipitation_history_log1p",
    "month_sin",
    "month_cos",
)
PRECIP_CHANNEL = len(base.METEOROLOGICAL_FEATURES)
MAP_MIN_SEASONAL_OBSERVATIONS = 24


class Tee:
    def __init__(self, stream, log_stream):
        self.stream = stream
        self.log_stream = log_stream

    def write(self, value):
        self.stream.write(value)
        if not self.log_stream.closed:
            self.log_stream.write(value)
        self.flush()
        return len(value)

    def flush(self):
        self.stream.flush()
        if not self.log_stream.closed:
            self.log_stream.flush()

    def close(self):
        self.flush()

    def isatty(self):
        return self.stream.isatty()

    @property
    def encoding(self):
        return getattr(self.stream, "encoding", "utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station-dir", type=Path, default=DEFAULT_STATION_DIR)
    parser.add_argument("--mask-tif", type=Path, default=base.DEFAULT_MASK)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-start-year", type=int, default=2001)
    parser.add_argument("--train-end-year", type=int, default=2010)
    parser.add_argument("--validation-start-year", type=int, default=2009)
    parser.add_argument("--validation-end-year", type=int, default=2010)
    parser.add_argument("--test-start-year", type=int, default=2011)
    parser.add_argument("--test-end-year", type=int, default=2020)
    parser.add_argument("--lookback-months", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--check-only", action="store_true")
    for name, folder in base.INPUT_DIRS.items():
        parser.add_argument(f"--{name}-dir", type=Path, default=folder)
    return parser.parse_args()


def make_base_args(args):
    values = {
        "target_dir": args.station_dir,
        "mask_tif": args.mask_tif,
        "out_dir": args.out_dir,
        "train_start_year": args.train_start_year,
        "train_end_year": args.train_end_year,
        "validation_start_year": args.validation_start_year,
        "validation_end_year": args.validation_end_year,
        "test_start_year": args.test_start_year,
        "test_end_year": args.test_end_year,
        "lookback_months": args.lookback_months,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "patience": args.patience,
    }
    values.update({f"{name}_dir": getattr(args, f"{name}_dir")
                   for name in base.METEOROLOGICAL_FEATURES})
    return argparse.Namespace(**values)


def index_station_files(folder, dates):
    if not folder.is_dir():
        raise FileNotFoundError(f"Station data folder not found: {folder}")
    files = {}
    for path in folder.iterdir():
        match = STATION_FILE_RE.match(path.name)
        if match is None:
            continue
        key = match.group(1)
        date = pd.Timestamp(int(key[:4]), int(key[4:]), 1)
        if date in files:
            raise ValueError(f"Duplicate station file for {date:%Y-%m}: {files[date]} and {path}")
        files[date] = path
    missing = [date.strftime("%Y-%m") for date in dates if date not in files]
    if missing:
        raise FileNotFoundError(f"Station monthly files are missing: {missing[:12]}")
    return files


def load_station_panel(args, dates):
    files = index_station_files(args.station_dir, dates)
    rows = []
    for date in dates:
        frame = pd.read_csv(
            files[date], sep=r"\s+", header=None,
            names=["StationID", "Longitude", "Latitude", "Observed"],
            dtype={"StationID": str, "Longitude": np.float32, "Latitude": np.float32,
                   "Observed": np.float32},
        )
        frame["Date"] = date
        rows.append(frame)
    station = pd.concat(rows, ignore_index=True)
    finite = (
        np.isfinite(station["Longitude"]) & np.isfinite(station["Latitude"])
        & np.isfinite(station["Observed"]) & (station["Observed"] >= 0)
    )
    invalid_rows = int((~finite).sum())
    station = station.loc[finite].copy()

    with rasterio.open(args.mask_tif) as src:
        reference = {
            "shape": (src.height, src.width),
            "crs": src.crs,
            "transform": tuple(src.transform),
            "profile": src.profile.copy(),
        }
        mask = src.read(1, masked=True).filled(0)
        domain = np.isfinite(mask) & (mask > 0)
        station_rows, station_cols = rowcol(
            src.transform, station["Longitude"].to_numpy(), station["Latitude"].to_numpy()
        )
    station["GridRow"] = np.asarray(station_rows, dtype=np.int32)
    station["GridCol"] = np.asarray(station_cols, dtype=np.int32)
    inside_grid = (
        (station["GridRow"] >= 0) & (station["GridRow"] < domain.shape[0])
        & (station["GridCol"] >= 0) & (station["GridCol"] < domain.shape[1])
    )
    station = station.loc[inside_grid].copy()
    inside_mask = domain[station["GridRow"].to_numpy(), station["GridCol"].to_numpy()]
    station = station.loc[inside_mask].copy()
    if station.empty:
        raise ValueError("No valid station observations fall inside the study-area mask")

    key_cols = ["StationID", "GridRow", "GridCol"]
    site_table = (
        station.groupby(key_cols, as_index=False)
        .agg(Longitude=("Longitude", "median"), Latitude=("Latitude", "median"),
             ObservationMonths=("Date", "nunique"))
        .sort_values(key_cols, kind="stable")
        .reset_index(drop=True)
    )
    site_table["SiteIndex"] = np.arange(len(site_table), dtype=np.int32)
    station = station.merge(site_table[key_cols + ["SiteIndex"]], on=key_cols, how="left")
    duplicate_rows = int(station.duplicated(["Date", "SiteIndex"]).sum())
    station = (
        station.groupby(["Date", "SiteIndex"], as_index=False)
        .agg(Observed=("Observed", "mean"))
    )

    date_index = pd.DatetimeIndex(dates)
    date_lookup = {date: idx for idx, date in enumerate(date_index)}
    target = np.full((len(dates), len(site_table)), np.nan, dtype=np.float32)
    ti = station["Date"].map(date_lookup).to_numpy(dtype=np.int32)
    si = station["SiteIndex"].to_numpy(dtype=np.int32)
    target[ti, si] = station["Observed"].to_numpy(dtype=np.float32)
    return target, site_table, domain, reference, {
        "station_files": len(files),
        "station_rows_read": int(sum(len(x) for x in rows)),
        "invalid_rows_removed": invalid_rows,
        "rows_in_study_area": int(len(station)),
        "duplicate_station_site_month_rows_averaged": duplicate_rows,
        "unique_station_ids_in_study_area": int(site_table["StationID"].nunique()),
        "station_site_count": int(len(site_table)),
        "study_mask_pixels": int(domain.sum()),
    }


def load_station_meteorology(args, dates, site_table, reference):
    site_rows = site_table["GridRow"].to_numpy(dtype=np.int32)
    site_cols = site_table["GridCol"].to_numpy(dtype=np.int32)
    values = np.full((len(dates), len(site_table), len(base.METEOROLOGICAL_FEATURES)),
                     np.nan, dtype=np.float32)
    for column, name in enumerate(base.METEOROLOGICAL_FEATURES):
        files = base.index_monthly_files(getattr(args, f"{name}_dir"), name)
        missing = [date.strftime("%Y-%m") for date in dates if date not in files]
        if missing:
            raise FileNotFoundError(f"{name} is missing monthly rasters: {missing[:12]}")
        for date in dates:
            path = files[date]
            base.inspect_raster(path, reference)
            with rasterio.open(path) as src:
                raster = src.read(1, masked=True).astype(np.float32).filled(np.nan)
            time_idx = dates.get_loc(date)
            values[time_idx, :, column] = raster[site_rows, site_cols]
        print(f"Loaded {name} at {len(site_table):,} station-site cells for {len(dates)} months")
    return values


def make_feature_tensor(meteorology, target, dates):
    features = np.full(
        (len(dates), target.shape[1], len(FEATURE_HISTORY_NAMES)), np.nan, dtype=np.float32
    )
    features[:, :, :len(base.METEOROLOGICAL_FEATURES)] = meteorology
    with np.errstate(invalid="ignore", divide="ignore"):
        features[:, :, PRECIP_CHANNEL] = np.log1p(np.maximum(target, 0.0))
    months = np.asarray([date.month for date in dates], dtype=np.float32)
    features[:, :, PRECIP_CHANNEL + 1] = np.sin(2 * np.pi * months / 12.0)[:, None]
    features[:, :, PRECIP_CHANNEL + 2] = np.cos(2 * np.pi * months / 12.0)[:, None]
    return features


def make_valid_mask(features, target, lookback):
    valid = np.zeros(target.shape, dtype=bool)
    met_count = len(base.METEOROLOGICAL_FEATURES)
    for time_idx in range(lookback, len(target)):
        hist_target_ok = np.all(np.isfinite(target[time_idx - lookback:time_idx]), axis=0)
        hist_met_ok = np.all(
            np.isfinite(features[time_idx - lookback:time_idx, :, :met_count]), axis=(0, 2)
        )
        current_met_ok = np.all(np.isfinite(features[time_idx, :, :met_count]), axis=1)
        valid[time_idx] = (
            hist_target_ok & hist_met_ok & current_met_ok & np.isfinite(target[time_idx])
        )
    return valid


def fit_station_scaler(features, dates, args, through_year):
    first_input = pd.Timestamp(args.train_start_year, 1, 1) - pd.DateOffset(months=args.lookback_months)
    last_input = pd.Timestamp(through_year, 12, 1)
    select = np.asarray((dates >= first_input) & (dates <= last_input))
    selected = features[select]
    means = np.zeros(features.shape[2], dtype=np.float32)
    scales = np.ones(features.shape[2], dtype=np.float32)
    for column in range(features.shape[2]):
        column_values = selected[:, :, column]
        finite = column_values[np.isfinite(column_values)]
        if finite.size == 0:
            raise ValueError(f"No finite training values for {FEATURE_HISTORY_NAMES[column]}")
        means[column] = float(np.mean(finite, dtype=np.float64))
        std = float(np.std(finite, dtype=np.float64))
        scales[column] = std if std > 1e-8 else 1.0
    return means, scales


def sample_indices(valid, dates, start_year, end_year):
    year_mask = (dates.year >= start_year) & (dates.year <= end_year)
    times, sites = np.where(valid & year_mask[:, None])
    if times.size == 0:
        raise ValueError(f"No valid station samples for {start_year}-{end_year}")
    return times.astype(np.int32), sites.astype(np.int32)


def build_sequences(features, target, times, sites, lookback, means, scales):
    offsets = np.arange(-lookback, 0, dtype=np.int32)
    history_times = times[:, None] + offsets[None, :]
    history_sites = np.broadcast_to(sites[:, None], history_times.shape)
    history = features[history_times, history_sites].copy()
    current = features[times, sites].copy()
    history = (history - means) / scales
    current = (current - means) / scales
    history_available = np.ones((*history.shape[:2], 1), dtype=np.float32)
    current[:, PRECIP_CHANNEL] = 0.0
    current_available = np.zeros((len(current), 1), dtype=np.float32)
    x = np.concatenate((
        np.concatenate((history, history_available), axis=2),
        np.concatenate((current[:, None, :], current_available[:, None, :]), axis=2),
    ), axis=1).astype(np.float32, copy=False)
    y = np.log1p(np.maximum(target[times, sites], 0.0)).astype(np.float32)
    return x, y


def save_station_r2_maps(season_rows, site_table, out_dir, test_period):
    map_dir = out_dir / "seasonal_r2_figures"
    map_dir.mkdir(exist_ok=True)
    eligible = season_rows[season_rows["N"] >= MAP_MIN_SEASONAL_OBSERVATIONS].copy()
    sites = site_table.set_index("SiteIndex")
    if eligible.empty:
        raise ValueError("No station has enough seasonal test observations for the R2 maps")
    eligible["Longitude"] = eligible["SiteIndex"].map(sites["Longitude"])
    eligible["Latitude"] = eligible["SiteIndex"].map(sites["Latitude"])
    color_norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    scatter = None
    for ax, season in zip(axes.flat, base.SEASONS):
        group = eligible[eligible["Season"] == season]
        scatter = ax.scatter(
            group["Longitude"], group["Latitude"], c=group["R2"], s=14,
            cmap="RdBu_r", norm=color_norm, edgecolors="none",
        )
        ax.set_xlim(90, 122)
        ax.set_ylim(24, 36)
        ax.set_title(f"{season} (n={len(group)})")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.grid(alpha=0.18, linewidth=0.4)
    fig.colorbar(scatter, ax=axes.ravel().tolist(), label="Station-wise R2", extend="min", shrink=0.86)
    fig.suptitle(f"CNN-LSTM seasonal station R2 | Station target, {test_period}")
    fig.savefig(out_dir / "seasonal_station_R2.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    for season in base.SEASONS:
        group = eligible[eligible["Season"] == season]
        fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
        scatter = ax.scatter(
            group["Longitude"], group["Latitude"], c=group["R2"], s=18,
            cmap="RdBu_r", norm=color_norm, edgecolors="none",
        )
        ax.set_xlim(90, 122)
        ax.set_ylim(24, 36)
        ax.set_title(f"{season} station-wise R2 | {test_period} (n={len(group)})")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.grid(alpha=0.18, linewidth=0.4)
        fig.colorbar(scatter, ax=ax, label="Station-wise R2", extend="min", shrink=0.88)
        fig.savefig(map_dir / f"station_spatial_R2_{season.lower()}.png", dpi=300,
                    bbox_inches="tight")
        plt.close(fig)


def main_train(args, dates, target, sites, reference, station_report, out_dir):
    import tensorflow as tf

    (out_dir / "predictions").mkdir()
    (out_dir / "spatial_evaluation").mkdir()
    meteorology = load_station_meteorology(args, dates, sites, reference)
    features = make_feature_tensor(meteorology, target, dates)
    valid = make_valid_mask(features, target, args.lookback_months)
    date_index = pd.DatetimeIndex(dates)
    train_times, train_sites = sample_indices(valid, date_index, args.train_start_year, args.train_end_year)
    selection_times, selection_sites = sample_indices(
        valid, date_index, args.train_start_year, args.validation_start_year - 1
    )
    validation_times, validation_sites = sample_indices(
        valid, date_index, args.validation_start_year, args.validation_end_year
    )
    test_times, test_sites = sample_indices(
        valid, date_index, args.test_start_year, args.test_end_year
    )
    print(f"Station-site cells: {len(sites):,}; valid samples: train={len(train_times):,}, "
          f"validation={len(validation_times):,}, test={len(test_times):,}")
    print("Split: chronological; stations may occur in both periods, but test years are not used for fitting.")

    select_means, select_scales = fit_station_scaler(features, date_index, args,
                                                      args.validation_start_year - 1)
    x_fit, y_fit = build_sequences(
        features, target, selection_times, selection_sites, args.lookback_months,
        select_means, select_scales,
    )
    x_val, y_val = build_sequences(
        features, target, validation_times, validation_sites, args.lookback_months,
        select_means, select_scales,
    )
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    model = base.build_compact_cnn_lstm(tf, args.lookback_months + 1, len(FEATURE_HISTORY_NAMES) + 1)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=args.patience, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=max(3, args.patience // 2),
            min_lr=1e-6, verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(out_dir / "epoch_selection_history.csv")),
    ]
    selection_history = model.fit(
        x_fit, y_fit, validation_data=(x_val, y_val), epochs=args.epochs,
        batch_size=args.batch_size, shuffle=True, verbose=2, callbacks=callbacks,
    )
    val_losses = np.asarray(selection_history.history.get("val_loss", []), dtype=np.float64)
    if not val_losses.size or not np.any(np.isfinite(val_losses)):
        raise RuntimeError("Validation did not produce a finite val_loss")
    best_epoch = int(np.nanargmin(val_losses)) + 1
    selection_epochs = int(len(val_losses))
    best_val_loss = float(np.nanmin(val_losses))
    print(f"Epoch selection: ran {selection_epochs} epoch(s); best epoch={best_epoch}; "
          f"best val_loss={best_val_loss:.6f}")
    del model, selection_history, x_fit, y_fit, x_val, y_val
    tf.keras.backend.clear_session()
    gc.collect()

    final_means, final_scales = fit_station_scaler(features, date_index, args, args.train_end_year)
    x_train, y_train = build_sequences(
        features, target, train_times, train_sites, args.lookback_months, final_means, final_scales
    )
    x_test, y_test_log = build_sequences(
        features, target, test_times, test_sites, args.lookback_months, final_means, final_scales
    )
    tf.keras.utils.set_random_seed(43)
    model = base.build_compact_cnn_lstm(tf, args.lookback_months + 1, len(FEATURE_HISTORY_NAMES) + 1)
    final_history = model.fit(
        x_train, y_train, epochs=best_epoch, batch_size=args.batch_size,
        shuffle=True, verbose=2,
        callbacks=[tf.keras.callbacks.CSVLogger(str(out_dir / "final_training_history.csv"))],
    )
    final_epochs = len(final_history.history.get("loss", []))
    model.save(out_dir / "cnn_lstm_station.keras")

    feature_columns = list(FEATURE_HISTORY_NAMES) + ["station_precipitation_available"]
    pd.DataFrame({"Feature": feature_columns}).to_csv(out_dir / "feature_columns.csv", index=False)
    (out_dir / "feature_scaler.json").write_text(json.dumps({
        "features": list(FEATURE_HISTORY_NAMES),
        "mean": final_means.tolist(),
        "scale": final_scales.tolist(),
        "fit_input_period": f"{args.train_start_year - 1}-{args.train_end_year}",
    }, indent=2), encoding="utf-8")
    epoch_summary = {
        "SelectionEpochsRun": selection_epochs,
        "SelectedEpoch": best_epoch,
        "FinalRefitEpochs": final_epochs,
        "TotalOptimizationEpochs": selection_epochs + final_epochs,
        "BestValidationLoss": best_val_loss,
    }
    pd.DataFrame([epoch_summary]).to_csv(out_dir / "training_epoch_summary.csv", index=False)
    run_config = {
        "target": "Monthly station precipitation observations",
        "station_source_dir": str(args.station_dir.resolve()),
        "study_mask": str(args.mask_tif.resolve()),
        "study_mask_role": "study-area filtering only; not climate-group training or a model feature",
        "input_features": list(base.METEOROLOGICAL_FEATURES),
        "precipitation_history_input": "Previous 12 monthly observations from the same station-site only",
        "station_site_definition": "StationID plus containing 0.1-degree input-grid row and column; moved sites are treated separately",
        "meteorological_sampling": "Nearest containing input-grid cell at station coordinates",
        "train_years": f"{args.train_start_year}-{args.train_end_year}",
        "internal_validation_years": f"{args.validation_start_year}-{args.validation_end_year}",
        "test_years": f"{args.test_start_year}-{args.test_end_year}",
        "lookback_months": args.lookback_months,
        "model_architecture": "Conv1D(32)-Conv1D(32)-BiLSTM(32)-BiLSTM(16)-Dense(32)",
        "sequence_features": feature_columns,
        "target_transform": "log1p; inverse-transformed for evaluation",
        "selected_epoch_count": best_epoch,
        "selection_epochs_run": selection_epochs,
        "final_refit_epochs_run": final_epochs,
        "total_optimization_epochs": selection_epochs + final_epochs,
        "batch_size": args.batch_size,
        "seed": 42,
        "test_used_for_fit_or_epoch_selection": False,
        "station_data_summary": station_report,
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    (out_dir / "README.md").write_text(
        "# CNN-LSTM Station Precipitation Estimation\n\n"
        "The target is monthly station precipitation, not a gridded GPM/ERA5 target. The eight"
        " monthly meteorological rasters are sampled at each station's containing 0.1-degree grid"
        " cell. Previous 12 months of precipitation are drawn from the same station-site. A site is"
        " keyed by station ID and grid cell; if a station moves to a different cell, its records are"
        " treated as a separate site. No station observations are interpolated or rasterized.\n\n"
        f"Training: {args.train_start_year}-{args.train_end_year}; validation inside training period:"
        f" {args.validation_start_year}-{args.validation_end_year}; test:"
        f" {args.test_start_year}-{args.test_end_year}. Epoch count is selected on validation data,"
        " then the model is refit on all training years. The test years are not used for fitting or"
        " epoch selection. The climate raster is only used to filter the study area; no climate-group"
        " models or predictors are used.\n\n"
        f"Seasonal spatial figures show station-site points only (a point is plotted when that site"
        f" has at least {MAP_MIN_SEASONAL_OBSERVATIONS} test observations for that season). They are"
        " not continuous raster maps and use no spatial interpolation.\n",
        encoding="utf-8",
    )

    pred_log = model.predict(x_test, batch_size=args.batch_size, verbose=0).reshape(-1)
    prediction = np.expm1(np.clip(pred_log, 0.0, 20.0)).astype(np.float64)
    observed = target[test_times, test_sites].astype(np.float64)
    pred_dates = date_index[test_times]
    sites_indexed = sites.set_index("SiteIndex")
    pred_table = pd.DataFrame({
        "StationID": sites_indexed.loc[test_sites, "StationID"].to_numpy(),
        "SiteIndex": test_sites,
        "GridRow": sites_indexed.loc[test_sites, "GridRow"].to_numpy(),
        "GridCol": sites_indexed.loc[test_sites, "GridCol"].to_numpy(),
        "Longitude": sites_indexed.loc[test_sites, "Longitude"].to_numpy(),
        "Latitude": sites_indexed.loc[test_sites, "Latitude"].to_numpy(),
        "Date": pred_dates,
        "Observed": observed,
        "Predicted": prediction,
        "Error": prediction - observed,
    })
    pred_table.to_csv(out_dir / "station_test_predictions.csv", index=False)
    overall = base.metrics_row(observed, prediction, "Test_2011_2020")
    pd.DataFrame([overall]).to_csv(out_dir / "overall_test_metrics.csv", index=False)

    seasonal_rows = []
    for season, months in base.SEASONS.items():
        select = pred_table["Date"].dt.month.isin(months).to_numpy()
        seasonal_rows.append(base.metrics_row(observed[select], prediction[select], season))
    pd.DataFrame(seasonal_rows).to_csv(out_dir / "seasonal_test_metrics.csv", index=False)
    annual_rows = []
    for year in range(args.test_start_year, args.test_end_year + 1):
        select = pred_table["Date"].dt.year.to_numpy() == year
        annual_rows.append(base.metrics_row(observed[select], prediction[select], year))
    pd.DataFrame(annual_rows).to_csv(out_dir / "annual_test_metrics.csv", index=False)

    station_rows = []
    seasonal_station_rows = []
    for site_idx, group in pred_table.groupby("SiteIndex", sort=False):
        row = base.metrics_row(group["Observed"], group["Predicted"], str(site_idx))
        site = sites_indexed.loc[site_idx]
        station_rows.append({
            "StationID": site["StationID"], "SiteIndex": int(site_idx),
            "Longitude": float(site["Longitude"]), "Latitude": float(site["Latitude"]),
            **{key: value for key, value in row.items() if key != "Group"},
        })
        for season, months in base.SEASONS.items():
            part = group[group["Date"].dt.month.isin(months)]
            metric = base.metrics_row(part["Observed"], part["Predicted"], season)
            seasonal_station_rows.append({
                "StationID": site["StationID"], "SiteIndex": int(site_idx), "Season": season,
                "Longitude": float(site["Longitude"]), "Latitude": float(site["Latitude"]),
                "MapEligible": bool(metric["N"] >= MAP_MIN_SEASONAL_OBSERVATIONS),
                **{key: value for key, value in metric.items() if key != "Group"},
            })
    pd.DataFrame(station_rows).to_csv(out_dir / "station_metrics.csv", index=False)
    seasonal_station_df = pd.DataFrame(seasonal_station_rows)
    seasonal_station_df.to_csv(out_dir / "seasonal_station_metrics.csv", index=False)
    map_counts = seasonal_station_df.groupby("Season")["MapEligible"].sum().to_dict()
    pd.DataFrame([{"Season": season, "StationSitesMapped": int(map_counts.get(season, 0)),
                   "MinimumTestObservations": MAP_MIN_SEASONAL_OBSERVATIONS}
                  for season in base.SEASONS]).to_csv(out_dir / "station_map_coverage.csv", index=False)
    save_station_r2_maps(seasonal_station_df, sites, out_dir,
                         f"{args.test_start_year}-{args.test_end_year}")

    print("Epochs:", epoch_summary)
    print("Overall station test metrics:")
    print(pd.DataFrame([overall]).to_string(index=False))
    print("Seasonal station test metrics:")
    print(pd.DataFrame(seasonal_rows).to_string(index=False))
    print("Station sites mapped by season:", map_counts)
    print(f"Station seasonal R2 figure: {out_dir / 'seasonal_station_R2.png'}")
    print(f"Output directory: {out_dir}")


def main():
    args = parse_args()
    base_args = make_base_args(args)
    dates = pd.DatetimeIndex(base.month_range(
        pd.Timestamp(args.train_start_year, 1, 1) - pd.DateOffset(months=args.lookback_months),
        pd.Timestamp(args.test_end_year, 12, 1),
    ))
    target, sites, domain, reference, station_report = load_station_panel(args, dates)
    met_reference = dict(reference)
    for name in base.METEOROLOGICAL_FEATURES:
        files = base.index_monthly_files(getattr(args, f"{name}_dir"), name)
        missing = [date.strftime("%Y-%m") for date in dates if date not in files]
        if missing:
            raise FileNotFoundError(f"{name} is missing required months: {missing[:12]}")
        for date in dates:
            base.inspect_raster(files[date], met_reference)
    preflight = {
        "target": "Monthly station precipitation observations",
        "station_directory": str(args.station_dir.resolve()),
        "target_months": len(dates),
        "date_range": f"{dates[0]:%Y-%m} to {dates[-1]:%Y-%m}",
        "input_features": list(base.METEOROLOGICAL_FEATURES),
        "train_years": f"{args.train_start_year}-{args.train_end_year}",
        "validation_years": f"{args.validation_start_year}-{args.validation_end_year}",
        "test_years": f"{args.test_start_year}-{args.test_end_year}",
        "grid_shape": list(reference["shape"]),
        "crs": str(reference["crs"]),
        "study_mask_pixels": station_report["study_mask_pixels"],
        "station_data_summary": station_report,
        "station_spatialization": "none; point targets and point maps only",
    }
    print(json.dumps(preflight, ensure_ascii=False, indent=2))
    if args.check_only:
        print("Preflight passed. No model was trained and no output directory was created.")
        return
    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir()
    with (out_dir / "training.log").open("w", encoding="utf-8", buffering=1) as log_stream:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(old_stdout, log_stream), Tee(old_stderr, log_stream)
        try:
            print(f"Training log: {out_dir / 'training.log'}")
            (out_dir / "preflight_report.json").write_text(
                json.dumps(preflight, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            main_train(args, dates, target, sites, reference, station_report, out_dir)
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout, sys.stderr = old_stdout, old_stderr


if __name__ == "__main__":
    main()
