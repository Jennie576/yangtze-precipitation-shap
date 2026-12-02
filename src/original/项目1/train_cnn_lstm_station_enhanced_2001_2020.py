"""Train an enhanced pooled CNN-LSTM for monthly station precipitation.

This is an independent experiment. It reuses the leakage-safe station target
pipeline, adds atmospheric and static spatial predictors, and never modifies
the original training script or an existing result directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from rasterio.warp import transform as transform_coordinates

import train_cnn_lstm_era5_target_2001_2020 as base
import train_cnn_lstm_station_target_2001_2020 as station


PROJECT_DIR = Path(__file__).resolve().parent
CORE_FEATURES = tuple(base.METEOROLOGICAL_FEATURES)
CORE_INPUT_DIRS = dict(base.INPUT_DIRS)
EXTRA_DYNAMIC_DIRS = {
    "u10": Path(r"C:\Users\23688\Desktop\data_train\10m u-component of wind"),
    "v10": Path(r"C:\Users\23688\Desktop\data_train\10m v-component of wind"),
    "sp": Path(r"C:\Users\23688\Desktop\data_train\surface_pressure"),
    "v850": Path(r"C:\Users\23688\Desktop\data_train\v850"),
    "z500": Path(r"C:\Users\23688\Desktop\data_train\z500"),
}
STATIC_FILES = {
    "elevation": "elevation_GPM_120x325.tif",
    "relief": "relief_GPM_120x325.tif",
    "slope": "slope_GPM_120x325.tif",
}
CLIMATE_FEATURES = tuple(f"climate_group_{group_id:02d}" for group_id in range(1, 7))
DYNAMIC_FEATURES = (
    CORE_FEATURES
    + tuple(EXTRA_DYNAMIC_DIRS)
    + tuple(STATIC_FILES)
    + ("longitude", "latitude")
    + CLIMATE_FEATURES
)
HISTORY_FEATURES = DYNAMIC_FEATURES + (
    "station_precipitation_history_log1p",
    "month_sin",
    "month_cos",
)
DEFAULT_OUTPUT = PROJECT_DIR / "cnn_lstm_station_target_enhanced_2001_2020_20261016"
DEFAULT_STATIC_DIR = Path(r"C:\Users\23688\Desktop\data_train\topography_resampled_to_GPM")
DEFAULT_CLIMATE_GROUP_TIF = PROJECT_DIR / "xgboost_test" / "climate_regions.tif"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station-dir", type=Path, default=station.DEFAULT_STATION_DIR)
    parser.add_argument("--mask-tif", type=Path, default=base.DEFAULT_MASK)
    parser.add_argument("--static-dir", type=Path, default=DEFAULT_STATIC_DIR)
    parser.add_argument("--climate-group-tif", type=Path, default=DEFAULT_CLIMATE_GROUP_TIF)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-start-year", type=int, default=2001)
    parser.add_argument("--train-end-year", type=int, default=2010)
    parser.add_argument("--validation-start-year", type=int, default=2009)
    parser.add_argument("--validation-end-year", type=int, default=2010)
    parser.add_argument("--test-start-year", type=int, default=2011)
    parser.add_argument("--test-end-year", type=int, default=2020)
    parser.add_argument("--lookback-months", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--check-only", action="store_true")
    for name, folder in CORE_INPUT_DIRS.items():
        parser.add_argument(f"--{name}-dir", type=Path, default=folder)
    for name, folder in EXTRA_DYNAMIC_DIRS.items():
        parser.add_argument(f"--{name}-dir", type=Path, default=folder)
    return parser.parse_args()


def _sample_raster(path, site_rows, site_cols, reference):
    base.inspect_raster(path, reference)
    with rasterio.open(path) as src:
        values = src.read(1, masked=True).astype(np.float32).filled(np.nan)
    return values[site_rows, site_cols]


def _sample_raster_at_coordinates(path, longitudes, latitudes):
    with rasterio.open(path) as src:
        xs = np.asarray(longitudes, dtype=np.float64)
        ys = np.asarray(latitudes, dtype=np.float64)
        if src.crs is not None and str(src.crs).upper() not in {"EPSG:4326", "OGC:CRS84"}:
            tx, ty = transform_coordinates("EPSG:4326", src.crs, xs.tolist(), ys.tolist())
            xs = np.asarray(tx, dtype=np.float64)
            ys = np.asarray(ty, dtype=np.float64)
        rows, cols = rowcol(src.transform, xs, ys)
        rows = np.asarray(rows, dtype=np.int32)
        cols = np.asarray(cols, dtype=np.int32)
        inside = (
            (rows >= 0) & (rows < src.height)
            & (cols >= 0) & (cols < src.width)
        )
        raster = src.read(1, masked=True).astype(np.float32).filled(np.nan)
        sampled = np.full(len(xs), np.nan, dtype=np.float32)
        sampled[inside] = raster[rows[inside], cols[inside]]
    sampled[~np.isfinite(sampled)] = np.nan
    return sampled


def load_enhanced_meteorology(args, dates, site_table, reference):
    site_rows = site_table["GridRow"].to_numpy(dtype=np.int32)
    site_cols = site_table["GridCol"].to_numpy(dtype=np.int32)
    longitudes = site_table["Longitude"].to_numpy(dtype=np.float64)
    latitudes = site_table["Latitude"].to_numpy(dtype=np.float64)
    values = np.full(
        (len(dates), len(site_table), len(DYNAMIC_FEATURES)), np.nan, dtype=np.float32
    )

    monthly_features = CORE_FEATURES + tuple(EXTRA_DYNAMIC_DIRS)
    for column, name in enumerate(monthly_features):
        files = base.index_monthly_files(getattr(args, f"{name}_dir"), name)
        missing = [date.strftime("%Y-%m") for date in dates if date not in files]
        if missing:
            raise FileNotFoundError(f"{name} is missing monthly rasters: {missing[:12]}")
        for time_idx, date in enumerate(dates):
            if name in CORE_FEATURES:
                sampled = _sample_raster(files[date], site_rows, site_cols, reference)
            else:
                sampled = _sample_raster_at_coordinates(
                    files[date], longitudes, latitudes
                )
            values[time_idx, :, column] = sampled
        print(
            f"Loaded {name} at {len(site_table):,} station-site cells "
            f"for {len(dates)} months"
        )

    column = len(monthly_features)
    for name, filename in STATIC_FILES.items():
        path = args.static_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Static predictor not found: {path}")
        sampled = _sample_raster(path, site_rows, site_cols, reference)
        values[:, :, column] = sampled[None, :]
        column += 1
        print(f"Loaded static predictor {name} for {len(site_table):,} station-site cells")

    values[:, :, column] = site_table["Longitude"].to_numpy(dtype=np.float32)[None, :]
    column += 1
    values[:, :, column] = site_table["Latitude"].to_numpy(dtype=np.float32)[None, :]
    column += 1

    if not args.climate_group_tif.is_file():
        raise FileNotFoundError(f"Climate-group raster not found: {args.climate_group_tif}")
    climate = _sample_raster(args.climate_group_tif, site_rows, site_cols, reference)
    climate_ids = np.zeros(len(climate), dtype=np.int16)
    finite_climate = np.isfinite(climate)
    climate_ids[finite_climate] = np.rint(climate[finite_climate]).astype(np.int16)
    for group_id in range(1, 7):
        values[:, :, column] = (climate_ids == group_id).astype(np.float32)[None, :]
        column += 1
    known = np.isin(climate_ids, np.arange(1, 7))
    print(
        f"Loaded six-group climate encoding: {int(known.sum()):,}/"
        f"{len(site_table):,} station-site cells assigned"
    )
    return values


def build_enhanced_cnn_lstm(tf, seq_len, n_features):
    inputs = tf.keras.Input(shape=(seq_len, n_features), name="input_seq")
    x = tf.keras.layers.Conv1D(64, 3, padding="same", activation="swish")(inputs)
    x = tf.keras.layers.LayerNormalization()(x)
    residual = x
    x = tf.keras.layers.Conv1D(64, 3, padding="same", activation="swish")(x)
    x = tf.keras.layers.Dropout(0.08)(x)
    x = tf.keras.layers.Add()([x, residual])
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(48, return_sequences=True, dropout=0.08)
    )(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(24, return_sequences=False, dropout=0.08)
    )(x)
    x = tf.keras.layers.Dense(64, activation="swish")(x)
    x = tf.keras.layers.Dropout(0.10)(x)
    outputs = tf.keras.layers.Dense(1, name="precip_output")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="enhanced_cnn_lstm_regressor")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4, clipnorm=1.0),
        loss=tf.keras.losses.Huber(delta=0.75),
        metrics=["mae"],
    )
    return model


def configure_station_module():
    import tensorflow as tf

    station.FEATURE_HISTORY_NAMES = HISTORY_FEATURES
    station.PRECIP_CHANNEL = len(DYNAMIC_FEATURES)
    station.load_station_meteorology = load_enhanced_meteorology
    base.METEOROLOGICAL_FEATURES = DYNAMIC_FEATURES
    base.build_compact_cnn_lstm = build_enhanced_cnn_lstm

    def save_weights_safely(model, filepath, *args, **kwargs):
        filepath = Path(filepath)
        weights_path = filepath.with_name(f"{filepath.stem}.weights.h5")
        model.save_weights(weights_path)
        print(f"Saved model weights: {weights_path}")

    tf.keras.Model.save = save_weights_safely


def update_documentation(args, out_dir):
    config_path = out_dir / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update({
        "experiment_variant": "enhanced pooled station CNN-LSTM",
        "input_features": list(DYNAMIC_FEATURES),
        "core_meteorological_features": list(CORE_FEATURES),
        "extra_dynamic_features": list(EXTRA_DYNAMIC_DIRS),
        "static_features": list(STATIC_FILES) + ["longitude", "latitude"],
        "climate_encoding": list(CLIMATE_FEATURES),
        "climate_group_role": "categorical model input; one pooled model, not six independent models",
        "model_architecture": (
            "Residual Conv1D(64)-Conv1D(64)-BiLSTM(48)-BiLSTM(24)-Dense(64)"
        ),
        "model_storage": "weights in cnn_lstm_station.weights.h5; architecture in this script",
        "loss": "Huber(delta=0.75) on log1p station precipitation",
        "maximum_epochs": args.epochs,
        "early_stopping_patience": args.patience,
        "test_used_for_fit_or_model_selection": False,
        "current_month_gridded_precipitation_used": False,
    })
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = (
        "# Enhanced pooled CNN-LSTM station precipitation experiment\n\n"
        "Target: observed monthly station precipitation. Training uses 2001-2010, with "
        "2009-2010 used only for internal epoch selection; testing uses 2011-2020. Test "
        "station targets are never used for fitting, feature scaling, or epoch selection.\n\n"
        "The model retains the eight core meteorological variables and previous 12 months "
        "of precipitation from the same station-site. It adds u10, v10, surface pressure, "
        "v850, z500, elevation, relief, slope, longitude, latitude, and six one-hot climate "
        "group indicators. Climate groups are inputs to one pooled model; this is not "
        "separate climate-zone training. No current-month ERA5 or GPM precipitation product "
        "is used, so this remains a meteorology/topography station-target experiment rather "
        "than a precipitation-product calibration model.\n\n"
        "The result directory is independent of earlier experiments. All evaluation metrics "
        "are calculated from observed station precipitation and held-out predictions in mm.\n"
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def main():
    args = parse_args()
    dates = pd.DatetimeIndex(base.month_range(
        pd.Timestamp(args.train_start_year, 1, 1)
        - pd.DateOffset(months=args.lookback_months),
        pd.Timestamp(args.test_end_year, 12, 1),
    ))
    target, sites, _, reference, station_report = station.load_station_panel(args, dates)

    configure_station_module()
    preflight = {
        "target": "Monthly station precipitation observations",
        "station_directory": str(args.station_dir.resolve()),
        "date_range": f"{dates[0]:%Y-%m} to {dates[-1]:%Y-%m}",
        "train_years": f"{args.train_start_year}-{args.train_end_year}",
        "validation_years": f"{args.validation_start_year}-{args.validation_end_year}",
        "test_years": f"{args.test_start_year}-{args.test_end_year}",
        "input_features": list(DYNAMIC_FEATURES),
        "lookback_months": args.lookback_months,
        "grid_shape": list(reference["shape"]),
        "crs": str(reference["crs"]),
        "station_data_summary": station_report,
        "test_used_for_fit_or_model_selection": False,
        "current_month_gridded_precipitation_used": False,
    }
    print(json.dumps(preflight, ensure_ascii=False, indent=2))
    if args.check_only:
        load_enhanced_meteorology(args, dates, sites, reference)
        print("Enhanced preflight passed. No model was trained.")
        return

    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")
    out_dir.mkdir(parents=True)
    with (out_dir / "training.log").open("w", encoding="utf-8", buffering=1) as log_stream:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout = station.Tee(old_stdout, log_stream)
        sys.stderr = station.Tee(old_stderr, log_stream)
        try:
            print(f"Training log: {out_dir / 'training.log'}")
            (out_dir / "preflight_report.json").write_text(
                json.dumps(preflight, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            station.main_train(
                args, dates, target, sites, reference, station_report, out_dir
            )
            update_documentation(args, out_dir)
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout, sys.stderr = old_stdout, old_stderr


if __name__ == "__main__":
    main()
