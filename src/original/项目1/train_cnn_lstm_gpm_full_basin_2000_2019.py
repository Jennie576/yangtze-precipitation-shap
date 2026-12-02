"""Train a separate full-basin GPM CNN-LSTM on 2000-2009 and test 2010-2019.

The source rasters start in 2000. Missing pre-2000 history is zero-padded after
normalization and marked unavailable; no 1999 observations are invented.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import geopandas as gpd
from rasterio.features import rasterize
from shapely.ops import unary_union

import train_cnn_lstm_era5_target_2001_2020 as base


PROJECT = Path(__file__).resolve().parent
DATA = Path(r"C:\Users\23688\Desktop\data_train")
GPM_DIR = DATA / "precip_GPM"
BOUNDARY_SHP = Path(r"E:\Datasets\Yangtze\Vector\yangtze.shp")
DEFAULT_OUTPUT = PROJECT / "cnn_lstm_gpm_full_basin_yangtze_shp_mask_20261019"
FEATURE_NAMES = base.METEOROLOGICAL_FEATURES + (
    "gpm_precipitation_history_log1p", "month_sin", "month_cos"
)
LOOKBACK = 12
FIRST_REAL_INDEX = LOOKBACK
REAL_DATES = pd.date_range("2000-01-01", "2019-12-01", freq="MS")
ALL_DATES = pd.date_range("1999-01-01", "2019-12-01", freq="MS")
SEASONS = base.SEASONS


class Tee:
    def __init__(self, screen, log):
        self.screen = screen
        self.log = log

    def write(self, chunk):
        self.screen.write(chunk)
        self.log.write(chunk)
        self.log.flush()
        return len(chunk)

    def flush(self):
        self.screen.flush()
        self.log.flush()

    def close(self):
        try:
            self.flush()
        except (OSError, ValueError):
            pass

    @property
    def encoding(self):
        return getattr(self.screen, "encoding", "utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--reuse-selection-history", type=Path)
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def json_write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def preflight() -> tuple[
    dict, dict[pd.Timestamp, Path], dict[str, dict[pd.Timestamp, Path]], dict, np.ndarray
]:
    target_files = base.index_monthly_files(GPM_DIR, "GPM monthly precipitation")
    missing = [date for date in REAL_DATES if date not in target_files]
    if missing:
        raise FileNotFoundError(f"GPM missing {len(missing)} required months; first: {missing[:5]}")
    with rasterio.open(target_files[REAL_DATES[0]]) as src:
        reference = {
            "shape": (src.height, src.width),
            "crs": src.crs,
            "transform": tuple(src.transform),
            "affine": src.transform,
            "profile": src.profile.copy(),
            "target_band_units": [str(unit) if unit else None for unit in (src.units or [])],
        }
    if reference["crs"] is None:
        raise ValueError("GPM target raster lacks CRS")
    if not BOUNDARY_SHP.is_file():
        raise FileNotFoundError(BOUNDARY_SHP)
    boundary = gpd.read_file(BOUNDARY_SHP)
    if boundary.crs is None:
        raise ValueError(f"Yangtze boundary shapefile has no CRS: {BOUNDARY_SHP}")
    geometries = [geom for geom in boundary.geometry if geom is not None and not geom.is_empty]
    if not geometries:
        raise ValueError(f"Yangtze boundary shapefile contains no geometry: {BOUNDARY_SHP}")
    if any(not geom.is_valid for geom in geometries):
        raise ValueError(f"Yangtze boundary shapefile contains invalid geometry: {BOUNDARY_SHP}")
    basin_geometry = unary_union(boundary.to_crs(reference["crs"]).geometry)
    domain = rasterize(
        [(basin_geometry, 1)],
        out_shape=reference["shape"],
        transform=reference["affine"],
        fill=0,
        all_touched=False,
        dtype="uint8",
    ).astype(bool)
    mask_pixels = int(domain.sum())
    if mask_pixels == 0:
        raise ValueError("Yangtze shapefile does not overlap the GPM target grid")

    meteorology_files = {}
    counts = {"GPM": len(target_files)}
    for name in base.METEOROLOGICAL_FEATURES:
        files = base.index_monthly_files(base.INPUT_DIRS[name], name)
        absent = [date for date in REAL_DATES if date not in files]
        if absent:
            raise FileNotFoundError(f"{name} missing {len(absent)} months; first: {absent[:5]}")
        meteorology_files[name] = files
        counts[name] = len(files)
    for date in REAL_DATES:
        base.inspect_raster(target_files[date], reference)
        for name in meteorology_files:
            base.inspect_raster(meteorology_files[name][date], reference)

    report = {
        "target": "GPM monthly precipitation",
        "target_directory": str(GPM_DIR),
        "meteorological_features": list(base.METEOROLOGICAL_FEATURES),
        "boundary_shapefile": str(BOUNDARY_SHP),
        "mask_method": (
            "Rasterized yangtze.shp on the GPM grid using pixel-center inclusion "
            "(all_touched=False); intersected with valid target, predictor, and history data."
        ),
        "train_label_months": "2000-01 to 2009-12",
        "epoch_selection_fit_months": "2000-01 to 2007-12",
        "epoch_selection_validation_months": "2008-01 to 2009-12",
        "test_months": "2010-01 to 2019-12",
        "train_years": "2000-2009",
        "test_years": "2010-2019",
        "lookback_months": LOOKBACK,
        "history_policy": (
            "Before 2000-01, no input data exist. The 2000 training samples use "
            "zero-valued normalized padding with a history-availability flag of 0 "
            "for missing months. All validation and test samples use full real history."
        ),
        "current_month_target_precipitation_as_input": False,
        "same_grid_as_original_full_basin_run": True,
        "grid_shape": list(reference["shape"]),
        "crs": str(reference["crs"]),
        "transform": list(reference["transform"]),
        "mask_pixels": mask_pixels,
        "available_months": counts,
        "target_band_units": reference["target_band_units"],
        "unit_note": "GeoTIFF unit metadata is absent; mm assumes the existing monthly GPM processing convention.",
    }
    return reference, target_files, meteorology_files, report, domain.reshape(-1)


def load_arrays(reference, target_files, meteorology_files, domain):
    n_pixels = reference["shape"][0] * reference["shape"][1]
    real_target = np.stack([
        base.read_month(target_files[date]).reshape(-1) for date in REAL_DATES
    ])
    domain = np.asarray(domain, dtype=bool).reshape(-1)
    if domain.size != n_pixels:
        raise ValueError("Rasterized Yangtze boundary mask does not match the GPM grid")
    negative = np.isfinite(real_target) & (real_target < -1e-5) & domain[None, :]
    if negative.any():
        raise ValueError("Negative GPM precipitation found inside study mask")
    real_target[(real_target < 0) & (real_target >= -1e-5)] = 0

    real_features = np.full((len(REAL_DATES), n_pixels, len(FEATURE_NAMES)), np.nan, dtype=np.float32)
    for feature_index, name in enumerate(base.METEOROLOGICAL_FEATURES):
        files = meteorology_files[name]
        for month_index, date in enumerate(REAL_DATES):
            real_features[month_index, :, feature_index] = base.read_month(files[date]).reshape(-1)
    with np.errstate(invalid="ignore"):
        real_features[:, :, base.PRECIP_CHANNEL] = np.log1p(np.maximum(real_target, 0))
    months = REAL_DATES.month.to_numpy(dtype=np.float32)
    real_features[:, :, base.PRECIP_CHANNEL + 1] = np.sin(2 * np.pi * months / 12)[:, None]
    real_features[:, :, base.PRECIP_CHANNEL + 2] = np.cos(2 * np.pi * months / 12)[:, None]

    target = np.full((len(ALL_DATES), n_pixels), np.nan, dtype=np.float32)
    features = np.full((len(ALL_DATES), n_pixels, len(FEATURE_NAMES)), np.nan, dtype=np.float32)
    target[FIRST_REAL_INDEX:] = real_target
    features[FIRST_REAL_INDEX:] = real_features
    del real_target, real_features

    finite_history = np.all(np.isfinite(features[:, :, :base.PRECIP_CHANNEL + 1]), axis=2)
    valid = np.zeros(target.shape, dtype=bool)
    for time_index in range(FIRST_REAL_INDEX, len(ALL_DATES)):
        history_start = max(FIRST_REAL_INDEX, time_index - LOOKBACK)
        history_ok = np.all(finite_history[history_start:time_index], axis=0)
        current_met_ok = np.all(
            np.isfinite(features[time_index, :, :base.PRECIP_CHANNEL]), axis=1
        )
        valid[time_index] = (
            domain & history_ok & current_met_ok & np.isfinite(target[time_index])
        )
    return target, features, valid, domain


def fit_scaler(features, domain, end_year):
    selected = features[
        (ALL_DATES >= pd.Timestamp("2000-01-01"))
        & (ALL_DATES <= pd.Timestamp(end_year, 12, 1))
    ][:, domain, :]
    means = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    scales = np.ones(len(FEATURE_NAMES), dtype=np.float32)
    for column, name in enumerate(FEATURE_NAMES):
        vals = selected[:, :, column]
        finite = vals[np.isfinite(vals)]
        if not finite.size:
            raise ValueError(f"No finite training values for {name}")
        means[column] = float(np.mean(finite, dtype=np.float64))
        std = float(np.std(finite, dtype=np.float64))
        scales[column] = std if std > 1e-8 else 1.0
    return means, scales


def make_sequence_class(tf):
    class PaddedRasterSequence(tf.keras.utils.Sequence):
        def __init__(self, features, target, valid, target_times, means, scales,
                     batch_size, shuffle, seed, **kwargs):
            super().__init__(**kwargs)
            self.features = features
            self.target = target
            self.target_times = np.asarray(target_times, dtype=np.int32)
            self.means = means
            self.scales = scales
            self.batch_size = batch_size
            self.shuffle = shuffle
            self.rng = np.random.default_rng(seed)
            self.n_pixels = target.shape[1]
            self.samples = np.flatnonzero(valid[self.target_times].reshape(-1)).astype(np.int64)
            if not self.samples.size:
                raise ValueError("No valid training or validation samples")
            self.on_epoch_end()

        def __len__(self):
            return int(np.ceil(len(self.samples) / self.batch_size))

        def __getitem__(self, batch_index):
            flat = self.samples[
                batch_index * self.batch_size:(batch_index + 1) * self.batch_size
            ]
            times = self.target_times[flat // self.n_pixels]
            pixels = (flat % self.n_pixels).astype(np.int32)
            history_times = times[:, None] + np.arange(-LOOKBACK, 0, dtype=np.int32)[None, :]
            history_pixels = np.broadcast_to(pixels[:, None], history_times.shape)
            history = self.features[history_times, history_pixels].copy()
            current = self.features[times, pixels].copy()
            history = (history - self.means) / self.scales
            current = (current - self.means) / self.scales
            missing = history_times < FIRST_REAL_INDEX
            history[missing] = 0.0
            history_available = (~missing).astype(np.float32)[..., None]
            current[:, base.PRECIP_CHANNEL] = 0.0
            current_available = np.zeros((len(current), 1), dtype=np.float32)
            x = np.concatenate((
                np.concatenate((history, history_available), axis=2),
                np.concatenate((current[:, None, :], current_available[:, None, :]), axis=2),
            ), axis=1).astype(np.float32, copy=False)
            y = np.log1p(np.maximum(self.target[times, pixels], 0)).astype(np.float32)
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("Nonfinite model batch after history padding")
            return x, y

        def on_epoch_end(self):
            if self.shuffle:
                self.rng.shuffle(self.samples)

    return PaddedRasterSequence


def validate_history_and_target_mask(Sequence, features, target, valid, means, scales):
    expected_history = {
        pd.Timestamp("2000-01-01"): 0,
        pd.Timestamp("2000-12-01"): 11,
        pd.Timestamp("2001-01-01"): 12,
        pd.Timestamp("2010-01-01"): 12,
    }
    for date, expected_available in expected_history.items():
        index = int(np.flatnonzero(ALL_DATES == date)[0])
        sequence = Sequence(
            features, target, valid, [index], means, scales,
            batch_size=32, shuffle=False, seed=0,
        )
        x, y = sequence[0]
        actual = x[:, :LOOKBACK, -1].sum(axis=1)
        if x.shape[1:] != (LOOKBACK + 1, len(FEATURE_NAMES) + 1):
            raise AssertionError(f"Unexpected input shape for {date:%Y-%m}: {x.shape}")
        if not np.all(actual == expected_available):
            raise AssertionError(f"Incorrect history availability for {date:%Y-%m}")
        if not np.all(x[:, -1, base.PRECIP_CHANNEL] == 0):
            raise AssertionError(f"Current target precipitation leaked for {date:%Y-%m}")
        if not np.all(x[:, -1, -1] == 0):
            raise AssertionError(f"Current target availability is nonzero for {date:%Y-%m}")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise AssertionError(f"Nonfinite input for {date:%Y-%m}")
        print(f"Sequence check {date:%Y-%m}: {expected_available}/12 history months available; target masked")


def train_and_test(args, reference, target_files, meteorology_files, report, domain, out_dir):
    import tensorflow as tf

    target, features, valid, domain = load_arrays(
        reference, target_files, meteorology_files, domain
    )
    train_mask = (ALL_DATES.year >= 2000) & (ALL_DATES.year <= 2009)
    selection_mask = (ALL_DATES.year >= 2000) & (ALL_DATES.year <= 2007)
    validation_mask = (ALL_DATES.year >= 2008) & (ALL_DATES.year <= 2009)
    test_mask = (ALL_DATES.year >= 2010) & (ALL_DATES.year <= 2019)
    train_times = np.flatnonzero(train_mask)
    selection_times = np.flatnonzero(selection_mask)
    validation_times = np.flatnonzero(validation_mask)
    test_times = np.flatnonzero(test_mask)
    sample_counts = {
        "selection": int(valid[selection_times].sum()),
        "validation": int(valid[validation_times].sum()),
        "full_train": int(valid[train_times].sum()),
        "test": int(valid[test_times].sum()),
        "training_year_2000": int(valid[(ALL_DATES.year == 2000)].sum()),
    }
    report["valid_sample_counts"] = sample_counts
    json_write(out_dir / "preflight_report.json", report)
    print(f"Loaded {len(REAL_DATES)} real months, grid={reference['shape']}, "
          f"study pixels={int(domain.sum()):,}")
    print("Valid pixel-month samples:", sample_counts)

    tf.keras.utils.set_random_seed(42)
    Sequence = make_sequence_class(tf)
    selection_means, selection_scales = fit_scaler(features, domain, 2007)
    validate_history_and_target_mask(
        Sequence, features, target, valid, selection_means, selection_scales
    )
    if args.reuse_selection_history is None:
        fit_seq = Sequence(features, target, valid, selection_times, selection_means,
                           selection_scales, args.batch_size, True, 42)
        val_seq = Sequence(features, target, valid, validation_times, selection_means,
                           selection_scales, args.batch_size, False, 43)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        selection_model = base.build_compact_cnn_lstm(
            tf, LOOKBACK + 1, len(FEATURE_NAMES) + 1
        )
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=args.patience,
                restore_best_weights=True, verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5,
                patience=max(3, args.patience // 2), min_lr=1e-6, verbose=1,
            ),
            tf.keras.callbacks.CSVLogger(str(out_dir / "epoch_selection_history.csv")),
        ]
        print("Selecting epoch count with 2000-2007 training and 2008-2009 validation.")
        selection_history = selection_model.fit(
            fit_seq, validation_data=val_seq, epochs=args.epochs,
            verbose=2, callbacks=callbacks,
        )
        val_losses = np.asarray(selection_history.history.get("val_loss", []), dtype=np.float64)
        del selection_model, fit_seq, val_seq, selection_history
    else:
        history_path = args.reuse_selection_history.resolve()
        history = pd.read_csv(history_path)
        if "val_loss" not in history or history.empty:
            raise ValueError(f"Invalid epoch-selection history: {history_path}")
        val_losses = history["val_loss"].to_numpy(dtype=np.float64)
        history.to_csv(out_dir / "epoch_selection_history.csv", index=False)
        report["reused_epoch_selection_history"] = str(history_path)
        print(f"Reusing completed epoch selection: {history_path}")
    if not val_losses.size or not np.isfinite(val_losses).any():
        raise RuntimeError("Epoch selection produced no finite validation loss")
    best_epoch = int(np.nanargmin(val_losses)) + 1
    epoch_selection_summary = {
        "SelectionEpochsRun": int(len(val_losses)),
        "SelectedEpoch": best_epoch,
        "BestValidationLoss": float(np.nanmin(val_losses)),
    }
    print("Epoch selection:", epoch_selection_summary)
    tf.keras.backend.clear_session()
    gc.collect()

    final_means, final_scales = fit_scaler(features, domain, 2009)
    final_seq = Sequence(features, target, valid, train_times, final_means,
                         final_scales, args.batch_size, True, 44)
    tf.keras.utils.set_random_seed(43)
    model = base.build_compact_cnn_lstm(tf, LOOKBACK + 1, len(FEATURE_NAMES) + 1)
    print(f"Final fit on 2000-2009: {best_epoch} epoch(s).")
    final_history = model.fit(
        final_seq, epochs=best_epoch, verbose=2,
        callbacks=[tf.keras.callbacks.CSVLogger(str(out_dir / "final_training_history.csv"))],
    )
    final_epochs = len(final_history.history.get("loss", []))
    model.save_weights(out_dir / "cnn_lstm_gpm.weights.h5")
    (out_dir / "model_architecture.json").write_text(model.to_json(), encoding="utf-8")
    pd.DataFrame({"Feature": [*FEATURE_NAMES, "gpm_precipitation_available"]}).to_csv(
        out_dir / "feature_columns.csv", index=False
    )
    json_write(out_dir / "feature_scaler.json", {
        "features": list(FEATURE_NAMES),
        "mean": final_means.tolist(),
        "scale": final_scales.tolist(),
        "fit_input_period": "2000-01 to 2009-12",
        "pre_2000_history": "normalized zero padding, availability=0",
    })
    pd.DataFrame([{
        **epoch_selection_summary,
        "FinalRefitEpochs": final_epochs,
        "TotalOptimizationEpochs": len(val_losses) + final_epochs,
    }]).to_csv(out_dir / "training_epoch_summary.csv", index=False)
    report.update({
        "model_architecture": "Conv1D(32)-Conv1D(32)-BiLSTM(32)-BiLSTM(16)-Dense(32)",
        "model_artifacts": ["cnn_lstm_gpm.weights.h5", "model_architecture.json"],
        "model_reload": "Rebuild with build_compact_cnn_lstm and load_weights; no whole-model .keras archive",
        "loss": "Huber(delta=0.75) on log1p target",
        "target_transform": "log1p; inverse transformed for evaluation",
        "input_features": [*FEATURE_NAMES, "gpm_precipitation_available"],
        "batch_size": args.batch_size,
        "selected_epoch_count": best_epoch,
        "final_refit_epochs_run": final_epochs,
        "seed": 42,
        "climate_group_training": False,
        "study_area_mask": str(BOUNDARY_SHP),
        "study_area_mask_rule": "Pixel center inside dissolved Yangtze polygon; dynamic valid-data intersection.",
        "test_data_used_for_fit_or_epoch_selection": False,
    })
    json_write(out_dir / "run_config.json", report)
    del final_seq, final_history

    test_dates = ALL_DATES[test_times]
    observed_stack = target[test_times].copy()
    prediction_stack = np.full(observed_stack.shape, np.nan, dtype=np.float32)
    per_year = {year: ([], []) for year in range(2010, 2020)}
    per_season = {season: ([], []) for season in SEASONS}
    print("Beginning held-out test inference for 2010-2019.")
    for output_index, time_index in enumerate(test_times):
        pixels = np.flatnonzero(valid[time_index])
        predicted = np.empty(len(pixels), dtype=np.float32)
        for start in range(0, len(pixels), args.batch_size):
            batch_pixels = pixels[start:start + args.batch_size]
            x = base.build_batch_x(
                features, int(time_index), batch_pixels, LOOKBACK,
                final_means, final_scales,
            )
            pred_log = model(x, training=False).numpy().reshape(-1)
            stop = min(start + args.batch_size, len(pixels))
            predicted[start:stop] = np.expm1(np.clip(pred_log, 0.0, 20.0))
        observed = target[time_index, pixels]
        prediction_stack[output_index, pixels] = predicted
        base.write_float_tif(
            out_dir / "test_predictions" / f"predicted_{test_dates[output_index]:%Y%m}.tif",
            prediction_stack[output_index].reshape(reference["shape"]),
            reference["profile"],
        )
        year = int(test_dates[output_index].year)
        per_year[year][0].append(observed)
        per_year[year][1].append(predicted)
        for season, months in SEASONS.items():
            if test_dates[output_index].month in months:
                per_season[season][0].append(observed)
                per_season[season][1].append(predicted)

    overall = base.metrics_row(
        np.concatenate([np.concatenate(pair[0]) for pair in per_year.values()]),
        np.concatenate([np.concatenate(pair[1]) for pair in per_year.values()]),
        "Test_2010_2019",
    )
    pd.DataFrame([overall]).to_csv(out_dir / "overall_test_metrics.csv", index=False)
    pd.DataFrame([
        base.metrics_row(np.concatenate(pair[0]), np.concatenate(pair[1]), year)
        for year, pair in per_year.items()
    ]).to_csv(out_dir / "annual_test_metrics.csv", index=False)
    seasons = pd.DataFrame([
        base.metrics_row(np.concatenate(pair[0]), np.concatenate(pair[1]), season)
        for season, pair in per_season.items()
    ])
    seasons.to_csv(out_dir / "seasonal_test_metrics.csv", index=False)
    pd.DataFrame([
        base.metrics_row(observed_stack[index], prediction_stack[index], date.strftime("%Y-%m"))
        for index, date in enumerate(test_dates)
    ]).to_csv(out_dir / "monthly_test_metrics.csv", index=False)
    base.spatial_seasonal_metrics(
        observed_stack, prediction_stack, test_dates, reference["profile"], out_dir
    )
    print("Overall held-out GPM metrics:\n", pd.DataFrame([overall]).to_string(index=False))
    print("Seasonal held-out GPM metrics:\n", seasons.to_string(index=False))
    print(f"Output directory: {out_dir}")


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise ValueError("epochs, batch size, and patience must be positive")
    reference, target_files, met_files, report, domain = preflight()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.check_only:
        print("Preflight passed; no output directory created.")
        return
    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output directory: {out_dir}")
    out_dir.mkdir(parents=True)
    (out_dir / "test_predictions").mkdir()
    (out_dir / "spatial_evaluation").mkdir()
    with (out_dir / "training.log").open("w", encoding="utf-8", buffering=1) as log:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout = Tee(old_stdout, log)
        sys.stderr = Tee(old_stderr, log)
        try:
            train_and_test(args, reference, target_files, met_files, report, domain, out_dir)
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr


if __name__ == "__main__":
    main()
