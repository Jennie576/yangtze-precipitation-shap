"""Train a leakage-safe CNN-LSTM to estimate monthly ERA5 precipitation."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "1")

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import array_bounds
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(r"C:\Users\23688\Desktop\data_train")
DEFAULT_TARGET_DIR = DATA_ROOT / "precip_ERA5"
DEFAULT_MASK = DATA_ROOT / "climate_region_to_GPM.tif"
DEFAULT_OUTPUT = PROJECT_DIR / "cnn_lstm_era5_target_2001_2020_20261008_compact"
DATE_PATTERN = re.compile(r"(19\d{2}|20\d{2})_?(\d{2})")

INPUT_DIRS = {
    "omega500": DATA_ROOT / "omega500",
    "tcwv": DATA_ROOT / "tcwv",
    "t2m": DATA_ROOT / "DATA_resampled_GPM" / "t2m",
    "sh850": DATA_ROOT / "Specific humidity-850 daily",
    "rh850": DATA_ROOT / "relative_humidity_850 daily",
    "u850": DATA_ROOT / "u850",
    "d2m": DATA_ROOT / "DATA_resampled_GPM" / "d2m",
    "msl": DATA_ROOT / "DATA_resampled_GPM" / "msl",
}
METEOROLOGICAL_FEATURES = tuple(INPUT_DIRS)
HISTORY_FEATURE_NAMES = METEOROLOGICAL_FEATURES + (
    "era5_precipitation_history_log1p",
    "month_sin",
    "month_cos",
)
PRECIP_CHANNEL = len(METEOROLOGICAL_FEATURES)
AVAILABILITY_CHANNEL = len(HISTORY_FEATURE_NAMES)
SEASONS = {
    "Spring": (3, 4, 5),
    "Summer": (6, 7, 8),
    "Autumn": (9, 10, 11),
    "Winter": (12, 1, 2),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--mask-tif", type=Path, default=DEFAULT_MASK)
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
    for name, folder in INPUT_DIRS.items():
        parser.add_argument(f"--{name}-dir", type=Path, default=folder)
    return parser.parse_args()


def month_range(start, end):
    return list(pd.date_range(start=start, end=end, freq="MS"))


def index_monthly_files(folder: Path, label: str):
    if not folder.is_dir():
        raise FileNotFoundError(f"{label} directory not found: {folder}")
    files = {}
    for path in folder.iterdir():
        if path.suffix.lower() not in (".tif", ".tiff"):
            continue
        match = DATE_PATTERN.search(path.name)
        if match is None:
            continue
        year, month = int(match.group(1)), int(match.group(2))
        if not 1 <= month <= 12:
            continue
        date = pd.Timestamp(year=year, month=month, day=1)
        if date in files:
            raise ValueError(f"Duplicate {label} raster for {date:%Y-%m}: {files[date]} and {path}")
        files[date] = path
    if not files:
        raise ValueError(f"No dated GeoTIFFs found for {label}: {folder}")
    return files


def inspect_raster(path: Path, reference):
    with rasterio.open(path) as src:
        if (src.height, src.width) != reference["shape"]:
            raise ValueError(f"Raster shape differs from ERA5 target grid: {path}")
        if src.crs != reference["crs"]:
            raise ValueError(f"Raster CRS differs from ERA5 target grid: {path}")
        if not np.allclose(tuple(src.transform), reference["transform"], rtol=0, atol=1e-6):
            raise ValueError(f"Raster transform differs from ERA5 target grid: {path}")


def preflight(args):
    if args.lookback_months < 1:
        raise ValueError("lookback-months must be at least 1")
    if not (args.train_start_year <= args.validation_start_year <= args.validation_end_year <= args.train_end_year):
        raise ValueError("Validation years must be contained in the training period")
    if args.test_start_year <= args.train_end_year:
        raise ValueError("Test period must begin after the training period")
    if args.test_end_year < args.test_start_year:
        raise ValueError("test-end-year must not precede test-start-year")

    target_files = index_monthly_files(args.target_dir, "ERA5 target")
    required_start = pd.Timestamp(args.train_start_year, 1, 1) - pd.DateOffset(months=args.lookback_months)
    required_end = pd.Timestamp(args.test_end_year, 12, 1)
    required_dates = month_range(required_start, required_end)
    missing_target = [date.strftime("%Y-%m") for date in required_dates if date not in target_files]
    if missing_target:
        raise ValueError(f"ERA5 target/history series is missing months: {missing_target[:12]}")

    with rasterio.open(target_files[required_dates[0]]) as src:
        reference = {
            "shape": (src.height, src.width),
            "crs": src.crs,
            "transform": tuple(src.transform),
            "profile": src.profile.copy(),
            "nodata": src.nodata,
            "units": src.units,
        }
    if reference["crs"] is None:
        raise ValueError("ERA5 target rasters have no CRS")

    if not args.mask_tif.is_file():
        raise FileNotFoundError(f"Study-area mask not found: {args.mask_tif}")
    inspect_raster(args.mask_tif, reference)
    with rasterio.open(args.mask_tif) as src:
        mask = src.read(1, masked=True).filled(0)
    valid_pixels = int(np.count_nonzero(np.isfinite(mask) & (mask > 0)))
    if valid_pixels == 0:
        raise ValueError("Study-area mask has no positive pixels")
    declared_units = [str(unit) for unit in (reference["units"] or ()) if unit]
    if not declared_units:
        unit_note = (
            "The target GeoTIFF has no unit metadata. No conversion is applied; verify that the "
            "monthly raster values are in mm before interpreting metrics labeled *_mm."
        )
    elif all(unit.strip().lower() in {"mm", "millimeter", "millimeters", "millimetre", "millimetres"}
             for unit in declared_units):
        unit_note = "GeoTIFF declares millimeters; no unit conversion is applied."
    else:
        unit_note = (
            f"GeoTIFF unit metadata is {declared_units}; no unit conversion is applied. "
            "Metrics labeled *_mm are valid only if the raster values have already been converted to mm."
        )

    counts = {"ERA5_target_and_lagged_history": len(target_files)}
    for name in METEOROLOGICAL_FEATURES:
        folder = getattr(args, f"{name}_dir")
        files = index_monthly_files(folder, name)
        missing = [date.strftime("%Y-%m") for date in required_dates if date not in files]
        if missing:
            raise ValueError(f"{name} is missing required months: {missing[:12]}")
        for date in required_dates:
            inspect_raster(files[date], reference)
        counts[name] = len(files)
    for date in required_dates:
        inspect_raster(target_files[date], reference)

    return {
        "target": "ERA5 monthly precipitation",
        "target_dir": str(args.target_dir.resolve()),
        "input_features": list(METEOROLOGICAL_FEATURES),
        "precipitation_input": "ERA5 precipitation from the previous 12 months only",
        "same_month_target_precipitation_used_as_input": False,
        "train_years": f"{args.train_start_year}-{args.train_end_year}",
        "internal_validation_years": f"{args.validation_start_year}-{args.validation_end_year}",
        "test_years": f"{args.test_start_year}-{args.test_end_year}",
        "lookback_months": args.lookback_months,
        "required_input_period": f"{required_start:%Y-%m} to {required_end:%Y-%m}",
        "available_months": counts,
        "grid_shape": list(reference["shape"]),
        "crs": str(reference["crs"]),
        "geotransform": list(reference["transform"]),
        "target_band_units": reference["units"],
        "target_units_note": unit_note,
        "valid_mask_pixels": valid_pixels,
        "mask_tif": str(args.mask_tif.resolve()),
        "raster_paths": {name: str(getattr(args, f"{name}_dir").resolve()) for name in METEOROLOGICAL_FEATURES},
    }, target_files, reference


def read_month(path: Path):
    with rasterio.open(path) as src:
        return src.read(1, masked=True).astype(np.float32).filled(np.nan)


def load_arrays(args, target_files, reference, dates):
    height, width = reference["shape"]
    n_pixels = height * width
    target = np.stack([read_month(target_files[date]).reshape(-1) for date in dates])
    mask_data = read_month(args.mask_tif)
    domain_mask = np.isfinite(mask_data.reshape(-1)) & (mask_data.reshape(-1) > 0)

    negative = np.isfinite(target) & (target < -1e-5) & domain_mask[None, :]
    if np.any(negative):
        raise ValueError("ERA5 target contains negative precipitation in the study mask")
    target[(target < 0) & (target >= -1e-5)] = 0.0

    features = np.full((len(dates), n_pixels, len(HISTORY_FEATURE_NAMES)), np.nan, dtype=np.float32)
    for column, name in enumerate(METEOROLOGICAL_FEATURES):
        files = index_monthly_files(getattr(args, f"{name}_dir"), name)
        for time_idx, date in enumerate(dates):
            features[time_idx, :, column] = read_month(files[date]).reshape(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        features[:, :, PRECIP_CHANNEL] = np.log1p(np.maximum(target, 0.0))
    months = np.asarray([date.month for date in dates], dtype=np.float32)
    features[:, :, len(METEOROLOGICAL_FEATURES) + 1] = np.sin(2 * np.pi * months / 12.0)[:, None]
    features[:, :, len(METEOROLOGICAL_FEATURES) + 2] = np.cos(2 * np.pi * months / 12.0)[:, None]

    finite_base = np.all(np.isfinite(features[:, :, :PRECIP_CHANNEL + 1]), axis=2)
    valid = np.zeros((len(dates), n_pixels), dtype=bool)
    lookback = args.lookback_months
    for time_idx in range(lookback, len(dates)):
        history_ok = np.all(finite_base[time_idx - lookback:time_idx], axis=0)
        current_met_ok = np.all(np.isfinite(features[time_idx, :, :len(METEOROLOGICAL_FEATURES)]), axis=1)
        valid[time_idx] = domain_mask & history_ok & current_met_ok & np.isfinite(target[time_idx])

    return target, features, valid, domain_mask


def fit_feature_scaler(features, domain_mask, dates, args, target_end_year):
    first_input_month = pd.Timestamp(args.train_start_year, 1, 1) - pd.DateOffset(months=args.lookback_months)
    last_input_month = pd.Timestamp(target_end_year, 12, 1)
    time_mask = np.asarray((dates >= first_input_month) & (dates <= last_input_month))
    selected = features[time_mask][:, domain_mask, :]
    means = np.zeros(features.shape[2], dtype=np.float32)
    scales = np.ones(features.shape[2], dtype=np.float32)
    for column in range(features.shape[2]):
        values = selected[:, :, column]
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            raise ValueError(f"No finite training values for input feature {HISTORY_FEATURE_NAMES[column]}")
        means[column] = float(np.mean(finite, dtype=np.float64))
        scale = float(np.std(finite, dtype=np.float64))
        scales[column] = scale if scale > 1e-8 else 1.0
    return means, scales


def make_raster_sequence_class(tf):
    class RasterSequence(tf.keras.utils.Sequence):
        def __init__(self, features, target, valid, target_times, lookback, means, scales,
                     batch_size, shuffle, seed, **kwargs):
            super().__init__(**kwargs)
            self.features = features
            self.target = target
            self.lookback = lookback
            self.means = means
            self.scales = scales
            self.batch_size = batch_size
            self.shuffle = shuffle
            self.rng = np.random.default_rng(seed)
            self.n_pixels = target.shape[1]
            self.target_times = np.asarray(target_times, dtype=np.int32)
            subset_valid = valid[self.target_times]
            self.samples = np.flatnonzero(subset_valid.reshape(-1)).astype(np.int64)
            if self.samples.size == 0:
                raise ValueError("No valid samples in a requested date split")
            self.on_epoch_end()

        def __len__(self):
            return int(np.ceil(self.samples.size / self.batch_size))

        def __getitem__(self, batch_idx):
            flat = self.samples[batch_idx * self.batch_size:(batch_idx + 1) * self.batch_size]
            target_times = self.target_times[flat // self.n_pixels]
            pixels = (flat % self.n_pixels).astype(np.int32)
            offsets = np.arange(-self.lookback, 0, dtype=np.int32)
            history_times = target_times[:, None] + offsets[None, :]
            history_pixels = np.broadcast_to(pixels[:, None], history_times.shape)
            history = self.features[history_times, history_pixels].copy()
            current = self.features[target_times, pixels].copy()

            history = (history - self.means) / self.scales
            current = (current - self.means) / self.scales
            history_available = np.ones((*history.shape[:2], 1), dtype=np.float32)
            current[:, PRECIP_CHANNEL] = 0.0
            current_available = np.zeros((len(current), 1), dtype=np.float32)
            x = np.concatenate((
                np.concatenate((history, history_available), axis=2),
                np.concatenate((current[:, None, :], current_available[:, None, :]), axis=2),
            ), axis=1).astype(np.float32, copy=False)
            y = np.log1p(np.maximum(self.target[target_times, pixels], 0.0)).astype(np.float32)
            return x, y

        def on_epoch_end(self):
            if self.shuffle:
                self.rng.shuffle(self.samples)

    return RasterSequence


def build_batch_x(features, target_time, pixels, lookback, means, scales):
    offsets = np.arange(-lookback, 0, dtype=np.int32)
    history_times = target_time + offsets
    history = features[history_times[:, None], pixels[None, :], :].transpose(1, 0, 2).copy()
    current = features[target_time, pixels, :].copy()
    history = (history - means) / scales
    current = (current - means) / scales
    current[:, PRECIP_CHANNEL] = 0.0
    history_available = np.ones((*history.shape[:2], 1), dtype=np.float32)
    current_available = np.zeros((len(current), 1), dtype=np.float32)
    return np.concatenate((
        np.concatenate((history, history_available), axis=2),
        np.concatenate((current[:, None, :], current_available[:, None, :]), axis=2),
    ), axis=1).astype(np.float32, copy=False)


def metrics_row(observed, predicted, group, sample_count=None):
    observed = np.asarray(observed, dtype=np.float64).reshape(-1)
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    finite = np.isfinite(observed) & np.isfinite(predicted)
    observed, predicted = observed[finite], predicted[finite]
    if observed.size == 0:
        return {"Group": group, "N": 0, "MAE_mm": np.nan, "RMSE_mm": np.nan,
                "R2": np.nan, "Pearson_r": np.nan, "Bias_mm": np.nan}
    r2 = float(r2_score(observed, predicted)) if observed.size > 1 and np.var(observed) > 0 else np.nan
    pearson = float(np.corrcoef(observed, predicted)[0, 1]) if (
        observed.size > 1 and np.std(observed) > 0 and np.std(predicted) > 0
    ) else np.nan
    return {
        "Group": group,
        "N": int(observed.size if sample_count is None else sample_count),
        "MAE_mm": float(mean_absolute_error(observed, predicted)),
        "RMSE_mm": float(np.sqrt(mean_squared_error(observed, predicted))),
        "R2": r2,
        "Pearson_r": pearson,
        "Bias_mm": float(np.mean(predicted - observed)),
    }


def write_float_tif(path, values, profile):
    profile = profile.copy()
    profile.update(count=1, dtype="float32", nodata=-9999.0, compress="lzw")
    arr = np.asarray(values, dtype=np.float32)
    arr = np.where(np.isfinite(arr), arr, -9999.0)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.reshape(profile["height"], profile["width"]), 1)


def spatial_seasonal_metrics(target_stack, prediction_stack, dates, profile, out_dir):
    rows = []
    arrays_by_season = {}
    n_months = len(dates)
    for season, months in SEASONS.items():
        select = np.asarray([date.month in months for date in dates])
        observed = target_stack[select]
        predicted = prediction_stack[select]
        valid = np.isfinite(observed) & np.isfinite(predicted)
        count = valid.sum(axis=0)
        obs_sum = np.where(valid, observed, 0.0).sum(axis=0)
        pred_sum = np.where(valid, predicted, 0.0).sum(axis=0)
        obs_mean = np.divide(obs_sum, count, out=np.full_like(obs_sum, np.nan, dtype=np.float64), where=count > 0)
        residual = np.where(valid, predicted - observed, 0.0)
        sse = np.square(residual).sum(axis=0)
        centered = np.where(valid, observed - obs_mean[None, :], 0.0)
        sst = np.square(centered).sum(axis=0)
        minimum_count = int(np.ceil(0.8 * int(select.sum())))
        sufficient = (count >= minimum_count) & (sst > 1e-10)
        r2 = np.full(count.shape, np.nan, dtype=np.float32)
        r2[sufficient] = (1.0 - sse[sufficient] / sst[sufficient]).astype(np.float32)
        rmse = np.full(count.shape, np.nan, dtype=np.float32)
        bias = np.full(count.shape, np.nan, dtype=np.float32)
        enough = count >= minimum_count
        rmse[enough] = np.sqrt(sse[enough] / count[enough]).astype(np.float32)
        bias[enough] = ((pred_sum[enough] - obs_sum[enough]) / count[enough]).astype(np.float32)
        arrays_by_season[season] = {"R2": r2, "RMSE": rmse, "Bias": bias, "Valid_Count": count.astype(np.float32)}
        rows.append({
            "Season": season,
            "MonthsPerPixelExpected": int(select.sum()),
            "MinimumValidMonths": minimum_count,
            "PixelsWithR2": int(np.isfinite(r2).sum()),
            "MeanPixelR2": float(np.nanmean(r2)) if np.any(np.isfinite(r2)) else np.nan,
            "MedianPixelR2": float(np.nanmedian(r2)) if np.any(np.isfinite(r2)) else np.nan,
            "MeanPixelRMSE_mm": float(np.nanmean(rmse)) if np.any(np.isfinite(rmse)) else np.nan,
            "MeanPixelBias_mm": float(np.nanmean(bias)) if np.any(np.isfinite(bias)) else np.nan,
        })

    spatial_dir = out_dir / "spatial_evaluation" / "seasonal"
    for season, arrays in arrays_by_season.items():
        season_dir = spatial_dir / season.lower()
        season_dir.mkdir(parents=True, exist_ok=True)
        for metric, values in arrays.items():
            write_float_tif(season_dir / f"{metric}.tif", values, profile)
    pd.DataFrame(rows).to_csv(out_dir / "seasonal_spatial_metrics.csv", index=False)
    return arrays_by_season


def save_spatial_pngs(arrays_by_season, profile, out_dir):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    height, width = profile["height"], profile["width"]
    left, bottom, right, top = array_bounds(height, width, profile["transform"])
    for metric in ("R2", "RMSE", "Bias"):
        finite_parts = [a[metric][np.isfinite(a[metric])] for a in arrays_by_season.values()]
        finite_parts = [a for a in finite_parts if a.size]
        if not finite_parts:
            continue
        all_values = np.concatenate(finite_parts)
        if metric == "R2":
            vmin, vmax = -1.0, 1.0
            cmap = "RdBu_r"
            norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
            extend = "min"
        elif metric == "Bias":
            limit = max(float(np.nanpercentile(np.abs(all_values), 99)), 1e-6)
            vmin, vmax = -limit, limit
            cmap = "RdBu_r"
            norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
            extend = "both"
        else:
            vmin, vmax = 0.0, max(float(np.nanpercentile(all_values, 99)), 1e-6)
            cmap = "viridis"
            norm = None
            extend = "max"
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        image = None
        for ax, (season, arrays) in zip(axes.flat, arrays_by_season.items()):
            arr = arrays[metric].reshape(height, width)
            image = ax.imshow(arr, extent=(left, right, bottom, top), origin="upper",
                              cmap=cmap, vmin=None if norm else vmin,
                              vmax=None if norm else vmax, norm=norm,
                              interpolation="nearest", aspect="auto")
            ax.set_title(season)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
        fig.colorbar(image, ax=axes.ravel().tolist(), label=metric, extend=extend, shrink=0.86)
        fig.suptitle(f"CNN-LSTM seasonal spatial {metric} | ERA5 target, 2011-2020")
        fig.savefig(out_dir / f"seasonal_spatial_{metric}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def build_compact_cnn_lstm(tf, seq_len, n_features):
    inputs = tf.keras.Input(shape=(seq_len, n_features), name="input_seq")
    x = tf.keras.layers.Conv1D(32, 3, padding="same", activation="swish")(inputs)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Conv1D(32, 3, padding="same", activation="swish")(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(32, return_sequences=True, dropout=0.05)
    )(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(16, return_sequences=False, dropout=0.05)
    )(x)
    x = tf.keras.layers.Dense(32, activation="swish")(x)
    outputs = tf.keras.layers.Dense(1, name="precip_output")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="compact_cnn_lstm_regressor")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4, clipnorm=1.0),
        loss=tf.keras.losses.Huber(delta=0.75),
        metrics=["mae"],
    )
    return model


def train_and_evaluate(args, report, target_files, reference):
    import tensorflow as tf

    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")
    out_dir.mkdir(parents=True)
    (out_dir / "preflight_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text(
        "# CNN-LSTM ERA5 Precipitation Estimation\n\n"
        "Target: monthly ERA5 precipitation. Predictors: the eight configured meteorological variables, "
        "the previous 12 months of ERA5 precipitation, and month-of-year sine/cosine encodings. "
        "The target-month ERA5 precipitation channel is explicitly masked and is never supplied as an input.\n\n"
        f"Training window: {args.train_start_year}-{args.train_end_year}; internal temporal validation: "
        f"{args.validation_start_year}-{args.validation_end_year}; test window: "
        f"{args.test_start_year}-{args.test_end_year}. The validation period selects the epoch count; "
        "the final model is refit on the full training window. The compact architecture is "
        "Conv1D(32)-Conv1D(32)-BiLSTM(32)-BiLSTM(16)-Dense(32), trained on all valid pixel-month "
        "samples without subsampling. Target and inputs are date/grid aligned.\n\n"
        "All test metrics use the full valid test sample. Spatial seasonal R2 is calculated per pixel "
        "over the test months in that season; the map color scale is clipped to [-1, 1] for display only.\n\n"
        f"Target raster unit metadata: {report['target_band_units']}. {report['target_units_note']}\n",
        encoding="utf-8",
    )

    dates = month_range(
        pd.Timestamp(args.train_start_year, 1, 1) - pd.DateOffset(months=args.lookback_months),
        pd.Timestamp(args.test_end_year, 12, 1),
    )
    target, features, valid, domain_mask = load_arrays(args, target_files, reference, dates)
    finite_domain = int(domain_mask.sum())
    print(f"Loaded {len(dates)} aligned months on {reference['shape']} grid; mask pixels={finite_domain:,}")
    print(f"Valid training samples: {int(valid[(pd.DatetimeIndex(dates).year >= args.train_start_year) & (pd.DatetimeIndex(dates).year <= args.train_end_year)].sum()):,}")
    print(f"Valid test samples: {int(valid[(pd.DatetimeIndex(dates).year >= args.test_start_year) & (pd.DatetimeIndex(dates).year <= args.test_end_year)].sum()):,}")

    tf.keras.utils.set_random_seed(42)
    RasterSequence = make_raster_sequence_class(tf)
    date_index = pd.DatetimeIndex(dates)
    validation_start = np.where(date_index.year == args.validation_start_year)[0][0]
    selection_end_year = args.validation_start_year - 1
    selection_start_times = np.where((date_index.year >= args.train_start_year) & (date_index.year <= selection_end_year))[0]
    validation_times = np.where((date_index.year >= args.validation_start_year) & (date_index.year <= args.validation_end_year))[0]
    if validation_start < args.lookback_months or selection_start_times.size == 0 or validation_times.size == 0:
        raise ValueError("Insufficient temporal train/validation samples for the requested split")

    select_means, select_scales = fit_feature_scaler(features, domain_mask, date_index, args, selection_end_year)
    fit_seq = RasterSequence(features, target, valid, selection_start_times, args.lookback_months,
                             select_means, select_scales, args.batch_size, True, 42)
    val_seq = RasterSequence(features, target, valid, validation_times, args.lookback_months,
                             select_means, select_scales, args.batch_size, False, 43)
    selection_model = build_compact_cnn_lstm(tf, args.lookback_months + 1, len(HISTORY_FEATURE_NAMES) + 1)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=max(3, args.patience // 2), min_lr=1e-6, verbose=1),
        tf.keras.callbacks.CSVLogger(str(out_dir / "epoch_selection_history.csv")),
    ]
    history = selection_model.fit(
        fit_seq, validation_data=val_seq, epochs=args.epochs, verbose=2, callbacks=callbacks,
    )
    val_losses = np.asarray(history.history.get("val_loss", []), dtype=np.float64)
    if val_losses.size == 0 or not np.any(np.isfinite(val_losses)):
        raise RuntimeError("Validation did not produce finite val_loss; final refit was not started")
    best_epoch = int(np.nanargmin(val_losses)) + 1
    del selection_model, fit_seq, val_seq, history
    tf.keras.backend.clear_session()

    final_means, final_scales = fit_feature_scaler(
        features, domain_mask, date_index, args, args.train_end_year
    )
    full_train_times = np.where(
        (date_index.year >= args.train_start_year) & (date_index.year <= args.train_end_year)
    )[0]
    final_train_seq = RasterSequence(features, target, valid, full_train_times, args.lookback_months,
                                    final_means, final_scales, args.batch_size, True, 44)
    tf.keras.utils.set_random_seed(43)
    model = build_compact_cnn_lstm(tf, args.lookback_months + 1, len(HISTORY_FEATURE_NAMES) + 1)
    final_history = model.fit(
        final_train_seq, epochs=best_epoch, verbose=2,
        callbacks=[tf.keras.callbacks.CSVLogger(str(out_dir / "final_training_history.csv"))],
    )
    model.save(out_dir / "cnn_lstm_era5.keras")
    del final_train_seq, final_history

    feature_columns = list(HISTORY_FEATURE_NAMES) + ["era5_precipitation_available"]
    pd.DataFrame({"Feature": feature_columns}).to_csv(out_dir / "feature_columns.csv", index=False)
    scaler_info = {
        "features": list(HISTORY_FEATURE_NAMES),
        "mean": final_means.tolist(),
        "scale": final_scales.tolist(),
        "fit_input_period": f"{args.train_start_year - 1}-{args.train_end_year}",
    }
    (out_dir / "feature_scaler.json").write_text(json.dumps(scaler_info, indent=2), encoding="utf-8")
    run_config = dict(report)
    run_config.update({
        "lookback_months": args.lookback_months,
        "model_architecture": "Conv1D(32)-Conv1D(32)-BiLSTM(32)-BiLSTM(16)-Dense(32)",
        "training_sample_strategy": "all valid training pixel-month samples; no subsampling",
        "sequence_steps": args.lookback_months + 1,
        "sequence_features": feature_columns,
        "target_transform": "log1p; inverse-transformed to mm for evaluation",
        "loss": "Huber on log1p target (model default)",
        "validation_strategy": "chronological validation within training years; epoch selected on 2009-2010",
        "final_refit": f"all {args.train_start_year}-{args.train_end_year} samples for {best_epoch} epochs",
        "selected_epoch_count": best_epoch,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "seed": 42,
        "same_month_era5_precipitation_as_feature": False,
    })
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    test_times = np.where((date_index.year >= args.test_start_year) & (date_index.year <= args.test_end_year))[0]
    predictions_dir = out_dir / "test_predictions"
    predictions_dir.mkdir()
    n_pixels = target.shape[1]
    prediction_stack = np.full((len(test_times), n_pixels), np.nan, dtype=np.float32)
    observed_stack = target[test_times].copy()
    month_rows = []
    metrics_by_year = {year: ([], []) for year in range(args.test_start_year, args.test_end_year + 1)}
    metrics_by_season = {season: ([], []) for season in SEASONS}
    batch_size = args.batch_size
    for out_idx, target_time in enumerate(test_times):
        pixels = np.flatnonzero(valid[target_time])
        pred_values = np.empty(len(pixels), dtype=np.float32)
        for start in range(0, len(pixels), batch_size):
            batch_pixels = pixels[start:start + batch_size]
            x = build_batch_x(features, int(target_time), batch_pixels, args.lookback_months,
                              final_means, final_scales)
            pred_log = model(x, training=False).numpy().reshape(-1)
            pred_values[start:start + len(batch_pixels)] = np.expm1(np.clip(pred_log, 0.0, 20.0))
        observed = target[target_time, pixels]
        month_date = date_index[target_time]
        prediction_stack[out_idx, pixels] = pred_values
        month_rows.append({"Date": month_date.strftime("%Y-%m"), **metrics_row(observed, pred_values, "Monthly")})
        metrics_by_year[int(month_date.year)][0].append(observed)
        metrics_by_year[int(month_date.year)][1].append(pred_values)
        for season, months in SEASONS.items():
            if month_date.month in months:
                metrics_by_season[season][0].append(observed)
                metrics_by_season[season][1].append(pred_values)
        pred_grid = np.full(n_pixels, np.nan, dtype=np.float32)
        pred_grid[pixels] = pred_values
        write_float_tif(predictions_dir / f"predicted_{month_date:%Y%m}.tif",
                         pred_grid.reshape(reference["shape"]), reference["profile"])

    all_observed = np.concatenate([np.concatenate(v[0]) for v in metrics_by_year.values()])
    all_predicted = np.concatenate([np.concatenate(v[1]) for v in metrics_by_year.values()])
    pd.DataFrame([metrics_row(all_observed, all_predicted, "Test_2011_2020")]).to_csv(
        out_dir / "overall_test_metrics.csv", index=False
    )
    pd.DataFrame([
        metrics_row(np.concatenate(values[0]), np.concatenate(values[1]), year)
        for year, values in metrics_by_year.items()
    ]).to_csv(out_dir / "annual_test_metrics.csv", index=False)
    pd.DataFrame([
        metrics_row(np.concatenate(values[0]), np.concatenate(values[1]), season)
        for season, values in metrics_by_season.items()
    ]).to_csv(out_dir / "seasonal_test_metrics.csv", index=False)
    pd.DataFrame(month_rows).to_csv(out_dir / "monthly_test_metrics.csv", index=False)

    arrays_by_season = spatial_seasonal_metrics(
        observed_stack, prediction_stack, date_index[test_times], reference["profile"], out_dir
    )
    save_spatial_pngs(arrays_by_season, reference["profile"], out_dir)
    print(f"Selected epoch count: {best_epoch}")
    print(f"Overall test metrics: {out_dir / 'overall_test_metrics.csv'}")
    print(f"Output directory: {out_dir}")


def main():
    args = parse_args()
    report, target_files, reference = preflight(args)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if "no unit metadata" in report["target_units_note"].lower():
        print(f"WARNING: {report['target_units_note']}")
    if args.check_only:
        print("Preflight passed. No model was trained and no output directory was created.")
        return
    train_and_evaluate(args, report, target_files, reference)


if __name__ == "__main__":
    main()
