"""Read frozen GPM models and reconstruct their exact original input sequences."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "6")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT))
import train_cnn_lstm_gpm_full_basin_2000_2019 as source
import train_cnn_lstm_gpm_full_basin_backcast_2010_2019 as reverse

MODELS = {
    "forward": PROJECT / "cnn_lstm_gpm_full_basin_yangtze_shp_mask_20261019",
    "backcast": PROJECT / "cnn_lstm_gpm_full_basin_backcast_train2010_2019_test2000_2009_yangtze_shp_20261021",
}
CORE = list(source.base.METEOROLOGICAL_FEATURES)
FEATURES = list(source.FEATURE_NAMES) + ["gpm_precipitation_available"]
DATES = source.ALL_DATES
SEASONS = source.SEASONS
CLIMATE_PATH = PROJECT / "xgboost_test" / "climate_regions.tif"
SEED = 20261026
BIN_LABELS = ["0-10", "10-50", "50-100", "100-200", ">=200"]


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def prepare_data():
    directory = ROOT / "data"
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / "gpm_inputs.npz"
    manifest = directory / "input_manifest.json"
    if cache.is_file() and manifest.is_file():
        with np.load(cache) as saved:
            arrays = {key: saved[key] for key in saved.files}
        return arrays, json.loads(manifest.read_text(encoding="utf-8"))
    reference, targets, meteorology, report, domain = source.preflight()
    target, features, valid, domain = source.load_arrays(reference, targets, meteorology, domain)
    pixels = np.flatnonzero(domain)
    with rasterio.open(CLIMATE_PATH) as src:
        assert src.shape == reference["shape"] and src.crs == reference["crs"]
        assert np.allclose(tuple(src.transform), reference["transform"], rtol=0, atol=1e-6)
        climate = src.read(1, masked=True).filled(-1).reshape(-1)[pixels].astype(np.int16)
    if not np.isin(climate, np.arange(1, 7)).all():
        raise ValueError("Some basin pixels lack a known original climate group; no groups invented")
    arrays = {"observed": target[:, pixels], "features": features[:, pixels],
              "valid": valid[:, pixels], "pixel_idx": pixels, "climate_group": climate}
    np.savez(cache, **arrays)
    manifest_data = {"dates": [str(date.date()) for date in DATES],
                     "shape": list(reference["shape"]), "transform": list(reference["transform"]),
                     "crs": str(reference["crs"]), "mask_pixels": len(pixels),
                     "weather_features": CORE, "sequence_features": FEATURES,
                     "climate_groups": {str(k): int(np.count_nonzero(climate == k)) for k in range(1, 7)},
                     "source_preflight": report, "climate_raster": str(CLIMATE_PATH),
                     "target_source": str(source.GPM_DIR),
                     "weather_sources": {name: str(path) for name, path in source.base.INPUT_DIRS.items()},
                     "raw_data_read_only": True,
                     "unit_note": "GPM GeoTIFF units are absent; mm follows the existing monthly-data convention. No unit conversion is applied."}
    write_json(manifest, manifest_data)
    definition = PROJECT / "xgboost_test" / "climate_region_summary.csv"
    if definition.is_file():
        pd.read_csv(definition).to_csv(directory / "climate_group_definition.csv", index=False)
    print(f"Loaded exact GPM inputs: {len(source.REAL_DATES)} real months, {len(pixels):,} pixels", flush=True)
    print("Climate pixels: " + json.dumps(manifest_data["climate_groups"]), flush=True)
    return arrays, manifest_data


def split(direction):
    return (2000, 2009, 2010, 2019) if direction == "forward" else (2010, 2019, 2000, 2009)


def season_id(months):
    result = np.empty(len(months), dtype=np.int8)
    for index, values in enumerate(SEASONS.values()):
        result[np.isin(months, values)] = index
    return result


def bin_id(observed):
    if np.any(~np.isfinite(observed)) or np.any(observed < 0):
        raise ValueError("Nonfinite/negative observed precipitation in a sampling population")
    return np.searchsorted([10, 50, 100, 200], observed, side="right").astype(np.int8)


def population(arrays, start, end):
    times = np.flatnonzero((DATES.year >= start) & (DATES.year <= end))
    take = np.zeros(len(DATES), dtype=bool)
    take[times] = True
    tt, ee = np.where(arrays["valid"] & take[:, None])
    if not len(tt):
        raise ValueError("Empty sampling population")
    observed = arrays["observed"][tt, ee]
    return tt.astype(np.int32), ee.astype(np.int32), observed


def manifest_rows(arrays, tt, ee, metadata):
    dates = DATES[tt]
    pixels = arrays["pixel_idx"][ee]
    width = metadata["shape"][1]
    affine = rasterio.Affine(*metadata["transform"][:6])
    rows, cols = pixels // width, pixels % width
    longitude, latitude = rasterio.transform.xy(affine, rows, cols, offset="center")
    return pd.DataFrame({"SampleID": np.arange(len(tt)), "TimeIndex": tt, "EntityIndex": ee,
                         "Date": dates, "Year": dates.year, "Month": dates.month,
                         "Season": np.asarray(list(SEASONS))[season_id(dates.month)],
                         "PixelIndex": pixels, "GridRow": rows, "GridCol": cols,
                         "Longitude": longitude, "Latitude": latitude,
                         "ClimateGroup": arrays["climate_group"][ee],
                         "Observed": arrays["observed"][tt, ee].astype(np.float64),
                         "PrecipitationBin": np.asarray(BIN_LABELS)[bin_id(arrays["observed"][tt, ee])]})


def sample_data(arrays, metadata, direction, per_stratum=24, background_size=256):
    out = ROOT / direction
    out.mkdir(parents=True, exist_ok=True)
    sample_path, background_path = out / "explain_samples.csv", out / "background_samples.csv"
    if sample_path.exists() and background_path.exists():
        return pd.read_csv(sample_path, parse_dates=["Date"]), pd.read_csv(background_path, parse_dates=["Date"])
    train_start, train_end, test_start, test_end = split(direction)
    tt, ee, observed = population(arrays, test_start, test_end)
    seasons = season_id(DATES[tt].month)
    climate = arrays["climate_group"][ee]
    bins = bin_id(observed)
    codes = (seasons * 6 + climate - 1) * 5 + bins
    rng = np.random.default_rng(SEED)
    chosen, weights, counts = [], [], []
    for code in sorted(np.unique(codes)):
        ids = np.flatnonzero(codes == code)
        n = min(per_stratum, len(ids))
        picked = rng.choice(ids, size=n, replace=False)
        chosen.extend(picked)
        weights.extend([len(ids) / n] * n)
        counts.append({"Stratum": int(code), "Season": list(SEASONS)[int(code) // 30],
                       "ClimateGroup": int(code) // 5 % 6 + 1,
                       "PrecipitationBin": BIN_LABELS[int(code) % 5],
                       "PopulationN": len(ids), "SampleN": n, "DesignWeight": len(ids) / n})
    chosen = np.asarray(chosen)
    table = manifest_rows(arrays, tt[chosen], ee[chosen], metadata)
    table["DesignWeight"] = weights
    table["Stratum"] = codes[chosen]
    assert np.isclose(table.DesignWeight.sum(), len(tt), rtol=0, atol=1e-8)
    table.to_csv(sample_path, index=False)
    pd.DataFrame(counts).to_csv(out / "sampling_strata.csv", index=False)
    bt, be, _ = population(arrays, train_start, train_end)
    chosen = rng.choice(len(bt), size=min(background_size, len(bt)), replace=False)
    background = manifest_rows(arrays, bt[chosen], be[chosen], metadata)
    background.to_csv(background_path, index=False)
    write_json(out / "sampling_design.json", {"seed": SEED, "test_population_N": len(tt),
        "explained_N": len(table), "background_N": len(background), "per_stratum_max": per_stratum,
        "strata": "Season x original six climate groups x observed monthly precipitation bin",
        "importance_estimator": "Inverse-inclusion-probability weighted mean over the SHAP sample",
        "background_sampling": "Uniform without replacement from original valid training samples",
        "background_train_years": f"{train_start}-{train_end}", "explained_test_years": f"{test_start}-{test_end}",
        "no_test_targets_for_fit": True, "all_bins_defined_by_observed": True})
    print(f"{direction}: explained N={len(table)}, population N={len(tt):,}, background={len(background)}", flush=True)
    return table, background


def load_scaler(direction):
    saved = json.loads((MODELS[direction] / "feature_scaler.json").read_text(encoding="utf-8"))
    assert saved["features"] == list(source.FEATURE_NAMES)
    return np.asarray(saved["mean"], dtype=np.float32), np.asarray(saved["scale"], dtype=np.float32)


def build_x(arrays, tt, ee, means, scales, direction, role="test"):
    tt, ee = np.asarray(tt, dtype=np.int32), np.asarray(ee, dtype=np.int32)
    history_times = tt[:, None] + np.arange(-12, 0, dtype=np.int32)[None, :]
    history = (arrays["features"][history_times, ee[:, None]].copy() - means) / scales
    current = (arrays["features"][tt, ee].copy() - means) / scales
    missing = history_times < source.FIRST_REAL_INDEX
    history[missing] = 0
    current[:, source.base.PRECIP_CHANNEL] = 0
    x = np.concatenate((np.concatenate((history, (~missing).astype(np.float32)[..., None]), axis=2),
                        np.concatenate((current[:, None, :], np.zeros((len(tt), 1, 1), dtype=np.float32)), axis=2)), axis=1)
    if direction == "backcast" and role == "background":
        first_year = DATES[tt].year == 2010
        x[first_year, :12] = 0
    assert np.all(x[:, -1, source.base.PRECIP_CHANNEL] == 0)
    assert np.all(x[:, -1, -1] == 0) and np.isfinite(x).all()
    return x.astype(np.float32)


def models(tf, direction):
    directory = MODELS[direction]
    model = source.base.build_compact_cnn_lstm(tf, 13, 12)
    model.load_weights(directory / "cnn_lstm_gpm.weights.h5")
    model.trainable = False
    inputs = tf.keras.Input(shape=(13, 12), dtype="float32")
    raw = model(inputs, training=False)
    physical = tf.keras.layers.Lambda(lambda values: tf.math.expm1(tf.clip_by_value(values, 0., 20.)),
                                     name="precipitation_mm")(raw)
    wrapper = tf.keras.Model(inputs, physical, name=f"{direction}_frozen_precipitation")
    return model, wrapper


def verify_predictions(tf, arrays, metadata, direction, table, model, x):
    expected = np.empty(len(table), dtype=np.float32)
    for date, part in table.groupby("Date", sort=False):
        path = MODELS[direction] / "test_predictions" / f"predicted_{date:%Y%m}.tif"
        with rasterio.open(path) as src:
            assert list(src.shape) == metadata["shape"] and str(src.crs) == metadata["crs"]
            expected[part.index] = src.read(1).reshape(-1)[part.PixelIndex.to_numpy()]
    prediction = model(x, training=False).numpy().reshape(-1)
    np.testing.assert_allclose(prediction, expected, rtol=2e-5, atol=0.002)
    means, scales = load_scaler(direction)
    first = table.iloc[:16]
    for time, group in first.groupby("TimeIndex"):
        ids = group.index.to_numpy()
        original = reverse.build_test_batch(source, arrays["features"], int(time),
                                            group.EntityIndex.to_numpy(), means, scales)
        np.testing.assert_array_equal(x[ids], original)
    write_json(ROOT / direction / "prediction_reproduction.json", {
        "success": True, "N_checked": len(table), "maximum_absolute_difference": float(np.max(np.abs(prediction - expected))),
        "saved_original_prediction_tifs_matched": True, "test_batch_matches_original_function": True,
        "current_precipitation_masked": True, "source_R2": float(pd.read_csv(MODELS[direction] / "overall_test_metrics.csv").R2.iloc[0])})
    return prediction


def source_hashes():
    result = {}
    for direction, directory in MODELS.items():
        for name in ["cnn_lstm_gpm.weights.h5", "feature_scaler.json", "model_architecture.json", "run_config.json"]:
            path = directory / name
            result[str(path)] = sha256(path)
    for name in ["train_cnn_lstm_gpm_full_basin_2000_2019.py", "train_cnn_lstm_gpm_full_basin_backcast_2010_2019.py",
                 "train_cnn_lstm_era5_target_2001_2020.py"]:
        result[str(PROJECT / name)] = sha256(PROJECT / name)
    return result
