"""Read existing experiments without fitting or changing source artifacts."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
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
PROJECT = Path(r"E:\PythonProject\项目1")
UNIFIED = PROJECT / "cnn_lstm_unified_2000_2019_20261025"
GPM_SHAP = PROJECT / "gpm_forward_backcast_shap_2000_2019_20261026"
CORE = ["omega500", "tcwv", "t2m", "sh850", "rh850", "u850", "d2m", "msl"]
SEASONS = {"Spring": [3, 4, 5], "Summer": [6, 7, 8], "Autumn": [9, 10, 11], "Winter": [12, 1, 2]}
BINS = ["0-10", "10-50", "50-100", "100-200", ">=200"]
SEED = 20261026
KEYS = [f"{kind}_{direction}" for kind in ["gpm", "era5", "station"] for direction in ["forward", "backcast"]]
GPM_MODELS = {
    "forward": PROJECT / "cnn_lstm_gpm_full_basin_yangtze_shp_mask_20261019",
    "backcast": PROJECT / "cnn_lstm_gpm_full_basin_backcast_train2010_2019_test2000_2009_yangtze_shp_20261021",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes():
    paths = []
    for direction, directory in GPM_MODELS.items():
        paths.extend(directory / name for name in ["cnn_lstm_gpm.weights.h5", "feature_scaler.json", "model_architecture.json", "run_config.json"])
        paths.extend(GPM_SHAP / direction / name for name in ["raw/complete_shap_data.npz", "explain_samples.csv", "background_samples.csv", "quality_report.json", "explanation_config.json"])
    for kind in ["era5", "station"]:
        paths.extend(UNIFIED / "data" / f"{kind}_dataset.{ext}" for ext in ["npz", "json"])
        for direction in ["forward", "backcast"]:
            paths.extend(UNIFIED / f"{kind}_{direction}" / name for name in ["final_model.weights.h5", "model_architecture.json", "feature_scaler.json", "run_config.json", "test_predictions.npz"])
    paths.extend([UNIFIED / "data/station_sites.csv", UNIFIED / "scripts/common.py", PROJECT / "xgboost_test/climate_regions.tif"])
    return {str(path): sha256(path) for path in paths}


def initialize():
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "summary/source_artifact_hashes.json"
    current = source_hashes()
    if path.exists() and read_json(path) != current:
        raise RuntimeError("Source artifacts differ from this analysis's initial manifest")
    write_json(path, current)
    rows = []
    for key in KEYS:
        kind, direction = key.split("_")
        model_dir = GPM_MODELS[direction] if kind == "gpm" else UNIFIED / key
        config = read_json(model_dir / "run_config.json")
        split = (2000, 2009, 2010, 2019) if direction == "forward" else (2010, 2019, 2000, 2009)
        rows.append({"Experiment": key, "ModelDirectory": str(model_dir), "ExistingSHAPDirectory": str(GPM_SHAP / direction) if kind == "gpm" else "", "OutputDirectory": str(ROOT / key), "TrainingYears": f"{split[0]}-{split[1]}", "TestYears": f"{split[2]}-{split[3]}", "Action": "Reuse verified SHAP arrays" if kind == "gpm" else "Compute SHAP with frozen saved model"})
    pd.DataFrame(rows).to_csv(ROOT / "summary/source_inventory.csv", index=False)


def reuse_gpm(direction):
    source = GPM_SHAP / direction
    out = ROOT / f"gpm_{direction}"
    config = read_json(source / "explanation_config.json")
    verified = {}
    for name in ["cnn_lstm_gpm.weights.h5", "feature_scaler.json", "model_architecture.json", "run_config.json"]:
        model_file = GPM_MODELS[direction] / name
        digest = sha256(model_file)
        if config["source_hashes"].get(str(model_file)) != digest:
            raise RuntimeError(f"Existing GPM SHAP does not match the current frozen model artifact: {model_file}")
        verified[str(model_file)] = digest
    names = ["raw/complete_shap_data.npz", "explain_samples.csv", "background_samples.csv", "sampling_strata.csv", "sampling_design.json", "quality_report.json", "explanation_config.json", "convergence_importance.csv", "prediction_reproduction.json", "additivity_diagnostics.csv"]
    for name in names:
        src, dst = source / name, out / name
        if not src.is_file():
            raise FileNotFoundError(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and sha256(dst) != sha256(src):
            raise RuntimeError(f"Refusing to overwrite a different reused artifact: {dst}")
        if not dst.exists():
            shutil.copy2(src, dst)
    write_json(out / "provenance.json", {"action": "reused_existing_SHAP", "source": str(source), "source_npz_sha256": sha256(source / "raw/complete_shap_data.npz"), "verified_model_artifact_hashes": verified, "models_refit": False})
    print(f"REUSED gpm_{direction}", flush=True)


def unified_module():
    name = "six_shap_source_unified"
    if name not in sys.modules:
        sys.path.insert(0, str(PROJECT))
        spec = importlib.util.spec_from_file_location(name, UNIFIED / "scripts/common.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def load_dataset(kind):
    # Require existing caches so the original reader never rebuilds or writes data.
    for ext in ["npz", "json"]:
        if not (UNIFIED / "data" / f"{kind}_dataset.{ext}").exists():
            raise FileNotFoundError(f"Missing saved input cache for {kind}")
    u = unified_module()
    data = u.prepare_dataset(kind)
    assert data.metadata["dynamic_features"][:8] == CORE
    with rasterio.open(PROJECT / "xgboost_test/climate_regions.tif") as src:
        assert src.shape == tuple(data.reference["shape"])
        assert src.crs == data.reference["crs"]
        assert np.allclose(tuple(src.transform), data.reference["transform"], atol=1e-6, rtol=0)
        raster = src.read(1, masked=True).filled(-1).reshape(-1)
    if kind == "era5":
        pixels = data.entities
    else:
        sites = data.sites
        np.testing.assert_array_equal(sites.SiteIndex, np.arange(len(sites)))
        pixels = sites.GridRow.to_numpy() * data.reference["shape"][1] + sites.GridCol.to_numpy()
    climate = raster[pixels].astype(np.int16)
    if not np.isin(climate, np.arange(1, 7)).all():
        raise ValueError("Sampling entities lack original climate labels")
    return data, climate


def season_ids(months):
    result = np.empty(len(months), dtype=np.int8)
    for index, values in enumerate(SEASONS.values()):
        result[np.isin(months, values)] = index
    return result


def rows(data, climate, times, entities):
    u = unified_module()
    dates = u.DATES[times]
    observed = data.target[times, entities].astype(np.float64)
    if np.any(~np.isfinite(observed)) or np.any(observed < 0):
        raise ValueError("Invalid sampling target")
    if data.kind == "era5":
        pixels = data.entities[entities]
        grid_row, grid_col = pixels // data.reference["shape"][1], pixels % data.reference["shape"][1]
        longitude, latitude = rasterio.transform.xy(data.reference["affine"], grid_row, grid_col, offset="center")
        station_ids = np.full(len(times), "", dtype=str)
    else:
        sites = data.sites.iloc[entities]
        grid_row, grid_col = sites.GridRow.to_numpy(), sites.GridCol.to_numpy()
        pixels = grid_row * data.reference["shape"][1] + grid_col
        longitude, latitude, station_ids = sites.Longitude.to_numpy(), sites.Latitude.to_numpy(), sites.StationID.to_numpy()
    return pd.DataFrame({"SampleID": np.arange(len(times)), "TimeIndex": times, "EntityIndex": entities,
        "Date": dates, "Year": dates.year, "Month": dates.month, "Season": np.asarray(list(SEASONS))[season_ids(dates.month)],
        "PixelIndex": pixels, "GridRow": grid_row, "GridCol": grid_col, "Longitude": longitude, "Latitude": latitude,
        "StationID": station_ids, "ClimateGroup": climate[entities], "Observed": observed,
        "PrecipitationBin": np.asarray(BINS)[np.searchsorted([10, 50, 100, 200], observed, side="right")]})


def sample_data(data, climate, direction, per_stratum=24, background_size=256):
    key = f"{data.kind}_{direction}"
    out, source = ROOT / key, UNIFIED / key
    out.mkdir(parents=True, exist_ok=True)
    u = unified_module()
    config = read_json(source / "run_config.json")
    split = config["split"]
    with np.load(source / "test_predictions.npz") as archive:
        times, entities = archive["time_index"], archive["entity_index"]
        observed, predicted = archive["observed"], archive["predicted"]
    np.testing.assert_array_equal(observed, data.target[times, entities].astype(np.float64))
    assert len(times) == config["sample_counts"]["test"]
    assert u.DATES[times].year.min() == split["test_start"] and u.DATES[times].year.max() == split["test_end"]
    codes = (season_ids(u.DATES[times].month) * 6 + climate[entities] - 1) * 5 + np.searchsorted([10, 50, 100, 200], observed, side="right")
    rng = np.random.default_rng(SEED)
    selected, weights, strata = [], [], []
    for code in np.unique(codes):
        indices = np.flatnonzero(codes == code)
        n = min(per_stratum, len(indices))
        selected.extend(rng.choice(indices, n, replace=False))
        weights.extend([len(indices) / n] * n)
        strata.append({"Stratum": int(code), "Season": list(SEASONS)[int(code) // 30], "ClimateGroup": int(code) // 5 % 6 + 1, "PrecipitationBin": BINS[int(code) % 5], "PopulationN": len(indices), "SampleN": n, "DesignWeight": len(indices) / n})
    selected = np.asarray(selected, dtype=int)
    table = rows(data, climate, times[selected], entities[selected])
    table["PredictionRow"], table["ExpectedPrediction"] = selected, predicted[selected]
    table["DesignWeight"], table["Stratum"] = weights, codes[selected]
    assert np.isclose(table.DesignWeight.sum(), len(times), rtol=0, atol=1e-8)
    train_floor = int(u.year_times(split["train_start"], split["train_end"])[0])
    valid = u.valid_samples(data, train_floor)
    train_mask = (u.DATES.year >= split["train_start"]) & (u.DATES.year <= split["train_end"])
    bt, be = np.where(valid & train_mask[:, None])
    assert len(bt) == config["sample_counts"]["train"]
    chosen = rng.choice(len(bt), min(background_size, len(bt)), replace=False)
    background = rows(data, climate, bt[chosen], be[chosen])
    for name, frame in [("explain_samples.csv", table), ("background_samples.csv", background), ("sampling_strata.csv", pd.DataFrame(strata))]:
        path = out / name
        if path.exists():
            old = pd.read_csv(path, parse_dates=["Date"] if "Date" in frame.columns else None,
                              dtype={"StationID": str} if "StationID" in frame.columns else None,
                              keep_default_na=False)
            pd.testing.assert_frame_equal(old, frame, check_dtype=False, rtol=1e-10, atol=1e-10)
        else:
            frame.to_csv(path, index=False)
    write_json(out / "sampling_design.json", {"seed": SEED, "test_population_N": len(times), "explained_N": len(table), "background_N": len(background), "train_population_N": len(bt), "per_stratum_max": per_stratum, "strata": "Season x original climate group x observed monthly precipitation bin", "importance_estimator": "Inverse-inclusion-probability weighted mean", "background_sampling": "Uniform without replacement from valid final-training-decade samples", "background_train_years": f"{split['train_start']}-{split['train_end']}", "explained_test_years": f"{split['test_start']}-{split['test_end']}", "history_floor_background": train_floor, "history_floor_test": 0})
    return table, background, config, train_floor
