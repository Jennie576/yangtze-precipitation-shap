"""Shared data and temporal-boundary handling for the four new experiments."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import rowcol
from shapely.ops import unary_union


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT))
import train_cnn_lstm_era5_target_2001_2020 as base
import train_cnn_lstm_station_enhanced_2001_2020 as enhanced
import train_cnn_lstm_station_target_2001_2020 as station


BOUNDARY = Path(r"E:\Datasets\Yangtze\Vector\yangtze.shp")
DATES = pd.date_range("2000-01-01", "2019-12-01", freq="MS")
LOOKBACK = 12
SEASONS = base.SEASONS


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def reference_grid():
    files = base.index_monthly_files(base.DEFAULT_TARGET_DIR, "ERA5")
    path = files[DATES[0]]
    with rasterio.open(path) as src:
        reference = {"shape": src.shape, "crs": src.crs,
                     "transform": tuple(src.transform), "affine": src.transform,
                     "profile": src.profile.copy(), "path": str(path)}
    if str(reference["crs"]).upper() != "EPSG:4326":
        raise ValueError("Expected the existing EPSG:4326 input grid")
    return reference


def basin_geometry(crs):
    frame = gpd.read_file(BOUNDARY)
    if frame.crs is None or frame.empty or not frame.geometry.is_valid.all():
        raise ValueError("Missing CRS, empty or invalid basin shapefile")
    return unary_union(frame.to_crs(crs).geometry)


def raster_domain(reference):
    return rasterize(
        [(basin_geometry(reference["crs"]), 1)], out_shape=reference["shape"],
        transform=reference["affine"], fill=0, all_touched=False, dtype="uint8",
    ).astype(bool)


def read_checked(path, reference):
    with rasterio.open(path) as src:
        if (src.shape != reference["shape"] or src.crs != reference["crs"]
                or not np.allclose(tuple(src.transform), reference["transform"], rtol=0, atol=1e-6)):
            raise ValueError(f"Input grid mismatch: {path}")
        return src.read(1, masked=True).astype(np.float32).filled(np.nan)


def require_dates(files, label):
    missing = [str(date.date())[:7] for date in DATES if date not in files]
    if missing:
        raise FileNotFoundError(f"{label} lacks required months: {missing[:12]}")


def assemble_features(meteorology, target):
    features = np.empty((*target.shape, meteorology.shape[2] + 3), dtype=np.float32)
    features[:, :, :meteorology.shape[2]] = meteorology
    features[:, :, meteorology.shape[2]] = np.log1p(np.maximum(target, 0))
    months = DATES.month.to_numpy(dtype=np.float32)
    features[:, :, -2] = np.sin(2 * np.pi * months / 12)[:, None]
    features[:, :, -1] = np.cos(2 * np.pi * months / 12)[:, None]
    return features


def load_era5(reference, domain):
    target_files = base.index_monthly_files(base.DEFAULT_TARGET_DIR, "ERA5")
    require_dates(target_files, "ERA5")
    pixels = np.flatnonzero(domain.reshape(-1))
    target = np.stack([read_checked(target_files[date], reference).reshape(-1)[pixels]
                       for date in DATES])
    if np.any(np.isfinite(target) & (target < -1e-5)):
        raise ValueError("Negative ERA5 precipitation inside the study area")
    target[(target < 0) & (target >= -1e-5)] = 0
    meteorology = np.empty((*target.shape, len(base.METEOROLOGICAL_FEATURES)), dtype=np.float32)
    for column, name in enumerate(base.METEOROLOGICAL_FEATURES):
        files = base.index_monthly_files(base.INPUT_DIRS[name], name)
        require_dates(files, name)
        for index, date in enumerate(DATES):
            meteorology[index, :, column] = read_checked(files[date], reference).reshape(-1)[pixels]
        print(f"Loaded ERA5 predictor {name}: 240 months", flush=True)
    features = assemble_features(meteorology, target)
    metadata = {"target": "ERA5 monthly precipitation",
                "target_directory": str(base.DEFAULT_TARGET_DIR),
                "dynamic_features": list(base.METEOROLOGICAL_FEATURES),
                "mask_pixels": len(pixels), "reference_path": reference["path"],
                "mask_rule": "Pixel center inside yangtze.shp (all_touched=False)",
                "unit_note": "Source GeoTIFF has no unit metadata. Existing values are retained without conversion. The mm label follows the previous experiment and requires confirmation against the original preprocessing."}
    return target, features, pixels, None, metadata


def load_station(reference, domain):
    files = station.index_station_files(station.DEFAULT_STATION_DIR, DATES)
    frames = []
    for date in DATES:
        frame = pd.read_csv(
            files[date], sep=r"\s+", header=None,
            names=["StationID", "Longitude", "Latitude", "Observed"],
            dtype={"StationID": str, "Longitude": np.float64,
                   "Latitude": np.float64, "Observed": np.float32})
        frame["Date"] = date
        frames.append(frame)
    observations = pd.concat(frames, ignore_index=True)
    n_read = len(observations)
    finite = (np.isfinite(observations[["Longitude", "Latitude", "Observed"]]).all(axis=1)
              & observations["Observed"].ge(0))
    observations = observations.loc[finite].copy()
    points = gpd.GeoSeries(gpd.points_from_xy(observations.Longitude, observations.Latitude),
                           crs="EPSG:4326")
    inside = points.covered_by(basin_geometry("EPSG:4326")).to_numpy()
    observations = observations.loc[inside].copy()
    rows, cols = rowcol(reference["affine"], observations.Longitude, observations.Latitude)
    observations["GridRow"] = np.asarray(rows, dtype=np.int32)
    observations["GridCol"] = np.asarray(cols, dtype=np.int32)
    in_grid = (observations.GridRow.between(0, reference["shape"][0] - 1)
               & observations.GridCol.between(0, reference["shape"][1] - 1))
    observations = observations.loc[in_grid].copy()
    keys = ["StationID", "GridRow", "GridCol"]
    sites = (observations.groupby(keys, as_index=False)
             .agg(Longitude=("Longitude", "median"), Latitude=("Latitude", "median"),
                  ObservationMonths=("Date", "nunique"))
             .sort_values(keys, kind="stable").reset_index(drop=True))
    sites["SiteIndex"] = np.arange(len(sites), dtype=np.int32)
    if sites.empty:
        raise ValueError("No station sites lie inside yangtze.shp")
    observations = observations.merge(sites[keys + ["SiteIndex"]], on=keys, how="left")
    duplicate_count = int(observations.duplicated(["Date", "SiteIndex"]).sum())
    observations = observations.groupby(["Date", "SiteIndex"], as_index=False).Observed.mean()
    target = np.full((len(DATES), len(sites)), np.nan, dtype=np.float32)
    times = DATES.get_indexer(observations.Date)
    target[times, observations.SiteIndex.to_numpy(dtype=np.int32)] = observations.Observed.to_numpy()
    options = {"static_dir": enhanced.DEFAULT_STATIC_DIR,
               "climate_group_tif": enhanced.DEFAULT_CLIMATE_GROUP_TIF}
    options.update({f"{name}_dir": path for name, path in enhanced.CORE_INPUT_DIRS.items()})
    options.update({f"{name}_dir": path for name, path in enhanced.EXTRA_DYNAMIC_DIRS.items()})
    meteorology = enhanced.load_enhanced_meteorology(SimpleNamespace(**options), DATES, sites, reference)
    climate_assigned = meteorology[0, :, -6:].sum(axis=1) == 1
    if not climate_assigned.all():
        raise ValueError(f"{int((~climate_assigned).sum())} basin station sites lack a known climate category")
    features = assemble_features(meteorology, target)
    metadata = {"target": "Monthly station precipitation observations",
                "station_source_dir": str(station.DEFAULT_STATION_DIR),
                "dynamic_features": list(enhanced.DYNAMIC_FEATURES),
                "station_rows_read": n_read, "invalid_rows_removed": int((~finite).sum()),
                "station_rows_inside_shp": len(observations),
                "duplicate_station_site_month_rows_averaged": duplicate_count,
                "station_site_count": len(sites), "unique_station_ids": int(sites.StationID.nunique()),
                "reference_path": reference["path"],
                "climate_encoding_raster": str(enhanced.DEFAULT_CLIMATE_GROUP_TIF),
                "climate_group_role": "Six categorical predictors in one pooled model; not a study-area mask or separate models",
                "mask_rule": "Actual station longitude/latitude covered by yangtze.shp; no station interpolation",
                "station_site_definition": "StationID plus containing input-grid row and column"}
    return target, features, np.arange(len(sites), dtype=np.int32), sites, metadata


@dataclass
class Dataset:
    kind: str
    target: np.ndarray
    features: np.ndarray
    entities: np.ndarray
    sites: pd.DataFrame | None
    metadata: dict
    reference: dict

    @property
    def precip_channel(self):
        return self.features.shape[2] - 3


def prepare_dataset(kind):
    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cache = data_dir / f"{kind}_dataset.npz"
    manifest = data_dir / f"{kind}_dataset.json"
    reference = reference_grid()
    if cache.is_file() and manifest.is_file():
        arrays = np.load(cache)
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        sites = pd.read_csv(data_dir / "station_sites.csv", dtype={"StationID": str}) if kind == "station" else None
        return Dataset(kind, arrays["target"], arrays["features"], arrays["entities"], sites, metadata, reference)
    domain = raster_domain(reference)
    if not domain.any():
        raise ValueError("No raster cells lie inside the basin shapefile")
    values = load_era5(reference, domain) if kind == "era5" else load_station(reference, domain)
    target, features, entities, sites, metadata = values
    metadata.update({"boundary_shapefile": str(BOUNDARY), "data_years": "2000-2019",
                     "months": len(DATES), "grid_shape": list(reference["shape"]),
                     "crs": str(reference["crs"]), "lookback_months": LOOKBACK})
    np.savez(cache, target=target, features=features, entities=entities)
    write_json(manifest, metadata)
    if sites is not None:
        sites.to_csv(data_dir / "station_sites.csv", index=False)
    mask_path = data_dir / "yangtze_pixel_center_mask.tif"
    if not mask_path.exists():
        profile = reference["profile"].copy()
        profile.update(dtype="uint8", count=1, nodata=0, compress="lzw")
        with rasterio.open(mask_path, "w", **profile) as dst:
            dst.write(domain.astype(np.uint8), 1)
    return Dataset(kind, target, features, entities, sites, metadata, reference)


def temporal_split(direction):
    if direction == "forward":
        return {"train_start": 2000, "train_end": 2009, "selection_end": 2007,
                "validation_start": 2008, "validation_end": 2009,
                "test_start": 2010, "test_end": 2019}
    return {"train_start": 2010, "train_end": 2019, "selection_end": 2017,
            "validation_start": 2018, "validation_end": 2019,
            "test_start": 2000, "test_end": 2009}


def year_times(start, end):
    return np.flatnonzero((DATES.year >= start) & (DATES.year <= end))


def valid_samples(data, history_floor):
    finite = np.isfinite(data.features).all(axis=2) & np.isfinite(data.target)
    valid = np.zeros(data.target.shape, dtype=bool)
    for time in range(history_floor, len(DATES)):
        start = max(history_floor, time - LOOKBACK)
        history_ok = finite[start:time].all(axis=0)
        valid[time] = finite[time] & history_ok
    return valid


def fit_scaler(data, start, end):
    times = year_times(start, end)
    seen = np.isfinite(data.target[times]).any(axis=0)
    selected = data.features[times][:, seen, :]
    means = np.empty(data.features.shape[2], dtype=np.float32)
    scales = np.empty_like(means)
    for column in range(len(means)):
        values = selected[:, :, column]
        values = values[np.isfinite(values)]
        if not values.size:
            raise ValueError(f"No training values for feature {column}")
        means[column] = values.mean(dtype=np.float64)
        scales[column] = max(float(values.std(dtype=np.float64)), 1e-8)
        if scales[column] <= 1e-8:
            scales[column] = 1.0
    return means, scales


def build_batch(data, times, entities, means, scales, history_floor):
    times = np.asarray(times, dtype=np.int32)
    entities = np.asarray(entities, dtype=np.int32)
    history_times = times[:, None] + np.arange(-LOOKBACK, 0, dtype=np.int32)[None, :]
    missing = history_times < history_floor
    safe_times = np.clip(history_times, 0, len(DATES) - 1)
    history = data.features[safe_times, entities[:, None]].copy()
    current = data.features[times, entities].copy()
    history = (history - means) / scales
    current = (current - means) / scales
    history[missing] = 0.0
    current[:, data.precip_channel] = 0.0
    x = np.concatenate((
        np.concatenate((history, (~missing).astype(np.float32)[..., None]), axis=2),
        np.concatenate((current[:, None, :], np.zeros((len(times), 1, 1), dtype=np.float32)), axis=2),
    ), axis=1).astype(np.float32, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite values in an available sequence step")
    y = np.log1p(data.target[times, entities]).astype(np.float32)
    return x, y
