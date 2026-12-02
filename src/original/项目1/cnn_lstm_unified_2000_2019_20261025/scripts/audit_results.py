"""Independently verify saved values, exported maps, and experiment boundaries."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

import common as c


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def independent_metrics(obs, pred):
    error = pred - obs
    sst = np.square(obs - obs.mean()).sum()
    return {"N": len(obs), "R2": 1 - np.square(error).sum() / sst,
            "RMSE_mm": np.sqrt(np.square(error).mean()), "MAE_mm": np.abs(error).mean(),
            "Bias_mm": error.mean()}


def audit_one(kind, direction):
    out = c.ROOT / f"{kind}_{direction}"
    verified = json.loads((out / "verification.json").read_text(encoding="utf-8"))
    assert verified["success"]
    assert sha256(out / "final_model.weights.h5") == verified["final_weights_sha256"]
    data = c.prepare_dataset(kind)
    with np.load(out / "test_predictions.npz") as archive:
        tt, ee = archive["time_index"], archive["entity_index"]
        obs, pred = archive["observed"], archive["predicted"]
    np.testing.assert_array_equal(obs, data.target[tt, ee])
    split = c.temporal_split(direction)
    assert c.DATES[tt].year.min() == split["test_start"]
    assert c.DATES[tt].year.max() == split["test_end"]
    assert not np.any((c.DATES[tt].year >= split["train_start"]) & (c.DATES[tt].year <= split["train_end"]))
    expected = pd.read_csv(out / "overall_test_metrics.csv").iloc[0]
    overall = independent_metrics(obs, pred)
    for name, value in overall.items():
        assert np.isclose(expected[name], value, rtol=1e-10, atol=1e-10), name
    seasonal = pd.read_csv(out / "seasonal_test_metrics.csv").set_index("Group")
    for season, months in c.SEASONS.items():
        take = c.DATES[tt].month.isin(months)
        values = independent_metrics(obs[take], pred[take])
        for name, value in values.items():
            assert np.isclose(seasonal.loc[season, name], value, rtol=1e-10, atol=1e-10), (season, name)
    floor = c.year_times(split["train_start"], split["train_end"])[0]
    valid = c.valid_samples(data, 0)
    test_valid = valid[c.year_times(split["test_start"], split["test_end"])]
    assert len(obs) == test_valid.sum()
    scaler = json.loads((out / "feature_scaler.json").read_text(encoding="utf-8"))
    means, scales = c.fit_scaler(data, split["train_start"], split["train_end"])
    np.testing.assert_array_equal(scaler["mean"], means)
    np.testing.assert_array_equal(scaler["scale"], scales)
    train_valid = c.valid_samples(data, int(floor))
    first = int(floor)
    ent = np.flatnonzero(train_valid[first])[:16]
    x, _ = c.build_batch(data, np.full(len(ent), first), ent, means, scales, int(floor))
    assert np.all(x[:, :-1] == 0) and np.all(x[:, -1, data.precip_channel] == 0)
    export_count = 0
    if kind == "era5":
        domain = c.raster_domain(data.reference)
        files = sorted((out / "monthly_predictions").glob("predicted_*.tif"))
        assert len(files) == 120
        grid_pred = []
        grid_obs = []
        test_times = c.year_times(split["test_start"], split["test_end"])
        for time, path in zip(test_times, files):
            assert path.stem == f"predicted_{c.DATES[time]:%Y%m}"
            with rasterio.open(path) as src:
                values = src.read(1, masked=True).filled(np.nan)
                assert src.transform == data.reference["affine"] and src.crs == data.reference["crs"]
            take = tt == time
            expected_grid = np.full(values.size, np.nan, dtype=np.float32)
            expected_grid[data.entities[ee[take]]] = pred[take]
            np.testing.assert_array_equal(values.reshape(-1), expected_grid)
            assert not np.isfinite(values[~domain]).any()
            grid_pred.append(values.reshape(-1).astype(np.float64))
            ob = np.full(values.size, np.nan, dtype=np.float64)
            ob[data.entities[ee[take]]] = obs[take]
            grid_obs.append(ob)
        grid_pred, grid_obs = np.stack(grid_pred), np.stack(grid_obs)
        for season, months in c.SEASONS.items():
            selected = c.DATES[test_times].month.isin(months)
            oo, pp = grid_obs[selected], grid_pred[selected]
            available = np.isfinite(oo) & np.isfinite(pp)
            count = available.sum(axis=0)
            mean = np.divide(np.where(available, oo, 0).sum(axis=0), count,
                             out=np.zeros(count.shape), where=count > 0)
            sst = np.where(available, np.square(oo - mean), 0).sum(axis=0)
            sse = np.where(available, np.square(pp - oo), 0).sum(axis=0)
            eligible = (count >= 24) & (sst > 1e-10)
            expected_r2 = np.full(count.shape, np.nan, dtype=np.float32)
            expected_r2[eligible] = 1 - sse[eligible] / sst[eligible]
            with rasterio.open(out / "spatial_evaluation" / "seasonal" / season.lower() / "R2.tif") as src:
                saved = src.read(1, masked=True).filled(np.nan).reshape(-1)
            np.testing.assert_allclose(saved, expected_r2, rtol=1e-6, atol=1e-6, equal_nan=True)
        export_count = len(files) + 4
    else:
        table = pd.read_csv(out / "station_test_predictions.csv", dtype={"StationID": str})
        np.testing.assert_allclose(table.Observed, obs, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(table.Predicted, pred, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(table.SiteIndex, ee)
        np.testing.assert_array_equal(pd.to_datetime(table.Date).to_numpy(), c.DATES[tt].to_numpy())
        pts = c.gpd.GeoSeries(c.gpd.points_from_xy(table.Longitude, table.Latitude), crs="EPSG:4326")
        assert pts.covered_by(c.basin_geometry("EPSG:4326")).all()
        export_count = 1
    result = {"Experiment": out.name, "Success": True, "N": len(obs), "R2": overall["R2"],
              "VerifiedExports": export_count, "WeightsUnchanged": True,
              "PredictionsMatchRealObserved": True, "AllValidTestSamplesIncluded": True,
              "ScalerTrainingOnly": True, "FirstTrainingMonthHistoryMasked": True}
    c.write_json(out / "independent_audit.json", result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    results = []
    for kind in ["era5", "station"]:
        for direction in ["forward", "backcast"]:
            if not (c.ROOT / f"{kind}_{direction}" / "verification.json").is_file() and args.allow_partial:
                continue
            results.append(audit_one(kind, direction))
    (c.ROOT / "summary").mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(c.ROOT / "summary" / "independent_audit.csv", index=False)
