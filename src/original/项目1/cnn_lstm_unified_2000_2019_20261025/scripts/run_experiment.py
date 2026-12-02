"""Train one held-out-decade CNN-LSTM experiment without changing old results."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "6")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

import common as c


def now():
    return datetime.now(timezone.utc).isoformat()


def status(out, stage, **extra):
    c.write_json(out / "status.json", {"stage": stage, "updated_utc": now(), **extra})


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def pairs(valid, start, end):
    mask = np.zeros(len(c.DATES), dtype=bool)
    mask[c.year_times(start, end)] = True
    times, entities = np.where(valid & mask[:, None])
    if not len(times):
        raise ValueError(f"No valid samples in {start}-{end}")
    return times.astype(np.int32), entities.astype(np.int32)


def audit(data, split, out):
    floor = int(c.year_times(split["train_start"], split["train_end"])[0])
    train_valid = c.valid_samples(data, floor)
    test_valid = c.valid_samples(data, 0)
    samples = {
        "selection": pairs(train_valid, split["train_start"], split["selection_end"]),
        "validation": pairs(train_valid, split["validation_start"], split["validation_end"]),
        "train": pairs(train_valid, split["train_start"], split["train_end"]),
        "test": pairs(test_valid, split["test_start"], split["test_end"]),
    }
    means, scales = c.fit_scaler(data, split["train_start"], split["selection_end"])
    checks = []
    for name, (times, entities) in samples.items():
        sample_floor = 0 if name == "test" else floor
        selected = np.unique(np.linspace(0, len(times) - 1, min(128, len(times))).astype(int))
        tt, ee = times[selected], entities[selected]
        x, _ = c.build_batch(data, tt, ee, means, scales, sample_floor)
        assert np.all(x[:, -1, data.precip_channel] == 0), "Current target was not masked"
        assert np.all(x[:, -1, -1] == 0), "Current target availability must be zero"
        history_times = tt[:, None] + np.arange(-c.LOOKBACK, 0)[None, :]
        available = x[:, :-1, -1].astype(bool)
        assert np.array_equal(available, history_times >= sample_floor)
        assert np.all(history_times[available] < np.broadcast_to(tt[:, None], available.shape)[available])
        if name != "test":
            assert np.all(history_times[available] >= floor), "Test-decade history entered training"
            assert np.all(c.DATES[tt].year >= split["train_start"])
            assert np.all(c.DATES[tt].year <= split["train_end"])
        for month in np.unique(times):
            checks.append({"Partition": name, "Date": str(c.DATES[month].date()),
                           "N": int(np.count_nonzero(times == month)),
                           "AvailableHistoryMonths": min(c.LOOKBACK, int(month - sample_floor))})
    pd.DataFrame(checks).to_csv(out / "sample_counts_and_history.csv", index=False)
    report = {"checked_utc": now(), "split": split, "history_floor_index": floor,
              "sample_counts": {key: len(value[0]) for key, value in samples.items()},
              "current_target_masked": True, "training_history_excludes_test_decade": True,
              "scaler_fit_excludes_test_decade": True, "metadata": data.metadata}
    c.write_json(out / "preflight_report.json", report)
    print("PREFLIGHT PASSED: " + json.dumps(report["sample_counts"]), flush=True)
    return samples, floor


def sequence_class(tf):
    class Samples(tf.keras.utils.Sequence):
        def __init__(self, data, sample_pairs, means, scales, floor, batch_size, shuffle, seed):
            super().__init__()
            self.data = data
            self.times, self.entities = sample_pairs
            self.means, self.scales = means, scales
            self.floor, self.batch_size = floor, batch_size
            self.shuffle = shuffle
            self.order = np.arange(len(self.times), dtype=np.int32)
            self.rng = np.random.default_rng(seed)
            self.on_epoch_end()

        def __len__(self):
            return (len(self.order) + self.batch_size - 1) // self.batch_size

        def __getitem__(self, index):
            ids = self.order[index * self.batch_size:(index + 1) * self.batch_size]
            return c.build_batch(self.data, self.times[ids], self.entities[ids],
                                 self.means, self.scales, self.floor)

        def on_epoch_end(self):
            if self.shuffle:
                self.rng.shuffle(self.order)

    return Samples


def make_model(tf, data):
    builder = c.base.build_compact_cnn_lstm if data.kind == "era5" else c.enhanced.build_enhanced_cnn_lstm
    return builder(tf, c.LOOKBACK + 1, data.features.shape[2] + 1)


def training(tf, data, split, samples, floor, out, settings):
    weight_file = out / "final_model.weights.h5"
    epoch_file = out / "training_epoch_summary.csv"
    if weight_file.is_file() and epoch_file.is_file():
        print("Reusing completed final weights; no additional fitting.", flush=True)
        scaler = json.loads((out / "feature_scaler.json").read_text(encoding="utf-8"))
        model = make_model(tf, data)
        model.load_weights(weight_file)
        return model, np.asarray(scaler["mean"], dtype=np.float32), np.asarray(scaler["scale"], dtype=np.float32)
    if weight_file.exists():
        raise RuntimeError("Final weights exist without a completed epoch record; inspect before fitting")
    select_file = out / "epoch_selection_history.csv"
    if select_file.exists():
        raise RuntimeError("Partial training exists. Refusing to overwrite; inspect status and logs first.")

    means, scales = c.fit_scaler(data, split["train_start"], split["selection_end"])
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    model = make_model(tf, data)
    model.summary(print_fn=lambda line: print(line, flush=True))
    callbacks = [
        tf.keras.callbacks.TerminateOnNaN(),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=settings["patience"],
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=max(3, settings["patience"] // 2),
                                             min_lr=1e-6, verbose=1),
        tf.keras.callbacks.CSVLogger(str(select_file)),
    ]
    status(out, "epoch_selection", samples=len(samples["selection"][0]), **settings)
    print(f"EPOCH SELECTION | {split['train_start']}-{split['selection_end']} fit; "
          f"{split['validation_start']}-{split['validation_end']} validation", flush=True)
    if data.kind == "station":
        x_fit, y_fit = c.build_batch(data, *samples["selection"], means, scales, floor)
        x_val, y_val = c.build_batch(data, *samples["validation"], means, scales, floor)
        history = model.fit(x_fit, y_fit, validation_data=(x_val, y_val),
                            batch_size=settings["batch_size"], shuffle=True, verbose=2,
                            epochs=settings["max_epochs"], callbacks=callbacks)
        del x_fit, y_fit, x_val, y_val
    else:
        cls = sequence_class(tf)
        fit = cls(data, samples["selection"], means, scales, floor, settings["batch_size"], True, 42)
        val = cls(data, samples["validation"], means, scales, floor, settings["batch_size"], False, 43)
        history = model.fit(fit, validation_data=val, epochs=settings["max_epochs"],
                            verbose=2, callbacks=callbacks)
        del fit, val
    losses = np.asarray(history.history["val_loss"], dtype=np.float64)
    if not len(losses) or not np.isfinite(losses).all():
        raise RuntimeError("Nonfinite validation loss; final fitting stopped")
    best = int(np.argmin(losses)) + 1
    selection_epochs = len(losses)
    print(f"SELECTION FINISHED | ran={selection_epochs}, selected={best}, val_loss={losses.min():.6f}", flush=True)
    c.write_json(out / "epoch_selection.json", {"epochs_run": selection_epochs,
                 "selected_epoch": best, "best_validation_loss": float(losses.min())})
    del model, history
    tf.keras.backend.clear_session()
    gc.collect()

    means, scales = c.fit_scaler(data, split["train_start"], split["train_end"])
    c.write_json(out / "feature_scaler.json", {"features": feature_names(data)[:-1],
                 "mean": means.tolist(), "scale": scales.tolist(),
                 "fit_input_period": f"{split['train_start']}-{split['train_end']}",
                 "test_data_used": False})
    tf.keras.utils.set_random_seed(43)
    model = make_model(tf, data)
    final_callbacks = [tf.keras.callbacks.TerminateOnNaN(),
                       tf.keras.callbacks.CSVLogger(str(out / "final_training_history.csv"))]
    status(out, "final_refit", selected_epochs=best, selection_epochs=selection_epochs)
    print(f"FINAL REFIT | {split['train_start']}-{split['train_end']}; epochs={best}", flush=True)
    if data.kind == "station":
        x_train, y_train = c.build_batch(data, *samples["train"], means, scales, floor)
        history = model.fit(x_train, y_train, batch_size=settings["batch_size"], shuffle=True,
                            epochs=best, verbose=2, callbacks=final_callbacks)
        del x_train, y_train
    else:
        train = cls(data, samples["train"], means, scales, floor, settings["batch_size"], True, 44)
        history = model.fit(train, epochs=best, verbose=2, callbacks=final_callbacks)
        del train
    if len(history.history["loss"]) != best or not np.isfinite(history.history["loss"]).all():
        raise RuntimeError("Final training did not complete with finite loss")
    model.save_weights(weight_file)
    (out / "model_architecture.json").write_text(model.to_json(), encoding="utf-8")
    pd.DataFrame([{"SelectionEpochsRun": selection_epochs, "SelectedEpoch": best,
                   "FinalRefitEpochs": best, "TotalOptimizationEpochs": selection_epochs + best,
                   "BestValidationLoss": float(losses.min())}]).to_csv(epoch_file, index=False)
    return model, means, scales


def feature_names(data):
    return data.metadata["dynamic_features"] + [f"{data.kind}_precipitation_history_log1p",
                                                "month_sin", "month_cos", "precipitation_available"]


def evaluate(model, data, split, sample_pairs, means, scales, out, batch_size):
    status(out, "test_evaluation", test_samples=len(sample_pairs[0]))
    times, entities = sample_pairs
    prediction = np.empty(len(times), dtype=np.float64)
    for start in range(0, len(times), batch_size):
        stop = min(start + batch_size, len(times))
        x, _ = c.build_batch(data, times[start:stop], entities[start:stop], means, scales, 0)
        log_pred = model(x, training=False).numpy().reshape(-1)
        prediction[start:stop] = np.expm1(np.clip(log_pred, 0.0, 20.0)).astype(np.float64)
        if start % (batch_size * 50) == 0:
            print(f"INFERENCE | {stop:,}/{len(times):,} samples", flush=True)
    if not np.isfinite(prediction).all():
        raise RuntimeError("Nonfinite test predictions")
    observed = data.target[times, entities].astype(np.float64)
    dates = c.DATES[times]
    test_cache = out / "test_predictions.npz"
    np.savez(test_cache, time_index=times, entity_index=entities,
             observed=observed, predicted=prediction)
    overall = c.base.metrics_row(observed, prediction, f"Test_{split['test_start']}_{split['test_end']}")
    pd.DataFrame([overall]).to_csv(out / "overall_test_metrics.csv", index=False)
    seasonal = [c.base.metrics_row(observed[dates.month.isin(months)], prediction[dates.month.isin(months)], name)
                for name, months in c.SEASONS.items()]
    pd.DataFrame(seasonal).to_csv(out / "seasonal_test_metrics.csv", index=False)
    annual = [c.base.metrics_row(observed[dates.year == year], prediction[dates.year == year], year)
              for year in range(split["test_start"], split["test_end"] + 1)]
    pd.DataFrame(annual).to_csv(out / "annual_test_metrics.csv", index=False)
    if data.kind == "era5":
        grid_exports(data, times, entities, observed, prediction, split, out)
    else:
        station_exports(data, times, entities, observed, prediction, out)
    verify(data, sample_pairs, out)
    print("OVERALL TEST METRICS: " + json.dumps(overall), flush=True)
    print(pd.DataFrame(seasonal).to_string(index=False), flush=True)
    return overall


def grid_exports(data, times, entities, observed, predicted, split, out):
    test_times = c.year_times(split["test_start"], split["test_end"])
    n_grid = int(np.prod(data.reference["shape"]))
    obs_stack = np.full((len(test_times), n_grid), np.nan, dtype=np.float64)
    pred_stack = np.full_like(obs_stack, np.nan)
    pred_dir = out / "monthly_predictions"
    pred_dir.mkdir(exist_ok=True)
    for index, time in enumerate(test_times):
        select = times == time
        pixels = data.entities[entities[select]]
        obs_stack[index, pixels] = observed[select]
        pred_stack[index, pixels] = predicted[select]
        c.base.write_float_tif(pred_dir / f"predicted_{c.DATES[time]:%Y%m}.tif",
                               pred_stack[index], data.reference["profile"])
    c.base.spatial_seasonal_metrics(obs_stack, pred_stack, c.DATES[test_times],
                                   data.reference["profile"], out)
    for path in pred_dir.glob("*.tif"):
        with c.rasterio.open(path) as src:
            if src.crs != data.reference["crs"] or src.transform != data.reference["affine"]:
                raise AssertionError(f"Prediction georeferencing mismatch: {path}")


def station_exports(data, times, entities, observed, predicted, out):
    sites = data.sites.set_index("SiteIndex")
    table = sites.loc[entities, ["StationID", "GridRow", "GridCol", "Longitude", "Latitude"]].reset_index()
    table["Date"] = c.DATES[times]
    table["Observed"] = observed
    table["Predicted"] = predicted
    table["Error"] = predicted - observed
    table.to_csv(out / "station_test_predictions.csv", index=False)
    site_rows, season_rows = [], []
    for site, group in table.groupby("SiteIndex", sort=True):
        info = sites.loc[site, ["StationID", "Longitude", "Latitude"]].to_dict()
        metric = c.base.metrics_row(group.Observed, group.Predicted, "Overall")
        site_rows.append({"SiteIndex": site, **info, **metric})
        for season, months in c.SEASONS.items():
            part = group.loc[group.Date.dt.month.isin(months)]
            metric = c.base.metrics_row(part.Observed, part.Predicted, season)
            season_rows.append({"SiteIndex": site, **info, "Season": season,
                                "MapEligible": metric["N"] >= 24 and np.isfinite(metric["R2"]), **metric})
    pd.DataFrame(site_rows).to_csv(out / "station_metrics.csv", index=False)
    seasonal = pd.DataFrame(season_rows)
    seasonal.to_csv(out / "seasonal_station_metrics.csv", index=False)
    summary = []
    for season in c.SEASONS:
        part = seasonal.loc[(seasonal.Season == season) & seasonal.MapEligible]
        summary.append({"Season": season, "SitesWithR2": len(part), "MinimumValidMonths": 24,
                        "MeanSiteR2": part.R2.mean(), "MedianSiteR2": part.R2.median()})
    pd.DataFrame(summary).to_csv(out / "seasonal_spatial_metrics.csv", index=False)


def verify(data, sample_pairs, out):
    with np.load(out / "test_predictions.npz") as archive:
        obs, pred = archive["observed"], archive["predicted"]
        times, entities = archive["time_index"], archive["entity_index"]
    assert np.array_equal(times, sample_pairs[0]) and np.array_equal(entities, sample_pairs[1])
    assert np.array_equal(obs, data.target[times, entities].astype(np.float64))
    expected = pd.read_csv(out / "overall_test_metrics.csv").iloc[0]
    recomputed = c.base.metrics_row(obs, pred, "Verify")
    for name in ["N", "R2", "RMSE_mm", "MAE_mm", "Bias_mm", "Pearson_r"]:
        assert np.isclose(expected[name], recomputed[name], rtol=1e-10, atol=1e-10, equal_nan=True), name
    seasonal = pd.read_csv(out / "seasonal_test_metrics.csv").set_index("Group")
    for season, months in c.SEASONS.items():
        selected = c.DATES[times].month.isin(months)
        metric = c.base.metrics_row(obs[selected], pred[selected], season)
        assert np.isclose(seasonal.loc[season, "R2"], metric["R2"], equal_nan=True)
    c.write_json(out / "verification.json", {"verified_utc": now(), "success": True,
                 "prediction_archive_sha256": digest(out / "test_predictions.npz"),
                 "final_weights_sha256": digest(out / "final_model.weights.h5"),
                 "N": int(len(obs)), "real_observed_values_verified": True,
                 "overall_and_seasonal_metrics_recomputed_from_saved_predictions": True})


def run(args):
    import tensorflow as tf

    out = c.ROOT / f"{args.kind}_{args.direction}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "verification.json").exists() and not args.evaluate_only:
        print(f"Already completed and verified: {out}", flush=True)
        return
    status(out, "loading_data")
    data = c.prepare_dataset(args.kind)
    split = c.temporal_split(args.direction)
    settings = {"max_epochs": 12 if args.kind == "era5" else 60,
                "batch_size": 4096 if args.kind == "era5" else 2048,
                "patience": 4 if args.kind == "era5" else 8}
    samples, floor = audit(data, split, out)
    features = feature_names(data)
    pd.DataFrame({"Feature": features}).to_csv(out / "feature_columns.csv", index=False)
    config = {"kind": args.kind, "direction": args.direction, "split": split,
              "metadata": data.metadata, "sequence_features": features,
              "history_months": c.LOOKBACK, "sequence_steps": c.LOOKBACK + 1,
              "model_architecture_source": str(c.PROJECT / (
                  "train_cnn_lstm_era5_target_2001_2020.py" if args.kind == "era5"
                  else "train_cnn_lstm_station_enhanced_2001_2020.py")),
              "sample_counts": {key: len(value[0]) for key, value in samples.items()},
              "training_sample_strategy": "All valid samples, no subsampling",
              "optimizer": "Adam(learning_rate=0.0003, clipnorm=1.0)",
              "loss": "Huber(delta=0.75) on log1p precipitation", "settings": settings,
              "seeds": {"selection": 42, "final_refit": 43},
              "same_month_precipitation_as_input": False,
              "test_used_for_fitting_or_epoch_selection": False,
              "scaler_rule": "Fit within fitting years only; station sites must appear in fitting years",
              "history_policy": "Progressive padding before data start or training start; real missing available data excludes sample",
              "test_history_policy": "Previous observed target precipitation may be used; no target-month precipitation. Conditional estimation, not precipitation-free historical reconstruction.",
              "old_gpm_backcast_difference": "Earlier GPM backcast masked all history in training year 2010; these runs progressively unmask within-training-year history",
              "backend": {"tensorflow": tf.__version__, "devices": [str(d) for d in tf.config.list_physical_devices()]}}
    c.write_json(out / "run_config.json", config)
    if args.check_only:
        status(out, "preflight_passed")
        return
    if args.evaluate_only and not (out / "final_model.weights.h5").is_file():
        raise FileNotFoundError("No saved final model for evaluate-only mode")
    model, means, scales = training(tf, data, split, samples, floor, out, settings)
    overall = evaluate(model, data, split, samples["test"], means, scales, out, settings["batch_size"])
    status(out, "completed", overall_R2=overall["R2"], test_N=overall["N"])
    (out / "README.md").write_text(
        f"# {args.kind.upper()} {args.direction} CNN-LSTM\n\n"
        f"Train: {split['train_start']}-{split['train_end']}; internal validation: "
        f"{split['validation_start']}-{split['validation_end']}; test: {split['test_start']}-{split['test_end']}.\n\n"
        "One pooled full-basin model. Architecture and hyperparameters reuse the original ERA5 compact / "
        "enhanced station model. The basin is defined by yangtze.shp, not positive climate-raster cells. "
        "Station climate classes are retained as existing predictors, not separate models.\n\n"
        "Inputs comprise 12 historical steps and the current meteorological step. Target-month precipitation "
        "is masked. Unavailable early history is padded with normalized zeros plus an availability flag; "
        "zero padding is not an observed zero-rainfall value. Training history never uses the held-out decade. "
        "Scalers fit only within the corresponding fitting window.\n\n"
        "Test samples can use preceding observed target precipitation. This is observation-assisted conditional "
        "estimation, not a reconstruction without historical precipitation. Test targets never select epochs.\n\n"
        "overall_test_metrics.csv and seasonal_test_metrics.csv use every valid test sample in mm, without "
        "sampling. Spatial R2 is computed separately at each pixel/site; its mean differs from pooled R2. "
        "Seasonal maps require at least 24/30 valid months and nonzero observed variance.\n\n"
        "Weights are stored in final_model.weights.h5, with model_architecture.json and feature_scaler.json. "
        "Saved predictions were reloaded to verify real observations and reported metrics; see verification.json.\n",
        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=["era5", "station"], required=True)
    parser.add_argument("--direction", choices=["forward", "backcast"], required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    arguments = parser.parse_args()
    try:
        run(arguments)
    except Exception:
        output = c.ROOT / f"{arguments.kind}_{arguments.direction}"
        output.mkdir(parents=True, exist_ok=True)
        message = traceback.format_exc()
        (output / "error.txt").write_text(message, encoding="utf-8")
        status(output, "failed", error=message)
        traceback.print_exc()
        sys.exit(1)
