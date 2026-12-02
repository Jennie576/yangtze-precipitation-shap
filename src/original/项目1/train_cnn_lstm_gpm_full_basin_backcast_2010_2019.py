"""Backcast GPM precipitation with a full-basin CNN-LSTM.

Train on 2010-2019 and evaluate on 2000-2009. The architecture and data
preparation follow train_cnn_lstm_gpm_full_basin_2000_2019.py.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parent
SOURCE_SCRIPT = PROJECT / "train_cnn_lstm_gpm_full_basin_2000_2019.py"
DEFAULT_OUTPUT = PROJECT / "cnn_lstm_gpm_full_basin_backcast_train2010_2019_test2000_2009_yangtze_shp_20261021"
TRAIN_START = 2010
TRAIN_END = 2019
SELECTION_END = 2017
TEST_START = 2000
TEST_END = 2009
TRAIN_FIRST_YEAR = 2010
MIN_HISTORY_INDEX = 12


def load_source_module():
    if not SOURCE_SCRIPT.is_file():
        raise FileNotFoundError(f"Base experiment script is missing: {SOURCE_SCRIPT}")
    spec = importlib.util.spec_from_file_location("base_gpm_full_basin", SOURCE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Load the saved weights and finish held-out evaluation without fitting.")
    return parser.parse_args()


def fit_scaler(source, features, domain, start_year, end_year):
    years = source.ALL_DATES.year.to_numpy()
    selected = features[(years >= start_year) & (years <= end_year)][:, domain, :]
    means = np.zeros(len(source.FEATURE_NAMES), dtype=np.float32)
    scales = np.ones(len(source.FEATURE_NAMES), dtype=np.float32)
    for column, name in enumerate(source.FEATURE_NAMES):
        values = selected[:, :, column]
        finite = values[np.isfinite(values)]
        if not finite.size:
            raise ValueError(f"No finite training values for {name}")
        means[column] = float(np.mean(finite, dtype=np.float64))
        std = float(np.std(finite, dtype=np.float64))
        scales[column] = std if std > 1e-8 else 1.0
    return means, scales


def build_leakage_safe_sequence(source, tf):
    parent = source.make_sequence_class(tf)

    class BackcastSequence(parent):
        def __getitem__(self, batch_index):
            x, y = super().__getitem__(batch_index)
            start = batch_index * self.batch_size
            flat = self.samples[start:start + self.batch_size]
            times = self.target_times[flat // self.n_pixels]
            first_training_year = np.asarray(
                [source.ALL_DATES[index].year == TRAIN_FIRST_YEAR for index in times]
            )
            if first_training_year.any():
                # 2010 training samples must not ingest 2009 test-period history.
                x[first_training_year, :source.LOOKBACK, :] = 0.0
            return x, y

    return BackcastSequence


def build_test_batch(source, features, time_index, pixels, means, scales):
    history_times = time_index + np.arange(-source.LOOKBACK, 0, dtype=np.int32)
    history = features[history_times[:, None], pixels[None, :], :].transpose(1, 0, 2).copy()
    current = features[time_index, pixels, :].copy()

    history = (history - means) / scales
    current = (current - means) / scales
    missing = history_times < MIN_HISTORY_INDEX
    if missing.any():
        history[:, missing, :] = 0.0
    current[:, source.base.PRECIP_CHANNEL] = 0.0

    history_available = np.broadcast_to(
        (~missing)[None, :, None], (len(pixels), source.LOOKBACK, 1)
    ).astype(np.float32, copy=False)
    current_available = np.zeros((len(pixels), 1), dtype=np.float32)
    return np.concatenate((
        np.concatenate((history, history_available), axis=2),
        np.concatenate((current[:, None, :], current_available[:, None, :]), axis=2),
    ), axis=1).astype(np.float32, copy=False)


def update_report(source, report):
    report.update({
        "train_label_months": "2010-01 to 2019-12",
        "epoch_selection_fit_months": "2010-01 to 2017-12",
        "epoch_selection_validation_months": "2018-01 to 2019-12",
        "test_months": "2000-01 to 2009-12",
        "train_years": "2010-2019",
        "test_years": "2000-2009",
        "backcast_design": (
            "Retrospective reverse-time holdout: train on the later decade and evaluate on the earlier decade; "
            "not a forward operational forecast."
        ),
        "history_policy": (
            "No pre-2000 data exist. Test samples in early 2000 use normalized zero padding "
            "with an unavailable-history flag; available earlier months are used as lagged inputs "
            "for subsequent test months. To prevent 2009 holdout data from entering training "
            "features, all 12 history steps are zeroed and marked unavailable for 2010 training targets. "
            "Training targets from 2011-2019 use preceding history within the training period."
        ),
        "scaler_fit_periods": {
            "epoch_selection": "2010-2017",
            "final_model": "2010-2019",
        },
        "test_data_used_for_fit_or_epoch_selection": False,
        "test_period_lagged_precipitation_used_for_prediction": True,
        "test_period_lag_note": (
            "At each test month, observed GPM from available preceding test months is used only as lagged input; "
            "the current-month GPM target is masked."
        ),
    })
    return report


def train_and_test(source, args, reference, target_files, met_files, report, domain, out_dir):
    import tensorflow as tf

    target, features, valid, domain = source.load_arrays(
        reference, target_files, met_files, domain
    )
    dates = source.ALL_DATES
    years = dates.year.to_numpy()
    train_times = np.flatnonzero((years >= TRAIN_START) & (years <= TRAIN_END))
    selection_times = np.flatnonzero((years >= TRAIN_START) & (years <= SELECTION_END))
    validation_times = np.flatnonzero((years >= SELECTION_END + 1) & (years <= TRAIN_END))
    test_times = np.flatnonzero((years >= TEST_START) & (years <= TEST_END))
    counts = {
        "selection_fit": int(valid[selection_times].sum()),
        "selection_validation": int(valid[validation_times].sum()),
        "final_train": int(valid[train_times].sum()),
        "test": int(valid[test_times].sum()),
        "training_year_2010": int(valid[years == TRAIN_FIRST_YEAR].sum()),
    }
    report["valid_sample_counts"] = counts
    source.json_write(out_dir / "preflight_report.json", report)
    print(f"Loaded {len(source.REAL_DATES)} monthly rasters; grid={reference['shape']}; "
          f"study pixels={int(domain.sum()):,}")
    print("Valid pixel-month samples:", counts)
    print("Reverse split: train=2010-2019; internal validation=2018-2019; test=2000-2009")
    print("Strict split guard: 2010 training sequences have all lag history masked.")

    tf.keras.utils.set_random_seed(42)
    Sequence = build_leakage_safe_sequence(source, tf)
    selection_means, selection_scales = fit_scaler(
        source, features, domain, TRAIN_START, SELECTION_END
    )
    jan_2010 = int(np.flatnonzero(dates == pd.Timestamp("2010-01-01"))[0])
    check_sequence = Sequence(
        features, target, valid, [jan_2010], selection_means, selection_scales,
        batch_size=32, shuffle=False, seed=0,
    )
    check_x, _ = check_sequence[0]
    if np.any(check_x[:, :source.LOOKBACK, :] != 0):
        raise AssertionError("2010 training history was not isolated from the test decade")
    if not np.all(check_x[:, -1, source.base.PRECIP_CHANNEL] == 0):
        raise AssertionError("Current-month target precipitation leaked into training inputs")
    print("Sequence check 2010-01: lag history masked; current-month target masked.")

    fit_seq = Sequence(
        features, target, valid, selection_times, selection_means, selection_scales,
        args.batch_size, True, 42,
    )
    val_seq = Sequence(
        features, target, valid, validation_times, selection_means, selection_scales,
        args.batch_size, False, 43,
    )
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    selection_model = source.base.build_compact_cnn_lstm(
        tf, source.LOOKBACK + 1, len(source.FEATURE_NAMES) + 1
    )
    print(f"TensorFlow devices: {tf.config.list_physical_devices()}")
    print("Selecting epoch count with 2010-2017 training and 2018-2019 validation.")
    selection_history = selection_model.fit(
        fit_seq,
        validation_data=val_seq,
        epochs=args.epochs,
        verbose=2,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=args.patience,
                restore_best_weights=True, verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5,
                patience=max(3, args.patience // 2), min_lr=1e-6, verbose=1,
            ),
            tf.keras.callbacks.CSVLogger(str(out_dir / "epoch_selection_history.csv")),
        ],
    )
    val_losses = np.asarray(selection_history.history.get("val_loss", []), dtype=np.float64)
    if not val_losses.size or not np.isfinite(val_losses).any():
        raise RuntimeError("Epoch selection produced no finite validation loss")
    best_epoch = int(np.nanargmin(val_losses)) + 1
    selection_summary = {
        "SelectionEpochsRun": int(len(val_losses)),
        "SelectedEpoch": best_epoch,
        "BestValidationLoss": float(np.nanmin(val_losses)),
    }
    print("Epoch selection:", selection_summary)
    del selection_model, selection_history, fit_seq, val_seq, check_sequence, check_x
    tf.keras.backend.clear_session()
    gc.collect()

    final_means, final_scales = fit_scaler(
        source, features, domain, TRAIN_START, TRAIN_END
    )
    final_seq = Sequence(
        features, target, valid, train_times, final_means, final_scales,
        args.batch_size, True, 44,
    )
    tf.keras.utils.set_random_seed(43)
    model = source.base.build_compact_cnn_lstm(
        tf, source.LOOKBACK + 1, len(source.FEATURE_NAMES) + 1
    )
    print(f"Final fit on 2010-2019: {best_epoch} epoch(s).")
    final_history = model.fit(
        final_seq,
        epochs=best_epoch,
        verbose=2,
        callbacks=[tf.keras.callbacks.CSVLogger(str(out_dir / "final_training_history.csv"))],
    )
    final_epochs = len(final_history.history.get("loss", []))
    model.save_weights(out_dir / "cnn_lstm_gpm.weights.h5")
    (out_dir / "model_architecture.json").write_text(model.to_json(), encoding="utf-8")
    pd.DataFrame({"Feature": [*source.FEATURE_NAMES, "gpm_precipitation_available"]}).to_csv(
        out_dir / "feature_columns.csv", index=False
    )
    source.json_write(out_dir / "feature_scaler.json", {
        "features": list(source.FEATURE_NAMES),
        "mean": final_means.tolist(),
        "scale": final_scales.tolist(),
        "fit_input_period": "2010-01 to 2019-12",
        "2010_training_history": "zero-padded and marked unavailable to isolate 2000-2009 test period",
    })
    pd.DataFrame([{
        **selection_summary,
        "FinalRefitEpochs": final_epochs,
        "TotalOptimizationEpochs": len(val_losses) + final_epochs,
    }]).to_csv(out_dir / "training_epoch_summary.csv", index=False)
    report.update({
        "model_architecture": "Conv1D(32)-Conv1D(32)-BiLSTM(32)-BiLSTM(16)-Dense(32)",
        "model_artifacts": ["cnn_lstm_gpm.weights.h5", "model_architecture.json"],
        "loss": "Huber(delta=0.75) on log1p target",
        "target_transform": "log1p; inverse transformed for evaluation",
        "input_features": [*source.FEATURE_NAMES, "gpm_precipitation_available"],
        "batch_size": args.batch_size,
        "selected_epoch_count": best_epoch,
        "selection_epochs_run": len(val_losses),
        "final_refit_epochs_run": final_epochs,
        "total_optimization_epochs": len(val_losses) + final_epochs,
        "seed": 42,
        "climate_group_training": False,
        "study_area_mask": source.BOUNDARY_SHP.as_posix(),
        "study_area_mask_rule": "Pixel center inside dissolved yangtze.shp; dynamic valid-data intersection.",
        "test_data_used_for_fit_or_epoch_selection": False,
    })
    source.json_write(out_dir / "run_config.json", report)

    evaluate_test_period(source, args, reference, target, features, valid,
                         test_times, model, final_means, final_scales, out_dir)


def evaluate_test_period(source, args, reference, target, features, valid,
                         test_times, model, final_means, final_scales, out_dir):
    test_dates = source.ALL_DATES[test_times]
    observed_stack = target[test_times].copy()
    prediction_stack = np.full(observed_stack.shape, np.nan, dtype=np.float32)
    per_year = {year: ([], []) for year in range(TEST_START, TEST_END + 1)}
    per_season = {season: ([], []) for season in source.SEASONS}
    print("Beginning held-out retrospective inference for 2000-2009.")
    for output_index, time_index in enumerate(test_times):
        pixels = np.flatnonzero(valid[time_index])
        predicted = np.empty(len(pixels), dtype=np.float32)
        for start in range(0, len(pixels), args.batch_size):
            batch_pixels = pixels[start:start + args.batch_size]
            x = build_test_batch(
                source, features, int(time_index), batch_pixels, final_means, final_scales
            )
            if not np.isfinite(x).all():
                raise ValueError(f"Nonfinite test input at {test_dates[output_index]:%Y-%m}")
            pred_log = model(x, training=False).numpy().reshape(-1)
            if not np.isfinite(pred_log).all():
                raise ValueError(f"Nonfinite prediction at {test_dates[output_index]:%Y-%m}")
            stop = min(start + args.batch_size, len(pixels))
            predicted[start:stop] = np.expm1(np.clip(pred_log, 0.0, 20.0))
        observed = target[time_index, pixels]
        prediction_stack[output_index, pixels] = predicted
        source.base.write_float_tif(
            out_dir / "test_predictions" / f"predicted_{test_dates[output_index]:%Y%m}.tif",
            prediction_stack[output_index].reshape(reference["shape"]), reference["profile"],
        )
        year = int(test_dates[output_index].year)
        per_year[year][0].append(observed)
        per_year[year][1].append(predicted)
        for season, months in source.SEASONS.items():
            if test_dates[output_index].month in months:
                per_season[season][0].append(observed)
                per_season[season][1].append(predicted)
        if test_dates[output_index].month == 12:
            print(f"Inference complete: {year}")

    all_observed = np.concatenate([np.concatenate(pair[0]) for pair in per_year.values()])
    all_predicted = np.concatenate([np.concatenate(pair[1]) for pair in per_year.values()])
    overall = source.base.metrics_row(all_observed, all_predicted, "Test_2000_2009")
    pd.DataFrame([overall]).to_csv(out_dir / "overall_test_metrics.csv", index=False)
    annual = pd.DataFrame([
        source.base.metrics_row(np.concatenate(pair[0]), np.concatenate(pair[1]), year)
        for year, pair in per_year.items()
    ])
    annual.to_csv(out_dir / "annual_test_metrics.csv", index=False)
    seasonal = pd.DataFrame([
        source.base.metrics_row(np.concatenate(pair[0]), np.concatenate(pair[1]), season)
        for season, pair in per_season.items()
    ])
    seasonal.to_csv(out_dir / "seasonal_test_metrics.csv", index=False)
    pd.DataFrame([
        source.base.metrics_row(observed_stack[index], prediction_stack[index],
                                date.strftime("%Y-%m"))
        for index, date in enumerate(test_dates)
    ]).to_csv(out_dir / "monthly_test_metrics.csv", index=False)
    source.base.spatial_seasonal_metrics(
        observed_stack, prediction_stack, test_dates, reference["profile"], out_dir
    )
    print("Overall held-out GPM metrics:\n", pd.DataFrame([overall]).to_string(index=False))
    print("Seasonal held-out GPM metrics:\n", seasonal.to_string(index=False))
    print(f"Output directory: {out_dir}")


def evaluate_existing_model(source, args, reference, target_files, met_files, domain, out_dir):
    import tensorflow as tf

    weights_path = out_dir / "cnn_lstm_gpm.weights.h5"
    scaler_path = out_dir / "feature_scaler.json"
    config_path = out_dir / "run_config.json"
    for path in (weights_path, scaler_path, config_path):
        if not path.is_file():
            raise FileNotFoundError(f"Saved training artifact is missing: {path}")
    if (out_dir / "overall_test_metrics.csv").exists():
        raise FileExistsError("Completed evaluation already exists; refusing to overwrite it")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
    if config.get("train_years") != "2010-2019" or config.get("test_years") != "2000-2009":
        raise ValueError("Saved model split does not match this backcast experiment")
    if scaler.get("fit_input_period") != "2010-01 to 2019-12":
        raise ValueError("Saved scaler has an unexpected fitting interval")
    if scaler.get("features") != list(source.FEATURE_NAMES):
        raise ValueError("Saved scaler feature order does not match the model input")
    means = np.asarray(scaler["mean"], dtype=np.float32)
    scales = np.asarray(scaler["scale"], dtype=np.float32)
    target, features, valid, domain = source.load_arrays(
        reference, target_files, met_files, domain
    )
    years = source.ALL_DATES.year.to_numpy()
    test_times = np.flatnonzero((years >= TEST_START) & (years <= TEST_END))
    for date_string, expected in (("2000-01-01", 0), ("2000-12-01", 11),
                                  ("2001-01-01", 12)):
        time_index = int(np.flatnonzero(source.ALL_DATES == pd.Timestamp(date_string))[0])
        pixels = np.flatnonzero(valid[time_index])[:32]
        x = build_test_batch(source, features, time_index, pixels, means, scales)
        if not np.isfinite(x).all():
            raise AssertionError(f"Invalid padded test input at {date_string}")
        if not np.all(x[:, :source.LOOKBACK, -1].sum(axis=1) == expected):
            raise AssertionError(f"Unexpected historical availability at {date_string}")
        if not np.all(x[:, -1, source.base.PRECIP_CHANNEL] == 0):
            raise AssertionError("Current-month GPM target is not masked")
        print(f"Test-input check {date_string[:7]}: {expected}/12 history months available")
    model = source.base.build_compact_cnn_lstm(
        tf, source.LOOKBACK + 1, len(source.FEATURE_NAMES) + 1
    )
    model.load_weights(weights_path)
    print(f"Loaded saved model weights: {weights_path}")
    print("Evaluation-only resume: no fit or model-selection calls are performed.")
    evaluate_test_period(source, args, reference, target, features, valid,
                         test_times, model, means, scales, out_dir)


def write_readme(out_dir: Path):
    text = """# Reverse-time GPM CNN-LSTM backcast experiment

This independent experiment keeps the existing full-basin GPM CNN-LSTM architecture, meteorological predictors, GPM lag-history input, and pixel-center `yangtze.shp` mask. It trains on 2010-2019 and evaluates on 2000-2009. This is a retrospective reverse-time holdout, not a forward operational forecast.

Epoch selection uses 2010-2017 for fitting and 2018-2019 for validation; the final model is refit on 2010-2019. Scalers are fit only on the corresponding training interval. To prevent the 2000-2009 test decade from entering the training data as lagged covariates, all lag history is masked for 2010 training targets. From 2011 onward, training samples use their preceding history from the training period. During test inference, the current-month GPM target is always masked; preceding observed GPM months are used as lagged inputs when available. Since the GPM series starts in 2000, missing history before January 2000 is zero-padded and marked unavailable.

No original training script, prior model, or experiment result is modified. Overall, annual, monthly, seasonal, and seasonal pixel-wise metrics are saved from the held-out observed/predicted GPM pairs in this directory. The run configuration and training log document the exact sample counts, model selection, epoch count, and input-history policy.
"""
    (out_dir / "README.md").write_text(text, encoding="utf-8")


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise ValueError("epochs, batch size, and patience must be positive")
    source = load_source_module()
    reference, target_files, met_files, report, domain = source.preflight()
    report = update_report(source, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.check_only:
        print("Preflight passed; no output directory created.")
        return

    out_dir = args.out_dir.resolve()
    if out_dir.exists() and not args.evaluate_only:
        raise FileExistsError(f"Refusing to overwrite an existing result directory: {out_dir}")
    if args.evaluate_only and not out_dir.is_dir():
        raise FileNotFoundError(f"Saved experiment directory is missing: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=args.evaluate_only)
    (out_dir / "test_predictions").mkdir(exist_ok=args.evaluate_only)
    (out_dir / "spatial_evaluation").mkdir(exist_ok=args.evaluate_only)
    log_path = out_dir / ("evaluation_resume.log" if args.evaluate_only else "training.log")
    with log_path.open("a" if args.evaluate_only else "w", encoding="utf-8", buffering=1) as log:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout = source.Tee(old_stdout, log)
        sys.stderr = source.Tee(old_stderr, log)
        try:
            if args.evaluate_only:
                evaluate_existing_model(source, args, reference, target_files, met_files,
                                        domain, out_dir)
            else:
                train_and_test(source, args, reference, target_files, met_files,
                               report, domain, out_dir)
            write_readme(out_dir)
        except Exception:
            traceback.print_exc()
            raise
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr


if __name__ == "__main__":
    main()
