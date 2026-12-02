"""Complete four missing SHAP analyses and reuse the two existing GPM analyses."""
from __future__ import annotations
import argparse
import gc
import json
import time

import common as c
import numpy as np
import pandas as pd
import shap
import tensorflow as tf
from scipy.stats import spearmanr

NSAMPLES, BATCH, CHUNK, CHECK_N, CHECK_NSAMPLES = 1024, 256, 32, 96, 4096


def unwrap(value, n, channels):
    array = np.asarray(value)
    if array.shape == (n, 13, channels, 1):
        array = array[..., 0]
    elif array.shape == (1, n, 13, channels):
        array = array[0]
    if array.shape != (n, 13, channels) or not np.isfinite(array).all():
        raise ValueError(f"Invalid SHAP shape/values: {array.shape}")
    return array.astype(np.float32)


def run(data, climate, direction):
    key = f"{data.kind}_{direction}"
    out, source = c.ROOT / key, c.UNIFIED / key
    table, background, config, train_floor = c.sample_data(data, climate, direction)
    u = c.unified_module()
    scaler = c.read_json(source / "feature_scaler.json")
    features = config["sequence_features"]
    assert scaler["features"] == features[:-1]
    means, scales = np.asarray(scaler["mean"], np.float32), np.asarray(scaler["scale"], np.float32)
    x, _ = u.build_batch(data, table.TimeIndex, table.EntityIndex, means, scales, 0)
    bg, _ = u.build_batch(data, background.TimeIndex, background.EntityIndex, means, scales, train_floor)
    channels = len(features)
    assert x.shape == (len(table), 13, channels)
    assert np.all(x[:, -1, data.precip_channel] == 0) and np.all(bg[:, -1, data.precip_channel] == 0)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(c.SEED)
    model = tf.keras.models.model_from_json((source / "model_architecture.json").read_text(encoding="utf-8"))
    model.load_weights(source / "final_model.weights.h5")
    model.trainable = False
    inputs = tf.keras.Input(shape=(13, channels), dtype="float32")
    raw = model(inputs, training=False)
    physical = tf.keras.layers.Lambda(lambda z: tf.math.expm1(tf.clip_by_value(z, 0., 20.)))(raw)
    physical_model = tf.keras.Model(inputs, physical)
    predicted = physical_model(x, training=False).numpy().reshape(-1)
    expected = table.ExpectedPrediction.to_numpy()
    np.testing.assert_allclose(predicted, expected, rtol=1e-4, atol=0.002)
    c.write_json(out / "prediction_reproduction.json", {"success": True, "N_checked": len(x), "maximum_absolute_difference": float(np.max(np.abs(predicted - expected))), "saved_original_test_predictions_matched": True, "current_precipitation_masked": True, "current_availability_zero": bool(np.all(x[:, -1, -1] == 0)), "models_refit": False})
    background_predicted = physical_model(bg, training=False).numpy().reshape(-1)
    baseline = float(background_predicted.mean(dtype=np.float64))
    settings = {"method": "shap.GradientExplainer / expected gradients (approximate SHAP)", "experiment": key, "model_directory": str(source), "direction": direction, "train_years": c.read_json(out / "sampling_design.json")["background_train_years"], "test_years": c.read_json(out / "sampling_design.json")["explained_test_years"], "features": features, "steps": list(range(-12, 1)), "nsamples": NSAMPLES, "gradient_batch_size": BATCH, "chunk_size": CHUNK, "seed": c.SEED, "background_N": len(bg), "explained_N": len(x), "population_N": int(round(table.DesignWeight.sum())), "baseline_output": baseline, "explanation_output": "expm1(clip(model_log1p_prediction, 0, 20)); matches saved evaluation", "output_units": "Monthly precipitation mm, following original preprocessing convention", "source_unit_metadata_missing": data.kind == "era5", "summary_variable_contribution": "Signed sum across 13 time steps; importance is weighted mean of its absolute value", "core_relative_denominator": "Eight shared core meteorological channels only", "all_relative_denominator": f"All {channels} model input channels", "history_policy": config["history_policy"], "models_refit": False, "source_model_sha256": c.sha256(source / "final_model.weights.h5"), "tensorflow": tf.__version__, "shap": shap.__version__}
    path = out / "explanation_config.json"
    if path.exists() and c.read_json(path) != settings:
        raise RuntimeError(f"Incompatible resume settings: {key}")
    c.write_json(path, settings)
    chunks = out / "raw/chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    explainer = shap.GradientExplainer(physical_model, bg, batch_size=BATCH, local_smoothing=0)
    begin = time.monotonic()
    print(f"BEGIN {key}: N={len(x)}, channels={channels}, baseline={baseline:.3f}, nsamples={NSAMPLES}", flush=True)
    parts, variances = [], []
    for start in range(0, len(x), CHUNK):
        stop = min(start + CHUNK, len(x))
        path = chunks / f"shap_{start:06d}_{stop:06d}.npz"
        if path.exists():
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved["sample_ids"], table.SampleID.to_numpy()[start:stop])
                phi, variance = saved["values"], saved["variance"]
        else:
            phi, variance = explainer.shap_values(x[start:stop], nsamples=NSAMPLES, rseed=c.SEED + start * 37, return_variances=True)
            phi, variance = unwrap(phi, stop - start, channels), unwrap(variance, stop - start, channels)
            assert np.all(phi[:, -1, data.precip_channel] == 0) and np.all(phi[:, -1, -1] == 0)
            np.savez(path, sample_ids=table.SampleID.to_numpy()[start:stop], values=phi, variance=variance)
        parts.append(phi)
        variances.append(variance)
        c.write_json(out / "status.json", {"stage": "computing_shap", "completed": stop, "total": len(x), "elapsed_seconds": time.monotonic() - begin})
        if start % (CHUNK * 8) == 0 or stop == len(x):
            print(f"{key}: {stop}/{len(x)}, elapsed={time.monotonic()-begin:.1f}s", flush=True)
    phi, variance = np.concatenate(parts), np.concatenate(variances)
    residual = predicted.astype(np.float64) - baseline - phi.sum(axis=(1, 2), dtype=np.float64)
    np.savez(out / "raw/complete_shap_data.npz", shap_values=phi, variance_estimate=variance, model_inputs=x, background_inputs=bg, feature_names=np.asarray(features), steps=np.arange(-12, 1), current_core_feature_values=data.features[table.TimeIndex.to_numpy(), table.EntityIndex.to_numpy(), :8], observed=table.Observed.to_numpy(), predicted=predicted, background_predicted=background_predicted, baseline_output=np.asarray(baseline), design_weight=table.DesignWeight.to_numpy(), sample_id=table.SampleID.to_numpy(), time_index=table.TimeIndex.to_numpy(), pixel_idx=table.PixelIndex.to_numpy(), signed_feature_contribution=phi.sum(axis=1, dtype=np.float64), additivity_residual=residual)
    diag = table[["SampleID", "Date", "Season", "ClimateGroup", "PrecipitationBin", "Observed", "DesignWeight"]].copy()
    diag["Predicted"], diag["Baseline"], diag["SumSHAP"], diag["AdditivityResidual"] = predicted, baseline, phi.sum(axis=(1, 2), dtype=np.float64), residual
    diag.to_csv(out / "additivity_diagnostics.csv", index=False)
    ids = np.sort(np.random.default_rng(c.SEED + 700).choice(len(x), min(CHECK_N, len(x)), replace=False))
    check_path = out / "raw/convergence_shap.npz"
    print(f"{key}: convergence check N={len(ids)}, nsamples={CHECK_NSAMPLES}", flush=True)
    if check_path.exists():
        with np.load(check_path) as archive:
            np.testing.assert_array_equal(archive["sample_ids"], ids)
            high = archive["values"]
    else:
        high = unwrap(explainer.shap_values(x[ids], nsamples=CHECK_NSAMPLES, rseed=c.SEED + 19000), len(ids), channels)
        np.savez(check_path, sample_ids=ids, values=high)
    weights = table.DesignWeight.to_numpy()
    low_imp = np.average(np.abs(phi[ids].sum(axis=1)), axis=0, weights=weights[ids])
    high_imp = np.average(np.abs(high.sum(axis=1)), axis=0, weights=weights[ids])
    high_residual = predicted[ids] - baseline - high.sum(axis=(1, 2), dtype=np.float64)
    pd.DataFrame({"Feature": features, "Importance1024": low_imp, "Importance4096": high_imp}).to_csv(out / "convergence_importance.csv", index=False)
    quality = {"method": settings["method"], "explained_N": len(x), "nsamples": NSAMPLES, "background_N": len(bg), "baseline_output": baseline,
        "weighted_additivity_MAE": float(np.average(np.abs(residual), weights=weights)), "additivity_median_abs": float(np.median(np.abs(residual))), "additivity_p95_abs": float(np.percentile(np.abs(residual), 95)), "additivity_max_abs": float(np.max(np.abs(residual))), "convergence_N": len(ids), "convergence_nsamples": CHECK_NSAMPLES, "core8_importance_spearman": float(spearmanr(low_imp[:8], high_imp[:8]).statistic), "all_input_importance_spearman": float(spearmanr(low_imp, high_imp).statistic), "core8_top4_overlap": len(set(np.argsort(low_imp[:8])[-4:]) & set(np.argsort(high_imp[:8])[-4:])), "check_MAE_1024": float(np.mean(np.abs(residual[ids]))), "check_MAE_4096": float(np.mean(np.abs(high_residual))), "current_target_SHAP_max_abs": float(np.max(np.abs(phi[:, -1, data.precip_channel]))), "nonfinite_shap_count": int(np.count_nonzero(~np.isfinite(phi))), "source_artifacts_unchanged": settings["source_model_sha256"] == c.sha256(source / "final_model.weights.h5"), "residuals_not_corrected_or_redistributed": True, "elapsed_seconds": time.monotonic() - begin}
    c.write_json(out / "quality_report.json", quality)
    c.write_json(out / "status.json", {"stage": "shap_complete", **quality})
    c.write_json(out / "provenance.json", {"action": "new_SHAP_from_saved_frozen_model", "source": str(source), "models_refit": False})
    assert quality["nonfinite_shap_count"] == 0 and quality["current_target_SHAP_max_abs"] == 0 and quality["source_artifacts_unchanged"]
    print(f"COMPLETE {key}: " + json.dumps(quality), flush=True)
    del model, physical_model, explainer, x, bg, phi, variance, parts, variances
    tf.keras.backend.clear_session()
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", nargs="*", choices=c.KEYS, default=c.KEYS)
    args = parser.parse_args()
    c.initialize()
    for direction in ["forward", "backcast"]:
        if f"gpm_{direction}" in args.experiments:
            c.reuse_gpm(direction)
    for kind in ["era5", "station"]:
        directions = [d for d in ["forward", "backcast"] if f"{kind}_{d}" in args.experiments]
        if not directions:
            continue
        data, climate = c.load_dataset(kind)
        for direction in directions:
            run(data, climate, direction)
        del data, climate
        gc.collect()
    final = c.source_hashes()
    assert final == c.read_json(c.ROOT / "summary/source_artifact_hashes.json")
    c.write_json(c.ROOT / "summary/source_artifact_verification.json", {"success": True, "model_fit_calls": 0, "all_source_artifacts_unchanged": True, "files_checked": len(final)})
    print("REQUESTED ANALYSES COMPLETE; SOURCE ARTIFACTS UNCHANGED", flush=True)


if __name__ == "__main__":
    main()
