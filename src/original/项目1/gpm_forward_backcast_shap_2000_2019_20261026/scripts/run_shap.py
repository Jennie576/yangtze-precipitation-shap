"""Compute reproducible expected-gradient SHAP on frozen forward/backcast models."""

from __future__ import annotations

import gc
import json
import sys
import time

import common as c

import numpy as np
import pandas as pd
import shap
import tensorflow as tf
from scipy.stats import spearmanr


NSAMPLES = 1024
GRADIENT_BATCH_SIZE = 256
CHUNK_SIZE = 32
CHECK_N = 96
CHECK_NSAMPLES = 4096


def unwrap(value, n):
    array = np.asarray(value)
    if array.shape == (n, 13, 12, 1):
        array = array[..., 0]
    elif array.shape == (1, n, 13, 12):
        array = array[0]
    if array.shape != (n, 13, 12) or not np.isfinite(array).all():
        raise ValueError(f"Invalid SHAP/variance tensor: {array.shape}")
    return array.astype(np.float32)


def magnitude(phi, weights):
    return np.average(np.abs(phi.sum(axis=1)), axis=0, weights=weights)


def direction_run(arrays, metadata, direction):
    out = c.ROOT / direction
    raw = out / "raw"
    chunks = raw / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    table, background = c.sample_data(arrays, metadata, direction)
    means, scales = c.load_scaler(direction)
    x = c.build_x(arrays, table.TimeIndex, table.EntityIndex, means, scales, direction)
    bg = c.build_x(arrays, background.TimeIndex, background.EntityIndex, means, scales, direction, "background")
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(c.SEED)
    model, physical_model = c.models(tf, direction)
    predicted = c.verify_predictions(tf, arrays, metadata, direction, table, physical_model, x)
    background_prediction = physical_model(bg, training=False).numpy().reshape(-1)
    baseline = float(np.mean(background_prediction, dtype=np.float64))
    train_start, train_end, test_start, test_end = c.split(direction)
    settings = {"method": "shap.GradientExplainer / expected gradients (approximate SHAP)",
                "model_directory": str(c.MODELS[direction]), "direction": direction,
                "train_years": f"{train_start}-{train_end}", "test_years": f"{test_start}-{test_end}",
                "explanation_output": "expm1(clip(model_log1p_prediction, 0, 20)); same postprocessing as original evaluation",
                "output_units": "Original monthly precipitation units; mm assumes original GPM preprocessing",
                "source_unit_metadata_missing": True, "nsamples": NSAMPLES,
                "gradient_batch_size": GRADIENT_BATCH_SIZE, "chunk_size": CHUNK_SIZE,
                "check_samples": CHECK_N, "check_nsamples": CHECK_NSAMPLES,
                "baseline_output": baseline, "seed": c.SEED, "features": c.FEATURES,
                "steps": list(range(-12, 1)), "background_N": len(bg), "explained_N": len(x),
                "population_N": int(round(table.DesignWeight.sum())),
                "summary_variable_contribution": "Signed sum across 13 time steps; importance = weighted mean absolute of this sum",
                "gross_time_magnitude": "Weighted mean of sum of absolute step SHAP; retained separately to expose cancellation",
                "core_relative_denominator": "Sum of MeanAbsSHAP across only the eight core meteorological channels",
                "all_relative_denominator": "Sum of MeanAbsSHAP across all 12 input channels",
                "models_refit": False, "source_hashes": c.source_hashes(),
                "tensorflow": tf.__version__, "shap": shap.__version__,
                "method_documentation": "https://shap.readthedocs.io/en/stable/generated/shap.GradientExplainer.html"}
    existing = out / "explanation_config.json"
    if existing.exists():
        old = json.loads(existing.read_text(encoding="utf-8"))
        for name in ["nsamples", "chunk_size", "features", "source_hashes", "explained_N", "background_N"]:
            if old[name] != settings[name]:
                raise ValueError(f"Refusing incompatible resume: {name}")
    else:
        c.write_json(existing, settings)
    explainer = shap.GradientExplainer(physical_model, bg, batch_size=GRADIENT_BATCH_SIZE, local_smoothing=0)
    begin = time.monotonic()
    phi_parts, variance_parts = [], []
    print(f"BEGIN {direction.upper()}: {len(x)} test explanations, nsamples={NSAMPLES}, baseline={baseline:.3f}", flush=True)
    for start in range(0, len(x), CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, len(x))
        path = chunks / f"shap_{start:06d}_{stop:06d}.npz"
        if path.exists():
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved["sample_ids"], table.SampleID.to_numpy()[start:stop])
                values, variance = saved["values"], saved["variance"]
        else:
            values, variance = explainer.shap_values(x[start:stop], nsamples=NSAMPLES,
                                                     rseed=c.SEED + start * 37, return_variances=True)
            values, variance = unwrap(values, stop - start), unwrap(variance, stop - start)
            assert np.all(values[:, -1, 8] == 0) and np.all(values[:, -1, 11] == 0)
            np.savez(path, sample_ids=table.SampleID.to_numpy()[start:stop], values=values, variance=variance)
        phi_parts.append(values)
        variance_parts.append(variance)
        c.write_json(out / "status.json", {"stage": "computing_shap", "completed": stop, "total": len(x),
                                             "elapsed_seconds": time.monotonic() - begin})
        print(f"{direction} SHAP {stop}/{len(x)} | elapsed={time.monotonic() - begin:.1f}s", flush=True)
    phi, variance = np.concatenate(phi_parts), np.concatenate(variance_parts)
    contribution = phi.sum(axis=1, dtype=np.float64)
    residual = predicted.astype(np.float64) - baseline - phi.sum(axis=(1, 2), dtype=np.float64)
    native_current = arrays["features"][table.TimeIndex.to_numpy(), table.EntityIndex.to_numpy(), :8]
    observed = arrays["observed"][table.TimeIndex.to_numpy(), table.EntityIndex.to_numpy()]
    np.savez(raw / "complete_shap_data.npz", shap_values=phi, variance_estimate=variance,
             model_inputs=x, background_inputs=bg, feature_names=np.asarray(c.FEATURES), steps=np.arange(-12, 1),
             current_core_feature_values=native_current, observed=observed, predicted=predicted,
             background_predicted=background_prediction, baseline_output=np.asarray(baseline),
             design_weight=table.DesignWeight.to_numpy(), sample_id=table.SampleID.to_numpy(),
             time_index=table.TimeIndex.to_numpy(), pixel_idx=table.PixelIndex.to_numpy(),
             signed_feature_contribution=contribution, additivity_residual=residual)
    flat_names = [f"{'current' if step == 0 else f'lag{-step:02d}'}__{name}"
                  for step in range(-12, 1) for name in c.FEATURES]
    pd.DataFrame(phi.reshape(len(phi), -1), columns=flat_names).to_csv(raw / "full_signed_shap.csv", index_label="SampleID")
    pd.DataFrame(x.reshape(len(x), -1), columns=flat_names).to_csv(raw / "full_normalized_inputs.csv", index_label="SampleID")
    additive = table[["SampleID", "Date", "Season", "ClimateGroup", "PrecipitationBin", "Observed", "DesignWeight"]].copy()
    additive["Observed"] = observed.astype(np.float64)
    additive["Predicted"] = predicted
    additive["Baseline"] = baseline
    additive["SumSHAP"] = phi.sum(axis=(1, 2), dtype=np.float64)
    additive["AdditivityResidual"] = residual
    additive["AbsoluteResidual"] = np.abs(residual)
    additive.to_csv(out / "additivity_diagnostics.csv", index=False)

    rng = np.random.default_rng(c.SEED + 700)
    ids = np.sort(rng.choice(len(x), size=min(CHECK_N, len(x)), replace=False))
    check_path = raw / "convergence_shap.npz"
    if check_path.exists():
        with np.load(check_path) as saved:
            np.testing.assert_array_equal(saved["sample_ids"], ids)
            high = saved["values"]
    else:
        print(f"{direction}: convergence check, N={len(ids)}, nsamples={CHECK_NSAMPLES}", flush=True)
        high = unwrap(explainer.shap_values(x[ids], nsamples=CHECK_NSAMPLES, rseed=c.SEED + 19000), len(ids))
        np.savez(check_path, sample_ids=ids, values=high)
    low_imp = magnitude(phi[ids], table.DesignWeight.to_numpy()[ids])
    high_imp = magnitude(high, table.DesignWeight.to_numpy()[ids])
    low_res = residual[ids]
    high_res = predicted[ids] - baseline - high.sum(axis=(1, 2), dtype=np.float64)
    check_table = pd.DataFrame({"Feature": c.FEATURES, "Importance1024": low_imp, "Importance4096": high_imp})
    check_table.to_csv(out / "convergence_importance.csv", index=False)
    quality = {"method": settings["method"], "explained_N": len(x),
               "nsamples": NSAMPLES, "background_N": len(bg), "baseline_output": baseline,
               "weighted_additivity_MAE": float(np.average(np.abs(residual), weights=table.DesignWeight)),
               "additivity_median_abs": float(np.median(np.abs(residual))),
               "additivity_p95_abs": float(np.percentile(np.abs(residual), 95)),
               "additivity_max_abs": float(np.max(np.abs(residual))),
               "convergence_N": len(ids), "convergence_nsamples": CHECK_NSAMPLES,
               "core8_importance_spearman": float(spearmanr(low_imp[:8], high_imp[:8]).statistic),
               "all_input_importance_spearman": float(spearmanr(low_imp, high_imp).statistic),
               "core8_top4_overlap": int(len(set(np.argsort(low_imp[:8])[-4:]) & set(np.argsort(high_imp[:8])[-4:]))),
               "check_MAE_1024": float(np.mean(np.abs(low_res))),
               "check_MAE_4096": float(np.mean(np.abs(high_res))),
               "current_target_SHAP_max_abs": float(np.max(np.abs(phi[:, -1, 8]))),
               "nonfinite_shap_count": int(np.count_nonzero(~np.isfinite(phi))),
               "source_artifacts_unchanged": settings["source_hashes"] == c.source_hashes(),
               "residuals_not_corrected_or_redistributed": True, "elapsed_seconds": time.monotonic() - begin}
    c.write_json(out / "quality_report.json", quality)
    assert quality["nonfinite_shap_count"] == 0 and quality["source_artifacts_unchanged"]
    c.write_json(out / "status.json", {"stage": "shap_complete", **quality})
    print(json.dumps(quality), flush=True)
    del model, physical_model, explainer
    tf.keras.backend.clear_session()
    gc.collect()


def main():
    hashes = json.loads((c.ROOT / "summary" / "original_artifact_hashes.json").read_text(encoding="utf-8"))
    assert hashes == c.source_hashes(), "Original source/model artifacts changed after the pilot"
    arrays, metadata = c.prepare_data()
    for direction in c.MODELS:
        direction_run(arrays, metadata, direction)
    assert hashes == c.source_hashes()
    c.write_json(c.ROOT / "summary" / "source_artifact_verification.json", {
        "success": True, "original_artifacts_unchanged": True, "model_fit_calls": 0, "hashes": hashes})
    print("BOTH SHAP RUNS COMPLETE; ORIGINAL MODELS UNCHANGED", flush=True)


if __name__ == "__main__":
    c.ROOT.mkdir(parents=True, exist_ok=True)
    with (c.ROOT / "computation.log").open("a", encoding="utf-8", buffering=1) as log:
        stdout, stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = c.source.Tee(stdout, log), c.source.Tee(stderr, log)
        try:
            main()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout, sys.stderr = stdout, stderr
