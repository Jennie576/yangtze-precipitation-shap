"""Test frozen-model reproduction and SHAP gradients before the main run."""

import time
import json

import common as c

import numpy as np
import tensorflow as tf
import shap


def main():
    hash_path = c.ROOT / "summary" / "original_artifact_hashes.json"
    if hash_path.exists():
        assert json.loads(hash_path.read_text(encoding="utf-8")) == c.source_hashes()
    else:
        c.write_json(hash_path, c.source_hashes())
    arrays, metadata = c.prepare_data()
    records = []
    for direction in c.MODELS:
        table, background = c.sample_data(arrays, metadata, direction)
        means, scales = c.load_scaler(direction)
        x = c.build_x(arrays, table.TimeIndex, table.EntityIndex, means, scales, direction)
        bg = c.build_x(arrays, background.TimeIndex, background.EntityIndex, means, scales, direction, "background")
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(c.SEED)
        raw_model, model = c.models(tf, direction)
        prediction = c.verify_predictions(tf, arrays, metadata, direction, table, model, x)
        baseline = float(model(bg, training=False).numpy().mean())
        explainer = shap.GradientExplainer(model, bg, batch_size=128, local_smoothing=0)
        # Spread pilot examples across the sampling strata instead of testing only the first stratum.
        ids = np.unique(np.linspace(0, len(table) - 1, 16).astype(int))
        start = time.monotonic()
        values, variance = explainer.shap_values(x[ids], nsamples=512, rseed=c.SEED, return_variances=True)
        values = np.asarray(values)
        if values.shape == (len(ids), 13, 12, 1):
            values = values[..., 0]
        assert values.shape == (len(ids), 13, 12) and np.isfinite(values).all()
        residual = prediction[ids] - baseline - values.sum(axis=(1, 2))
        record = {"direction": direction, "method": "shap.GradientExplainer / expected gradients",
                  "pilot_N": len(ids), "nsamples": 512, "elapsed_seconds": time.monotonic() - start,
                  "baseline_output": baseline, "additivity_MAE": float(np.mean(np.abs(residual))),
                  "additivity_max_abs": float(np.max(np.abs(residual))),
                  "max_abs_shap": float(np.max(np.abs(values))),
                  "current_target_shap_max_abs": float(np.max(np.abs(values[:, -1, 8]))),
                  "tensorflow": tf.__version__, "shap": shap.__version__}
        assert record["current_target_shap_max_abs"] == 0
        records.append(record)
        np.savez(c.ROOT / direction / "pilot_shap.npz", sample_ids=ids, values=values,
                 variance=np.asarray(variance), residual=residual)
        print(record, flush=True)
    c.write_json(c.ROOT / "summary" / "pilot_report.json", records)


if __name__ == "__main__":
    main()
