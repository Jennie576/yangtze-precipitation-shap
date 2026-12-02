"""Confirm that saved architectures, weights, and scalers reproduce predictions."""

import argparse
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np
import pandas as pd
import tensorflow as tf

import common as c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    rows = []
    for kind in ["era5", "station"]:
        data = None
        for direction in ["forward", "backcast"]:
            out = c.ROOT / f"{kind}_{direction}"
            if not (out / "verification.json").is_file() and args.allow_partial:
                continue
            if data is None:
                data = c.prepare_dataset(kind)
            scaler = json.loads((out / "feature_scaler.json").read_text(encoding="utf-8"))
            means = np.asarray(scaler["mean"], dtype=np.float32)
            scales = np.asarray(scaler["scale"], dtype=np.float32)
            with np.load(out / "test_predictions.npz") as saved:
                rng = np.random.default_rng(20261025)
                ids = np.sort(rng.choice(len(saved["predicted"]), size=256, replace=False))
                times, entities = saved["time_index"][ids], saved["entity_index"][ids]
                expected = saved["predicted"][ids]
            tf.keras.backend.clear_session()
            model = tf.keras.models.model_from_json((out / "model_architecture.json").read_text(encoding="utf-8"))
            model.load_weights(out / "final_model.weights.h5")
            x, _ = c.build_batch(data, times, entities, means, scales, 0)
            output = model(x, training=False).numpy().reshape(-1)
            prediction = np.expm1(np.clip(output, 0, 20)).astype(np.float64)
            np.testing.assert_allclose(prediction, expected, rtol=1e-4, atol=1e-3)
            record = {"Experiment": out.name, "ReloadedSuccessfully": True, "Samples": len(ids),
                      "MaxAbsolutePredictionDifference": float(np.max(np.abs(prediction - expected))),
                      "RelativeTolerance": 1e-4, "AbsoluteTolerance": 1e-3, "RefitPerformed": False}
            rows.append(record)
            c.write_json(out / "model_reload_verification.json", record)
            print(json.dumps(record), flush=True)
            del model, x
        del data
    (c.ROOT / "summary").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(c.ROOT / "summary" / "model_reload_verification.csv", index=False)


if __name__ == "__main__":
    main()
