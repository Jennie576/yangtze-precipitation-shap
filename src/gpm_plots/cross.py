from pathlib import Path
import os, json

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf
import numpy as np, torch
from compute_full import archive, model_dir, GPM, pred

rng = np.random.default_rng(7219)
with torch.inference_mode():
    for direction in ["forward", "backcast"]:
        z, rows = archive(direction)
        p = model_dir(direction)
        m = tf.keras.models.model_from_json(
            (p / "model_architecture.json").read_text(encoding="utf-8-sig")
        )
        m.load_weights(str(p / "cnn_lstm_gpm.weights.h5"))
        x = z["model_inputs"][rng.integers(0, len(rows), 192)].copy()
        d = z["background_inputs"][rng.integers(256, size=192), -1, :8]
        take = rng.integers(0, 2, (len(x), 8)).astype(bool)
        x[:, -1, :8] = np.where(take, x[:, -1, :8], d)
        raw = m(x, training=False).numpy().ravel()
        tfv = np.expm1(np.clip(raw, 0, 20))
        tv = pred(GPM(p).eval().cuda(), torch.from_numpy(x).cuda()).cpu().numpy()
        a = np.abs(tfv - tv)
        print(
            direction,
            len(x),
            "independent hybrid reproduction",
            a.max(),
            a.mean(),
            flush=True,
        )
        assert np.max(a) < 0.03
