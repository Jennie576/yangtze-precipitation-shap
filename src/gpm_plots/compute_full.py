from pathlib import Path, PureWindowsPath
import json, os, sys, math, time, hashlib
from itertools import combinations
import numpy as np
import pandas as pd
import h5py, torch
from torch import nn
from torch.nn import functional as F
from paths import DATA, MODELS as PROJ, WORK as TMP

DIRECTIONS = {"forward": "正向", "backcast": "回溯"}
FNAME = ["omega500", "tcwv", "t2m", "sh850", "rh850", "u850", "d2m", "msl"]


def archive(direction):
    p = DATA / ("gpm_" + direction) / "audit"
    with np.load(p / "complete_shap_data.npz", allow_pickle=False) as record:
        z = {k: record[k] for k in record.files if k != "variance_estimate"}
    rows = pd.read_csv(p / "explain_samples.csv", encoding="utf-8-sig")
    assert np.array_equal(z["sample_id"], rows.SampleID)
    assert np.allclose(z["observed"], rows.Observed) and np.allclose(
        z["design_weight"], rows.DesignWeight
    )
    assert z["feature_names"].tolist()[:8] == FNAME and z["steps"].tolist() == list(
        range(-12, 1)
    )
    return z, rows


class GPM(nn.Module):
    def __init__(self, modeldir):
        super().__init__()
        self.conv1 = nn.Conv1d(12, 32, 3, padding=1)
        self.norm = nn.LayerNorm(32, eps=0.001)
        self.conv2 = nn.Conv1d(32, 32, 3, padding=1)
        self.lstm1 = nn.LSTM(32, 32, batch_first=True, bidirectional=True)
        self.lstm2 = nn.LSTM(64, 16, batch_first=True, bidirectional=True)
        self.dense1 = nn.Linear(32, 32)
        self.dense2 = nn.Linear(32, 1)
        with torch.no_grad(), h5py.File(modeldir / "cnn_lstm_gpm.weights.h5", "r") as f:

            def get(base, index):
                return torch.from_numpy(
                    f["layers/" + base + "/vars/" + str(index)][:].copy()
                )

            for layer, key in [(self.conv1, "conv1d"), (self.conv2, "conv1d_1")]:
                layer.weight.copy_(get(key, 0).permute(2, 1, 0))
                layer.bias.copy_(get(key, 1))
            self.norm.weight.copy_(get("layer_normalization", 0))
            self.norm.bias.copy_(get("layer_normalization", 1))
            for layer, base in [
                (self.lstm1, "bidirectional"),
                (self.lstm2, "bidirectional_1"),
            ]:
                for dr, suffix in [("forward", ""), ("backward", "_reverse")]:
                    key = base + "/" + dr + "_layer/cell"
                    for n, a in [
                        ("weight_ih_l0", get(key, 0).T),
                        ("weight_hh_l0", get(key, 1).T),
                        ("bias_ih_l0", get(key, 2)),
                    ]:
                        getattr(layer, n + suffix).copy_(a)
                    getattr(layer, "bias_hh_l0" + suffix).zero_()
            for layer, key in [(self.dense1, "dense"), (self.dense2, "dense_1")]:
                layer.weight.copy_(get(key, 0).T)
                layer.bias.copy_(get(key, 1))

    def forward(self, x):
        x = F.silu(self.conv1(x.transpose(1, 2))).transpose(1, 2)
        x = self.norm(x)
        x = F.silu(self.conv2(x.transpose(1, 2))).transpose(1, 2)
        x, _ = self.lstm1(x)
        _, (h, _) = self.lstm2(x)
        y = self.dense2(F.silu(self.dense1(torch.cat([h[0], h[1]], -1)))).flatten()
        return torch.expm1(torch.clamp(y, 0, 20))


def pred(model, x, bs=1536):
    return torch.cat([model(t) for t in x.split(bs)])


def wquant(x, w, qs):
    o = np.argsort(x, kind="stable")
    a = np.asarray(x)[o]
    weight = np.asarray(w)[o]
    return np.interp(qs, (np.cumsum(weight) - 0.5 * weight) / weight.sum(), a)


def interactions(v):
    n = v.shape[0]
    M = 8
    masks = np.arange(1 << M, dtype=int)
    sizes = np.array([int(m).bit_count() for m in masks])
    phi = np.zeros((n, M))
    matrix = np.zeros((n, M, M))
    for i in range(M):
        S = masks[(masks & (1 << i)) == 0]
        coeff = np.array([1 / (M * math.comb(M - 1, int(k))) for k in sizes[S]])
        phi[:, i] = (v[:, S | (1 << i)] - v[:, S]) @ coeff
        for j in range(i + 1, M):
            S = masks[(masks & ((1 << i) | (1 << j))) == 0]
            coeff = np.array(
                [1 / (2 * (M - 1) * math.comb(M - 2, int(k))) for k in sizes[S]]
            )
            delta = (
                v[:, S | (1 << i) | (1 << j)]
                - v[:, S | (1 << i)]
                - v[:, S | (1 << j)]
                + v[:, S]
            )
            matrix[:, i, j] = matrix[:, j, i] = delta @ coeff
    for i in range(M):
        matrix[:, i, i] = phi[:, i] - matrix[:, i, :].sum(1)
    np.testing.assert_allclose(matrix.sum((1, 2)), v[:, -1] - v[:, 0], atol=2e-8)
    return phi, matrix


def stratified(rows, rng, cap):
    ids = []
    weights = []
    for _, g in rows.groupby("Stratum", sort=True):
        w = g.DesignWeight.to_numpy()
        assert np.ptp(w) < 1e-5
        take = min(cap, len(g))
        sub = np.sort(rng.choice(g.index.to_numpy(), size=take, replace=False))
        ids.extend(sub)
        weights.extend([w.sum() / take] * take)
    return np.array(ids), np.array(weights)


def unit_background(x, rng):
    order = np.argsort(x[:, -1, 1], kind="stable")
    groups = np.array_split(order, 8)
    return np.stack([rng.choice(v, 2, replace=False) for v in groups]).T.ravel()


def model_dir(direction):
    return PROJ / ("GPM" + DIRECTIONS[direction] + "实验结果")


def run(direction):
    t0 = time.monotonic()
    z, rows = archive(direction)
    d = model_dir(direction)
    config = json.loads(
        (DATA / ("gpm_" + direction) / "audit/explanation_config.json").read_text(
            encoding="utf-8-sig"
        )
    )
    for key in [
        "model_architecture.json",
        "cnn_lstm_gpm.weights.h5",
        "feature_scaler.json",
    ]:
        targets = {
            v
            for k, v in config["source_hashes"].items()
            if PureWindowsPath(k).name == key
        }
        assert hashlib.sha256((d / key).read_bytes()).hexdigest() in targets
    m = GPM(d).eval().to("cuda")
    x = torch.from_numpy(z["model_inputs"]).cuda()
    replay = pred(m, x).cpu().numpy()
    err = np.max(np.abs(replay - z["predicted"]))
    print(direction, "model replay maximum error", err, flush=True)
    assert err < 0.012
    mean_scale = json.loads((d / "feature_scaler.json").read_text(encoding="utf-8-sig"))
    mean = np.asarray(mean_scale["mean"][:8])
    scale = np.asarray(mean_scale["scale"][:8])
    np.testing.assert_allclose(
        z["current_core_feature_values"],
        z["model_inputs"][:, -1, :8] * scale + mean,
        rtol=1e-5,
        atol=8e-5,
    )
    rng = np.random.default_rng(20261201 + int(direction == "backcast"))
    ix = np.arange(len(rows))
    weights = z["design_weight"].copy()
    bgorder = np.argsort(z["background_inputs"][:, -1, 1], kind="stable")
    select_bg = np.concatenate([bgorder[::2], bgorder[1::2]])
    assert len(select_bg) == 256 and len(np.unique(select_bg)) == 256
    donor = torch.from_numpy(z["background_inputs"][select_bg, -1, :8].copy()).cuda()
    masks = torch.tensor(
        [[bool(k & (1 << j)) for j in range(8)] for k in range(256)], device="cuda"
    )
    sums = np.empty((len(ix), 2, 256), dtype=np.float64)
    print(direction, "explanations", len(ix), "background", len(select_bg), flush=True)
    # Each subset borrows missing current-weather channels jointly from the same training donor.
    # Keep all other values, including the observed sequence history, intact.
    local_batch = 1
    for start in range(0, len(ix), local_batch):
        ids = ix[start : start + local_batch]
        n = len(ids)
        orig = x[ids.tolist()]
        mixed = orig[:, None, None].expand(n, len(donor), 256, 13, 12).clone()
        mixed[:, :, :, -1, :8] = torch.where(
            masks[None, None], orig[:, None, None, -1, :8], donor[None, :, None]
        )
        result = (
            pred(m, mixed.reshape(-1, 13, 12), 2048)
            .reshape(n, 2, len(select_bg) // 2, 256)
            .double()
            .mean(2)
            .cpu()
            .numpy()
        )
        sums[start : start + n] = result
        if (start + 1) in (1, 30) or (start + 1) % 600 == 0:
            print(direction, start + 1, round(time.monotonic() - t0, 1), flush=True)
    v = sums.mean(1)
    ph, matrix = interactions(v)
    assert np.max(np.abs(v[:, -1] - replay[ix])) < 0.012
    halves = np.stack([interactions(sums[:, a, :])[1] for a in range(2)])
    np.savez_compressed(
        TMP / ("int_full_" + direction + ".npz"),
        ids=ix,
        weights=weights,
        bgids=select_bg,
        phi=ph,
        matrix=matrix,
        halves=halves,
        vs=v[:, 0],
        vf=v[:, -1],
        replay=err,
    )
    pairs = list(combinations(range(8), 2))
    ranks = sorted(
        pairs,
        key=lambda ij: -np.average(np.abs(matrix[:, ij[0], ij[1]]), weights=weights),
    )
    ranked = ranks[0]
    print(direction, "top pair", FNAME[ranked[0]], FNAME[ranked[1]], flush=True)
    # Test contexts sampled within each original stratum. The subweights recover the original target population.
    pids = ix
    pw = weights
    contexts = x[pids.tolist()]
    ctxw = torch.tensor(pw / pw.sum(), device="cuda", dtype=torch.float64)
    for pair in dict.fromkeys([(2, 3), ranked]):
        i, j = pair
        vals = z["current_core_feature_values"]
        weights0 = z["design_weight"]
        xx = np.linspace(*wquant(vals[:, i], weights0, [0.05, 0.95]), 23)
        yy = np.linspace(*wquant(vals[:, j], weights0, [0.05, 0.95]), 23)
        gr = np.array(np.meshgrid(xx, yy)).reshape(2, -1).T
        result = []
        for start in range(0, len(gr), 4):
            chunk = gr[start : start + 4]
            n = len(chunk)
            mixed = contexts[None].expand(n, -1, 13, 12).clone()
            for col, k in enumerate([i, j]):
                normalized = torch.tensor(
                    (chunk[:, col] - mean[k]) / scale[k],
                    dtype=torch.float32,
                    device="cuda",
                )
                mixed[:, :, -1, k] = normalized[:, None]
            val = pred(m, mixed.reshape(-1, 13, 12), 2048).reshape(n, -1).double()
            result.extend((val @ ctxw).cpu().numpy())
        # Count real target-month pairs within half a grid cell of each centre plus adjacent half-cell on either side.
        cover = np.array(
            [
                np.sum(
                    (np.abs(vals[:, i] - a) <= np.diff(xx)[0])
                    & (np.abs(vals[:, j] - b) <= np.diff(yy)[0])
                )
                for a, b in gr
            ],
            int,
        )
        assert np.isfinite(result).all()
        np.savez_compressed(
            TMP / f"pdp_full_{direction}_{i}_{j}.npz",
            i=i,
            j=j,
            xx=xx,
            yy=yy,
            values=np.array(result).reshape(len(yy), len(xx)),
            support=cover.reshape(len(yy), len(xx)),
            pids=pids,
            pweights=pw,
        )
    print(direction, "complete", round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    TMP.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    with torch.inference_mode():
        for key in sys.argv[1:]:
            run(key)
