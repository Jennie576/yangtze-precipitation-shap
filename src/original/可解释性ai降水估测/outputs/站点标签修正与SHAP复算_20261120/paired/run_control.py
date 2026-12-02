"""Fit paired CNN–BiLSTMs differing only in the target precipitation archive."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from torch import nn


OUT = Path(__file__).resolve().parent
WORKSPACE = OUT.parents[1]
PROJECT = WORKSPACE.parent / "项目1"
UNIFIED = PROJECT / "cnn_lstm_unified_2000_2019_20261025/data"
GPM = PROJECT / "gpm_forward_backcast_shap_2000_2019_20261026/data"
OBSERVATIONS = PROJECT / "observed_precipitation_decadal_comparison_2000_2019_20261026/data"
PRODUCTS = ("gpm", "era5", "station")
CORE = ("omega500", "tcwv", "t2m", "sh850", "rh850", "u850", "d2m", "msl")
DATES = pd.date_range("2000-01-01", "2019-12-01", freq="MS")
SEEDS = (43, 149, 271)
BACKGROUND_N = 48
EXPLAIN_PER_MONTH = 12
QUADRATURE = 8


def write_json(path, data):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def paired_data():
    stable = pd.read_csv(OBSERVATIONS / "station_entities.csv")
    all_sites = pd.read_csv(UNIFIED / "station_sites.csv").set_index("SiteIndex")
    columns = ["StationID", "GridRow", "GridCol"]
    np.testing.assert_array_equal(stable[columns], all_sites.loc[stable.SiteIndex, columns])
    assert stable.SiteIndex.is_unique and (stable.Months == 240).all()
    assert (stable.MaximumPositionDistance_m <= 1000).all()
    with (GPM / "input_manifest.json").open(encoding="utf-8-sig") as file:
        manifest = json.load(file)
    date_idx = pd.DatetimeIndex(manifest["dates"]).get_indexer(DATES)
    assert (date_idx >= 0).all() and tuple(manifest["weather_features"]) == CORE
    with (UNIFIED / "era5_dataset.json").open(encoding="utf-8-sig") as file:
        era5_manifest = json.load(file)
    assert manifest["shape"] == era5_manifest["grid_shape"]
    assert tuple(era5_manifest["dynamic_features"]) == CORE
    grid_columns = ["Entity", "GridRow", "GridCol", "Longitude", "Latitude"]
    gpm_grid = pd.read_csv(OBSERVATIONS / "gpm_entities.csv", usecols=grid_columns)
    era5_grid = pd.read_csv(OBSERVATIONS / "era5_entities.csv", usecols=grid_columns)
    pd.testing.assert_frame_equal(gpm_grid, era5_grid)
    pixel = stable.GridRow.to_numpy() * manifest["shape"][1] + stable.GridCol.to_numpy()
    with np.load(GPM / "gpm_inputs.npz", allow_pickle=False) as archive:
        entities = archive["pixel_idx"]
        np.testing.assert_array_equal(gpm_grid.Entity, entities)
        grid = pd.Index(entities).get_indexer(pixel)
        keep = grid >= 0
        excluded = stable.loc[~keep, "StationID"].tolist()
        stable = stable.loc[keep].reset_index(drop=True)
        grid = grid[keep]
        assert len(np.unique(grid)) == len(grid)
        assert archive["valid"][np.ix_(date_idx, grid)].all()
        gpm = archive["observed"][np.ix_(date_idx, grid)]
        weather = archive["features"][date_idx][:, grid, :8]
    with np.load(UNIFIED / "era5_dataset.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["entities"], entities)
        era5 = archive["target"][:, grid]
        np.testing.assert_array_equal(archive["features"][:, grid, :8], weather)
    with np.load(UNIFIED / "station_dataset.npz", allow_pickle=False) as archive:
        columns = pd.Index(archive["entities"]).get_indexer(stable.SiteIndex)
        assert (columns >= 0).all()
        station = archive["target"][:, columns]
    raw_station = pd.read_csv(OBSERVATIONS / "common_station_observations.csv", parse_dates=["Date"])
    raw_station = raw_station.pivot(index="Date", columns="SiteIndex", values="Observed")
    np.testing.assert_allclose(raw_station.loc[DATES, stable.SiteIndex].to_numpy(), station, rtol=1e-7, atol=1e-6)
    target = np.stack([gpm, era5, station], axis=-1)
    assert np.isfinite(weather).all() and np.isfinite(target).all() and (target >= 0).all()
    np.savez_compressed(OUT / "paired_data.npz", weather=weather, target=target, site_id=stable.StationID.to_numpy(),
                        pixel=entities[grid], climate=stable.ClimateGroup.to_numpy(),
                        latitude=stable.Latitude.to_numpy(), longitude=stable.Longitude.to_numpy())
    write_json(OUT / "cohort.json", {
        "site_n": len(stable), "months": len(DATES), "matched_rows": len(stable) * len(DATES),
        "excluded_station_ids_outside_mask": excluded, "equal_gpm_era5_weather": True,
        "weather_features": CORE, "targets": PRODUCTS,
        "source_paths": [str(GPM / "gpm_inputs.npz"), str(UNIFIED / "era5_dataset.npz"),
                         str(UNIFIED / "station_dataset.npz"), str(OBSERVATIONS / "station_entities.csv")],
    })
    return weather, target


class CompactCnnLstm(nn.Module):
    """PyTorch implementation of the archive's compact CNN–BiLSTM structure."""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, 32, 3, padding=1)
        self.norm = nn.LayerNorm(32, eps=1e-3)
        self.conv2 = nn.Conv1d(32, 32, 3, padding=1)
        self.lstm1 = nn.LSTM(32, 32, batch_first=True, bidirectional=True)
        self.lstm2 = nn.LSTM(64, 16, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.05)
        self.output = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, inputs):
        x = torch.nn.functional.silu(self.conv1(inputs.transpose(1, 2)))
        x = self.norm(x.transpose(1, 2))
        x = torch.nn.functional.silu(self.conv2(x.transpose(1, 2))).transpose(1, 2).contiguous()
        x, _ = self.lstm1(self.dropout(x))
        _, (state, _) = self.lstm2(self.dropout(x))
        return self.output(torch.cat([state[0], state[1]], dim=1)).squeeze(-1)

    def precipitation(self, inputs):
        return torch.expm1(self(inputs).clamp(0, 20))


def sequence_inputs(weather, times, history_floor, mean, scale, rain_history=None):
    history = times[:, None] + np.arange(-12, 1)
    meteorology = (weather[history.clip(min=0)] - mean) / scale
    phase = (history % 12) * (2 * np.pi / 12)
    calendar = np.stack([np.sin(phase), np.cos(phase)], axis=-1)
    calendar = np.broadcast_to(calendar[:, :, None, :], (*meteorology.shape[:-1], 2))
    sequences = np.concatenate([meteorology, calendar], axis=-1)
    sequences[history < history_floor] = 0
    if rain_history is not None:
        available = (history >= history_floor) & (history < times[:, None])
        lagged = np.where(available[:, :, None], rain_history[history.clip(min=0)], 0)
        mask = np.broadcast_to(available[:, :, None], lagged.shape)
        sequences = np.concatenate([sequences, lagged[..., None], mask[..., None]], axis=-1)
    return sequences.transpose(0, 2, 1, 3).reshape(-1, 13, sequences.shape[-1]).astype(np.float32)


def predictions(model, inputs, physical):
    model.eval()
    predict = model.precipitation if physical else model
    with torch.no_grad():
        return torch.cat([predict(chunk) for chunk in inputs.split(2048)])


def fit(x_fit, y_fit, x_val, y_val, seed, max_epochs, batch):
    torch.manual_seed(seed)
    generator = torch.Generator(device=x_fit.device).manual_seed(seed + 1)
    model = CompactCnnLstm(x_fit.shape[2]).to(x_fit.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    loss_fn = nn.HuberLoss(delta=0.75)
    best_loss, best_epoch, best_weights = float("inf"), 0, None
    validation = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(x_fit), device=x_fit.device, generator=generator)
        for ids in order.split(batch):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_fit[ids]), y_fit[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        value = float(loss_fn(predictions(model, x_val, physical=False), y_val).item())
        if not np.isfinite(value):
            raise RuntimeError(f"Nonfinite validation loss at epoch {epoch}")
        validation.append(value)
        if value < best_loss:
            best_loss, best_epoch = value, epoch
            best_weights = {name: weight.detach().cpu().clone() for name, weight in model.state_dict().items()}
        if epoch in (1, 10, 20, 30, 40, max_epochs):
            print(f"  epoch {epoch:2} validation Huber={value:.5f}", flush=True)
        if epoch - best_epoch >= 7:
            break
    model.load_state_dict(best_weights)
    return model, best_epoch, validation


def attribution(model, inputs, background, nodes):
    """Expected gradients with equal background weights and Gauss–Legendre quadrature."""
    model.eval().requires_grad_(False)
    # cuDNN needs saved LSTM intermediates for input gradients. The RNNs have no internal dropout.
    model.lstm1.train()
    model.lstm2.train()
    a, weights = np.polynomial.legendre.leggauss(nodes)
    a = torch.as_tensor((a + 1) / 2, dtype=inputs.dtype, device=inputs.device).view(1, 1, nodes, 1, 1)
    weights = torch.as_tensor(weights / 2, dtype=inputs.dtype, device=inputs.device).view(1, 1, nodes, 1, 1)
    reference = background[None, :, None]
    outputs = []
    per_batch = max(1, 4096 // (len(background) * nodes))
    for x in inputs.split(per_batch):
        delta = x[:, None, None] - reference
        paths = (reference + a * delta).reshape(-1, *x.shape[1:]).requires_grad_(True)
        summed = model.precipitation(paths).sum()
        gradients, = torch.autograd.grad(summed, paths)
        attribution = (gradients.reshape(len(x), len(background), nodes, *x.shape[1:]) * weights).sum(dim=2)
        outputs.append((attribution * delta.squeeze(2)).mean(dim=1).detach().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def sample_rows(fit_times, test_times, n_sites):
    generator = np.random.default_rng(20261111)
    months = fit_times % 12
    background = []
    for month in range(12):
        rows = np.flatnonzero(months == month)
        population = (rows[:, None] * n_sites + np.arange(n_sites)).ravel()
        background.extend(generator.choice(population, BACKGROUND_N // 12, replace=False))
    expl = np.concatenate([month * n_sites + generator.choice(n_sites, EXPLAIN_PER_MONTH, replace=False)
                           for month in range(len(test_times))])
    return np.asarray(background), expl


def run(direction, weather, target, seeds, device, epochs, batch, history_product=None):
    n_sites = target.shape[1]
    floor, test_start = (0, 120) if direction == "forward" else (120, 0)
    fit_times, val_times, test_times = np.arange(floor, floor + 96), np.arange(floor + 96, floor + 120), np.arange(test_start, test_start + 120)
    mean = weather[fit_times].mean(axis=(0, 1), dtype=np.float64)
    scale = weather[fit_times].std(axis=(0, 1), dtype=np.float64)
    assert (scale > 0).all()
    rain_history = None
    product_indices = range(len(PRODUCTS))
    root = OUT
    if history_product is not None:
        log_rain = np.log1p(target[:, :, PRODUCTS.index(history_product)])
        history_mean = log_rain[fit_times].mean(dtype=np.float64)
        history_scale = log_rain[fit_times].std(dtype=np.float64)
        assert history_scale > 0
        rain_history = (log_rain - history_mean) / history_scale
        product_indices = range(2)
        root = OUT / f"history_{history_product}"
        root.mkdir(exist_ok=True)
    to_device = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    x_fit = to_device(sequence_inputs(weather, fit_times, floor, mean, scale, rain_history))
    x_val = to_device(sequence_inputs(weather, val_times, floor, mean, scale, rain_history))
    x_test = to_device(sequence_inputs(weather, test_times, 0, mean, scale, rain_history))
    if rain_history is not None:
        assert torch.count_nonzero(x_fit[:, -1, -2:]).item() == 0
        assert torch.count_nonzero(x_val[:, -1, -2:]).item() == 0
        assert torch.count_nonzero(x_test[:, -1, -2:]).item() == 0
    bg_ids, expl_ids = sample_rows(fit_times, test_times, n_sites)
    background, explain = x_fit[bg_ids], x_test[expl_ids]
    check_ids = np.linspace(0, len(expl_ids) - 1, 96, dtype=np.int64)
    folder = root / direction
    folder.mkdir(exist_ok=True)
    np.savez(folder / "design.npz", fit_times=fit_times, val_times=val_times, test_times=test_times, mean=mean,
             scale=scale, background_rows=bg_ids, explain_rows=expl_ids, quadrature_check_rows=check_ids)
    if history_product is not None:
        write_json(folder / "history_scaler.json", {"product": history_product, "log1p_mean": history_mean,
                   "log1p_std": history_scale})
    climatology = np.stack([target[fit_times[fit_times % 12 == m]].mean(axis=0) for m in range(12)])
    baseline = climatology[test_times % 12]
    for seed in seeds:
        for product_idx in product_indices:
            product = PRODUCTS[product_idx]
            case = folder / f"{product}_{seed}"
            case.mkdir(exist_ok=True)
            complete = case / "complete.json"
            if complete.exists():
                print(f"reuse {direction} {product} seed={seed}", flush=True)
                continue
            start = time.monotonic()
            print(f"fit {direction} {product} seed={seed}, {len(x_fit)} fit, {len(x_val)} validation", flush=True)
            labels = target[:, :, product_idx]
            y_fit = to_device(np.log1p(labels[fit_times]).ravel())
            y_val = to_device(np.log1p(labels[val_times]).ravel())
            model, best_epoch, validation = fit(x_fit, y_fit, x_val, y_val, seed, epochs, batch)
            torch.save(model.state_dict(), case / "weights.pt")
            actual = labels[test_times].ravel().astype(np.float64)
            pred = predictions(model, x_test, physical=True).cpu().numpy().astype(np.float64)
            bg_mean = float(predictions(model, background, physical=True).mean().item())
            metrics = {
                "direction": direction, "product": product, "history_product": history_product,
                "seed": seed, "best_epoch": best_epoch,
                "epochs_run": len(validation), "test_n": len(actual), "explain_n": len(explain),
                "rmse": float(np.sqrt(np.mean((pred - actual) ** 2))), "mae": float(np.mean(np.abs(pred - actual))),
                "bias": float(np.mean(pred - actual)),
                "r2": float(1 - np.mean((pred - actual) ** 2) / actual.var()),
                "climatology_rmse": float(np.sqrt(np.mean((baseline[:, :, product_idx].ravel() - actual) ** 2))),
                "baseline_output": bg_mean, "validation_huber": validation,
            }
            print(f"  epoch {best_epoch} selected, R2={metrics['r2']:.3f}, SHAP on {len(explain)} common rows", flush=True)
            phi = attribution(model, explain, background, QUADRATURE)
            check = attribution(model, explain[check_ids], background, 2 * QUADRATURE)
            assert np.isfinite(phi).all() and np.isfinite(check).all()
            residual = pred[expl_ids] - bg_mean - phi.sum(axis=(1, 2), dtype=np.float64)
            metrics["shap_additivity_mae"] = float(np.mean(np.abs(residual)))
            metrics["shap_integration_change_mae"] = float(np.mean(np.abs(check - phi[check_ids])))
            metrics["elapsed_seconds"] = time.monotonic() - start
            np.savez_compressed(case / "evaluation.npz", predicted=pred, phi=phi, phi_check=check, residual=residual)
            write_json(complete, metrics)
            print(f"complete {direction} {product} seed={seed} in {metrics['elapsed_seconds']:.1f}s; "
                  f"SHAP residual MAE {metrics['shap_additivity_mae']:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--direction", choices=("forward", "backcast", "both"), default="both")
    parser.add_argument("--epochs", type=int, default=42)
    parser.add_argument("--batch", type=int, default=768)
    parser.add_argument("--history", nargs="+", choices=("gpm", "era5"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if (OUT / "paired_data.npz").exists() and (OUT / "cohort.json").exists():
        with np.load(OUT / "paired_data.npz", allow_pickle=False) as archive:
            weather, target = archive["weather"], archive["target"]
    else:
        weather, target = paired_data()
    print(f"Paired target data {target.shape}, device={device}, torch={torch.__version__}", flush=True)
    settings = {"torch_version": torch.__version__, "device": str(device), "seeds": args.seeds,
                "max_epochs": args.epochs, "batch": args.batch, "background_n": BACKGROUND_N,
                "explained_per_month": EXPLAIN_PER_MONTH, "quadrature_nodes": QUADRATURE}
    directions = ("forward", "backcast") if args.direction == "both" else (args.direction,)
    for history_product in args.history or [None]:
        settings_path = OUT / (f"settings_history_{history_product}.json" if history_product else "settings.json")
        write_json(settings_path, {**settings, "history_product": history_product})
        print(f"Past precipitation input: {history_product or 'none'}", flush=True)
        for direction in directions:
            run(direction, weather, target, args.seeds, device, args.epochs, args.batch, history_product)


if __name__ == "__main__":
    main()
