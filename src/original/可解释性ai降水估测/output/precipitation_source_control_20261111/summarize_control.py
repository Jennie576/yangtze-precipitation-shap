"""Summarize paired precipitation-target effects and their sensitivity."""
from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd

from run_control import CORE, DATES, OUT, PRODUCTS, SEEDS, WORKSPACE, write_json


MODES = ("net", "absolute_steps", "target_month")
TCWV = CORE.index("tcwv")
D2M = CORE.index("d2m")


def amplitudes(phi):
    weather = phi[..., :len(CORE)].astype(np.float64)
    return np.stack([np.abs(weather.sum(axis=-2)), np.abs(weather).sum(axis=-2), np.abs(weather[..., -1, :])])


def importance(phi, weights):
    average = np.einsum("wn,mnv->wmv", weights, amplitudes(phi))
    return average, 100 * average / average.sum(axis=-1, keepdims=True), average[..., TCWV] / average[..., D2M]


def range_of(values):
    return [float(np.min(values)), float(np.max(values))]


def sensitivity(values, year_n):
    # Rows are the full estimate, each held-out year deletion, and each climate region deletion.
    full = values[0]
    return {
        "mean": float(full.mean()), "seed_range": range_of(full), "seed_values": full.tolist(),
        "year_omission_range": range_of(values[1:1 + year_n].mean(axis=1)),
        "climate_omission_range": range_of(values[1 + year_n:].mean(axis=1)),
        "omit_boundary_year": float(values[1].mean()),
    }


def summarize():
    original_dir = WORKSPACE / "output/shap_six_experiments_2000_2019_20261107/summary/tables"
    original = 100 * pd.read_csv(original_dir / "core8_relative_importance_matrix.csv").set_index("Experiment")
    assert np.allclose(original.sum(axis=1), 100)
    with np.load(OUT / "paired_data.npz", allow_pickle=False) as archive:
        target = archive["target"]
        climate = archive["climate"]
    result = {"products": PRODUCTS, "features": CORE, "seeds": SEEDS, "directions": {}}
    evaluations, attribution_rows = [], []
    for direction in ("forward", "backcast"):
        with np.load(OUT / direction / "design.npz", allow_pickle=False) as design:
            test_times = design["test_times"]
            explain_rows = design["explain_rows"]
            check_rows = design["quadrature_check_rows"]
        explained_year = DATES.year[test_times[explain_rows // target.shape[1]]]
        explained_climate = climate[explain_rows % target.shape[1]]
        years = np.unique(explained_year)
        climates = np.unique(explained_climate)
        mask = np.stack([np.ones(len(explain_rows), dtype=bool),
                         *[explained_year != y for y in years], *[explained_climate != c for c in climates]])
        weights = mask / mask.sum(axis=1, keepdims=True)
        shares = np.empty((len(mask), len(SEEDS), len(PRODUCTS), len(MODES), len(CORE)))
        ratios = np.empty(shares.shape[:-1])
        for s, seed in enumerate(SEEDS):
            for p, product in enumerate(PRODUCTS):
                folder = OUT / direction / f"{product}_{seed}"
                with (folder / "complete.json").open(encoding="utf-8") as file:
                    metrics = json.load(file)
                with np.load(folder / "evaluation.npz", allow_pickle=False) as data:
                    phi, check = data["phi"], data["phi_check"]
                    pred, residual = data["predicted"], data["residual"]
                assert len(phi) == len(explain_rows) and len(pred) == len(test_times) * target.shape[1]
                assert phi.shape == (len(explain_rows), 13, 10) and np.isfinite(phi).all()
                close = pred[explain_rows] - metrics["baseline_output"] - phi.sum(axis=(1, 2), dtype=np.float64)
                np.testing.assert_allclose(close, residual, rtol=0, atol=1e-9)
                amp, shares[:, s, p, :, :], ratios[:, s, p, :] = importance(phi, weights)
                check_weights = np.ones((1, len(check_rows))) / len(check_rows)
                _, check_share, check_ratio = importance(check, check_weights)
                _, regular_share, regular_ratio = importance(phi[check_rows], check_weights)
                metrics["shap_net_ratio_quadrature_change"] = abs(check_ratio[0, 0] - regular_ratio[0, 0])
                metrics["shap_net_share_max_quadrature_change_pp"] = np.max(np.abs(check_share[0, 0] - regular_share[0, 0]))
                metrics["rmse_gain_over_climatology_percent"] = 100 * (1 - metrics["rmse"] / metrics["climatology_rmse"])
                metrics.pop("validation_huber")
                evaluations.append(metrics)
                for m, mode in enumerate(MODES):
                    for v, feature in enumerate(CORE):
                        attribution_rows.append({"direction": direction, "product": product, "seed": seed,
                                                 "summary": mode, "variable": feature, "amplitude": amp[0, m, v],
                                                 "share_percent": shares[0, s, p, m, v]})
        np.testing.assert_allclose(shares.sum(axis=-1), 100)

        baseline = original.loc[[f"{p}_{direction}" for p in PRODUCTS], list(CORE)].to_numpy()
        baseline_ratio = baseline[:, TCWV] / baseline[:, D2M]
        pairs = {}
        for i, j in combinations(range(len(PRODUCTS)), 2):
            ratio_effect = ratios[:, :, i] - ratios[:, :, j]
            share_effect = shares[:, :, i] - shares[:, :, j]
            observed = target[test_times].reshape(-1, len(PRODUCTS)).astype(np.float64)
            pairs[f"{PRODUCTS[i]}-{PRODUCTS[j]}"] = {
                "original_ratio_gap": float(baseline_ratio[i] - baseline_ratio[j]),
                "original_share_gap_pp": dict(zip(CORE, (baseline[i] - baseline[j]).tolist(), strict=True)),
                "original_profile_distance_pp": float(np.abs(baseline[i] - baseline[j]).sum() / 2),
                "controlled_ratio_gap": {m: sensitivity(ratio_effect[..., k], len(years)) for k, m in enumerate(MODES)},
                "controlled_share_gap_pp": {v: sensitivity(share_effect[..., 0, k], len(years)) for k, v in enumerate(CORE)},
                "controlled_profile_distance_pp": sensitivity(np.abs(share_effect[..., 0, :]).sum(axis=-1) / 2, len(years)),
                "observed_monthly_difference_mean": float((observed[:, i] - observed[:, j]).mean()),
                "observed_monthly_pearson_r": float(np.corrcoef(observed[:, i], observed[:, j])[0, 1]),
            }
        result["directions"][direction] = {
            "years": years.tolist(), "climates": climates.tolist(),
            "original_shares": baseline.tolist(), "original_ratios": baseline_ratio.tolist(),
            "controlled_share_mean": shares[0].mean(axis=0).tolist(),
            "controlled_ratios": {m: {p: sensitivity(ratios[:, :, k, j], len(years)) for k, p in enumerate(PRODUCTS)}
                                  for j, m in enumerate(MODES)},
            "comparisons": pairs,
        }
    pd.DataFrame(evaluations).to_csv(OUT / "model_metrics.csv", encoding="utf-8-sig", index=False)
    pd.DataFrame(attribution_rows).to_csv(OUT / "controlled_importance.csv", encoding="utf-8-sig", index=False)
    write_json(OUT / "comparison.json", result)


if __name__ == "__main__":
    summarize()
