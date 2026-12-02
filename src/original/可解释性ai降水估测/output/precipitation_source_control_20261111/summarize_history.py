"""Separate the target and lagged-precipitation changes in a matched 2×2 design."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from run_control import DATES, OUT, SEEDS, write_json
from summarize_control import D2M, TCWV, importance, sensitivity


HISTORIES = TARGETS = ("gpm", "era5")
METRICS = ("tcwv_d2m", "tcwv_share_pp", "d2m_share_pp")


def summarize():
    with np.load(OUT / "paired_data.npz", allow_pickle=False) as archive:
        climate = archive["climate"]
    result, performance = {}, []
    for direction in ("forward", "backcast"):
        with np.load(OUT / direction / "design.npz", allow_pickle=False) as design:
            original_design = dict(design)
        explain = original_design["explain_rows"]
        years = DATES.year[original_design["test_times"][explain // len(climate)]]
        regions = climate[explain % len(climate)]
        unique_years = np.unique(years)
        mask = np.stack([np.ones(len(explain), dtype=bool), *[years != y for y in unique_years],
                         *[regions != r for r in np.unique(regions)]])
        weights = mask / mask.sum(axis=1, keepdims=True)
        # Axes are sample subset, paired seed, target, history, metric.
        statistics = np.empty((len(mask), len(SEEDS), len(TARGETS), len(HISTORIES), len(METRICS)))
        for h, history in enumerate(HISTORIES):
            root = OUT / f"history_{history}" / direction
            with np.load(root / "design.npz", allow_pickle=False) as design:
                for key, values in original_design.items():
                    np.testing.assert_array_equal(design[key], values)
            check_rows = original_design["quadrature_check_rows"]
            check_weights = np.ones((1, len(check_rows))) / len(check_rows)
            for t, target in enumerate(TARGETS):
                for s, seed in enumerate(SEEDS):
                    case = root / f"{target}_{seed}"
                    with (case / "complete.json").open(encoding="utf-8") as file:
                        metrics = json.load(file)
                    assert metrics["history_product"] == history and metrics["product"] == target
                    metrics.pop("validation_huber")
                    with np.load(case / "evaluation.npz", allow_pickle=False) as data:
                        phi, check = data["phi"], data["phi_check"]
                        residual = data["predicted"][explain] - metrics["baseline_output"] - phi.sum(axis=(1, 2), dtype=np.float64)
                        np.testing.assert_allclose(data["residual"], residual, rtol=0, atol=1e-9)
                    assert phi.shape == (len(explain), 13, 12) and np.isfinite(phi).all()
                    assert np.count_nonzero(phi[:, -1, -2:]) == 0
                    _, shares, ratios = importance(phi, weights)
                    statistics[:, s, t, h] = np.stack([ratios[:, 0], shares[:, 0, TCWV], shares[:, 0, D2M]], axis=1)
                    _, _, refined = importance(check, check_weights)
                    _, _, regular = importance(phi[check_rows], check_weights)
                    metrics["shap_net_ratio_quadrature_change"] = abs(refined[0, 0] - regular[0, 0])
                    metrics["rmse_gain_over_climatology_percent"] = 100 * (1 - metrics["rmse"] / metrics["climatology_rmse"])
                    performance.append(metrics)

        result[direction] = {}
        for k, metric in enumerate(METRICS):
            gg, ge = statistics[:, :, 0, 0, k], statistics[:, :, 0, 1, k]
            eg, ee = statistics[:, :, 1, 0, k], statistics[:, :, 1, 1, k]
            own_history = gg - ee
            target_only = ((gg - eg) + (ge - ee)) / 2
            history_only = ((gg - ge) + (eg - ee)) / 2
            np.testing.assert_allclose(target_only + history_only, own_history, rtol=0, atol=1e-12)
            output = {"gpm_target_gpm_history": gg, "gpm_target_era5_history": ge,
                      "era5_target_gpm_history": eg, "era5_target_era5_history": ee,
                      "target_gap_given_gpm_history": gg - eg, "target_gap_given_era5_history": ge - ee,
                      "target_effect": target_only, "history_effect": history_only, "own_history_gap": own_history,
                      "target_history_interaction": (gg - eg) - (ge - ee)}
            result[direction][metric] = {key: sensitivity(values, len(unique_years)) for key, values in output.items()}
    pd.DataFrame(performance).to_csv(OUT / "history_model_metrics.csv", encoding="utf-8-sig", index=False)
    write_json(OUT / "history_comparison.json", result)


if __name__ == "__main__":
    summarize()
