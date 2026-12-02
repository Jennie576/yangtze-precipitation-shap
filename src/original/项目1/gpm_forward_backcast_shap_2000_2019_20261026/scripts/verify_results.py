"""Verify SHAP outputs, weighting, temporal masks, normalization, and PNG files."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import common as c


def main():
    arrays, metadata = c.prepare_data()
    snapshot = json.loads((c.ROOT / "summary" / "original_artifact_hashes.json").read_text(encoding="utf-8"))
    assert snapshot == c.source_hashes(), "Original source artifacts changed"
    records = []
    for direction in c.MODELS:
        out = c.ROOT / direction
        table = pd.read_csv(out / "explain_samples.csv", parse_dates=["Date"])
        background = pd.read_csv(out / "background_samples.csv", parse_dates=["Date"])
        design = json.loads((out / "sampling_design.json").read_text(encoding="utf-8"))
        with np.load(out / "raw" / "complete_shap_data.npz") as saved:
            phi, x = saved["shap_values"], saved["model_inputs"]
            weights, observed = saved["design_weight"], saved["observed"]
            predicted, baseline = saved["predicted"], saved["baseline_output"]
            residual = saved["additivity_residual"]
        assert phi.shape == x.shape == (len(table), 13, 12)
        assert np.isfinite(phi).all() and np.isfinite(x).all()
        assert np.all(phi[:, -1, 8] == 0) and np.all(phi[:, -1, 11] == 0)
        assert np.all(x[:, -1, 8] == 0) and np.all(x[:, -1, 11] == 0)
        train_start, train_end, test_start, test_end = c.split(direction)
        assert table.Year.between(test_start, test_end).all()
        assert background.Year.between(train_start, train_end).all()
        assert np.isclose(weights.sum(), design["test_population_N"], rtol=0, atol=1e-6)
        assert len(table) == design["explained_N"]
        assert not table.duplicated(["TimeIndex", "PixelIndex"]).any()
        np.testing.assert_array_equal(observed, arrays["observed"][table.TimeIndex, table.EntityIndex])
        np.testing.assert_array_equal(table.PrecipitationBin.to_numpy(), np.asarray(c.BIN_LABELS)[c.bin_id(observed)])
        means, scales = c.load_scaler(direction)
        np.testing.assert_array_equal(x, c.build_x(arrays, table.TimeIndex, table.EntityIndex, means, scales, direction))
        bg = c.build_x(arrays, background.TimeIndex, background.EntityIndex, means, scales, direction, "background")
        if direction == "backcast":
            first_year = background.Year.to_numpy() == 2010
            assert np.all(bg[first_year, :12] == 0)
        np.testing.assert_allclose(residual, predicted - baseline - phi.sum(axis=(1, 2), dtype=np.float64), atol=1e-9)
        net = phi.sum(axis=1, dtype=np.float64)
        for filename, names, selected in [("all_input_shap_importance.csv", c.FEATURES, net),
                                           ("global_shap_importance.csv", c.CORE, net[:, :8]),
                                           ("current_step_shap_importance.csv", c.CORE, phi[:, -1, :8])]:
            expected = np.average(np.abs(selected), weights=weights, axis=0)
            saved = pd.read_csv(out / "tables" / filename).set_index("Feature").loc[names]
            np.testing.assert_allclose(expected, saved.MeanAbsSHAP, rtol=1e-10, atol=1e-10)
            assert np.isclose(saved.RelativeImportance.sum(), 1)
        for prefix, column, groups in [("season", "Season", list(c.SEASONS)),
                                       ("region", "ClimateGroup", list(range(1, 7))),
                                       ("precip_bin", "PrecipitationBin", c.BIN_LABELS)]:
            relative = pd.read_csv(out / "tables" / f"{prefix}_shap_relative_importance.csv").set_index(column)
            assert list(relative.index) == groups
            assert np.allclose(relative[c.CORE].sum(axis=1), 1)
            for group in groups:
                choose = table[column].to_numpy() == group
                expected = np.average(np.abs(net[choose, :8]), axis=0, weights=weights[choose])
                expected /= expected.sum()
                np.testing.assert_allclose(expected, relative.loc[group, c.CORE].to_numpy(dtype=float), rtol=1e-10, atol=1e-10)
        top4 = (out / "top4_features.txt").read_text(encoding="utf-8").split()
        assert len(top4) == 4 and set(top4).issubset(c.CORE)
        required = ["all_input_shap_importance_bar.png", "global_shap_importance_bar.png", "global_shap_beeswarm.png",
                    "current_step_shap_beeswarm.png", "ordinary_precip_shap_beeswarm.png", "heavy_precip_shap_beeswarm.png",
                    "season_shap_relative_heatmap.png", "region_shap_relative_heatmap.png", "precip_bin_shap_relative_heatmap.png",
                    "time_feature_shap_heatmap.png", "time_step_shap_importance.png", "precip_bin_importance_transition.png",
                    "precip_bin_top4_importance_transition.png"]
        required += [f"{prefix}_{feature}.png" for feature in top4 for prefix in ["dependence", "seasonal_dependence"]]
        for name in required:
            path = out / "figures" / name
            assert path.is_file() and path.stat().st_size > 10000
            with Image.open(path) as image:
                assert all(abs(dpi - 300) < 1 for dpi in image.info.get("dpi", (0, 0)))
                image.verify()
        record = {"Direction": direction, "Success": True, "SHAPSampleN": len(table),
                  "PopulationN": design["test_population_N"], "BackgroundN": len(background),
                  "RequiredFigures": len(required), "FullTimeFeatureSHAPPreserved": True,
                  "WeightsAndObservedBinsVerified": True, "NormalizationVerified": True,
                  "CurrentTargetMasked": True, "OriginalArtifactsUnchanged": True}
        records.append(record)
        c.write_json(out / "result_verification.json", record)
        print(json.dumps(record), flush=True)
    compare = pd.read_csv(c.ROOT / "comparison" / "tables" / "global_importance_comparison.csv")
    assert len(compare) == 8 and set(compare.Feature) == set(c.CORE)
    assert np.isclose(compare.Forward_RelativeImportance.sum(), 1) and np.isclose(compare.Backcast_RelativeImportance.sum(), 1)
    images = list(c.ROOT.rglob("*.png"))
    assert len(images) == 48, len(images)
    pd.DataFrame(records).to_csv(c.ROOT / "summary" / "result_verification.csv", index=False)
    c.write_json(c.ROOT / "summary" / "final_verification.json", {
        "success": True, "completed_directions": ["forward", "backcast"], "png_files": len(images),
        "no_model_refit": True, "source_artifacts_unchanged": snapshot == c.source_hashes(),
        "raw_expected_gradient_residuals_retained": True,
        "interpretation_limit": "Approximate model contributions; not physical causation; mm assumes source preprocessing."})
    index_path = c.ROOT / "summary" / "result_index.csv"
    index = [{"Section": path.relative_to(c.ROOT).parts[0], "ResultType": path.suffix.lower(),
              "File": str(path), "Bytes": path.stat().st_size} for path in c.ROOT.rglob("*")
             if path.is_file() and path != index_path and "__pycache__" not in str(path)]
    pd.DataFrame(index).to_csv(index_path, index=False)
    print(f"ALL RESULTS VERIFIED: {len(images)} PNGs, original models unchanged", flush=True)


if __name__ == "__main__":
    main()
