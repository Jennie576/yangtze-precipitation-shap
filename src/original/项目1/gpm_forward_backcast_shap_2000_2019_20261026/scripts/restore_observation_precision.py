"""Recover exact source-float32 observations after CSV display round-tripping."""

import hashlib

import numpy as np
import pandas as pd

import common as c


def main():
    arrays, _ = c.prepare_data()
    rows = []
    for direction in c.MODELS:
        out = c.ROOT / direction
        for name in ["explain_samples.csv", "background_samples.csv"]:
            path = out / name
            table = pd.read_csv(path)
            canonical = arrays["observed"][table.TimeIndex, table.EntityIndex]
            np.testing.assert_array_equal(table.Observed.to_numpy().astype(np.float32), canonical)
            difference = float(np.max(np.abs(table.Observed.to_numpy() - canonical.astype(np.float64))))
            table["Observed"] = canonical.astype(np.float64)
            table.to_csv(path, index=False)
            rows.append({"Direction": direction, "File": str(path), "MaxCSVFloatDifference": difference})
        path = out / "raw" / "complete_shap_data.npz"
        with np.load(path) as saved:
            values = {name: saved[name] for name in saved.files}
        table = pd.read_csv(out / "explain_samples.csv")
        canonical = arrays["observed"][table.TimeIndex, table.EntityIndex]
        np.testing.assert_array_equal(values["observed"].astype(np.float32), canonical)
        shap_hash = hashlib.sha256(values["shap_values"].tobytes()).hexdigest()
        values["observed"] = canonical
        temporary = path.with_name("complete_shap_data.precision_check.npz")
        np.savez(temporary, **values)
        with np.load(temporary) as verified:
            assert hashlib.sha256(verified["shap_values"].tobytes()).hexdigest() == shap_hash
        temporary.replace(path)
        diagnostic = pd.read_csv(out / "additivity_diagnostics.csv")
        diagnostic["Observed"] = canonical.astype(np.float64)
        diagnostic.to_csv(out / "additivity_diagnostics.csv", index=False)
        rows.append({"Direction": direction, "File": str(path), "SHAPTensorUnchanged": True,
                     "SHAPSHA256": shap_hash, "ObservedMatchesSourceExactly": True})
    pd.DataFrame(rows).to_csv(c.ROOT / "summary" / "observation_precision_recovery.csv", index=False)
    print("Exact float32 source observations restored; SHAP tensors unchanged.")


if __name__ == "__main__":
    main()
