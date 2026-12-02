"""Expose the station-coordinate precision difference from the old pipeline."""

import numpy as np
import pandas as pd

import common as c


def main():
    data = c.prepare_dataset("station")
    table = data.sites.copy()
    rows, cols = c.rowcol(data.reference["affine"],
                         table.Longitude.to_numpy(dtype=np.float32),
                         table.Latitude.to_numpy(dtype=np.float32))
    table["Float64_GridRow"] = table.GridRow
    table["Float64_GridCol"] = table.GridCol
    table["Float32_GridRow"] = rows
    table["Float32_GridCol"] = cols
    table["ContainingCellDiffers"] = (table.GridRow != rows) | (table.GridCol != cols)
    directory = c.ROOT / "summary"
    directory.mkdir(exist_ok=True)
    table.to_csv(directory / "station_coordinate_precision_comparison.csv", index=False)
    c.write_json(directory / "station_coordinate_precision_note.json", {
        "new_station_coordinate_dtype": "float64", "old_station_coordinate_dtype": "float32",
        "site_positions_checked": len(table),
        "site_positions_with_different_containing_cell": int(table.ContainingCellDiffers.sum()),
        "comparison_scope": "Current 969 site median coordinates; not a complete re-execution of old site grouping",
        "interpretation": "An additional preprocessing difference, not a hyperparameter change. Both new temporal directions use identical float64 positions. Do not attribute old-vs-new scores only to dates or study mask.",
    })
    print(f"Coordinate precision difference documented: {int(table.ContainingCellDiffers.sum())}/{len(table)} site positions.")


if __name__ == "__main__":
    main()
