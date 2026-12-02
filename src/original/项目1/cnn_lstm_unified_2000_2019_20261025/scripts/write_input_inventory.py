"""Record the exact source files and original script hashes for reproducibility."""

import hashlib
from pathlib import Path

import pandas as pd

import common as c


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main():
    rows = []
    for feature, directory in {"ERA5_target_and_history": c.base.DEFAULT_TARGET_DIR,
                                **c.base.INPUT_DIRS, **c.enhanced.EXTRA_DYNAMIC_DIRS}.items():
        files = c.base.index_monthly_files(directory, feature)
        c.require_dates(files, feature)
        for date in c.DATES:
            path = files[date]
            rows.append({"Role": feature, "Month": date.strftime("%Y-%m"),
                         "File": str(path), "Bytes": path.stat().st_size})
    files = c.station.index_station_files(c.station.DEFAULT_STATION_DIR, c.DATES)
    for date, path in sorted(files.items()):
        if date in c.DATES:
            rows.append({"Role": "station_target_and_history", "Month": date.strftime("%Y-%m"),
                         "File": str(path), "Bytes": path.stat().st_size})
    for feature, filename in c.enhanced.STATIC_FILES.items():
        path = c.enhanced.DEFAULT_STATIC_DIR / filename
        rows.append({"Role": feature, "Month": "static", "File": str(path), "Bytes": path.stat().st_size})
    path = c.enhanced.DEFAULT_CLIMATE_GROUP_TIF
    rows.append({"Role": "station_climate_category_feature_only", "Month": "static",
                 "File": str(path), "Bytes": path.stat().st_size})
    for path in sorted(c.BOUNDARY.parent.glob(c.BOUNDARY.stem + ".*")):
        rows.append({"Role": "basin_boundary", "Month": "static", "File": str(path), "Bytes": path.stat().st_size})
    directory = c.ROOT / "summary"
    directory.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(directory / "input_file_inventory.csv", index=False)
    originals = [c.PROJECT / name for name in (
        "train_cnn_lstm_era5_target_2001_2020.py", "train_cnn_lstm_station_target_2001_2020.py",
        "train_cnn_lstm_station_enhanced_2001_2020.py")]
    hashes = [{"File": str(path), "SHA256": digest(path)} for path in originals]
    output = directory / "original_script_hashes.csv"
    if output.exists():
        previous = pd.read_csv(output)
        if not previous.equals(pd.DataFrame(hashes)):
            raise RuntimeError("An original source script changed since inventory creation")
    else:
        pd.DataFrame(hashes).to_csv(output, index=False)
    print(f"Recorded {len(rows)} source-file entries; original scripts hashed without modification.")


if __name__ == "__main__":
    main()
