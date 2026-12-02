"""Extract aggregate results for the six published experiments from the desktop bundle."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCTS = ("gpm", "era5", "station")
DIRECTIONS = {
    "forward": ("正向", "2000-2009", "2010-2019"),
    "backcast": ("回溯", "2010-2019", "2000-2009"),
}
FEATURES = {"tcwv", "d2m", "t2m", "sh850", "rh850", "omega500", "u850", "msl"}


def read_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def model_directory(root, product, direction):
    label = DIRECTIONS[direction][0]
    if product == "gpm":
        return root / f"GPM{label}实验结果"
    if product == "era5":
        return root / "ERA5、站点实验结果" / f"ERA5{label}实验结果"
    return root / "站点标签修正与SHAP复算_20261120" / "unified" / f"station_{direction}"


def extract(bundle: Path, output: Path):
    models = bundle / "01_模型与预测"
    data = bundle / "02_SHAP图表" / "六组SHAP图表汇总_20261130" / "data"
    corrected = models / "站点标签修正与SHAP复算_20261120"
    all_ratios = [
        row
        for row in read_rows(data / "summary/tables/six_ratios.csv")
        if row["Grouping"] == "All" and row["Group"] == "All"
    ]
    ratios = {row["Experiment"]: row for row in all_ratios}
    audited = {
        (r["product"], r["direction"]): r
        for r in read_rows(corrected / "主实验_三种口径并列.csv")
        if r["version"] == ("修订后" if r["product"] == "station" else "原归档")
    }
    scores, water, importance = [], [], []
    for product in PRODUCTS:
        for direction, (_, train, test) in DIRECTIONS.items():
            run = product + "_" + direction
            (record,) = read_rows(
                model_directory(models, product, direction) / "overall_test_metrics.csv"
            )
            scores.append(
                dict(
                    product=product,
                    direction=direction,
                    train=train,
                    test=test,
                    test_n=record["N"],
                    r2=record["R2"],
                    rmse_mm=record["RMSE_mm"],
                    mae_mm=record["MAE_mm"],
                    bias_mm=record["Bias_mm"],
                    pearson_r=record["Pearson_r"],
                )
            )
            wr = ratios[run]
            row = dict(
                product=product, direction=direction, explained_n=wr["ExplainedN"]
            )
            for method in ("net", "gross", "current"):
                a, b = wr[method + "_tcwv_mm"], wr[method + "_d2m_mm"]
                value = float(wr[method + "_ratio"])
                if (
                    abs(float(a) / float(b) - value) > 1e-6
                    or abs(value - float(audited[product, direction][method])) > 1e-6
                ):
                    raise ValueError(
                        f"Inconsistent moisture attribution for {run} / {method}"
                    )
                row.update(
                    {
                        method + "_tcwv_mm": a,
                        method + "_d2m_mm": b,
                        method + "_ratio": wr[method + "_ratio"],
                    }
                )
            water.append(row)
            values = read_rows(data / run / "tables/global_shap_importance.csv")
            if {r["Feature"] for r in values} != FEATURES or abs(
                sum(float(r["RelativeImportance"]) for r in values) - 1
            ) > 1e-6:
                raise ValueError(f"Unrecognized feature importance for {run}")
            for r in sorted(values, key=lambda entry: int(entry["Rank"])):
                importance.append(
                    dict(
                        product=product,
                        direction=direction,
                        feature=r["Feature"],
                        rank=r["Rank"],
                        mean_abs_net_mm=r["MeanAbsSHAP"],
                        core8_share_pct=f"{100 * float(r['RelativeImportance']):.9f}",
                    )
                )
    paired = read_rows(corrected / "共同站点_GPM减ERA5_18组配对差.csv")
    if len(paired) != 18:
        raise ValueError("Expected 18 paired comparisons")
    output.mkdir(parents=True, exist_ok=True)
    for name, records in [
        ("test_metrics", scores),
        ("moisture_ratios", water),
        ("feature_importance", importance),
        ("paired_differences", paired),
    ]:
        write_rows(output / (name + ".csv"), records)


def extract_interactions(work: Path, output: Path):
    from itertools import combinations
    import numpy as np

    names = ("omega500", "tcwv", "t2m", "sh850", "rh850", "u850", "d2m", "msl")
    rows = []
    for direction in DIRECTIONS:
        with np.load(work / f"int_full_{direction}.npz", allow_pickle=False) as data:
            matrix, weights = data["matrix"], data["weights"]
            if matrix.shape != (len(weights), 8, 8) or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid interaction matrix for {direction}")
            for i, j in combinations(range(8), 2):
                score = np.average(abs(2 * matrix[:, i, j]), weights=weights)
                rows.append(
                    dict(
                        direction=direction,
                        feature1=names[i],
                        feature2=names[j],
                        explained_n=len(weights),
                        mean_abs_pair_mm=f"{score:.9f}",
                    )
                )
    write_rows(output / "gpm_interactions.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", required=True, type=Path, help="Extracted six-experiment archive"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--gpm-work",
        type=Path,
        help="Optional directory with int_full_{direction}.npz from compute_full.py",
    )
    args = parser.parse_args()
    extract(args.bundle, args.output)
    if args.gpm_work:
        extract_interactions(args.gpm_work, args.output)
