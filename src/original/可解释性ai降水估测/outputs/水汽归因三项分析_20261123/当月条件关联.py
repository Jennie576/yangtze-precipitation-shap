"""163 个共同站点的当月条件关联。系数单位为 mm/站点同历月气象标准差。"""
from pathlib import Path
import csv
import numpy as np

out = Path(__file__).resolve().parent
source = out.parent / "站点标签修正与SHAP复算_20261120" / "paired" / "paired_data.npz"
with np.load(source) as data:
    weather = data["weather"].astype(float).reshape(20, 12, 163, 8)
    precip = data["target"].astype(float).reshape(20, 12, 163, 3)
names = ["omega500", "tcwv", "t2m", "sh850", "rh850", "u850", "d2m", "msl"]
targets = ["GPM", "ERA5", "站点"]
rows = []
for omitted in [None, *range(20)]:
    take = np.arange(20) != omitted if omitted is not None else np.ones(20, dtype=bool)
    x, y = weather[take], precip[take]
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    anomaly = (y - y.mean(axis=0)).reshape(-1, 3)
    for design, columns in [("三项气象变量", [1, 6, 0]), ("八项气象变量", list(range(8)))]:
        predictors = z[..., columns].reshape(-1, len(columns))
        coefs, _, rank, _ = np.linalg.lstsq(predictors, anomaly, rcond=None)
        assert rank == len(columns)
        for j, target in enumerate(targets):
            rows.append(["全部年份" if omitted is None else 2000 + omitted, design, target,
                         coefs[columns.index(1), j], coefs[columns.index(6), j]])
with (out / "当月条件关联_水汽和露点.csv").open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["剔除年份", "解释变量", "目标", "整层水汽斜率", "露点斜率"])
    writer.writerows(rows)
