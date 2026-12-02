"""Resolve archived model inputs and local plot outputs."""

import os
from pathlib import Path

bundle = Path(os.environ.get("YANGTZE_BUNDLE", ".")).expanduser().resolve()
DATA = bundle / "02_SHAP图表" / "六组SHAP图表汇总_20261130" / "data"
MODELS = bundle / "01_模型与预测"
WORK = (
    Path(
        os.environ.get(
            "YANGTZE_WORK", Path(__file__).resolve().parents[2] / ".work" / "gpm-plots"
        )
    )
    .expanduser()
    .resolve()
)
if not (DATA / "gpm_forward" / "audit" / "complete_shap_data.npz").is_file():
    raise FileNotFoundError(
        "请将 YANGTZE_BUNDLE 指向已解压且包含 01_模型与预测 和 02_SHAP图表 的目录。"
    )
