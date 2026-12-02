# 实验源码索引

六个主实验分为 GPM、ERA5 和站点三个降水目标，各有正向和回溯两套时间划分。保存的原实验脚本位于 `original/`。GPM 两组训练脚本和共用模型定义与当时 SHAP 档案记录的 SHA-256 一致。 [逐文件校验值](original-sha256.csv)

| 实验或分析 | 主要源码入口 |
|---|---|
| GPM 正向训练 | [训练与预测](original/项目1/train_cnn_lstm_gpm_full_basin_2000_2019.py) · [共享网络和气象输入](original/项目1/train_cnn_lstm_era5_target_2001_2020.py) |
| GPM 回溯训练 | [反向年代划分与可用历史处理](original/项目1/train_cnn_lstm_gpm_full_basin_backcast_2010_2019.py) |
| ERA5 正向、回溯及初版站点模型 | [按目标和方向运行](original/项目1/cnn_lstm_unified_2000_2019_20261025/scripts/run_experiment.py) · [样本与时间边界](original/项目1/cnn_lstm_unified_2000_2019_20261025/scripts/common.py) · [边界规则测试](original/项目1/cnn_lstm_unified_2000_2019_20261025/scripts/test_pipeline.py) |
| 站点修订版正向、回溯 | [重建月标签](original/可解释性ai降水估测/outputs/站点标签修正与SHAP复算_20261120/repair.py) · [调用共享训练与 SHAP 管线](original/可解释性ai降水估测/outputs/站点标签修正与SHAP复算_20261120/station.py) |
| GPM 的期望梯度 SHAP | [计算逐样本归因](original/项目1/gpm_forward_backcast_shap_2000_2019_20261026/scripts/run_shap.py) · [归因汇总](original/项目1/gpm_forward_backcast_shap_2000_2019_20261026/scripts/summarize_shap.py) |
| 六组 SHAP 汇总 | [冻结权重与复用核对](original/可解释性ai降水估测/output/shap_six_experiments_2000_2019_20261107/scripts/common.py) · [计算入口](original/可解释性ai降水估测/output/shap_six_experiments_2000_2019_20261107/scripts/compute_shap.py) · [分组汇总与出图](original/可解释性ai降水估测/output/shap_six_experiments_2000_2019_20261107/scripts/make_figures.py) |
| 修订后的共同站点配对对照 | [同站点、同历史的配对训练](original/可解释性ai降水估测/outputs/站点标签修正与SHAP复算_20261120/paired/run_control.py) · [汇总与配对差值](original/可解释性ai降水估测/outputs/站点标签修正与SHAP复算_20261120/summarize.py) |
| 专题分析与复核 | [水汽消融和跨月抵消](original/可解释性ai降水估测/outputs/水汽归因三项分析_20261123) · [降水资料差异](original/可解释性ai降水估测/outputs/降水资料差异诊断_20261124) · [权重回放与输入核验](original/可解释性ai降水估测/outputs/实验复核_20261119) |

## 数据路径与运行环境

`original/` 保留了原始 Python 脚本的字节内容及两棵项目目录的结构。其中若干脚本直接读取原机的 Windows 绝对路径；移到新机器时，需要在运行副本里映射气象月栅格、GPM 月降水、ERA5 月降水、站点日值、流域边界、气候分区图和结果目录。历史代码中的 `cnn_lstm_unified_2000_2019_20261025` 对应归档内的 `ERA5、站点实验结果`。早期的 GPM 权重目录对应归档中的 `GPM正向实验结果` 和 `GPM回溯实验结果`。按原始脚本哈希核验时，请保留原件。

主模型使用 TensorFlow 2.20.0、Keras 3.12.0，逐样本期望梯度使用 SHAP 0.50.0。归档分析使用 NumPy 2.1.2、pandas 2.3.3、rasterio 1.4.4、GeoPandas 1.1.1。共同站点对照与 GPM 当月交互重放使用 PyTorch 2.8.0；当前 GPM 交互计算程序使用 CUDA。仓库根目录的轻量依赖仅用于重绘汇总图。

## 用冻结权重复算 GPM 图件

`gpm_plots/` 保存本次 GPM 图册使用的计算和绘图程序，输入地址可通过环境变量指定。完整归档中需有 `01_模型与预测` 和 `02_SHAP图表` 两个子目录。以下命令在仓库根目录的 PowerShell 运行。将第一行改成自己的归档目录。

```powershell
$env:YANGTZE_BUNDLE = 'D:/实验结果/六组实验结果汇总_20261202'
$env:YANGTZE_WORK = Join-Path (Get-Location) '.work/gpm-plots'
python src/gpm_plots/compute_full.py forward backcast
python src/gpm_plots/cross.py
python src/gpm_plots/figs.py
python scripts/extract_results.py --bundle "$env:YANGTZE_BUNDLE" --gpm-work "$env:YANGTZE_WORK"
python scripts/plot_summary.py
```

`compute_full.py` 使用两个方向各自的全部解释样本与全部 256 条背景，计算当月八变量的交互和二维部分依赖。`cross.py` 用原 TensorFlow 权重交叉校验混合输入上的预测。`figs.py` 读取归档的 13 个月期望梯度和新计算的当月交互，导出每个方向的 25 张图及其图册。中文图件在原实验环境使用微软雅黑字体。 [交互计算](gpm_plots/compute_full.py) · [模型回放核验](gpm_plots/cross.py) · [单变量及分组图](gpm_plots/figs.py)

## 汇总表字段

- `test_metrics.csv` 的 `test_n` 为有效测试格点月或站点月数，`bias_mm` 为模型预测减对应参考雨量。
- `moisture_ratios.csv` 提供 tcwv、d2m 三种口径的平均幅度及两者之比。 `feature_importance.csv` 的百分比以共同八变量的净贡献幅度之和为分母。
- `paired_differences.csv` 的三个数值列均为 GPM 比值减 ERA5 比值；`history` 表示两模型共用的历史降水设置。
- `gpm_interactions.csv` 的 `mean_abs_pair_mm` 为完整成对交互项 2Φij 的加权平均绝对值，单位为 mm。
