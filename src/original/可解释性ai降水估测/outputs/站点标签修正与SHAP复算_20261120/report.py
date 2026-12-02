from pathlib import Path
import html
import numpy as np
import pandas as pd
from repair import OUT
from summarize import DIRS, METHODS, read

def frame(name):
    return pd.read_csv(OUT/(name+".csv"))
def table(df):
    return df.to_html(index=False, border=0, float_format=lambda x:f"{x:.3f}")
def link(name,label=None):
    return '<a href="'+html.escape(name,quote=True)+'">'+html.escape(label or name)+'</a>'
def labels(df):
    return df.replace({"direction":DIRS,"product":{"gpm":"GPM","era5":"ERA5","station":"站点"},"history":{"none":"无历史降水","gpm":"统一 GPM 历史","era5":"统一 ERA5 历史"}}).rename(columns={"direction":"方向","product":"目标资料","history":"历史输入","version":"版本","subset":"评价范围","explained_n":"归因样本数","net":"跨月净幅度","gross":"逐月绝对幅度之和","current":"仅目标月","n":"测试样本数","MAE":"MAE（mm）","RMSE":"RMSE（mm）","Bias":"偏差（mm）"})
def generate():
    all_shap=frame("主实验_三种口径并列")
    main=all_shap[(all_shap["product"]!="station")|(all_shap.version=="修订后")]
    errors=frame("站点评分_原集与相同测试行")
    deltas=frame("共同站点_GPM减ERA5_18组配对差")
    contrast=deltas.melt(id_vars=["direction","history","seed"],var_name="method",value_name="delta")
    ranges=contrast.groupby(["direction","history","method"],sort=False).delta.agg(["min","mean","max","size"]).reset_index()
    def describe_range(row):
        return f"{row['mean']:.3f} [{row['min']:.3f}, {row['max']:.3f}]"
    ranges["三种子差值"]=ranges.apply(describe_range,axis=1)
    wide=ranges.pivot(index=["direction","history"],columns="method",values="三种子差值")[METHODS].reset_index()
    counts=frame("站点训练与测试样本数")
    sens=frame("共同样本质控敏感性")
    replay=frame("站点两模型_全测试集权重回放")
    controls=frame("共同站点42模型_权重回放及归因核验")
    sites=frame("共同站点各气候区覆盖")
    qc=[{"方向":cn,**{k:read(OUT/"shap"/("station_"+dr)/"quality_report.json")[k] for k in ["explained_N","weighted_additivity_MAE","core8_importance_spearman","current_target_SHAP_max_abs"]}} for dr,cn in DIRS.items()]
    qc=pd.DataFrame(qc).rename(columns={"explained_N":"归因样本数","weighted_additivity_MAE":"加权加和残差 MAE（mm）","core8_importance_spearman":"抽数加密后八变量排序相关","current_target_SHAP_max_abs":"当月降水输入最大绝对归因"})
    affected=pd.read_csv(OUT/"标签修订明细.csv")
    ledger=pd.read_csv(OUT/"标签逐月核对.csv.gz")
    masks={"整月缺测":ledger.StationID.eq(56449)&ledger.Date.eq("2008-02-01"),
           "完整观测为零":ledger.new_mm.eq(0)&ledger.qc0.eq(ledger.expected_days)&ledger.trace32700.eq(0),
           "记录少一天":ledger.days.eq(ledger.expected_days-1)&ledger.missing32766.eq(0)&ledger.qc_other.eq(0),
           "保留但标记 QC9":ledger.new_mm.gt(0)&ledger.qc9.eq(ledger.expected_days)}
    examples=pd.DataFrame([{**ledger.loc[m,["StationID","Date","expected_days","days","valid","missing32766","old_mm","new_mm"]].iloc[0].to_dict(),"情形":name} for name,m in masks.items()])
    examples=examples[["情形","StationID","Date","expected_days","days","valid","missing32766","old_mm","new_mm"]].rename(columns={"StationID":"站号","Date":"月份","expected_days":"应有日","days":"实有日","valid":"合格日","missing32766":"缺测码日数","old_mm":"旧值 mm","new_mm":"新值 mm"})
    examples["月份"]=examples["月份"].str[:7]
    examples["新值 mm"]=examples["新值 mm"].map(lambda v:"缺测" if pd.isna(v) else f"{v:.1f}")
    reasons=[("含明确缺测码",len(affected[affected.missing32766.gt(0)])),("其余月份中，日历日或记录数不完整",len(affected[affected.missing32766.eq(0)&((affected.days!=affected.expected_days)|(affected.records!=affected.expected_days))])),("其余月份中，仅因日质量码被排除",len(affected[affected.missing32766.eq(0)&affected.days.eq(affected.expected_days)&affected.records.eq(affected.expected_days)]))]
    assert sum(n for _,n in reasons)==642
    min_delta=contrast.delta.min()
    positives=int(contrast.delta.gt(0).sum())
    sitestr="，".join(f"{name} {n} 个" for name,n in reasons)
    marker=f"{positives} / {len(contrast)}"
    paths=["标签修订明细.csv","标签逐月核对.csv.gz","共同站点去留.csv","独立复算逐月检查.csv","逐月日质量码分布.csv","站点训练与测试样本数.csv","站点评分_原集与相同测试行.csv","主实验_三种口径并列.csv","主实验_八变量贡献.csv","共同站点42模型_三种口径并列.csv","共同站点42模型_八变量贡献.csv","共同站点_GPM减ERA5_18组配对差.csv","共同站点42模型_同站评分.csv","站点两模型_全测试集权重回放.csv","共同站点42模型_权重回放及归因核验.csv","六组实验_三种SHAP口径.pdf"]
    ref='https://www.cma.gov.cn/zfxxgk/gknr/flfgbz/bz/202209/P020220921544874991798.pdf'
    html_text=f"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>站点降水标签修订、模型复算与归因对照</title>
<style>
body{{font:16px/1.72 "Microsoft YaHei",sans-serif;color:#18353d;max-width:980px;margin:auto;padding:30px 22px}}h1,h2,h3{{line-height:1.4;color:#124853}} h1{{font-size:1.9rem}}h2{{margin-top:2em;border-bottom:1px solid #bacaca;padding-bottom:.25em}}table{{width:100%;border-collapse:collapse;font-size:.88rem;font-variant-numeric:tabular-nums;margin:1em 0 1.4em}}td,th{{border-bottom:1px solid #d9e5e4;text-align:right;padding:5px}}th{{background:#eaf3f3}}td:first-child,th:first-child{{text-align:left}}img{{display:block;width:100%;height:auto}}a{{color:#006a71}}li{{margin-bottom:.28em}}@media print{{body{{max-width:none;font-size:11pt}}table,img,tr{{break-inside:avoid}}h2,h3{{break-after:avoid}}}}
</style><main><h1>站点降水标签修订、模型复算与归因对照</h1>
<p>研究范围为长江流域 2000—2019 年月降水。此次从日观测重建了站点月标签，重新拟合两组站点主模型和 42 个共同站点对照模型，并用三种时间汇总方法复核了水汽归因。四个全流域格点主模型沿用已核验的原始归因张量。</p>
<h2>一、怎样确认缺测月份已经处理好</h2>
<p>按站号、年月匹配每一个原有站点月，保留原站址所在网格和原有效观测范围。读取第 10 列“20–20 时累计降水量”，按文件记录日归月，并配对第 13 列质量码。每日整数以 0.1 mm 为单位。先识别缺测 32766 和微量 32700，微量按 0 mm 参与累加并单独计数。按档案说明解码雪、雨雪混合、雾露霜等带前缀记录，沿用原观测累计定义。</p>
<p>主分析要求每个日历日恰好一条可解码日值，且质量码为 0 或 9。质量码 9 在相应气象行业标准中表示未作质量控制，此次保留有观测数值的此类记录，并单列筛选结果。数据里实际出现的其他码为 1、2、8。这个保留规则是本次研究的选择。{link(ref,"质量码参照标准 QX/T 119—2010")}</p>
<p>旧标签有 172,229 个站点月，新标签保留 171,587 个。642 个转为缺测，涉及 {affected.StationID.nunique()} 个站号。按以下优先顺序互斥计数。{sitestr}。66 个整月缺测的旧标签均为零。例如 56449 站 2008 年 2 月，29 天全部为 32766，该月修订为缺测。保留月份在存档数值精度上与旧标签完全一致。另一个解码程序逐月独立求和，核对了 240 个月，并检查降水历史通道、气象输入和站址索引。</p>
<h3>自己核对四条观测</h3>{table(examples)}<p>共有 1,689 个完整站点月的降水仍为 0 mm，其中含微量按零累计的月份。</p><p>共同站点要求二十年里每个月都通过规则，因此少量坏月份也会使一个站退出全时段对照。原来 257 站，本次保留 163 站，共 39,120 个站点月。原 257 站中若只排除出现 32766 的站，仍会保留缺少日记录的月份。下表展示完整性与质控要求各自的影响。主分析的保留月份中有 9,391 个含质量码 9，其中 8,572 个在 2019 年。</p>
{table(sens)}<p>共同站点的六个气候区均有保留观测。各区原有与保留站数如下。站点减少会改变空间代表性。</p>{table(sites.rename(columns={"size":"原站数","sum":"保留站数"}))}
<h2>二、标签修订怎样影响训练和测试</h2>
<p>站点主模型沿用原模型结构、训练设置及随机种子（选轮次 42，最终拟合 43）。在各自训练年代内使用前八年拟合、后两年选择轮次，再用完整十年重新拟合。正向测试 2010—2019 年，回溯测试 2000—2009 年。输入含前 12 个月的已观测降水和当月气象信息，当月降水被屏蔽。一个新标记的缺测月会影响当月目标，还可能让随后 12 个月缺少所需历史。</p>
{table(labels(counts[["direction","version","selection","validation","train","test","SelectedEpoch"]]).rename(columns={"selection":"内部拟合","validation":"内部验证","train":"最终拟合","test":"测试","SelectedEpoch":"选中轮次"}))}
<p>以下分别比较原、新各自完整测试集和双方共有的站点月。共有行上的误差都用同一份修订后观测评分。低雨量与高雨量按观测分组。最后一组额外要求目标和实际历史月份都无质量码 9，只检验测试表现的敏感性。RMSE 与 MAE 越小表示误差越小，偏差等于预测减观测。</p>
{table(labels(errors[["direction","subset","version","n","RMSE","MAE","Bias","R2"]]))}
<p>两组站点模型均从最终权重重新计算了整个测试集的预测，与存档预测的最大绝对差为 {replay.max_abs_mm.max():.6f} mm。每组的预测文件还核对了样本索引、观测、全体评分和季节评分。</p>
<h2>三、同一份 SHAP 值为什么会得到三个答案</h2>
<p>每条测试记录、每个输入变量都有 13 个时间步的带符号归因。跨月净幅度先把 13 步带符号相加，再取绝对值。逐月绝对幅度之和先对每一步取绝对值，再相加。仅目标月只计算最后一步的绝对值。例如同一变量三个时间步分别为 +3、−2、+1 mm，三个口径分别得到 2、6、1 mm。随后才对测试样本求均值。六组主实验使用分层抽样设计权重，共同站点对照各月等量抽站并等权汇总。</p>
<p>下表给出整层水汽（tcwv）与 2 m 露点（d2m）的平均归因幅度之比 R。R 大于 1 表示在该口径下，整层水汽的幅度更大。八变量百分比另以八个共同气象变量的幅度和为分母。“仅目标月”仍然解释同一套有历史输入的时序模型。</p>
{table(labels(main[["direction","product","explained_n",*METHODS]]))}
<img src="六组实验_三种SHAP口径.png" alt="正向与回溯下三种时间汇总口径的 tcwv/d2m 比值">
<h3>站点版本对照与数值检查</h3>
{table(labels(all_shap[all_shap["product"]=="station"][["direction","version","explained_n",*METHODS]]))}
<p>新站点归因沿用原分层设计，每组从最终训练集取 256 条背景序列，每条待解释样本计算 1,024 次期望梯度抽样。另选 96 条，以 4,096 次抽样复核。设计权重还原各分层在该版测试总体中的占比。新旧站点归因同时受到模型重新拟合和有效测试总体变化的影响。</p>{table(qc)}
<h3>在完全相同的 163 站比较三个降水来源</h3>
<p>无降水历史的实验含三个目标、两个方向、三个配对种子，共 18 个模型。另有两种统一降水历史输入，每种比较 GPM 与 ERA5 两个目标，共 24 个模型。模型结构和变量在每个对照内一致。每个模型均完整测试 19,560 个站点月，对分布在全部测试月份的 1,440 条记录做归因。每方向各目标使用相同抽样行，共用 48 条背景，采用 8 点数值积分，在 96 条样本上加密至 16 点。</p>
<p>先在同一方向、历史输入和随机种子下计算 GPM 的 R 减 ERA5 的 R，再报告三个种子的均值及 [最小值，最大值]。三种子范围反映此次训练重复间的差异。正值表示 GPM 目标模型的归因比更高。54 项“配对 × 口径”中正值占 {marker}，最小差值为 {min_delta:.3f}。</p>
{table(labels(wide))}<p>42 组各自回放了 128 条测试预测，最大差为 {controls.replay_max_abs_mm.max():.6f} mm。各模型归因和与“预测减背景均值”之间的平均绝对残差范围为 {controls.shap_residual_MAE_mm.min():.2f}—{controls.shap_residual_MAE_mm.max():.2f} mm。</p>
<h2>论文中可以怎样表述</h2>
<p>在两种年代方向下，原全流域 GPM 目标模型的 tcwv/d2m 归因比在三种汇总口径下均高于 ERA5 目标模型。GPM 自身的比值会因跨月抵消方式不同而跨过 1。163 站共同样本结果应连同上表按历史输入和方向报告。站点模型的估测精度和水汽归因采用本次修订值，质量码 9 的处理及完整站点筛选写入资料与局限性部分。这些比值解释模型在给定输入和背景下怎样使用湿度信息。真实降水过程的因果作用、无站资料地区的表现和提前预报能力需要另行验证。</p>
<h2>数据与复算入口</h2><ul>{''.join('<li>'+link(n)+'</li>' for n in paths)}</ul>
<p>本机脚本及顺序为 {link("repair.py","重建站点标签")}、{link("check_labels.py","独立检查日值与输入")}、{link("jobs.py","站点与共同站点训练、归因")}、{link("verify_models.py","从权重回放预测")}、{link("summarize.py","汇总三种口径及评分")}、{link("report.py","生成本报告")}。站点新模型在 unified，归因张量在 shap，对照模型和积分归因在 paired。</p><p>本机可在本目录依次运行下列命令。新一轮更换质控规则时，请复制脚本到新的同级结果目录，让新权重与新输入对应。下列两条训练命令也可以分开运行。</p><pre> E:/PYTHON/python.exe repair.py
 E:/PYTHON/python.exe check_labels.py
 E:/PYTHON/python.exe jobs.py station
 E:/PYTHON/python.exe jobs.py paired
 E:/PYTHON/python.exe verify_models.py station
 E:/PYTHON/python.exe verify_models.py paired
 E:/PYTHON/python.exe summarize.py
 E:/PYTHON/python.exe report.py</pre>
</main></html>"""
    (OUT/"复算报告.html").write_text(html_text,encoding="utf-8")
if __name__=="__main__":
    generate()
