from analyze import OUT,DIRS,PRODUCTS,plt,pd,np,save
def frame(name):
    return pd.read_csv(OUT/(name+".csv"))
def table(d):
    return d.to_html(index=False,border=0,float_format=lambda x:f"{x:.2f}")
def output():
    times=frame("13步总量与抵消")
    steps=frame("13步带符号与绝对贡献")
    fig,axs=plt.subplots(2,3,figsize=(10,5.5),constrained_layout=True,sharex=True,sharey=True)
    for i,dr in enumerate(DIRS):
        for j,p in enumerate(PRODUCTS):
            ax=axs[i,j]
            for k,(var,c) in enumerate([("tcwv","#207b89"),("d2m","#b8633b")]):
                a=steps[(steps.direction==dr)&(steps["product"]==p)&(steps.variable==var)]
                ax.bar(a.lag+(k-.5)*.4,a.cancel_share_pct,width=.4,color=c,label=var)
            ax.set_title({"station":"站点"}.get(p,p.upper())+" "+{"forward":"正向","backcast":"回溯"}[dr]);ax.set_xticks([-12,-9,-6,-3,0])
            if j==0:ax.set_ylabel("该步占总抵消量（%）")
            if i==1:ax.set_xlabel("相对目标月的时间步")
    axs[0,0].legend();fig.savefig(OUT/"抵消来自哪些时间步.png",dpi=180);plt.close(fig)
    s=frame("分组配对差三种子汇总")
    err=frame("54次重训逐模型预测误差")
    sums=err.groupby(["direction","product","mode"])[["delta_rmse","delta_mae"]].mean()
    keys=["direction","product"]
    change=err.pivot(index=keys+["seed"],columns="mode",values="delta_rmse")
    diff=(change.drop_tcwv-change.drop_d2m).rename("drop_tcwv_minus_drop_d2m").reset_index()
    save(diff,"单删两变量的配对损失差")
    pivot_diff=diff.pivot(index=["direction","seed"],columns="product",values="drop_tcwv_minus_drop_d2m")
    pivot_diff["gpm_minus_era5"]=pivot_diff.gpm-pivot_diff.era5
    save(pivot_diff.reset_index(),"删变量两种目标的配对对照")
    ablation_text="。".join(f"{name} 的六组对照中，删整层水汽比删露点造成更大 RMSE 的有 {int((pivot_diff[p]>0).sum())} 组" for p,name in [("gpm","GPM"),("era5","ERA5"),("station","站点")])
    paired_positive=int((pivot_diff.gpm_minus_era5>0).sum())
    lab={"forward":"正向","backcast":"回溯","station":"站点","gpm":"GPM","era5":"ERA5"}
    t=times.pivot(index=["product","direction"],columns="variable",values=["cancel_pct","current_share"]).round(1)
    t.columns=["露点抵消 %","整层水汽抵消 %","露点当月占逐步幅度 %","整层水汽当月占逐步幅度 %"]
    t=t.reset_index().replace(lab).rename(columns={"product":"目标","direction":"方向"})
    sub=s[(s.history=="none")&s.group.isin(["season","rain","climate"])].copy()
    sub["估计"]=sub.apply(lambda r:f"{r.net_mean:.2f} [{r.net_min:.2f}, {r.net_max:.2f}]，n={r.n}",axis=1)
    pivot=sub.pivot(index=["group","level"],columns="direction",values="估计").reset_index().replace({"season":"季节","rain":"站点月降水（mm）","climate":"气候区","DJF":"冬季","MAM":"春季","JJA":"夏季","SON":"秋季","200-inf":"≥200"}).rename(columns={"group":"分组依据","level":"组别","forward":"正向","backcast":"回溯"})
    e=frame("删变量三种子结果")
    e["RMSE变化（mm）"]=e.apply(lambda r:f"{r.delta_rmse_mean:+.2f} [{r.delta_rmse_min:+.2f}, {r.delta_rmse_max:+.2f}]",axis=1)
    e["MAE变化（mm）"]=e.apply(lambda r:f"{r.delta_mae_mean:+.2f} [{r.delta_mae_min:+.2f}, {r.delta_mae_max:+.2f}]",axis=1)
    e=e[["direction","product","mode","RMSE变化（mm）","MAE变化（mm）"]].replace({**lab,"drop_tcwv":"删整层水汽","drop_d2m":"删露点","drop_both":"同时删除"}).rename(columns={"direction":"方向","product":"目标","mode":"重训方案"})
    links=["13步带符号与绝对贡献","当月与前一月方向核对","共同站点分组比值","分组配对差与逐年剔除","分组配对差三种子汇总","54次重训逐模型预测误差","删变量三种子结果","单删两变量的配对损失差","删变量两种目标的配对对照","季节和雨量样本数_forward","季节和雨量样本数_backcast"]
    all_links=" · ".join(f'<a href="{x}.csv">{x}</a>' for x in links)
    text=f"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><title>月降水模型的水汽归因与删变量验证</title><style>
    body{{max-width:1000px;margin:30px auto;padding:12px 22px;font:16px/1.7 'Microsoft YaHei',sans-serif;color:#18353d}}h1,h2{{color:#115664}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:6px;text-align:left;border-bottom:1px solid #cadcdd}}th{{background:#edf6f5}}img{{width:100%;margin:12px 0}}a{{color:#126977}}
    </style><h1>月降水模型的水汽归因与删变量验证</h1>
    <h2>一、原图的两根柱子怎样由 13 个月叠加得到</h2>
    <p>使用原格点主模型及修订后站点主模型的逐样本 SHAP 和分层抽样权重。每条序列包含前 12 个月和目标月。逐步幅度为各步绝对值之和，净幅度为带符号相加后取绝对值，两者对样本加权平均再计算比例。图一显示各时间步平均绝对归因，单位为模型月降水输出的 mm。不同面板的纵轴刻度分别设置。</p>
    <img src="13步归因幅度.png"><p>抵消率为 1 减去净幅度除以逐步幅度。为定位抵消来源，在每条样本中把抵消量归到与 13 步合计方向相反的步骤，分摊值为其幅度的两倍。合计恰为零时按各步绝对值分摊。这是一种明确的记账方式，时间步分摊之和等于总损失。图二以每个变量自身的总抵消量为分母。</p>
    <img src="抵消来自哪些时间步.png">{table(t)}
    <p>六组主模型中，露点在前一月的抵消分摊均为最高。GPM 回溯中，露点逐步幅度为 173.21 mm，净幅度为 37.13 mm。前一月占其总抵消分摊的 57.3%。直接把当月和前一月配对，在加权解释样本中两步露点归因异号的比例为 87.3%。仅相加这两步就产生 100.52 mm 的平均抵消。同期整层水汽的两步抵消为 5.47 mm。归因符号描述相对于解释背景的模型输出方向。</p>
    <h2>二、在什么样的站点月，GPM 和 ERA5 的比值差异更大</h2>
    <p>共同站点实验覆盖 163 站，每个方向从 120 个月各抽取 12 站，共 1,440 条归因记录。两个产品、同一方向各随机种子及历史方案使用相同抽样行。下表聚焦无历史降水的统一模型。每个分组内先分别计算两变量平均净归因幅度之比，再计算同种子的 GPM 比值减 ERA5 比值。表中为三个种子的均值及 [最小值，最大值]，n 为每个模型该组解释记录数。雨量采用同一份站点月观测，分组含下界不含上界。</p>
    <img src="季节与雨量分组.png">{table(pivot)}
    <p>无历史降水输入下，夏季和月雨量 ≥200 mm 组在各自分组中均获得两个方向最大的平均比值差。在三种历史输入、两种方向的六种配置中，高雨量组均居首，夏季在五种配置中居首。正向高雨量组的 171 条记录中有 120 条在夏季，回溯的 142 条中有 100 条在夏季。两项分组有约七成样本重叠（分母为高雨量组），应作为分别分组的结果解释。六个气候区的差值方向一致，排序随方向改变，气候区 6 每方向仅 23 条解释记录。对每个方向轮流剔除一个测试年、用剩下九年重新汇总，三种历史输入和三个种子中净比值差的最小值为 0.335。此项固定权重并改变解释样本。种子范围和剔除检查描述稳健性，不构成显著性检验。</p>
    <h2>三、拿走变量后，模型重新训练的预测误差</h2>
    <p>针对 163 站、无历史降水的统一模型，复用 18 个已核验的完整模型，另行训练 54 个模型。每次把所删变量全部 13 步的标准化输入固定为零，训练、验证、测试同时处理。这样完全移除该变量的样本信息，同时保留输入宽度和每个配对种子的初始参数。相同模型结构、年代划分、标准化、训练顺序、42 轮上限及按验证误差选权重。每次独立从头优化，并在同样的 19,560 个站点月计算误差。正差值表示删后误差增加，负值表示删后误差降低；误差按各自降水目标评分。</p>
    <img src="删变量误差变化.png">{table(e)}
    <p>{ablation_text}。进一步以同方向、同种子配对，两种单删方案之间的 RMSE 差（删整层水汽减删露点）在 GPM 大于 ERA5 的次数为 {paired_positive}/6。不同目标的降水分布会影响绝对误差量级，逐模型表也列出相对完整模型的百分比变化。</p><p>每组测试分数从保存的预测重新计算，每个新模型额外加载权重回放 128 条测试记录，最大差 {err.replay_max_mm.max():.5f} mm。删变量衡量在其余输入仍可用时该变量增加了多少预测能力。SHAP 度量完整模型已经怎样使用这个变量。物理因果作用需要独立证据。</p>
    <h2>复算数据</h2><p>{all_links}</p></html>"""
    (OUT/"三项分析报告.html").write_text(text.replace("；","。"),encoding="utf-8")
if __name__=="__main__":
    output()
