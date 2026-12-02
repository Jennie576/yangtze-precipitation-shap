from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MultipleLocator
from matplotlib.lines import Line2D
from matplotlib.dates import YearLocator, DateFormatter

out=Path(__file__).resolve().parent
rev=out.parent/"站点标签修正与SHAP复算_20261120"
archive=out.parents[1]/"output/shap_six_experiments_2000_2019_20261107"
ref=pd.read_csv(rev/"主实验_八变量贡献.csv")
keys=["omega500","tcwv","t2m","sh850","rh850","u850","d2m","msl"]
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"pdf.fonttype":42})
products={"gpm":"GPM","era5":"ERA5","station":"站点"}
directions={"forward":"正向","backcast":"回溯"}
monthly=[];calendar=[]
for p in products:
    for dr in directions:
        folder=(rev/"shap" if p=="station" else archive)/f"{p}_{dr}"
        meta=pd.read_csv(folder/"explain_samples.csv",parse_dates=["Date"])
        with np.load(folder/"raw/complete_shap_data.npz") as z:
            for key,col in [("sample_id","SampleID"),("time_index","TimeIndex"),("pixel_idx","PixelIndex")]:
                np.testing.assert_array_equal(z[key].ravel(),meta[col])
            w=z["design_weight"].ravel()
            np.testing.assert_allclose(w,meta.DesignWeight)
            assert np.isfinite(w).all() and (w>0).all() and list(z["steps"])==list(range(-12,1))
            features=list(z["feature_names"])
            v=abs(z["shap_values"][:,:,[features.index(k) for k in keys]].sum(axis=1,dtype=float))
        dates=pd.date_range("2010-01-01" if dr=="forward" else "2000-01-01",periods=120,freq="MS")
        assert meta.Date.isin(dates).all() and np.isfinite(v).all()
        def group(ids,label):
            ww=w[ids]
            a=np.average(v[ids],weights=ww,axis=0) if len(ww) else np.full(8,np.nan)
            pct=a/a.sum()*100
            return dict(product=p,direction=dr,period=label,n=len(ww),weight_sum=ww.sum(),
                        core8_net_mm=a.sum(),**dict(zip([k+"_pct" for k in keys],pct)))
        rows=[group(meta.Date.eq(dt),dt.strftime("%Y-%m")) for dt in dates]
        monthly.extend(rows)
        calendar.extend(group(meta.Date.dt.month.eq(m),m) for m in range(1,13))
        d=pd.DataFrame(rows).query("n>0")
        orig=ref[(ref["product"]==p)&(ref.direction==dr)&(ref.method=="net")&(ref.version==("修订后" if p=="station" else "原归档"))].set_index("feature")
        assert d.n.sum()==len(meta)
        for k in keys:
            recovered=np.average(d[k+"_pct"],weights=d.weight_sum*d.core8_net_mm)
            np.testing.assert_allclose(recovered,orig.loc[k,"percent_core8"],atol=1e-8,rtol=0)
def plot(rows,annual):
    df=pd.DataFrame(rows)
    name="测试集逐年月净贡献份额" if annual else "按日历月汇总净贡献份额"
    df.to_csv(out/(name+".csv"),index=False,encoding="utf-8-sig")
    fig,axs=plt.subplots(3,2,figsize=(14,8.6) if annual else (12,7.5),sharey=True)
    fig.subplots_adjust(left=.07,right=.985,bottom=.12,top=.846,hspace=.31,wspace=.13)
    colors=["#217c88","#b76137"]
    for i,(p,pl) in enumerate(products.items()):
        for j,(dr,dl) in enumerate(directions.items()):
            d=df[(df["product"]==p)&(df.direction==dr)]
            ax=axs[i,j]
            x=pd.to_datetime(d.period) if annual else d.period
            for k,c in zip(["tcwv","d2m"],colors):
                ax.plot(x,d[k+"_pct"],color=c,lw=1.55 if annual else 2.1,marker=None if annual else "o",ms=3.5)
            ax.set_title(f"{pl} {dl}   ·   "+("2010–2019" if dr=="forward" else "2000–2009"),loc="left",fontsize=12,color="#203e50")
            if annual:
                ax.xaxis.set_major_locator(YearLocator(2));ax.xaxis.set_major_formatter(DateFormatter("%Y"))
            else: ax.set_xticks(range(1,13));ax.set_xlabel("目标月" if i==2 else "")
            ax.margins(x=.01);ax.grid(axis="y",color="#d9e2e5",lw=.65);ax.spines[["top","right"]].set_visible(False)
            ax.spines[["left","bottom"]].set_color("#b9c8cc")
            ax.tick_params(length=2,labelsize=9)
            ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.yaxis.set_major_locator(MultipleLocator(10))
    ymax=np.ceil(df[["tcwv_pct","d2m_pct"]].max().max()/10)*10
    axs[0,0].set_ylim(0,ymax)
    fig.suptitle("共同八个气象变量中的净贡献份额"+("（逐年月）" if annual else "（按日历月汇总）"),fontsize=19,fontweight="bold",y=.974)
    fig.legend([Line2D([0],[0],color=c,lw=3) for c in colors],["整层水汽 tcwv","2 米露点 d2m"],loc="upper center",bbox_to_anchor=(.5,.931),ncol=2,frameon=False)
    fig.text(.07,.035,("每个点对应一个测试年月。" if annual else "同一日历月的十年解释样本按设计权重合并。")+"每条样本先将 13 步 SHAP 带符号相加并取绝对值，再在组内加权，以八个变量的幅度和归一化。",fontsize=10,color="#475f6c")
    for ext in ["png","pdf"]:fig.savefig(out/(name+"."+ext),dpi=190)
    plt.close(fig)
plot(monthly,True);plot(calendar,False)
print(pd.DataFrame(monthly).groupby(["product","direction"]).n.agg(["min","max","sum"]).to_string())
