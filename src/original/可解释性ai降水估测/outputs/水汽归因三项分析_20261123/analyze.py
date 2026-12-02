from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
OUT=Path(__file__).resolve().parent
REV=OUT.parent/"站点标签修正与SHAP复算_20261120"
PAIR=REV/"paired"
MAIN=OUT.parents[1]/"output/shap_six_experiments_2000_2019_20261107"
DIRS=["forward","backcast"]
PRODUCTS=["gpm","era5","station"]
SEEDS=[43,149,271]
VARS=["tcwv","d2m"]
M=["net","gross","current"]
def save(df,name):
    df.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")
def timeseries():
    rows=[]; summary=[]
    for dr in DIRS:
        for p in PRODUCTS:
            root=REV/"shap" if p=="station" else MAIN
            with np.load(root/f"{p}_{dr}"/"raw/complete_shap_data.npz") as f:
                assert list(f["steps"])==list(range(-12,1))
                names=list(f["feature_names"]); x=f["shap_values"][:,:,[names.index(v) for v in VARS]].astype(float)
                w=f["design_weight"]
            net=x.sum(1)
            opposite=np.maximum(-x*np.sign(net[:,None,:]),0)
            opposite=np.where(net[:,None,:]==0,abs(x)/2,opposite)
            lost=2*opposite
            np.testing.assert_allclose(lost.sum(1),abs(x).sum(1)-abs(net),atol=1e-8)
            mean=lambda a:np.average(a,axis=0,weights=w)
            a=mean(abs(x)); loss=mean(lost)
            for j,v in enumerate(VARS):
                summary.append(dict(direction=dr,product=p,variable=v,gross=a[:,j].sum(),net=mean(abs(net))[j],cancel_pct=100*loss[:,j].sum()/a[:,j].sum(),current_share=100*a[-1,j]/a[:,j].sum(),peak_cancel_lag=np.argmax(loss[:,j])-12))
                for t in range(13):
                    rows.append(dict(direction=dr,product=p,variable=v,lag=t-12,absolute_mm=a[t,j],positive_mm=mean(x.clip(min=0))[t,j],negative_magnitude_mm=mean((-x).clip(min=0))[t,j],opposite_mm=mean(opposite)[t,j],allocated_cancellation_mm=loss[t,j],cancel_share_pct=100*loss[t,j]/loss[:,j].sum()))
    d=pd.DataFrame(rows);save(d,"13步带符号与绝对贡献");save(pd.DataFrame(summary),"13步总量与抵消")
    fig,axes=plt.subplots(2,3,figsize=(11,5.5),sharex=True,constrained_layout=True)
    for i,dr in enumerate(DIRS):
        for j,p in enumerate(PRODUCTS):
            ax=axes[i,j]
            for v,c in zip(VARS,["#207b89","#b8633b"]):
                s=d[(d.direction==dr)&(d["product"]==p)&(d.variable==v)]
                ax.plot(s.lag,s.absolute_mm,color=c,marker="o",ms=3,label=v)
            ax.set_title({"station":"站点"}.get(p,p.upper())+" "+{"forward":"正向","backcast":"回溯"}[dr]);ax.grid(alpha=.2);ax.set_xticks([-12,-9,-6,-3,0])
            if j==0: ax.set_ylabel("平均绝对归因（mm）")
            if i==1: ax.set_xlabel("相对目标月的时间步")
    axes[0,0].legend(frameon=False)
    fig.savefig(OUT/"13步归因幅度.png",dpi=190);plt.close(fig)

def groups():
    out=[]
    with np.load(PAIR/"paired_data.npz") as f:
        rain=f["target"][:,:,2]; climate=f["climate"]; ns=len(climate)
    for dr in DIRS:
        for hist in ["none","gpm","era5"]:
            base=(PAIR if hist=="none" else PAIR/("history_"+hist))/dr
            with np.load(base/"design.npz") as f:
                idx=f["explain_rows"];t=f["test_times"][idx//ns];site=idx%ns
            with np.load(PAIR/dr/"design.npz") as ref:
                np.testing.assert_array_equal(ref["explain_rows"],idx)
            month=t%12+1;year=2000+t//12;y=rain[t,site]
            slices=[("all","all",np.ones(len(t),bool))]
            for name,months in zip(["DJF","MAM","JJA","SON"],[[12,1,2],[3,4,5],[6,7,8],[9,10,11]]):
                slices.append(("season",name,np.isin(month,months)))
            for low,hi in [(0,10),(10,50),(50,100),(100,200),(200,np.inf)]:
                slices.append(("rain",f"{low}-{hi}",(y>=low)&(y<hi)))
            if hist=="none":
                season=pd.Series(month).map({12:"DJF",1:"DJF",2:"DJF",3:"MAM",4:"MAM",5:"MAM",6:"JJA",7:"JJA",8:"JJA",9:"SON",10:"SON",11:"SON"})
                bins=pd.cut(y,[0,10,50,100,200,np.inf],right=False)
                tab=pd.crosstab(season,bins)
                save(tab.rename_axis("season").reset_index(),"季节和雨量样本数_"+dr)
            for z in np.unique(climate):slices.append(("climate",str(z),climate[site]==z))
            for yr in np.unique(year):slices.append(("omit_year",str(yr),year!=yr))
            for seed in SEEDS:
                for p in PRODUCTS if hist=="none" else PRODUCTS[:2]:
                    with np.load(base/f"{p}_{seed}"/"evaluation.npz") as f:
                        phi=f["phi"][:,:,[1,6]].astype(float)
                    a=[abs(phi.sum(1)),abs(phi).sum(1),abs(phi[:,-1])]
                    for kind,name,mask in slices:
                        assert mask.any()
                        vals=[v[mask].mean(0) for v in a]
                        out.append(dict(direction=dr,history=hist,seed=seed,product=p,group=kind,level=name,n=int(mask.sum()),sites=len(set(site[mask])),tcwv_mm=vals[0][0],d2m_mm=vals[0][1],**{k:q[0]/q[1] for k,q in zip(M,vals)}))
    a=pd.DataFrame(out);save(a,"共同站点分组比值")
    idx=["direction","history","seed","group","level","n","sites"]
    u=a[a['product']=="gpm"].set_index(idx)[M]-a[a['product']=="era5"].set_index(idx)[M]
    u=u.reset_index();save(u,"分组配对差与逐年剔除")
    v=u.groupby(["direction","history","group","level","n","sites"])[M].agg(["mean","min","max"])
    v.columns=["_".join(k) for k in v.columns];save(v.reset_index(),"分组配对差三种子汇总")
    old=pd.read_csv(REV/"共同站点_GPM减ERA5_18组配对差.csv").sort_values(["direction","history","seed"])
    np.testing.assert_allclose(old[M],u[u.group=="all"].sort_values(["direction","history","seed"])[M],atol=1e-7)
if __name__=="__main__":
    timeseries();groups()
