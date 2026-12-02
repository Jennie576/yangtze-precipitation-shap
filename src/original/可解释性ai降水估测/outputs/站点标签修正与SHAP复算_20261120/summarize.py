from pathlib import Path
import json
import numpy as np
import pandas as pd
from repair import OUT, ORIG, SHAP, CONTROL, DATES

CORE = ["omega500","tcwv","t2m","sh850","rh850","u850","d2m","msl"]
METHODS=["net","gross","current"]
DIRS={"forward":"正向","backcast":"回溯"}
PRODUCTS=["gpm","era5","station"]
def csv(df,name):
    df.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")
def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def contributions(phi,w,meta):
    x=np.asarray(phi[:,:,:8],dtype=np.float64)
    assert x.shape[1:]==(13,8) and np.isfinite(x).all()
    assert w is None or (np.isfinite(w).all() and (w>0).all())
    net=np.abs(x.sum(axis=1))
    gross=np.abs(x).sum(axis=1)
    assert (net<=gross+1e-9).all()
    long=[]
    ratios={**meta,"explained_n":len(x)}
    for name,values in zip(METHODS,[net,gross,np.abs(x[:,-1,:])]):
        v=np.average(values,axis=0,weights=w)
        pct=100*v/v.sum()
        np.testing.assert_allclose(pct.sum(),100.)
        ratios[name]=v[1]/v[6]
        for j,feature in enumerate(CORE):
            long.append({**meta,"method":name,"feature":feature,"amplitude_mm":v[j],"percent_core8":pct[j]})
    return ratios,long

def originals(final):
    rows, details=[],[]
    for direction in DIRS:
        for product in PRODUCTS:
            old=SHAP/f"{product}_{direction}"
            paths=[("原归档",old)]
            if product=="station" and final:
                paths.append(("修订后",OUT/"shap"/f"station_{direction}"))
            for version,path in paths:
                if version=="修订后":
                    quality=read(path/"quality_report.json")
                    assert quality["current_target_SHAP_max_abs"]==0 and quality["source_artifacts_unchanged"]
                    assert read(path/"prediction_reproduction.json")["success"]
                with np.load(path/"raw/complete_shap_data.npz") as data:
                    assert list(data["feature_names"][:8])==CORE
                    row,long=contributions(data["shap_values"],data["design_weight"],
                                      dict(product=product,direction=direction,version=version))
                rows.append(row)
                details.extend(long)
    r=pd.DataFrame(rows)
    dest="主实验" if final else "旧模型复核"
    csv(r,dest+"_三种口径并列")
    csv(pd.DataFrame(details),dest+"_八变量贡献")
    return r

def score(obs,pred):
    y=np.asarray(obs,dtype=float)
    e=np.asarray(pred,dtype=float)-y
    assert np.isfinite(e).all()
    return {"n":len(y),"MAE":np.mean(abs(e)),"RMSE":np.sqrt(np.mean(e**2)),
            "Bias":e.mean(),"R2":1-np.sum(e**2)/np.sum((y-y.mean())**2) if y.var()>0 else np.nan}

def station_errors():
    rows, selection=[],[]
    ledger=pd.read_csv(OUT/"标签逐月核对.csv.gz",usecols=["Date","SiteIndex","qc9","new_mm"])
    ledger["Date"]=pd.to_datetime(ledger.Date)
    marks=ledger.pivot(index="Date",columns="SiteIndex",values="qc9").reindex(index=DATES,columns=range(969))
    # Days with unchecked observations in the target month or any of its actual 12 history months.
    flagged=marks.fillna(0).gt(0).rolling(13,min_periods=1).max().astype(bool)
    for dr,cn in DIRS.items():
        old_dir=ORIG/("站点数据"+cn+"实验结果")
        new_dir=OUT/"unified"/("station_"+dr)
        key=["Date","SiteIndex"]
        frames=[]
        for version,path in [("原归档",old_dir),("修订后",new_dir)]:
            df=pd.read_csv(path/"station_test_predictions.csv",parse_dates=["Date"])
            assert not df.duplicated(key).any()
            base=score(df.Observed,df.Predicted)
            saved=pd.read_csv(path/"overall_test_metrics.csv").iloc[0]
            np.testing.assert_allclose([base["RMSE"],base["MAE"],base["R2"]],[saved.RMSE_mm,saved.MAE_mm,saved.R2],rtol=1e-6)
            rows.append(dict(direction=dr,subset="各自完整测试集",version=version,**base))
            frames.append(df)
            design=read(path/"run_config.json")
            selection.append(dict(direction=dr,version=version,**design["sample_counts"],**pd.read_csv(path/"training_epoch_summary.csv").iloc[0].to_dict()))
        common=frames[1].merge(frames[0],on=key,suffixes=("_new","_old"),validate="one_to_one")
        assert len(common)==len(frames[1])
        np.testing.assert_allclose(common.Observed_new,common.Observed_old,atol=.001,rtol=0)
        active=flagged.to_numpy()[DATES.get_indexer(common.Date),common.SiteIndex.to_numpy()]
        for name,mask in {"相同测试行_全部":np.ones(len(common),bool),"相同测试行_小于10mm":common.Observed_new<10,
                          "相同测试行_至少200mm":common.Observed_new>=200,"相同测试行_标签与所用历史无QC9":~active}.items():
            for version,col in [("原归档","Predicted_old"),("修订后","Predicted_new")]:
                rows.append(dict(direction=dr,subset=name,version=version,**score(common.Observed_new[mask],common.loc[mask,col])))
    df=pd.DataFrame(rows)
    csv(df,"站点评分_原集与相同测试行")
    csv(pd.DataFrame(selection),"站点训练与测试样本数")
    return df

def paired():
    pair=OUT/"paired"
    cohort=pd.read_csv(OUT/"共同站点去留.csv")
    mask=cohort.retained.to_numpy()
    ratios,details,metrics=[],[],[]
    with np.load(pair/"paired_data.npz") as f:
        labels=f["target"]
    for path in sorted(pair.rglob("complete.json")):
        folder=path.parent
        z=read(path)
        dr,pr,seed=z["direction"],z["product"],z["seed"]
        h=z.get("history_product") or "none"
        meta=dict(direction=dr,product=pr,history=h,seed=seed)
        with np.load(folder.parent/"design.npz") as design:
            times=design["test_times"]
            assert len(times)==120
        obs=labels[times,:,PRODUCTS.index(pr)].ravel()
        with np.load(folder/"evaluation.npz") as d:
            new=score(obs,d["predicted"])
            np.testing.assert_allclose([new["R2"],new["RMSE"]],[z["r2"],z["rmse"]],rtol=1e-5)
            row,long=contributions(d["phi"],None,meta)
        ratios.append(row)
        details.extend(long)
        old_folder=CONTROL/folder.relative_to(pair)
        with np.load(old_folder/"evaluation.npz") as old:
            prev=score(obs,old["predicted"].reshape(len(times),len(mask))[:,mask].ravel())
        metrics.extend([{**meta,"version":v,**scores} for v,scores in [("修订后",new),("旧模型在同163站",prev)]])
    assert len(ratios)==42 and len(set((r["direction"],r["history"],r["seed"],r["product"]) for r in ratios))==42
    df=pd.DataFrame(ratios)
    csv(df,"共同站点42模型_三种口径并列")
    csv(pd.DataFrame(details),"共同站点42模型_八变量贡献")
    csv(pd.DataFrame(metrics),"共同站点42模型_同站评分")
    paired_keys=["direction","history","seed"]
    g,e=(df.loc[df["product"]==k].set_index(paired_keys)[METHODS] for k in ["gpm","era5"])
    delta=(g-e).reset_index()
    assert len(delta)==18 and np.isfinite(delta[METHODS].to_numpy()).all()
    csv(delta,"共同站点_GPM减ERA5_18组配对差")
    return df,delta

def chart(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"pdf.fonttype":42,"svg.fonttype":"none"})
    fig,axes=plt.subplots(1,2,figsize=(9.2,4.3),sharey=True,constrained_layout=True)
    colors=["#006a71","#b45719","#524794"]
    labels=["跨月净幅度","逐月绝对幅度之和","仅目标月"]
    for ax,(dr,cn) in zip(axes,DIRS.items()):
        s=df[(df.direction==dr)&((df["product"]!="station")|(df.version=="修订后"))].set_index("product").loc[PRODUCTS]
        for i,name in enumerate(METHODS):
            ax.scatter(np.arange(3)+(i-1)*.17,s[name],s=60,c=colors[i],marker=["o","s","^"][i],label=labels[i],zorder=3)
        ax.axhline(1,lw=1,color="#666666",ls="--")
        ax.set_xticks(range(3),["GPM","ERA5","站点"]); ax.set_xlim(-.52,2.52); ax.set_ylim(0,df[METHODS].to_numpy().max()*1.12)
        ax.set_title(cn+("（测试 2010—2019）" if dr=="forward" else "（测试 2000—2009）"))
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("整层水汽 / 2 m 露点的归因幅度比")
    axes[1].legend(frameon=False,fontsize=9)
    for ext in ["png","pdf"]:
        fig.savefig(OUT/("六组实验_三种SHAP口径."+ext),dpi=220)
    plt.close(fig)

if __name__=="__main__":
    import sys
    if sys.argv[1:]==["old"]:
        originals(False)
    else:
        r=originals(True)
        station_errors()
        paired()
        chart(r)
