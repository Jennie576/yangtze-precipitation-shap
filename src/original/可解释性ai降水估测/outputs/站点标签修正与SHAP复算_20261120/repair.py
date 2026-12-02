from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
PROJECT = Path("E:/PythonProject/项目1")
ORIG = PROJECT / "ERA5、站点实验结果"
RAW = Path("C:/Users/23688/Desktop/实验数据/初始数据/站点数据")
CONTROL = OUT.parents[1] / "output/precipitation_source_control_20261111"
SHAP = OUT.parents[1] / "output/shap_six_experiments_2000_2019_20261107"
DATES = pd.date_range("2000-01-01", "2019-12-01", freq="MS")
def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def main():
    data_dir = OUT / "unified/data"
    data_dir.mkdir(parents=True, exist_ok=True)
    pair = OUT / "paired"
    pair.mkdir(exist_ok=True)
    sites = pd.read_csv(ORIG / "data/station_sites.csv")
    with np.load(ORIG / "data/station_dataset.npz") as f:
        old, features, entities = f["target"], f["features"], f["entities"]
    np.testing.assert_array_equal(sites.SiteIndex, entities)
    target = np.full_like(old, np.nan)
    ledger = []
    for t, dt in enumerate(DATES):
        tag = dt.strftime("%Y%m")
        path, = RAW.rglob("*PRE-13011-" + tag + ".TXT")
        daily = pd.read_csv(path, header=None, sep=r"\s+", usecols=[0,4,5,6,9,12])
        daily.columns = ["StationID","year","month","day","value","qc"]
        active = sites.loc[np.isfinite(old[t])].copy()
        assert active.StationID.is_unique
        daily = daily[daily.StationID.isin(active.StationID)].copy()
        assert daily.year.eq(dt.year).all() and daily.month.eq(dt.month).all()
        assert daily.day.between(1,dt.days_in_month).all()
        q = daily.value
        raw = q.where(q.between(0,29999)).astype(float)
        for base, end in [(30000,30999),(31000,31999),(32000,32699)]:
            use = q.between(base,end)
            raw.loc[use] = q[use]-base
        raw.loc[q==32700] = 0
        daily["valid"] = raw.notna() & daily.qc.isin([0,9])
        daily["tenths"] = raw.where(daily.valid)
        for name, mask in {"missing32766":q.eq(32766),"trace32700":q.eq(32700),"coded_type":q.between(30000,32699),
                           "unknown_value":raw.isna() & q.ne(32766),"qc0":daily.qc.eq(0),"qc9":daily.qc.eq(9),
                           "qc_other":~daily.qc.isin([0,9])}.items():
            daily[name] = mask.astype(int)
        g = daily.groupby("StationID")
        sums = g[["tenths","valid","missing32766","trace32700","coded_type","unknown_value","qc0","qc9","qc_other"]].sum()
        sums["days"] = g.day.nunique()
        sums["records"] = g.size()
        rec = active.merge(sums,on="StationID",how="left",validate="one_to_one")
        ok = rec.valid.eq(dt.days_in_month) & rec.days.eq(dt.days_in_month) & rec.records.eq(dt.days_in_month)
        rec["Date"] = dt
        rec["expected_days"] = dt.days_in_month
        rec["old_mm"] = old[t,rec.SiteIndex]
        rec["new_mm"] = (rec.tenths/10).where(ok)
        target[t,rec.SiteIndex] = rec.new_mm
        ledger.append(rec)
    df = pd.concat(ledger, ignore_index=True)
    df.to_csv(OUT/"标签逐月核对.csv.gz",index=False,compression="gzip")
    df[df.new_mm.isna() | (df.old_mm-df.new_mm).abs().gt(.001)].to_csv(OUT/"标签修订明细.csv",index=False,encoding="utf-8-sig")
    np.testing.assert_allclose(features[:,:,-3],np.log1p(old),equal_nan=True,atol=1e-6)
    features[:,:,-3] = np.log1p(target)
    np.savez_compressed(data_dir/"station_dataset.npz",target=target,features=features,entities=entities)
    sites["ObservationMonths"] = np.isfinite(target).sum(axis=0)
    sites.to_csv(data_dir/"station_sites.csv",index=False)
    meta=json.loads((ORIG/"data/station_dataset.json").read_text(encoding="utf-8-sig"))
    meta.update(corrected_source=str(RAW),corrected_finite_site_months=int(np.isfinite(target).sum()),
                target_quality_rule="All calendar days present exactly once, decoded daily value and QC in {0,9}; QC9 flagged; trace=0.")
    save(data_dir/"station_dataset.json",meta)
    with np.load(CONTROL/"paired_data.npz") as f:
        a=dict(f)
    key=pd.MultiIndex.from_arrays([sites.StationID,sites.GridRow*325+sites.GridCol])
    cols=key.get_indexer(pd.MultiIndex.from_arrays([a["site_id"],a["pixel"]]))
    assert (cols>=0).all()
    np.testing.assert_allclose(old[:,cols],a["target"][:,:,2],atol=.0001)
    keep=np.isfinite(target[:,cols]).all(axis=0)
    cohort=pd.DataFrame({"StationID":a["site_id"],"pixel":a["pixel"],"SiteIndex":cols,"valid_months":np.isfinite(target[:,cols]).sum(axis=0),"retained":keep})
    cohort.to_csv(OUT/"共同站点去留.csv",index=False,encoding="utf-8-sig")
    a["target"][:,:,2]=target[:,cols]
    for k in a:
        a[k]=a[k][:,keep] if k in ["target","weather"] else a[k][keep]
    assert np.isfinite(a["target"]).all()
    np.savez_compressed(pair/"paired_data.npz",**a)
    save(pair/"cohort.json",{"site_n":int(keep.sum()),"months":240,"matched_rows":int(keep.sum()*240),"source":str(CONTROL),"rule":meta["target_quality_rule"]})
    shutil.copyfile(CONTROL/"run_control.py",pair/"run_control.py")
    valid=df.new_mm.notna()
    stats=dict(old=len(df),new=int(valid.sum()),removed=int((~valid).sum()),missing32766=int(df.missing32766.gt(0).sum()),whole_month_missing=int(df.missing32766.eq(df.expected_days).sum()),qc_other=int(df.qc_other.gt(0).sum()),kept_qc9=int((valid & df.qc9.gt(0)).sum()),changed_valid=int((df.old_mm-df.new_mm).abs().gt(.001).sum()),paired_old=len(cols),paired_new=int(keep.sum()))
    save(OUT/"修订计数.json",stats)
    print(stats,flush=True)

if __name__=="__main__":
    main()