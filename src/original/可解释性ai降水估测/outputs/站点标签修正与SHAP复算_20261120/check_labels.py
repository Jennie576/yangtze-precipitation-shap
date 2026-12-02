import calendar
import numpy as np
import pandas as pd
from repair import OUT, RAW, DATES, ORIG, CONTROL, save

def main():
    ledger=pd.read_csv(OUT/"标签逐月核对.csv.gz",parse_dates=["Date"])
    audit=[]
    code_counts=[]
    for dt,month in ledger.groupby("Date",sort=True):
        file,=RAW.rglob("*PRE-13011-"+dt.strftime("%Y%m")+".TXT")
        daily=pd.read_csv(file,sep=r"\s+",header=None,usecols=[0,6,9,12])
        daily=daily[daily[0].isin(month.StationID)].copy()
        qc=daily[12]
        code_counts.extend({"month":dt.date(),"qc":c,"day_records":v} for c,v in qc.value_counts().items())
        # Independently decode integer tenths before any station-month summation.
        raw=daily[9].to_numpy()
        amounts=np.select([raw==32700,(raw>=30000)&(raw<32700),(raw>=0)&(raw<30000)],[0,raw%1000,raw],default=-1)
        daily["valid_amount"]=amounts
        daily["bad"]=(amounts<0)|(~qc.isin([0,9]))
        g=daily.groupby(0)
        s=pd.DataFrame({"integer_sum":g.valid_amount.sum(),"all_days":g[6].nunique(),"n":g.size(),"bad":g.bad.sum()})
        aligned=s.reindex(month.StationID)
        keep=aligned.all_days.eq(calendar.monthrange(dt.year,dt.month)[1]) & aligned.n.eq(aligned.all_days) & aligned.bad.eq(0)
        reconstructed=(aligned.integer_sum/10).where(keep)
        np.testing.assert_allclose(month.new_mm,reconstructed,atol=1e-9,rtol=0,equal_nan=True)
        audit.append({"Date":dt.date(),"old":len(month),"new":int(keep.sum()),"qc9_retained":int((month.qc9.gt(0)&month.new_mm.notna()).sum()),"maximum_kept_change_mm":(month.new_mm-month.old_mm).abs().max()})
    pd.DataFrame(code_counts).to_csv(OUT/"逐月日质量码分布.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(audit).to_csv(OUT/"独立复算逐月检查.csv",index=False,encoding="utf-8-sig")
    with np.load(ORIG/"data/station_dataset.npz") as a,np.load(OUT/"unified/data/station_dataset.npz") as b:
        np.testing.assert_array_equal(a["entities"],b["entities"])
        f,h=a["features"],b["features"]
        np.testing.assert_array_equal(f[:,:,:-3],h[:,:,:-3])
        np.testing.assert_array_equal(f[:,:,-2:],h[:,:,-2:])
        ref=b["target"]
        np.testing.assert_equal(h[:,:,-3],np.log1p(ref))
        np.testing.assert_equal(np.isfinite(ref).sum(),ledger.new_mm.notna().sum())
    co=pd.read_csv(OUT/"共同站点去留.csv")
    cs=ledger[ledger.SiteIndex.isin(co.SiteIndex)]
    assert len(cs)==257*240
    base_ok=cs.missing32766.eq(0) & cs.unknown_value.eq(0) & cs.days.eq(cs.expected_days) & cs.records.eq(cs.expected_days)
    cases={"仅要求日值完整":base_ok,"主分析（质量码0或9）":cs.new_mm.notna(),"仅质量码0":cs.qc0.eq(cs.expected_days)&base_ok}
    sensitivity=[]
    for rule,ok in cases.items():
        eligible=cs.loc[ok].groupby("SiteIndex").size().eq(240).sum()
        sensitivity.append({"规则":rule,"合格站点月":int(ok.sum()),"20年全月合格站点":int(eligible)})
    pd.DataFrame(sensitivity).to_csv(OUT/"共同样本质控敏感性.csv",index=False,encoding="utf-8-sig")
    with np.load(CONTROL/"paired_data.npz") as a,np.load(OUT/"paired/paired_data.npz") as b:
        keep=co.retained.to_numpy()
        np.testing.assert_array_equal(a["weather"][:,keep],b["weather"])
        np.testing.assert_array_equal(a["target"][:,keep,:2],b["target"][:,:,:2])
        np.testing.assert_array_equal(ref[:,co.SiteIndex[keep]],b["target"][:,:,2])
        rows=pd.DataFrame({"气候区":a["climate"],"保留":keep}).groupby("气候区").保留.agg(["size","sum"])
        rows.to_csv(OUT/"共同站点各气候区覆盖.csv",encoding="utf-8-sig")
    print("daily reconstruction and input checks passed")
if __name__=="__main__":
    main()