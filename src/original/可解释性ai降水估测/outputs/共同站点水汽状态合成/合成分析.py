from pathlib import Path
import pandas as pd
import numpy as np
out=Path(__file__).resolve().parent
base=out.parent/'站点标签修正与SHAP复算_20261120/paired'
with np.load(base/'paired_data.npz') as f:
    w=f['weather'].reshape(20,12,163,8).astype(float)
    p=f['target'].reshape(20,12,163,3).astype(float)
a=w-w.mean(0);q=p-p.mean(0)
z=a/w.std(0)
c,d=z[...,1],z[...,6]
states={'均近常年':(abs(c)<=.5)&(abs(d)<=.5),'整层偏湿、露点近常年':(c>=1)&(abs(d)<=.5),'露点偏高、整层近常年':(d>=1)&(abs(c)<=.5),'两者均偏湿':(c>=1)&(d>=1)}
rows=[];sh=[]
for group,mask in states.items():
    for season,mon in [('全年',range(12)),('夏季',[5,6,7])]:
        m=mask&np.isin(np.arange(12),mon)[None,:,None]
        b=q[m].mean(0)
        rows.append(dict(group=group,season=season,n=m.sum(),gpm_mm=b[0],era5_mm=b[1],station_mm=b[2],gpm_minus_era5_mm=b[0]-b[1],omega500_anomaly=a[...,0][m].mean(),q850_anomaly_gkg=a[...,3][m].mean()*1000))
    for dr in ['forward','backcast']:
        with np.load(base/dr/'design.npz') as f:
            idx=f['explain_rows'];t=f['test_times'][idx//163];site=idx%163
        m=mask.reshape(240,163)[t,site]; rr=[]
        for seed in [43,149,271]:
            vals=[]
            for prod in ['gpm','era5','station']:
                with np.load(base/dr/f'{prod}_{seed}'/'evaluation.npz') as f:
                    amp=abs(f['phi'][m][:,:,[1,6]].sum(1,dtype=float)).mean(0)
                vals.append(amp[0]/amp[1])
            sh.append(dict(group=group,direction=dr,seed=seed,n=m.sum(),R_gpm=vals[0],R_era5=vals[1],R_station=vals[2],delta_R=vals[0]-vals[1]))
x=pd.DataFrame(rows);y=pd.DataFrame(sh);x.to_csv(out/'水汽状态与降水距平.csv',encoding='utf-8-sig',index=False);y.to_csv(out/'同状态样本归因比.csv',encoding='utf-8-sig',index=False)
print(x.round(4).to_string(index=False));print(y.groupby(['group','direction']).delta_R.agg(['min','mean','max']).round(3))
