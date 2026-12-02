from pathlib import Path
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
with np.load(out.parent/'站点标签修正与SHAP复算_20261120'/'paired'/'paired_data.npz') as f:
    x=f['weather'].astype(float).reshape(20,12,163,8)
    p=f['target'].astype(float).reshape(20,12,163,3)
# Each directional split estimates the site/calendar-month climate and regression using training years only.
diff=p[...,1]-p[...,0]
keys=['omega500','tcwv','t2m','sh850','rh850','u850','d2m','msl']
sets={'同站同历月平均':[], '仅垂直运动':[0], '仅两种湿度':[1,6], '两种湿度及垂直运动':[0,1,6], '全部八项':list(range(8)),
     '去垂直运动':[i for i in range(8) if i!=0], '去整层水汽':[i for i in range(8) if i!=1],
     '去露点':[i for i in range(8) if i!=6], '去两种湿度':[i for i in range(8) if i not in (1,6)]}
scores=[];conds=[];coefs=[]
for dr,tr,te in [('早训晚测',slice(0,10),slice(10,20)),('晚训早测',slice(10,20),slice(0,10))]:
    climate=x[tr].mean(0); sd=x[tr].std(0)
    assert np.all(sd>0)
    z=(x-climate)/sd
    ya=diff-diff[tr].mean(0)
    ref=float(np.mean(ya[te]**2))
    for name,idx in sets.items():
        if idx:
            X=z[tr][...,idx].reshape(-1,len(idx))
            beta,_,rank,_=np.linalg.lstsq(X,ya[tr].ravel(),rcond=None)
            assert rank==len(idx)
            pred=z[te][...,idx]@beta
            for j,b in zip(idx,beta):coefs.append([dr,name,keys[j],b])
        else:pred=np.zeros_like(ya[te])
        err=pred-ya[te]
        mse=np.mean(err**2)
        scores.append([dr,name,err.size,np.sqrt(mse),np.mean(abs(err)),100*(1-mse/ref)])
    # Hold-out samples only, all thresholds and normals from training decade.
    py=(p-p[tr].mean(0))[te]
    c,d,w=[z[te][...,j] for j in [1,6,0]]
    for label,mask in [('整层偏湿、露点近常年',(c>=1)&(abs(d)<=.5)),('两者近常年',(abs(c)<=.5)&(abs(d)<=.5)),('露点偏高、整层近常年',(d>=1)&(abs(c)<=.5))]:
        for lev,m in [('偏向上升',w<=-.5),('近常年',abs(w)<.5),('偏向下沉',w>=.5)]:
            use=mask&m
            vals=py[use].mean(0)
            conds.append([dr,label,lev,use.sum(),*vals,vals[1]-vals[0],vals[1]-vals[2],vals[0]-vals[2]])
def save(name,cols,rows):
    df=pd.DataFrame(rows,columns=cols);df.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig');return df
scores=save('跨年代产品差值误差',['方向','变量组合','站点月','RMSE_mm','MAE_mm','相对同期均值的MSE降低_pct'],scores)
conds=save('独立年代天气分组',['方向','湿度状态','垂直运动','站点月','GPM距平','ERA5距平','站点距平','ERA5减GPM距平差','ERA5减站点距平差','GPM减站点距平差'],conds)
save('训练期斜率',['方向','变量组合','变量','斜率_mm每标准差'],coefs)
print(scores.pivot(index='变量组合',columns='方向',values='RMSE_mm').round(3))
print(conds[conds['湿度状态']=='整层偏湿、露点近常年'].round(2).to_string(index=False))

