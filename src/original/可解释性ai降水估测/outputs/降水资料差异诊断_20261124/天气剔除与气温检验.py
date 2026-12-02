from pathlib import Path
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
src=out.parent/'站点标签修正与SHAP复算_20261120'
pair=src/'paired'
ref=pd.read_csv(src/'共同站点_GPM减ERA5_18组配对差.csv').set_index(['direction','history','seed'])
with np.load(pair/'paired_data.npz') as f:
    weather=f['weather'];climate=f['climate']; rain=f['target']
w=weather.astype(float).reshape(20,12,163,8)
z=((w-w.mean(0))/w.std(0)).reshape(240,163,8)
focus=(z[...,1]>=1)&(abs(z[...,6])<=.5)&(z[...,0]<=-.5)
rng=np.random.default_rng(20261124)
records=[]
for direction in ['forward','backcast']:
    with np.load(pair/direction/'design.npz') as f:
        rows=f['explain_rows'];time=f['test_times'][rows//163];site=rows%163
    selected=focus[time,site];target=np.flatnonzero(selected)
    # match by meteorological season (DJF=0) and stored climate class; draws paired across target, seed, history
    strata=((time%12+1)%12//3)*100+climate[site]
    blocks=[]
    for group in np.unique(strata[selected]):
        count=np.sum(selected&(strata==group)); pool=np.flatnonzero(~selected&(strata==group))
        assert len(pool)>=count
        blocks.append(np.stack([rng.choice(pool,count,replace=False) for i in range(1000)]))
    controls=np.concatenate(blocks,axis=1)
    for history in ['none','gpm','era5']:
        base=(pair if history=='none' else pair/('history_'+history))/direction
        with np.load(base/'design.npz') as f: np.testing.assert_array_equal(f['explain_rows'],rows)
        for seed in [43,149,271]:
            parts=[]
            for model in ['gpm','era5']:
                with np.load(base/f'{model}_{seed}'/'evaluation.npz') as f:
                    parts.append(abs(f['phi'][:,:,[1,6]].sum(axis=1,dtype=float)))
            A=np.stack(parts,axis=1); total=A.sum(0)
            def gap(t):return t[...,0,0]/t[...,0,1]-t[...,1,0]/t[...,1,1]
            before=gap(total); after=gap(total-A[target].sum(0)); random_gap=gap(total-A[controls].sum(1))
            np.testing.assert_allclose(before,ref.loc[(direction,history,seed),'net'])
            q=np.quantile(before-random_gap,[.025,.5,.975])
            records.append([direction,history,seed,len(rows),len(target),before,after,before-after,100*(before-after)/before,*q])
r=pd.DataFrame(records,columns=['方向','历史','种子','解释样本数','剔除湿润上升数','原比值差','剔除后比值差','缩小量','缩小百分比','匹配随机剔除P2.5','匹配随机剔除中位数','匹配随机剔除P97.5'])
r.to_csv(out/'湿润上升剔除与匹配对照.csv',index=False,encoding='utf-8-sig')
print(r.groupby('方向')[['剔除湿润上升数','原比值差','剔除后比值差','缩小百分比']].agg(['min','max']).round(4))
print('counts positive,below,above',sum(r['缩小量']>0),sum(r['缩小量']<r.iloc[:,-3]),sum(r['缩小量']>r.iloc[:,-1]))
def fit_slopes(yy,ww,mode,cols):
    XX=ww-ww.mean(0);zz=(XX/ww.std(0)).reshape(-1,8)[:,cols];yy=(yy-yy.mean(0)).reshape(-1,3)
    co=np.linalg.lstsq(zz,yy,rcond=None)[0]
    return [[mode,pr,co[cols.index(1),j],co[cols.index(6),j]] for j,pr in enumerate(['GPM','ERA5','站点'])]
Y=rain.astype(float).reshape(20,12,163,3)
sl=[]
for name,interval in [('全期',slice(None)),('早十年',slice(0,10)),('晚十年',slice(10,20))]:
    for lab,cols in [('三变量',[0,1,6]),('三变量加气温',[0,1,6,2]),('八变量去气温',[0,1,3,4,5,6,7]),('八变量',list(range(8)))]:
        sl += [[name]+v for v in fit_slopes(Y[interval],w[interval],lab,cols)]
pd.DataFrame(sl,columns=['时段','控制设置','产品','整层水汽斜率','露点斜率']).to_csv(out/'近地面气温对条件关系的影响.csv',index=False,encoding='utf-8-sig')

