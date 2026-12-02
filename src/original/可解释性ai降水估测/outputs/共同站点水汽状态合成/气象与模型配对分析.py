from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

out=Path(__file__).resolve().parent
base=out.parent/"站点标签修正与SHAP复算_20261120/paired"
model=out.parent/"水汽归因三项分析_20261123"
with np.load(base/"paired_data.npz") as f:
    x=f["weather"].astype(float).reshape(20,12,163,8)
    y=f["target"].astype(float).reshape(20,12,163,3)
a=x-x.mean(0);b=y-y.mean(0)
z=a/x.std(0)
C,D=z[...,1],z[...,6]
keys=["两者近常年","整层偏湿","露点偏高","两者偏湿"]
def masks(h=1):
    return [ (abs(C)<=.5)&(abs(D)<=.5),(C>=h)&(abs(D)<=.5),(D>=h)&(abs(C)<=.5),(C>=h)&(D>=h)]
def save(df,name):
    df.to_csv(out/(name+".csv"),index=False,encoding="utf-8-sig")
rows=[]
for h in [.75,1,1.25]:
    for g,m in zip(keys,masks(h)):
        for lab,per in [('20年',slice(None)),('前十年',slice(0,10)),('后十年',slice(10,20))]:
            for season,se in [('全年',np.ones((1,12,1),bool)),('夏季',np.isin(np.arange(12),[5,6,7])[None,:,None])]:
                for lev,take in [('全部',np.ones_like(m)),('偏向上升',z[...,0]<=-.5),('偏向下沉',z[...,0]>=.5)]:
                    hit=m[per]&se&take[per]
                    if not hit.any():continue
                    pair=b[per][hit].mean(0)
                    rows.append([h,g,lab,season,lev,hit.sum(),*pair,a[per][hit,0].mean(),a[per][hit,1].mean(),a[per][hit,6].mean()])
obs=pd.DataFrame(rows,columns=['湿度阈值','状态','时期','季节','垂直运动','站点月数','GPM','ERA5','站点','omega距平_Pa_s','整层水汽距平_kg_m2','露点距平_K'])
save(obs,'分湿度与动力条件的降水距平')
annual=[]
for yr in range(20):
    vals=[b[yr][m[yr],2].mean() for m in masks()]
    annual.append([2000+yr,*vals,vals[1]-vals[2]])
annual=pd.DataFrame(annual,columns=['年',*keys,'整层偏湿减露点偏高_mm'])
save(annual,'每年站点实测降水对照')
errs=[]
products=['gpm','era5','station']
for dr in ['forward','backcast']:
    with np.load(base/dr/'design.npz') as d:t=d['test_times']
    assert np.array_equal(t,np.arange(120,240) if dr=='forward' else np.arange(120))
    for j,p in enumerate(products):
        target=y.reshape(240,163,3)[t,:,j].ravel()
        for seed in [43,149,271]:
            src=base/dr/f'{p}_{seed}'
            with np.load(src/'evaluation.npz') as f:full=f['predicted'].astype(float).ravel()
            np.testing.assert_allclose(np.sqrt(((full-target)**2).mean()),json.loads((src/'complete.json').read_text())['rmse'])
            delta={}
            for mode in ['drop_tcwv','drop_d2m','drop_both']:
                pred=np.load(model/'models'/dr/mode/f'{p}_{seed}'/'predicted.npy').astype(float).ravel()
                assert pred.shape==target.shape and np.isfinite(pred).all()
                for g,m in zip(keys,masks()):
                    ix=m.reshape(240,163)[t].ravel()
                    e=(pred-target)[ix];e0=(full-target)[ix]
                    rm=lambda v:np.sqrt(np.mean(v*v))
                    errs.append([dr,p,seed,g,ix.sum(),mode,rm(e0),rm(e),rm(e)-rm(e0),np.mean(abs(e))-np.mean(abs(e0))])
e=pd.DataFrame(errs,columns=['方向','目标','种子','状态','站点月数','删变量','完整RMSE','删后RMSE','RMSE变化','MAE变化'])
save(e,'同状态删变量配对误差')
pv=e.pivot(index=['方向','目标','种子','状态'],columns='删变量',values='RMSE变化')
pv['单删损失差']=pv.drop_tcwv-pv.drop_d2m
v=pv.groupby(['方向','目标','状态']).agg(['mean','min','max'])
save(v.reset_index().set_axis(['_'.join(str(u) for u in col if u) for col in v.reset_index().columns],axis=1),'状态误差三种子汇总')
main=obs.query("湿度阈值==1 and 时期=='20年' and 季节=='全年' and 垂直运动=='全部'").set_index('状态').loc[keys]
previous=pd.read_csv(out/'水汽状态与降水距平.csv').query("season=='全年'")
np.testing.assert_allclose(main['站点'],previous.station_mm,atol=1e-8)
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'pdf.fonttype':42})
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
colors=['#297e88','#b86238','#425676']
for ax,var,unit,title in [(axes[0,0],'站点','mm','A   站点实测月降水距平'),(axes[0,1],'omega距平_Pa_s','Pa/s','B   500 hPa 气压垂直速度距平')]:
    vals=main[var];ax.bar(keys,vals,color=['#94a1a6',colors[0],colors[1],colors[2]],width=.64)
    ax.set_ylabel(unit);ax.set_title(title,loc='left');ax.axhline(0,lw=.7,color='#666')
for ax,g,tag in [(axes[1,0],keys[1],'C'),(axes[1,1],keys[2],'D')]:
    for i,dr in enumerate(['forward','backcast']):
        sub=v.xs((dr,g),level=('方向','状态')).loc[products]['单删损失差']
        mu=sub['mean'];ax.errorbar(np.arange(3)+(i-.5)*.17,mu,yerr=[mu-sub['min'],sub['max']-mu],color=colors[i],marker='o',ls='none',capsize=4,label=['正向','回溯'][i])
    ax.axhline(0,color='#555',lw=.8);ax.set_xticks(range(3),['GPM','ERA5','站点']);ax.set_xlim(-.5,2.5)
    ax.set_title(tag+'   '+g+'组的单删误差差值',loc='left');ax.set_ylabel('删整层水汽 RMSE − 删露点 RMSE（mm）')
    ax.legend(frameon=False)
lo=min(ax.get_ylim()[0] for ax in axes[1]);hi=max(ax.get_ylim()[1] for ax in axes[1])
for ax in axes[1]:ax.set_ylim(lo,hi)
for ax in axes.flat:
    ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);ax.spines[['right','top']].set_visible(False)
fig.suptitle('相同水汽状态下的降水、垂直运动与预测误差',fontsize=18)
for ext in ['png','pdf']:fig.savefig(out/('气象状态与模型损失.'+ext),dpi=180)
print(main.round(3).to_string())
print(obs.query("湿度阈值==1 and 时期=='20年' and 季节=='全年' and 状态 in ['整层偏湿','露点偏高']")[['状态','垂直运动','站点月数','站点']].round(2))
print(v.loc[(slice(None),slice(None),[keys[1],keys[2]]),:].round(2).to_string())
print(annual.iloc[:,-1].agg(['min','median','max']));print('positive years',sum(annual.iloc[:,-1]>0))
