from audit import *
flags=pd.read_csv(out/'站点需核实明细.csv')
suspect=flags[flags.missing_32766>0]
bad=set(zip(suspect.ym,suspect.id));rows=[]
for path in (proj/'ERA5、站点实验结果').glob('站点*实验结果/station_test_predictions.csv'):
    g=pd.read_csv(path); keep=np.array([(int(t[:7].replace('-','')),i) not in bad for t,i in zip(g.Date,g.StationID)])
    for name,mask in [('all',np.ones(len(g),bool)),('exclude_missing_days',keep)]:
        rows.append(dict(model=path.parent.name,filter=name,**met(g.Observed.to_numpy()[mask],g.Predicted.to_numpy()[mask])))
save('站点固定预测剔除缺测月',rows)
sites=np.load(control/'paired_data.npz')['site_id'];rows=[]
for path in control.rglob('evaluation.npz'):
    case=path.parent; dr=case.parent.name;kind,seed=case.name.split('_');hist=case.parent.parent.name
    design=np.load(case.parent/'design.npz');ids=design['explain_rows'];site=sites[ids%len(sites)];dt=dates[design['test_times'][ids//len(sites)]]
    phi=np.load(path)['phi'].astype(float).sum(1); good=~np.isin(site,suspect.id.unique())
    for name,mask in [('all',np.ones(len(phi),bool)),('exclude_affected_sites',good)]:
        a=abs(phi[mask]).mean(0);rows.append(dict(history=hist,direction=dr,seed=seed,kind=kind,filter=name,n=int(mask.sum()),ratio=a[1]/a[6]))
save('共同站点固定权重整站删除',rows)
print(pd.DataFrame(rows).query("filter=='exclude_affected_sites'").pivot(index=['history','direction','seed'],columns='kind',values='ratio').eval('gpm-era5').groupby(['history','direction']).agg(['min','mean','max']))
