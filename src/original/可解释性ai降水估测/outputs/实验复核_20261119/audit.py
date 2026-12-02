from pathlib import Path
import sys, json, calendar, re
import numpy as np
import pandas as pd
import rasterio as rio
import h5py
from scipy.ndimage import map_coordinates

out=Path(__file__).resolve().parent
proj=Path('E:/PythonProject/项目1')
work=out.parents[1]
raw=Path('C:/Users/23688/Desktop/实验数据/初始数据')
data=Path('C:/Users/23688/Desktop/data_train')
gpm=Path('E:/Datasets/Yangtze/GPM')
control=work/'output/precipitation_source_control_20261111'
shap=work/'output/shap_six_experiments_2000_2019_20261107'
dates=pd.date_range('2000-01-01',periods=240,freq='MS')
def read(path):
    with rio.open(path) as d:
        return d.read(1,masked=True).filled(np.nan).astype(float)
def save(name,rows):
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
def met(y,p):
    e=p-y
    return dict(N=y.size,RMSE_mm=np.mean(e**2)**.5,MAE_mm=np.mean(abs(e)),Bias_mm=e.mean(),R2=1-np.mean(e**2)/y.var())
def masks():
    return np.isfinite(read(next((proj/'GPM正向实验结果/test_predictions').glob('*.tif'))))
def rawg():
    files=sorted((gpm/'precipitation_GPM_daily').glob('*.nc4'))
    files={re.search(r'(\d{8})-S',p.name)[1]:p for p in files}
    mask=masks(); rows=[]
    for dt in dates:
        days=pd.date_range(dt,periods=dt.days_in_month)
        summed=np.zeros(mask.shape); missing=np.zeros(mask.shape,int)
        for day in days:
            f=files.get(day.strftime('%Y%m%d'))
            if f is None:
                missing+=1;continue
            with h5py.File(f) as d:
                assert d.attrs['BeginDate'].decode()==day.strftime('%Y-%m-%d')
                assert np.allclose(d['lat'][:],np.arange(24.05,36,.1),atol=.0001)
                assert np.allclose(d['lon'][:325],np.arange(90.05,122.5,.1),atol=.0001)
                v=d['precipitation'][0,:325,:].T[::-1]
                bad=(v<0)|~np.isfinite(v); missing+=bad; summed+=np.where(bad,0,v)
        tag=dt.strftime('%Y%m'); y=read(data/'precip_GPM'/f'precip_{tag}_monthly.tif')
        e=(summed-y)[mask]
        rows.append(dict(month=tag,missing_pixel_days=int(missing[mask].sum()),incomplete_cells=int((missing[mask]>0).sum()),max_abs=np.nanmax(abs(e)),mean_abs=np.nanmean(abs(e)),first_cell_raw=summed[mask][0],first_cell_target=y[mask][0]))
    save('GPM逐日原始文件到月标签',rows)
def era():
    mask=masks(); row,col=np.where(mask); lat=35.95-row*.1;lon=90.050003+col*.1
    rows=[]
    with h5py.File(next((raw/'ERA5降水数据').glob('*.nc'))) as d:
        tt=pd.to_datetime(d['valid_time'][:],unit='s'); assert (tt[:240].normalize()==dates).all()
        for i,dt in enumerate(dates):
            y=read(data/'precip_ERA5'/(dt.strftime('%Y%m')+'.tif'))[mask]
            field=d['tp'][i].astype(float)*1000*dt.days_in_month
            coords=[(60-lat)/.25,(lon-60)/.25]
            v=map_coordinates(field,coords,order=1)
            n=map_coordinates(field,coords,order=0)
            rows.append(dict(month=dt.strftime('%Y%m'),days=dt.days_in_month,ratio=y.mean()/v.mean(),bilinear_mae=np.mean(abs(y-v)),nearest_mae=np.mean(abs(y-n)),corr=np.corrcoef(y,v)[0,1],first_cell_expected=v[0],first_cell_target=y[0]))
    save('ERA5月累计核查',rows)
def station():
    dailies={p.stem[-6:]:p for p in (raw/'站点数据').rglob('*.TXT')};monthly=raw/'站点数据月度/站点数据月度'
    rows=[]; flags=[]
    for dt in dates:
        tag=dt.strftime('%Y%m'); d=pd.read_csv(dailies[tag],sep=r'\s+',header=None)
        m=pd.read_csv(monthly/f'station{tag}.txt',sep=r'\s+',header=None).set_index(0)
        clean=(d[9].between(0,30000,inclusive='left'))&(d[12]==0)
        agg=d.loc[clean].groupby(0)[9].agg(['sum','count']); agg=agg[agg['count']==dt.days_in_month].join(m[[3]]).dropna()
        e=agg['sum']/10-agg[3]
        ok=abs(e)<.011
        rows.append(dict(month=tag,monthly=len(m),complete_clean_compared=len(agg),agree_001=int(ok.sum()),max_abs=abs(e).max(),raw_unchecked=len(m)-len(agg)))
        if len(agg) and (~ok).any():flags.extend([(tag,int(k),float(agg.loc[k,'sum']/10),float(agg.loc[k,3])) for k in agg.index[~ok][:2]])
    save('站点日值复算',rows);save('站点日值差异示例',[dict(month=t,id=k,raw=v,target=y) for t,k,v,y in flags])
def results():
    rows=[]; sr=[]; pairs=[]
    for kind,label in [('gpm','GPM'),('era5','ERA5'),('station','站点数据')]:
        for dr,cn in [('forward','正向'),('backcast','回溯')]:
            folder=(proj if kind=='gpm' else proj/'ERA5、站点实验结果')/(label+cn+'实验结果')
            dates1=dates[120:] if dr=='forward' else dates[:120]
            if kind=='station':
                df=pd.read_csv(folder/'station_test_predictions.csv'); y=df.Observed.to_numpy();pred=df.Predicted.to_numpy()
                assert df.duplicated(['SiteIndex','Date']).sum()==0 and set(df.Date)==set(dates1.strftime('%Y-%m-%d'))
                for date,g in df.groupby('Date'):
                    m=pd.read_csv(raw/'站点数据月度/站点数据月度'/('station'+date[:7].replace('-','')+'.txt'),sep=r'\s+',header=None)
                    a=g.merge(m,left_on='StationID',right_on=0,validate='m:1');assert len(a)==len(g) and np.allclose(a.Observed,a[3],atol=.001)
            else:
                ys=[];ps=[]
                for dt in dates1:
                    tag=dt.strftime('%Y%m'); pf=folder/('test_predictions' if kind=='gpm' else 'monthly_predictions')/f'predicted_{tag}.tif'
                    yf=data/('precip_GPM' if kind=='gpm' else 'precip_ERA5')/(f'precip_{tag}_monthly.tif' if kind=='gpm' else tag+'.tif')
                    with rio.open(pf) as a,rio.open(yf) as b:assert a.transform.almost_equals(b.transform) and a.crs==b.crs
                    p=read(pf); t=read(yf); mask=np.isfinite(p);assert np.isfinite(t[mask]).all() and mask.sum()==16868;ys.append(t[mask]);ps.append(p[mask])
                y=np.concatenate(ys);pred=np.concatenate(ps)
            mm=met(y,pred);ref=pd.read_csv(folder/'overall_test_metrics.csv').iloc[0]; rows.append(dict(kind=kind,direction=dr,**mm,max_metric_diff=max(abs(ref[k]-v) for k,v in mm.items())))
            z=np.load(shap/(kind+'_'+dr)/'raw/complete_shap_data.npz',allow_pickle=True);v=z['shap_values'].astype(float);w=z['design_weight'];names=list(z['feature_names']);j=names.index('tcwv');k=names.index('d2m')
            for key,a in [('net',abs(v.sum(1))),('gross',abs(v).sum(1)),('current',abs(v[:,-1]))]:
                amp=np.average(a,weights=w,axis=0);sr.append(dict(kind=kind,direction=dr,method=key,n=len(v),ratio=amp[j]/amp[k],masked_max=abs(z['model_inputs'][:,-1,[-4,-1]]).max(),additivity_mae=np.mean(abs(z['predicted'].ravel()-z['baseline_output'].mean()-v.sum((1,2))))))
    save('六组逐记录精度',rows);save('六组归因复算',sr)
    targets=np.load(control/'paired_data.npz')['target']; kinds=['gpm','era5','station']
    for path in control.rglob('evaluation.npz'):
        dr=path.parent.parent.name; kind,seed=path.parent.name.split('_');hist=path.parent.parent.parent.name
        hist=hist if hist.startswith('history_') else 'none'
        z=np.load(path); v=z['phi'].astype(float);amp=abs(v.sum(1)).mean(0);mm=met((targets[120:] if dr=='forward' else targets[:120])[:,:,kinds.index(kind)].ravel().astype(float),z['predicted'].ravel().astype(float));pairs.append(dict(direction=dr,history=hist,kind=kind,seed=seed,R=amp[1]/amp[6],**mm))
    save('共同站点42模型复算',pairs)
if __name__=='__main__':
    {'era':era,'gpm':rawg,'station':station,'results':results}[sys.argv[1]]()
