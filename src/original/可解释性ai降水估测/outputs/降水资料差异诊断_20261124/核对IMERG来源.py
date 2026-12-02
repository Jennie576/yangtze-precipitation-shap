from pathlib import Path
import calendar
import numpy as np
import pandas as pd
import h5py
import rasterio
out=Path(__file__).resolve().parent
source=out.parent/'站点标签修正与SHAP复算_20261120'/'paired'/'paired_data.npz'
with np.load(source) as f:
    target=f['target'][:,:,0].astype(float)
    rows,cols=np.divmod(f['pixel'],325)
raw=Path('E:/Datasets/Yangtze/GPM/precipitation_GPM_daily')
train=Path('C:/Users/23688/Desktop/data_train/precip_GPM')
dates=pd.date_range('2000-01-01','2019-12-01',freq='MS')
records=[]
for i,month in enumerate(dates):
    path=train/month.strftime('precip_%Y%m_monthly.tif')
    with rasterio.open(path) as r:
        target_grid=r.read(1)[rows,cols]
        lon,lat=rasterio.transform.xy(r.transform,rows,cols)
    aggregate=np.zeros(rows.size)
    days=calendar.monthrange(month.year,month.month)[1]
    for day in range(1,days+1):
        tag=month.replace(day=day).strftime('%Y%m%d')
        file=raw/f'3B-DAY.MS.MRG.3IMERG.{tag}-S000000-E235959.V07B.nc4.SUB.nc4'
        with h5py.File(file) as h:
            assert h.attrs['DOI'].decode()=='10.5067/GPM/IMERGDF/DAY/07'
            field=h['precipitation']
            assert field.attrs['units'].decode()=='mm/day'
            if day==1 and i==0:
                ref_lon=h['lon'][:];ref_lat=h['lat'][:]
                ix=np.abs(np.asarray(lon)[:,None]-ref_lon).argmin(1)
                iy=np.abs(np.asarray(lat)[:,None]-ref_lat).argmin(1)
                assert max(abs(ref_lon[ix]-lon))<1e-4 and max(abs(ref_lat[iy]-lat))<1e-4
            assert np.array_equal(h['lon'][:],ref_lon) and np.array_equal(h['lat'][:],ref_lat)
            vals=field[0][ix,iy]
            assert np.all(np.isfinite(vals)) and np.min(vals)>=0
            aggregate+=vals
    records.append([str(month.date()),days,len(rows),np.max(abs(target_grid-target[i])),np.max(abs(aggregate-target[i])),np.mean(abs(aggregate-target[i]))])
pd.DataFrame(records,columns=['月份','日文件数','站点数','训练格点月档与目标最大差_mm','IMERG日累加与目标最大差_mm','IMERG日累加与目标平均绝对差_mm']).to_csv(out/'产品来源复核.csv',index=False,encoding='utf-8-sig')
print('months,days,max differences:',len(records),sum(v[1] for v in records),np.max(np.array(records,dtype=object)[:,3:].astype(float),axis=0))

