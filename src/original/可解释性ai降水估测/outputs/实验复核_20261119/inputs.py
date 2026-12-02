from audit import *
from scipy.ndimage import binary_erosion
from rasterio.warp import reproject,Resampling
from rasterio.transform import from_origin

def weather():
    mask=masks(); rr,cc=np.where(mask);lat=35.95-rr*.1;lon=90.050003+cc*.1
    interior=binary_erosion(mask,iterations=4)[mask]
    dirs=[('omega500','w',raw/'Vertical velocity','omega500'),('tcwv','tcwv',raw/'Total column water vapour','tcwv'),('t2m','t2m',Path('E:/Datasets/Yangtze/t2m/raw'),'DATA_resampled_GPM/t2m'),('sh850','q',raw/'Specific humidity-850 daily','Specific humidity-850 daily'),('rh850','r',raw/'relative_humidity_850 daily','relative_humidity_850 daily'),('u850','u',raw/'u850','u850'),('d2m','d2m',Path('E:/Datasets/Yangtze/2m dewpoint temperature/raw'),'DATA_resampled_GPM/d2m'),('msl','msl',raw/'Mean sea level pressure','DATA_resampled_GPM/msl')]
    rows=[]; traces=[]
    z=np.load(proj/'ERA5、站点实验结果/data/era5_dataset.npz');print(z.files,flush=True);features=z['features'];pix=z['entities'];assert np.array_equal(pix,np.flatnonzero(mask))
    for j,(name,var,src,training) in enumerate(dirs):
        files=sorted((data/training).glob('*.tif'))
        idx={re.search(r'((?:19|20)\d\d)[_-]?(0[1-9]|1[0-2])',f.stem).group(0).replace('_','').replace('-',''):f for f in files}
        for year in [2000,2010,2019]:
            f=next(src.rglob(f'*{year}.nc'),None) or next(src.rglob('*2000-2020.nc'))
            with h5py.File(f) as d:
                times=d['valid_time'];unit,origin=times.attrs['units'].decode().split(' since ')
                td=pd.to_datetime(origin)+pd.to_timedelta(times[:],unit={'days':'D','seconds':'s','hours':'h'}[unit])
                lats=d['latitude'][:];lons=d['longitude'][:]
                for month in (1,4,7,10):
                    ti=(year-2000)*12+month-1;tag=f'{year}{month:02}'
                    ids=np.flatnonzero((td.year==year)&(td.month==month))
                    daily=d[var][ids[0]:ids[-1]+1]
                    field=daily.mean(0,dtype=float).squeeze()
                    y=read(idx[tag])[mask];c=features[ti,:,j];coords=[(lat-lats[0])/(lats[1]-lats[0]),(lon-lons[0])/(lons[1]-lons[0])]
                    ref=map_coordinates(field,coords,order=1,mode='nearest');err=abs(y-ref)
                    maxref=map_coordinates(daily.max(0).squeeze().astype(float),coords,order=1,mode='nearest')
                    nearest=map_coordinates(field,coords,order=0,mode='nearest')
                    chain_mae=np.nan
                    with rio.open(idx[tag]) as dst:
                        def warp(arr,src_transform,dst_transform,shape,method):
                            dest=np.full(shape,np.nan,dtype=float)
                            reproject(arr,dest,src_transform=src_transform,dst_transform=dst_transform,src_crs=dst.crs,dst_crs=dst.crs,src_nodata=np.nan,dst_nodata=np.nan,resampling=method)
                            return dest
                        orig=from_origin(lons[0]-.125,lats[0]+.125,.25,.25)
                        if name in ['d2m','t2m','msl']:
                            middle=data/({'d2m':'d2m','t2m':'t2m','msl':'Mean sea level pressure'}[name])/idx[tag].name
                            if name=='msl':
                                middle=data/'Mean sea level pressure'/f'msl_{tag}_mean_clip.tif'
                            if middle.exists():
                                with rio.open(middle) as mid:
                                    original_mid=warp(field,orig,mid.transform,mid.shape,Resampling.average)
                                    original_mid[~np.isfinite(read(middle))]=np.nan
                                    rebuilt=warp(original_mid,mid.transform,dst.transform,dst.shape,Resampling.bilinear)
                                    chain_mae=np.nanmean(abs(rebuilt[mask]-y))
                        if name=='rh850':
                            rebuilt=warp(daily.max(0).squeeze().astype(float),orig,dst.transform,dst.shape,Resampling.average)
                            chain_mae=np.nanmean(abs(rebuilt[mask]-y))
                            after_max=np.max([map_coordinates(day.squeeze().astype(float),coords,order=1) for day in daily],axis=0)
                    rows.append(dict(feature=name,ym=tag,raw_n=len(ids),raw_unit=d[var].attrs['units'].decode(),input_min=y.min(),input_max=y.max(),max_cache_diff=max(abs(y-c)),raw_mae=err.mean(),interior_mae=err[interior].mean(),max_abs=err.max(),corr=np.corrcoef(y,ref)[0,1],median_diff=np.median(y-ref),p99_abs=np.quantile(err,.99),monthly_max_mae=np.mean(abs(y-maxref)),mean_nearest_mae=np.mean(abs(y-nearest))))
                    rows[-1]['alternative_chain_mae']=chain_mae
                    if name=='rh850': rows[-1]['bilinear_daily_then_max_mae']=np.mean(abs(after_max-y))
    save('八变量原始场抽核',rows)
def stations():
    pred=pd.concat([pd.read_csv(p/'station_test_predictions.csv') for p in (proj/'ERA5、站点实验结果').glob('站点*实验结果')]);rows=[];bad=[]
    for dt in dates:
        tag=dt.strftime('%Y%m');g=pred[pred.Date==dt.strftime('%Y-%m-%d')].set_index('StationID')
        d=pd.read_csv(next((raw/'站点数据').rglob('*'+tag+'.TXT')),sep=r'\s+',header=None)
        d=d[d[0].isin(g.index)].copy();q=d[9]; value=q.where(q<30000,np.nan).where(q!=32700,0)
        for base in [30000,31000,32000]:
            s=(q>=base)&(q<base+(700 if base==32000 else 1000));value.loc[s]=q[s]-base
        clean=(value>=0)&d[12].eq(0);d['valid']=clean;d['mm']=value.where(clean)/10
        a=d.groupby(0).agg(mm=('mm','sum'),n=('valid','sum'),days=(6,'nunique'),raw_rows=(6,'size')).join(g.Observed)
        full=(a.n==dt.days_in_month)&(a.days==dt.days_in_month)&(a.raw_rows==dt.days_in_month);e=a.mm-a.Observed
        mismatch=abs(e)>.011
        for k,rec in a.loc[(~full)|mismatch].iterrows():
            s=d[d[0]==k]
            bad.append(dict(ym=tag,id=k,estimated_sum=rec.mm,saved=rec.Observed,valid_days=rec.n,days=dt.days_in_month,missing_32766=int(s[9].eq(32766).sum()),nonzero_qc=int(s[12].ne(0).sum()),qc_codes=','.join(map(str,sorted(s[12].unique()))),flags=','.join(map(str,s.loc[~clean.loc[s.index],9].unique()))))
        rows.append(dict(ym=tag,test_n=len(g),daily_sites=len(a),full=full.sum(),full_agree=(full&~mismatch).sum(),incomplete=(~full).sum(),full_max_abs=abs(e[full]).max()))
    save('建模站点特殊码核查',rows);save('站点需核实明细',bad)
if __name__=='__main__':{'station':stations,'weather':weather}[sys.argv[1]]()
