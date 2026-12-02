from audit import *
import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
def original():
    import tensorflow as tf
    rows=[]
    for kind,label in [('gpm','GPM'),('era5','ERA5'),('station','站点数据')]:
        for dr,cn in [('forward','正向'),('backcast','回溯')]:
            folder=(proj if kind=='gpm' else proj/'ERA5、站点实验结果')/(label+cn+'实验结果')
            model=tf.keras.models.model_from_json((folder/'model_architecture.json').read_text(encoding='utf-8-sig'));model.load_weights(next(folder.glob('*.weights.h5')))
            z=np.load(shap/(kind+'_'+dr)/'raw/complete_shap_data.npz');x=z['model_inputs'];pred=np.concatenate([model(x[i:i+128],training=False).numpy().ravel() for i in range(0,len(x),128)])
            p=np.expm1(np.clip(pred,0,20));e=p-z['predicted'].ravel()
            rows.append(dict(kind=kind,dir=dr,n=len(p),max_abs=max(abs(e)),mae=abs(e).mean()))
    save('原六组权重回放',rows)
def controls():
    sys.path.insert(0,str(control));import run_control as rc
    import torch
    torch.set_num_threads(2); dataset=np.load(control/'paired_data.npz'); w=dataset['weather']; y=dataset['target']; rows=[]
    for path in control.rglob('evaluation.npz'):
        folder=path.parent; dr=folder.parent.name; kind,seed=folder.name.split('_');hist=folder.parent.parent.name
        i=['gpm','era5','station'].index(kind);fit=np.arange(0,96) if dr=='forward' else np.arange(120,216);test=np.arange(120,240) if dr=='forward' else np.arange(120)
        hist_rain=None
        if hist.startswith('history_'):
            r=np.log1p(y[:,:,['gpm','era5'].index(hist[8:])]);hist_rain=(r-r[fit].mean(dtype=float))/r[fit].std(dtype=float)
        x=rc.sequence_inputs(w,test,0,w[fit].mean((0,1),dtype=float),w[fit].std((0,1),dtype=float),hist_rain); ids=np.linspace(0,len(x)-1,128,dtype=int)
        m=rc.CompactCnnLstm(x.shape[-1]);m.load_state_dict(torch.load(folder/'weights.pt',map_location='cpu',weights_only=True));m.eval()
        with torch.no_grad(): p=m.precipitation(torch.tensor(x[ids])).numpy()
        actual=y[test,:,i].astype(float);clim=np.array([y[fit[fit%12==month],:,i].mean(0) for month in range(12)])
        rmse=np.mean((clim[test%12]-actual)**2)**.5
        z=np.load(path);sp=z['predicted'].ravel()
        rows.append(dict(kind=kind,direction=dr,seed=seed,history=hist,n=len(ids),max_abs=np.max(abs(sp[ids]-p)),gain=1-np.sqrt(np.mean((sp-actual.ravel())**2))/rmse))
    save('配对模型权重及气候态回放',rows)
if __name__=='__main__':{'original':original,'controls':controls}[sys.argv[1]]()
