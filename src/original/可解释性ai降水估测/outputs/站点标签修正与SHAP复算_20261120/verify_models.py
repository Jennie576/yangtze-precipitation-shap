import hashlib
import sys
import numpy as np
import pandas as pd
from repair import OUT, ORIG
from summarize import csv, read, score, PRODUCTS, DIRS, contributions

def controls():
    pair=OUT/"paired"
    sys.path.insert(0,str(pair))
    import run_control as rc
    import torch
    torch.set_num_threads(2)
    with np.load(pair/"paired_data.npz") as f:
        w,y=f["weather"],f["target"]
    results=[]
    for folder in sorted(p for p in pair.glob("**/*") if p.is_dir() and (p/"design.npz").is_file()):
        h=folder.parent.name.removeprefix("history_") if folder.parent!=pair else None
        dr=folder.name
        with np.load(folder/"design.npz") as f:
            fit=f["fit_times"];test=f["test_times"]; ids=f["explain_rows"]; check=f["quadrature_check_rows"]
            mean=w[fit].mean((0,1),dtype=float);scale=w[fit].std((0,1),dtype=float)
            np.testing.assert_allclose(mean,f["mean"]);np.testing.assert_allclose(scale,f["scale"])
        hist=None
        if h:
            raw=np.log1p(y[:,:,PRODUCTS.index(h)])
            hist=(raw-raw[fit].mean(dtype=float))/raw[fit].std(dtype=float)
        x=rc.sequence_inputs(w,test,0,mean,scale,hist)
        sample=np.linspace(0,len(x)-1,128,dtype=int)
        for path in folder.glob("*/complete.json"):
            case=path.parent
            meta=read(path);pr=meta["product"];j=PRODUCTS.index(pr)
            m=rc.CompactCnnLstm(x.shape[-1])
            m.load_state_dict(torch.load(case/"weights.pt",map_location="cpu",weights_only=True))
            m.eval()
            with torch.no_grad():
                pred=m.precipitation(torch.tensor(x[sample])).numpy().ravel()
            obs=y[test,:,j].ravel()
            with np.load(case/"evaluation.npz") as f:
                stored=f["predicted"].ravel()
                diff=float(np.max(np.abs(stored[sample]-pred)))
                assert diff<.01
                residual=stored[ids]-meta["baseline_output"]-f["phi"].sum(axis=(1,2),dtype=float)
                np.testing.assert_allclose(f["residual"],residual,atol=.0001)
                assert np.isfinite(residual).all()
                score_new=score(obs,stored)
                np.testing.assert_allclose(score_new["RMSE"],meta["rmse"],rtol=2e-6)
                phi_check=f["phi_check"]
                if h:
                    assert np.max(np.abs(f["phi"][:,-1,-2:]))==0.
                hi,_=contributions(phi_check,None,{})
                lo,_=contributions(f["phi"][check],None,{})
            results.append(dict(history=h or "none",direction=dr,product=pr,seed=meta["seed"],n=len(obs),
                      replay_n=len(sample),replay_max_abs_mm=diff,shap_residual_MAE_mm=np.abs(residual).mean(),
                      check_N=len(check),check_change_net=hi["net"]-lo["net"],
                      check_change_gross=hi["gross"]-lo["gross"],check_change_current=hi["current"]-lo["current"],
                      rmse_mm=score_new["RMSE"],climatology_rmse_mm=meta["climatology_rmse"]))
    assert len(results)==42
    csv(pd.DataFrame(results),"共同站点42模型_权重回放及归因核验")

def stations():
    import tensorflow as tf
    sys.path.insert(0,str(ORIG/"scripts"))
    import common as c
    c.ROOT=OUT/"unified"
    data=c.prepare_dataset("station")
    checks=[]
    for dr in DIRS:
        path=c.ROOT/("station_"+dr)
        m=tf.keras.models.model_from_json((path/"model_architecture.json").read_text(encoding="utf-8-sig"))
        m.load_weights(path/"final_model.weights.h5")
        scaler=read(path/"feature_scaler.json")
        mean=np.asarray(scaler["mean"],np.float32)
        scale=np.asarray(scaler["scale"],np.float32)
        with np.load(path/"test_predictions.npz") as f:
            t,e=f["time_index"],f["entity_index"]
            obs,p=f["observed"],f["predicted"]
        np.testing.assert_array_equal(obs,data.target[t,e])
        numerator=0.; maxerr=0.
        for start in range(0,len(p),1024):
            ids=slice(start,start+1024)
            x,_=c.build_batch(data,t[ids],e[ids],mean,scale,0)
            assert np.all(x[:,-1,data.precip_channel]==0)
            replay=np.expm1(np.clip(m(x,training=False).numpy().ravel(),0,20))
            err=np.abs(replay-p[ids])
            numerator+=err.sum()
            maxerr=max(maxerr,err.max())
        assert maxerr<.01
        checks.append(dict(direction=dr,n=len(p),max_abs_mm=maxerr,mae_mm=numerator/len(p),model_sha256=hashlib.sha256((path/"final_model.weights.h5").read_bytes()).hexdigest()))
    csv(pd.DataFrame(checks),"站点两模型_全测试集权重回放")
if __name__=="__main__":
    {"paired":controls,"station":stations}[sys.argv[1]]()
