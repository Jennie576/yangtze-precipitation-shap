from pathlib import Path
import json
import sys
import numpy as np
OUT=Path(__file__).resolve().parent
REVISED=OUT.parent/"站点标签修正与SHAP复算_20261120"
PAIR=REVISED/"paired"
sys.path.insert(0,str(PAIR))
import run_control as rc
import torch

def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    def tensor(a):
        return torch.as_tensor(a,dtype=torch.float32,device=device)
    with np.load(PAIR/"paired_data.npz") as f:
        w,y=f["weather"],f["target"]
    assert rc.CORE[1]=="tcwv" and rc.CORE[6]=="d2m"
    for dr in ["forward","backcast"]:
        with np.load(PAIR/dr/"design.npz") as f:
            fit,val,test=[f[k] for k in ["fit_times","val_times","test_times"]]
            base=[tensor(rc.sequence_inputs(w,t,floor,f["mean"],f["scale"])) for t,floor in [(fit,fit[0]),(val,fit[0]),(test,0)]]
        for mode,cols in [("drop_tcwv",[1]),("drop_d2m",[6]),("drop_both",[1,6])]:
            inputs=[x.clone() for x in base]
            for x in inputs:
                x[:,:,cols]=0
            for j,p in enumerate(rc.PRODUCTS):
                for seed in rc.SEEDS:
                    folder=OUT/"models"/dr/mode/f"{p}_{seed}"
                    folder.mkdir(parents=True,exist_ok=True)
                    if (folder/"complete.json").exists(): continue
                    m,epoch,loss=rc.fit(inputs[0],tensor(np.log1p(y[fit,:,j]).ravel()),inputs[1],tensor(np.log1p(y[val,:,j]).ravel()),seed,42,768)
                    torch.save(m.state_dict(),folder/"weights.pt")
                    pred=rc.predictions(m,inputs[2],True).cpu().numpy()
                    assert len(pred)==19560 and np.isfinite(pred).all()
                    np.save(folder/"predicted.npy",pred)
                    rc.write_json(folder/"complete.json",dict(mode=mode,columns=cols,product=p,seed=seed,direction=dr,epoch=epoch,val_loss=loss,device=str(device)))
                    print("DONE",dr,mode,p,seed,flush=True)
if __name__=="__main__":
    main()
