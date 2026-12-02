import json
import sys
import numpy as np
import pandas as pd
from analyze import OUT,PAIR,DIRS,PRODUCTS,SEEDS,save,plt
sys.path.insert(0,str(PAIR))
import run_control as rc
import torch

def metrics(y,p):
    e=p.astype(float)-y.astype(float)
    return np.sqrt(np.mean(e*e)),np.mean(abs(e))
def main():
    torch.set_num_threads(2)
    with np.load(PAIR/"paired_data.npz") as f:
        weather,targets=f["weather"],f["target"]
    rows=[]
    for dr in DIRS:
        with np.load(PAIR/dr/"design.npz") as f:
            test=f["test_times"]
            x=rc.sequence_inputs(weather,test,0,f["mean"],f["scale"])
        ids=np.linspace(0,len(x)-1,128,dtype=int)
        for pidx,p in enumerate(PRODUCTS):
            y=targets[test,:,pidx].ravel()
            for seed in SEEDS:
                src=PAIR/dr/f"{p}_{seed}"
                with np.load(src/"evaluation.npz") as f:
                    r0,m0=metrics(y,f["predicted"])
                chk=json.loads((src/"complete.json").read_text())
                np.testing.assert_allclose([r0,m0],[chk["rmse"],chk["mae"]],rtol=1e-6)
                for mode,cols in [("drop_tcwv",[1]),("drop_d2m",[6]),("drop_both",[1,6])]:
                    folder=OUT/"models"/dr/mode/f"{p}_{seed}"
                    info=json.loads((folder/"complete.json").read_text())
                    pred=np.load(folder/"predicted.npy")
                    sample=x[ids].copy();sample[:,:,cols]=0
                    model=rc.CompactCnnLstm(x.shape[-1])
                    model.load_state_dict(torch.load(folder/"weights.pt",map_location="cpu",weights_only=True))
                    model.eval()
                    with torch.no_grad():
                        replay=model.precipitation(torch.from_numpy(sample)).numpy()
                    err=np.max(abs(replay-pred[ids]));assert err<.02 and info["columns"]==cols
                    r,m=metrics(y,pred)
                    rows.append(dict(direction=dr,product=p,seed=seed,mode=mode,n=len(y),rmse_full=r0,mae_full=m0,rmse=r,mae=m,delta_rmse=r-r0,delta_mae=m-m0,relative_rmse_pct=100*(r/r0-1),epoch=info["epoch"],replay_max_mm=err))
    a=pd.DataFrame(rows);assert len(a)==54
    save(a,"54次重训逐模型预测误差")
    sums=a.groupby(["direction","product","mode"])[["delta_rmse","delta_mae","relative_rmse_pct"]].agg(["mean","min","max"])
    sums.columns=["_".join(k) for k in sums.columns];save(sums.reset_index(),"删变量三种子结果")
    fig,axs=plt.subplots(1,2,sharey=True,figsize=(10,4),constrained_layout=True)
    for ax,dr in zip(axs,DIRS):
        for i,mode in enumerate(["drop_tcwv","drop_d2m","drop_both"]):
            s=sums.loc[dr].xs(mode,level="mode").loc[PRODUCTS];mu=s.delta_rmse_mean
            ax.errorbar(np.arange(3)+(i-1)*.19,mu,yerr=[mu-s.delta_rmse_min,s.delta_rmse_max-mu],marker="o",ls="none",capsize=3,label={"drop_tcwv":"删整层水汽","drop_d2m":"删露点","drop_both":"同时删除"}[mode])
        ax.axhline(0,color=".5",lw=.8);ax.set_xticks(range(3),["GPM","ERA5","站点"]);ax.set_title({"forward":"正向","backcast":"回溯"}[dr])
    axs[0].set_ylabel("相对完整模型的 RMSE 变化（mm）")
    axs[1].legend(fontsize=8);fig.savefig(OUT/"删变量误差变化.png",dpi=190);plt.close(fig)
if __name__=="__main__":
    main()
