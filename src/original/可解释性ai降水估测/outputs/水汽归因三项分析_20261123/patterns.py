import numpy as np
import pandas as pd
from analyze import OUT,REV,MAIN,DIRS,PRODUCTS,VARS,save,plt
def main():
    rows=[]
    for dr in DIRS:
        for p in PRODUCTS:
            base=REV/"shap" if p=="station" else MAIN
            with np.load(base/f"{p}_{dr}"/"raw/complete_shap_data.npz") as f:
                x=f["shap_values"];w=f["design_weight"];names=list(f["feature_names"]);time=f["time_index"]
            for v in VARS:
                a,b=x[:,-2,names.index(v)].astype(float),x[:,-1,names.index(v)].astype(float)
                for scope,flag in [("all",np.ones(len(w),bool))]:
                    avg=lambda z:np.average(z[flag],weights=w[flag])
                    pairloss=abs(a)+abs(b)-abs(a+b)
                    rows.append(dict(direction=dr,product=p,feature=v,scope=scope,n=flag.sum(),opposite_sign_percent=100*avg(a*b<0),two_step_loss_mm=avg(pairloss),two_step_gross_mm=avg(abs(a)+abs(b))))
    save(pd.DataFrame(rows),"当月与前一月方向核对")
    s=pd.read_csv(OUT/"分组配对差三种子汇总.csv")
    fig,axes=plt.subplots(1,2,figsize=(10.2,4),sharey=True,constrained_layout=True)
    for ax,group,levels,labels in [(axes[0],"season",["DJF","MAM","JJA","SON"],["冬季","春季","夏季","秋季"]),(axes[1],"rain",["0-10","10-50","50-100","100-200","200-inf"],["<10","10–50","50–100","100–200","≥200"])]:
        for j,dr in enumerate(DIRS):
            d=s[(s.group==group)&(s.history=="none")&(s.direction==dr)].set_index('level').loc[levels]
            y=d.net_mean
            ax.errorbar(np.arange(len(y))+(j-.5)*.16,y,yerr=[y-d.net_min,d.net_max-y],ls="none",marker="o",capsize=3,label={"forward":"正向","backcast":"回溯"}[dr])
        ax.axhline(0,color=".5",lw=.8);ax.set_xticks(range(len(levels)),labels)
    axes[0].set_ylabel("GPM 与 ERA5 的净归因比之差");axes[1].set_xlabel("站点实测月降水（mm）")
    axes[0].legend();fig.savefig(OUT/"季节与雨量分组.png",dpi=190);plt.close(fig)
if __name__=="__main__":
    main()
