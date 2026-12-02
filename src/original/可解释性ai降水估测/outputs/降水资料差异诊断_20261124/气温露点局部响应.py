from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
out=Path(__file__).resolve().parent
pair=out.parent/'站点标签修正与SHAP复算_20261120'/'paired'
sys.path.insert(0,str(pair))
import run_control as rc
torch.set_num_threads(3)
with np.load(pair/'paired_data.npz') as f: w=f['weather']
ans=[]
for direction in ['forward','backcast']:
    with np.load(pair/direction/'design.npz') as f:
        times=f['test_times']; rows=f['explain_rows']; mean=f['mean'];scale=f['scale']
    X=rc.sequence_inputs(w,times,0,mean,scale)[rows]
    time=times[rows//163];site=rows%163
    # Keep both symmetric dewpoint perturbations below dry-bulb temperature.
    good=(w[time,site,2]-w[time,site,6])>.25
    xx=torch.tensor(X[good])
    for seed in [43,149,271]:
        for tag in ['gpm','era5']:
            fold=pair/direction/f'{tag}_{seed}'
            model=rc.CompactCnnLstm(xx.shape[-1])
            model.load_state_dict(torch.load(fold/'weights.pt',map_location='cpu',weights_only=True));model.eval()
            with np.load(fold/'evaluation.npz') as f: ref=f['predicted'].ravel()[rows[good]]
            with torch.no_grad():
                def predict(v): return torch.cat([model.precipitation(u) for u in v.split(256)]).numpy()
                np.testing.assert_allclose(predict(xx),ref,rtol=2e-5,atol=.01)
                for typ,cols,step in [('固定气温变露点',[6],.25),('气温露点同升降',[2,6],.25),('固定露点变气温',[2],.25),('仅变整层水汽',[1],.25)]:
                    up=xx.clone();dn=xx.clone()
                    for j in cols:
                        up[:,-1,j]+=step/scale[j];dn[:,-1,j]-=step/scale[j]
                    r=(predict(up)-predict(dn))/(2*step)
                    ans.append([direction,seed,tag,typ,len(r),r.mean(),np.mean(abs(r)),np.median(r),ref.mean(),100*r.mean()/ref.mean()])
df=pd.DataFrame(ans,columns=['方向','种子','目标','目标月局部变动','样本量','平均有符号响应_mm每单位','平均绝对响应_mm每单位','中位数响应','该模型样本平均估测_mm','平均响应除以平均估测_pct每单位'])
df.to_csv(out/'固定权重气温露点局部响应.csv',index=False,encoding='utf-8-sig')
p=df.pivot(index=['方向','种子'],columns=['目标月局部变动','目标'],values='平均有符号响应_mm每单位')
print(p.round(2).to_string());print(df.groupby('方向').样本量.first())


