import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

base = Path(__file__).resolve().parent
env = os.environ.copy()
env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", TF_NUM_INTRAOP_THREADS="6", TF_NUM_INTEROP_THREADS="2", OMP_NUM_THREADS="6", TF_CPP_MIN_LOG_LEVEL="2", MPLBACKEND="Agg")
def launch(name,args):
    with (base/(name+".log")).open("ab") as log:
        print(datetime.now().isoformat(),name,flush=True)
        subprocess.run([sys.executable,"-u",*args],cwd=base,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
if __name__ == '__main__':
    if sys.argv[1]=="paired":
        launch("对照_无历史",["paired/run_control.py"])
        launch("对照_含历史",["paired/run_control.py","--history","gpm","era5"])
    else:
        for direction in ["forward","backcast"]:
            launch("站点训练_"+direction,["station.py","train",direction])
        for direction in ["forward","backcast"]:
            launch("站点归因_"+direction,["station.py","shap",direction])
    