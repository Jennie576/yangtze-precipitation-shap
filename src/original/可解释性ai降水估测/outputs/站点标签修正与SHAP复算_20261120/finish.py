from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
from jobs import base, launch

def wait_for(ready,job):
    while not ready():
        err=base/("job_"+job+".err")
        if err.exists() and err.stat().st_size>0:
            raise RuntimeError(str(err))
        time.sleep(15)

def verify_pair():
    wait_for(lambda:len(list((base/"paired").rglob("complete.json")))==42,"paired")
    launch("对照权重回放",["verify_models.py","paired"])

def verify_station():
    wait_for(lambda:all((base/"unified"/("station_"+d)/"verification.json").is_file() for d in ("forward","backcast")),"station")
    launch("站点权重回放",["verify_models.py","station"])

if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks=[pool.submit(f) for f in (verify_pair,verify_station)]
        for result in tasks:
            result.result()
    wait_for(lambda:all((base/"shap"/("station_"+d)/"status.json").is_file() and '"shap_complete"' in (base/"shap"/("station_"+d)/"status.json").read_text(encoding="utf-8") for d in ("forward","backcast")),"station")
    launch("汇总所有实验",["summarize.py"])
    launch("生成报告",["report.py"])
