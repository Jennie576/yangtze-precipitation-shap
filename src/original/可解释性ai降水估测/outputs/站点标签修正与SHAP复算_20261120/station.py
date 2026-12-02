from types import SimpleNamespace
import sys
from repair import OUT, ORIG, SHAP
sys.path.insert(0,str(ORIG/"scripts"))
import common as unified
unified.ROOT=OUT/"unified"
if sys.argv[1]=="train":
    import run_experiment as exp
    for direction in sys.argv[2:]:
        exp.run(SimpleNamespace(kind="station",direction=direction,check_only=False,evaluate_only=False))
elif sys.argv[1]=="shap":
    del sys.modules["common"]
    sys.path.insert(0,str(SHAP/"scripts"))
    import compute_shap as explain
    explain.c.ROOT=OUT/"shap"
    explain.c.UNIFIED=unified.ROOT
    explain.c.unified_module=lambda:unified
    data,climate=explain.c.load_dataset("station")
    for direction in sys.argv[2:]:
        explain.run(data,climate,direction)
else:
    raise ValueError(sys.argv[1])