"""Run the four independent experiments sequentially and keep live disk logs."""

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    failures = []
    environment = os.environ.copy()
    environment.update(PYTHONUNBUFFERED="1", PYTHONUTF8="1", MPLBACKEND="Agg")
    for kind, direction in [("station", "forward"), ("station", "backcast"),
                            ("era5", "forward"), ("era5", "backcast")]:
        out = ROOT / f"{kind}_{direction}"
        out.mkdir(parents=True, exist_ok=True)
        print(f"\nSTART {kind.upper()} {direction.upper()} | {out}", flush=True)
        command = [sys.executable, "-u", str(ROOT / "scripts" / "run_experiment.py"),
                   "--kind", kind, "--direction", direction]
        with (out / "training.log").open("a", encoding="utf-8", buffering=1) as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace", env=environment)
            for line in process.stdout:
                log.write(line)
                print(line, end="", flush=True)
            code = process.wait()
        if code:
            failures.append(f"{kind}_{direction}")
            print(f"FAILED {kind} {direction}; see error.txt. Continuing independent experiments.", flush=True)
        else:
            print(f"FINISHED {kind} {direction}", flush=True)
    if failures:
        raise RuntimeError(f"Experiments need attention: {failures}")
    print("ALL FOUR EXPERIMENTS COMPLETED", flush=True)


if __name__ == "__main__":
    main()
