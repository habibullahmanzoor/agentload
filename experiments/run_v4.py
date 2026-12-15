"""Run the full v4 grid (3 datasets x 3 horizons x 2 origins x seeds).

Settings below were fixed before any v4 result was inspected. Finished cases are
skipped, so an interrupted sweep can be restarted with the same command.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "v4"
sys.path.insert(0, str(ROOT / "experiments"))
from run_internal_review import DATASETS, EARLIER_END  # same windows as before

SEEDS = [7, 11, 23, 42, 101]
HORIZONS = [1, 24, 168]
DEEP_EPOCHS, GATE_EPOCHS = 20, 18


def run_case(case):
    dataset, horizon, seed, origin = case
    filename, series, hours, end = DATASETS[dataset]
    if dataset == "UCI" and origin == "primary":
        hours = 6750
    if origin == "earlier":
        end = EARLIER_END[dataset]
    suffix = "_earlier" if origin == "earlier" else ""
    output = RESULTS / f"{dataset}_{horizon:03d}_{seed}{suffix}"
    if (output / "run_summary.json").exists():
        return None
    output.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-u", str(ROOT / "agentic_load_forecasting_simulation.py"), "--review",
        "--dataset", "real", "--data-path", str(ROOT / "data" / filename),
        "--n-series", str(series), "--n-hours", str(hours), "--window-end", end,
        "--horizon", str(horizon), "--seed", str(seed), "--output-dir", str(output),
        "--compare-deep", "--use-deep-agent",
        "--deep-epochs", str(DEEP_EPOCHS), "--gate-epochs", str(GATE_EPOCHS),
    ]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONWARNINGS="ignore")
    start = time.time()
    with (output / "console.log").open("w", encoding="utf-8") as log:
        print(subprocess.list2cmdline(command), file=log, flush=True)
        code = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    status = "OK" if code == 0 else f"FAILED({code})"
    print(f"{status} {output.name} {time.time() - start:.0f}s", flush=True)
    return None if code == 0 else output.name


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    code_hash = sha256((ROOT / "agentic_load_forecasting_simulation.py").read_bytes()).hexdigest()
    (RESULTS / "sweep_config.json").write_text(json.dumps(dict(
        seeds=args.seeds, horizons=HORIZONS, deep_epochs=DEEP_EPOCHS, gate_epochs=GATE_EPOCHS,
        simulation_sha256=code_hash), indent=2), encoding="utf-8")
    cases = [(d, h, s, o) for s in args.seeds for h in HORIZONS for d in DATASETS for o in ("primary", "earlier")]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        failed = [name for name in executor.map(run_case, cases) if name]
    print(f"SWEEP FINISHED: {len(cases)} cases, {len(failed)} failed: {failed}", flush=True)
