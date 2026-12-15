"""Run the prespecified CPU benchmark and retain a console log per case."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "internal_review"
DATASETS = {
    "AUS": ("australian_electricity_demand_dataset.zip", 5, 3840, "2015-01-05 00:00"),
    "UCI": ("electricityloaddiagrams20112014.zip", 6, 3840, "2014-12-27 00:00"),
    "GEF": ("gefcom2014_l1_train.csv", 1, 6800, "2009-12-30 00:00"),
}
EARLIER_END = {
    "AUS": "2014-10-24 00:00",
    "UCI": "2014-09-30 00:00",
    "GEF": "2009-05-15 00:00",
}


def run_case(case):
    dataset, horizon, seed, origin = case
    filename, series, hours, end = DATASETS[dataset]
    if dataset == "UCI" and origin == "primary":
        hours = 6750
    if origin == "earlier":
        end = EARLIER_END[dataset]
    suffix = "_earlier" if origin == "earlier" else ""
    output = RESULTS / f"{dataset}_{horizon:03d}_{seed}{suffix}"
    output.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-u", str(ROOT / "agentic_load_forecasting_simulation.py"), "--review",
        "--dataset", "real", "--data-path", str(ROOT / "data" / filename),
        "--n-series", str(series), "--n-hours", str(hours), "--window-end", end,
        "--horizon", str(horizon), "--seed", str(seed), "--output-dir", str(output),
        "--compare-deep", "--use-deep-agent", "--deep-epochs", "3", "--gate-epochs", "12",
    ]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (output / "console.log").open("w", encoding="utf-8") as log:
        print(subprocess.list2cmdline(command), file=log, flush=True)
        subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f"Completed {dataset}, {horizon} h, seed {seed}, {origin} origin", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 24, 168])
    parser.add_argument("--origin", choices=["primary", "earlier", "both"], default="primary")
    args = parser.parse_args()
    origins = ["primary", "earlier"] if args.origin == "both" else [args.origin]
    cases = [(dataset, horizon, seed, origin) for seed in args.seeds for horizon in args.horizons
             for dataset in args.datasets for origin in origins]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(run_case, cases))
