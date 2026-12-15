"""Expert runs for the confirmation grid: 3 sources x 3 leads x 2 windows x 5 seeds.

Classical models do not depend on the seed, so seed 7 fits and caches them and the
other seeds reuse the cache. Neural models train on the GPU. Finished cases are
skipped, so an interrupted sweep restarts with the same command.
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
sys.path.insert(0, str(ROOT / "experiments"))
from confirm_setup import CONFIRM, ENDS, FILES, window  # noqa: E402

SEEDS = [7, 11, 23, 42, 101]
HORIZONS = [1, 24, 168]
DEEP_EPOCHS = 20


def command(dataset, horizon, seed, origin, output, spec, device):
    filename, series = FILES[dataset]
    return [sys.executable, "-u", str(ROOT / "agentic_load_forecasting_simulation.py"), "--review",
            "--experts-only", "--compare-deep", "--dataset", "real", "--data-path", str(ROOT / "data" / filename),
            "--n-series", str(series), "--n-hours", str(spec["n_hours"]), "--window-end", spec["end"],
            "--calib-start", spec["calib_start"], "--test-start", spec["test_start"],
            "--horizon", str(horizon), "--seed", str(seed), "--output-dir", str(output),
            "--deep-epochs", str(DEEP_EPOCHS), "--neural-device", device,
            "--classical-cache", str(output.parent / "_classical" / f"{dataset}_{horizon:03d}{origin}.joblib")]


def run_case(case, root=CONFIRM, spec=None, device="cuda"):
    dataset, horizon, seed, origin = case
    output = root / f"{dataset}_{horizon:03d}_{seed}{origin}"
    if (output / "run_summary.json").exists():
        return None
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONWARNINGS="ignore")
    start = time.time()
    with (output / "console.log").open("w", encoding="utf-8") as log:
        code = subprocess.run(command(dataset, horizon, seed, origin, output, spec or window(dataset, origin),
                                      device), cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"{'OK' if code == 0 else f'FAILED({code})'} {output.name} {time.time() - start:.0f}s", flush=True)
    return None if code == 0 else output.name


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    CONFIRM.mkdir(parents=True, exist_ok=True)
    code_hash = sha256((ROOT / "agentic_load_forecasting_simulation.py").read_bytes()).hexdigest()
    (CONFIRM / "sweep_config.json").write_text(json.dumps(dict(
        seeds=SEEDS, horizons=HORIZONS, deep_epochs=DEEP_EPOCHS, neural_device="cuda",
        simulation_sha256=code_hash), indent=2), encoding="utf-8")
    failed = []
    for batch in ([7], SEEDS[1:]):  # seed 7 first: it creates the classical-model cache
        cases = [(d, h, s, o) for s in batch for h in HORIZONS for d in ENDS for o in ("", "_earlier")]
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            failed += [n for n in executor.map(run_case, cases) if n]
    print(f"CONFIRM EXPERTS FINISHED: {len(failed)} failed: {failed}", flush=True)
