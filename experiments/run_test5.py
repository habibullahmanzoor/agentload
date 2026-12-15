"""Whole fifth test, unattended: forecasters, then the frozen analysis (once).

The leakage test is run alone BEFORE this script and must have passed. Order: seed 7 of both blocks first
(it creates the classical-model cache); then LightGBM and Chronos run while the other seeds train (both
need only issue times, which are the same for every seed). At the end the CPU power setting changed by
turbo.py is restored. Finished cases are skipped, so an interrupted run restarts with the same command.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import atexit
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import run_confirm as rc  # noqa: E402
from confirm5_setup import BLOCKS, CONFIRM5, FILES5, window5  # noqa: E402
from thermal import wait_until_cool  # noqa: E402

rc.FILES = FILES5
FREEZE = CONFIRM5 / "FREEZE_SHA256.txt"
LEAK = ROOT / "results" / "v9_leakcheck" / "result.json"
DATASETS = ("AUS", "UCI", "EUR")


def verify_freeze():
    bad, checked = [], 0
    for entry in FREEZE.read_text(encoding="utf-8").splitlines():
        if " *" not in entry:
            continue
        digest, name = entry.split(" *", 1)
        checked += 1
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            bad.append(name)
    if bad or not checked:
        sys.exit(f"FREEZE VIOLATION: {bad} (checked {checked})")
    print(f"{checked} frozen files verified", flush=True)


def require_leak_pass():
    if not (LEAK.exists() and json.loads(LEAK.read_text())["passed"]):
        sys.exit("LEAK TEST NOT PASSED: nothing is run")
    print("leak test passed", flush=True)


def run(job):
    block, (dataset, horizon, seed, origin) = job
    root = CONFIRM5 / block
    if not (root / f"{dataset}_{horizon:03d}_{seed}{origin}" / "run_summary.json").exists():
        wait_until_cool(f"{block} {dataset} {horizon} {seed}{origin}")
    failed = rc.run_case((dataset, horizon, seed, origin), root=root, spec=window5(dataset, block, origin))
    return None if failed is None else f"{block}/{failed}"


def step(label, command, log):
    wait_until_cool(label)
    with (CONFIRM5 / log).open("w", encoding="utf-8") as handle:
        code = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                              env=dict(os.environ, PYTHONWARNINGS="ignore", OMP_NUM_THREADS="8")).returncode
    print(f"STEP {label}: {'OK' if code == 0 else f'FAILED({code})'}", flush=True)
    return code == 0


def grid(seeds):
    return [(block, (d, h, s, o)) for s in seeds for h in rc.HORIZONS for d in DATASETS
            for block in BLOCKS for o in BLOCKS[block]]


def side_steps():
    """LightGBM/holiday experts, then Chronos, block by block; each needs only the finished seed-7 records."""
    for block in BLOCKS:
        root = CONFIRM5 / block
        done = step(f"LightGBM and holiday experts ({block})",
                    [sys.executable, "-u", str(ROOT / "experiments" / "extra_experts_v8.py"), str(root),
                     str(root / "extra"), *[f"{d}={f}:{n}" for d, (f, n) in FILES5.items()]],
                    f"extra_{block}.log")
        if not (done and step(f"Chronos ({block})",
                              [str(ROOT / ".venv_chronos" / "Scripts" / "python.exe"), "-u",
                               str(ROOT / "experiments" / "chronos_generic_v8.py"), str(root),
                               str(root / "chronos"), *[f"{d}={ROOT / 'data' / f}" for d, (f, _) in FILES5.items()]],
                              f"chronos_{block}.log")):
            return False
    return True


def main():
    verify_freeze()
    require_leak_pass()
    with ThreadPoolExecutor(max_workers=4) as executor:  # seed 7 first: it creates the classical-model cache
        failed = [n for n in executor.map(run, grid([7])) if n]
    print("BATCH [7] FINISHED", flush=True)
    if failed:
        sys.exit(f"seed-7 failures: {failed}")
    with ThreadPoolExecutor(max_workers=1) as side:
        extras = side.submit(side_steps)
        with ThreadPoolExecutor(max_workers=4) as executor:
            failed = [n for n in executor.map(run, grid(rc.SEEDS[1:])) if n]
        print(f"EXPERTS FINISHED: {len(failed)} failed: {failed}", flush=True)
        extras_ok = extras.result()
    if failed or not extras_ok:
        sys.exit(1)
    verify_freeze()
    if (CONFIRM5 / "summary" / "report.json").exists():
        sys.exit("analysis already exists; it is run once")
    if not step("frozen analysis", [sys.executable, "-u", str(ROOT / "experiments" / "analyse_confirm5.py")],
                "analysis.log"):
        sys.exit(1)
    print("TEST 5 FINISHED", flush=True)


if __name__ == "__main__":
    atexit.register(lambda: subprocess.run([sys.executable, str(ROOT / "experiments" / "turbo.py"), "restore"]))
    main()
