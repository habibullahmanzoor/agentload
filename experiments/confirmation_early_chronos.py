"""Run a prescribed Chronos stage after a period's seed-7 records are ready.

The source/issue-time geometry is seed-independent. This executes the exact
later-stage command and completion protocol, without computing error rankings.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import confirmation_run as runner
import confirmation_replay as replay
from final_confirmation_setup import digest

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results/v20_confirmation"


def main(period):
    manifest_path = FINAL / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if not manifest.get("external_use_provenance_resolved"):
        raise ValueError("Confirmation provenance is unresolved")
    entry = next(p for p in manifest["periods"] if p["name"] == period)
    records = ROOT / entry["records"]
    for dataset in manifest["files"]:
        for horizon in (1, 24, 168):
            run = records / f"{dataset}_{horizon:03d}_7{entry['origin']}"
            if not (run / "run_summary.json").is_file():
                raise ValueError(f"Seed-7 records are not complete: {run}")
    if len(list(FINAL.glob("p*/*/run_summary.json"))) >= 36:
        raise ValueError("Leave further Chronos scheduling to the main controller after the cold-cache batch")
    replay.verify_frozen_sources()
    for audit in manifest["source_audit"].values():
        if digest(ROOT / "data" / audit["file"]) != audit["sha256"]:
            raise ValueError("Final source changed")
    lock = FINAL / "early_chronos.lock"
    descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        command = [str(ROOT / ".venv_chronos/Scripts/python.exe"), "-u",
                   str(ROOT / "experiments/chronos_generic_v8.py"), str(records), str(records / "chronos"),
                   *[f"{d}={ROOT / 'data' / filename}" for d, (filename, _) in manifest["files"].items()]]
        artifacts = [records / "chronos" / f"chronos_{d}.csv" for d in manifest["files"]]
        artifacts.append(records / "chronos/chronos_meta.json")
        runner.stage(command, FINAL / f"chronos_{period}.log", FINAL / f"chronos_{period}.done.json",
                     artifacts, digest(manifest_path))
        replay.verify_frozen_sources()
    finally:
        lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", choices=("p1", "p2", "p3", "p4"), required=True)
    main(parser.parse_args().period)
