"""Resume the fixed confirmation pipeline from a prepared source manifest.

--plan writes commands without launching anything. Executions verify source
hashes, preserve failures and reuse only matching completed artifacts.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import confirmation_replay as replay
from final_confirmation_setup import atomic_json, digest
import run_confirm as rc

ROOT = Path(__file__).resolve().parents[1]


def build_jobs(manifest):
    previous = rc.FILES
    rc.FILES = {d: tuple(v) for d, v in manifest["files"].items()}
    jobs = []
    try:
        for entry in manifest["periods"]:
            for seed in manifest["seeds"]:
                for horizon in (1, 24, 168):
                    for dataset in manifest["files"]:
                        origin = entry["origin"]
                        records = ROOT / entry["records"]
                        output = records / f"{dataset}_{horizon:03d}_{seed}{origin}"
                        spec = entry["windows"][dataset]
                        jobs.append(dict(period=entry["name"], dataset=dataset, horizon=horizon, seed=seed,
                                         source_file=manifest["files"][dataset][0], n_series=manifest["files"][dataset][1],
                                         origin=origin, output=str(output), window=spec,
                                         command=rc.command(dataset, horizon, seed, origin, output, spec, "cuda")))
    finally:
        rc.FILES = previous
    if len({j["output"] for j in jobs}) != len(jobs):
        raise ValueError("Duplicate output paths in confirmation grid")
    return jobs


def check_existing(job):
    output = Path(job["output"])
    marker = output / "run_summary.json"
    if not marker.exists():
        return False
    config = json.loads(marker.read_text())["config"]
    expected = dict(horizon=job["horizon"], seed=job["seed"], n_series=job["n_series"], n_hours=job["window"]["n_hours"],
                    window_end=job["window"]["end"], calib_start=job["window"]["calib_start"],
                    test_start=job["window"]["test_start"])
    import pandas as pd
    for field, value in expected.items():
        same = pd.Timestamp(config[field]) == pd.Timestamp(value) if field in ("window_end", "calib_start", "test_start") else config[field] == value
        if not same:
            raise ValueError(f"Completed job has a different {field}: {output}")
    if Path(config["data_path"]).resolve() != (ROOT / "data" / job["source_file"]).resolve():
        raise ValueError(f"Completed job used a different data source: {output}")
    for name in ("forecast_records.csv", "calibration_records.csv"):
        if not (output / name).is_file():
            raise ValueError(f"Completed job is missing {name}: {output}")
    return True


def execute_job(job):
    if check_existing(job):
        return dict(output=job["output"], status="reused")
    output = Path(job["output"])
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONWARNINGS="ignore")
    start = time.time()
    log_path = output / f"console_attempt_{time.time_ns()}.log"
    with log_path.open("x", encoding="utf-8") as log:
        result = subprocess.run(job["command"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Expert job failed ({result.returncode}); see {log_path}")
    if not check_existing(job):
        raise RuntimeError(f"Expert job produced no completion marker: {output}")
    return dict(output=str(output), status="finished", seconds=round(time.time() - start, 1), log=str(log_path))


def run_experts(jobs, workers, journal):
    # Seed 7 creates each cache. No other seed starts until every seed-7 job is complete.
    if 7 not in {j["seed"] for j in jobs}:
        raise ValueError("Seed 7 is required to initialize classical caches")
    reports, failures = [], []
    for first in (True, False):
        batch = [j for j in jobs if (j["seed"] == 7) == first]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(execute_job, job): job for job in batch}
            for future in as_completed(futures):
                job = futures[future]
                try:
                    report = future.result()
                    reports.append(report)
                    outcome = report
                    print(f"{report['status']} {Path(job['output']).name} {job['period']}", flush=True)
                except Exception as error:
                    outcome = dict(output=job["output"], error=str(error))
                    failures.append(outcome)
                    print(f"FAILED {job['output']}: {error}", flush=True)
                with journal.with_name("expert_attempts.jsonl").open("a", encoding="utf-8") as history:
                    history.write(json.dumps(dict(time_ns=time.time_ns(), job=job, report=outcome)) + "\n")
                atomic_json(journal, dict(completed=reports, failures=failures))
        if failures:
            raise RuntimeError(f"{len(failures)} expert jobs failed; see {journal}")


def stage(command, log, marker, artifacts, identity):
    """Commit only successful stages with all required artifacts present."""
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved["manifest_sha256"] != identity:
            raise ValueError(f"Stage marker belongs to a different manifest: {marker}")
        if saved["command"] != command:
            raise ValueError(f"Completed stage used a different command: {marker}")
        if set(saved["artifacts"]) != {str(p) for p in artifacts}:
            raise ValueError(f"Completed stage has a different artifact set: {marker}")
        if any(not Path(p).is_file() or digest(p) != value for p, value in saved["artifacts"].items()):
            raise ValueError(f"Completed stage artifacts changed: {marker}")
        print(f"Reusing {marker.stem}", flush=True)
        return
    start = time.time()
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", PYTHONWARNINGS="ignore")
    attempt_log = log.with_name(f"{log.stem}.{time.time_ns()}{log.suffix}")
    with attempt_log.open("x", encoding="utf-8") as stream:
        code = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
    missing = [str(p) for p in artifacts if not Path(p).is_file()]
    if code or missing:
        raise RuntimeError(f"Stage failed ({code}), missing artifacts {missing}; see {attempt_log}")
    atomic_json(marker, dict(manifest_sha256=identity, seconds=round(time.time() - start, 1),
                             command=command, log=str(attempt_log), artifacts={str(p): digest(p) for p in artifacts}))
    print(f"Finished {marker.stem}", flush=True)


def run(manifest_path, which="all", workers=2, plan_only=False):
    manifest = json.loads(manifest_path.read_text())
    jobs = build_jobs(manifest)
    if plan_only:
        return dict(expert_jobs=jobs, manifest_sha256=digest(manifest_path), launched=False)
    if manifest.get("development_only", False) or not manifest.get("external_use_provenance_resolved", False):
        raise ValueError("This runner requires the prepared independent-cohort manifest")
    if manifest["seeds"] != rc.SEEDS or set(manifest["files"]) != {"AUS", "UCI", "EUR"} or len(jobs) != 180:
        raise ValueError("Unexpected final evaluation grid")
    root = ROOT / "results/v20_confirmation"
    identity = digest(manifest_path)
    if digest(root / "selection.json") != manifest["selection_sha256"]:
        raise ValueError("Final cohort selection changed")
    replay.verify_frozen_sources()
    for dataset, audit in manifest["source_audit"].items():
        if digest(ROOT / "data" / audit["file"]) != audit["sha256"]:
            raise ValueError(f"Final source file changed: {dataset}")
    lock = root / "pipeline.lock"
    descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        registered = root / "pipeline_identity.json"
        current = dict(manifest_sha256=identity, jobs=len(jobs))
        if registered.exists() and json.loads(registered.read_text()) != current:
            raise ValueError("Pipeline was initialized with a different manifest")
        atomic_json(registered, current)
        if which in ("all", "experts"):
            run_experts(jobs, workers, root / "expert_jobs.json")
        if which in ("all", "extra"):
            for entry in manifest["periods"]:
                records = ROOT / entry["records"]
                origin, label = entry["origin"], entry["name"]
                command = [sys.executable, "-u", str(ROOT / "experiments/extra_experts_v8.py"),
                           str(records), str(records / "extra"),
                           *[f"{d}={f}:{n}" for d, (f, n) in manifest["files"].items()]]
                artifacts = [records / "extra" / f"{d}_{h:03d}{origin}.csv" for d in manifest["files"] for h in (1, 24, 168)]
                stage(command, root / f"extra_{label}.log", root / f"extra_{label}.done.json", artifacts, identity)
                command = [str(ROOT / ".venv_chronos/Scripts/python.exe"), "-u",
                           str(ROOT / "experiments/chronos_generic_v8.py"), str(records), str(records / "chronos"),
                           *[f"{d}={ROOT / 'data' / f}" for d, (f, _) in manifest["files"].items()]]
                artifacts = [records / "chronos" / f"chronos_{d}.csv" for d in manifest["files"]]
                artifacts.append(records / "chronos/chronos_meta.json")
                stage(command, root / f"chronos_{label}.log", root / f"chronos_{label}.done.json", artifacts, identity)
        if which in ("all", "specialists"):
            artifacts = []
            for entry in manifest["periods"]:
                name, origin = entry["refit_set"], entry["origin"]
                for dataset in manifest["files"]:
                    for horizon in (1, 24, 168):
                        artifacts += [ROOT / manifest["refit_root"] / name / f"{dataset}_{horizon:03d}{origin}{ext}" for ext in (".csv", ".json")]
                    artifacts += [ROOT / manifest["treecap_root"] / name / f"{dataset}_001{origin}{suffix}" for suffix in (".json", "_original.csv", "_refit.csv")]
                    suffix = origin or "_later"
                    artifacts += [ROOT / manifest[field] / name / f"{dataset}_168{suffix}_{variant}{ext}"
                                  for field, variant in (("global_root", "direct"), ("local_root", "local")) for ext in (".csv", ".json")]
            stage([sys.executable, "-u", str(ROOT / "experiments/confirmation_specialists.py"),
                   "--manifest", str(manifest_path), "--execute"], root / "specialists.log",
                  root / "specialists.done.json", artifacts, identity)
        if which in ("all", "point"):
            output = root / "point_summary"
            artifacts = [output / name for name in ("manifest.json", "decision.json", "comparisons.csv", "blocks.csv", "dm.csv",
                                                    "prototype_forecasts.csv.gz", "metric_blocks.csv", "metric_levels.csv",
                                                    "metric_changes.csv", "cost_blocks.csv", "cost_changes.csv", "secondary_qualification.json")]
            stage([sys.executable, "-u", str(ROOT / "experiments/confirmation_replay.py"),
                   "--manifest", str(manifest_path), "--output", str(output), "--secondary"], root / "point.log",
                  root / "point.done.json", artifacts, identity)
        replay.verify_frozen_sources()
    finally:
        lock.unlink()
    return dict(stage=which, completed=True, manifest_sha256=identity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "experts", "extra", "specialists", "point"), default="all")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    result = run(args.manifest.resolve(), args.stage, args.workers, args.plan)
    if args.plan:
        output = args.manifest.with_name("execution_plan.json")
        atomic_json(output, result)
        print(f"Wrote {len(result['expert_jobs'])} planned jobs to {output}; none launched", flush=True)
    else:
        print(json.dumps(result), flush=True)
