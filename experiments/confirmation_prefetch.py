"""Compute already prescribed CPU forecasts while base jobs continue fitting.

Only completed seed-7 cases are eligible. Fitter implementations and parameters
are unchanged. Artifacts are built in staging and committed without overwriting
an existing canonical artifact. This module computes no benchmark rankings.
"""
import argparse
import json
import os
from pathlib import Path
import time

import confirmation_replay as replay
import confirmation_specialists as specialists
from final_confirmation_setup import atomic_json, digest
import extra_experts_v8 as ex
import refit_lgbm as rf
import treecap_lgbm as cap
import week_models as wm
import local_week_models as lm

ROOT = rf.ROOT
FINAL = ROOT / "results/v20_confirmation"
STAGING = FINAL / "prefetch_staging"


def commit_bundle(source_prefix, destination_prefix, suffixes):
    """Link completed data first and the completion marker last; never replace."""
    destinations = [Path(str(destination_prefix) + suffix) for suffix in suffixes]
    if destinations[-1].exists():
        if not all(p.is_file() for p in destinations):
            raise ValueError(f"Completion marker exists without its data: {destination_prefix}")
        return True
    if any(p.exists() for p in destinations):
        # Another writer or incomplete earlier attempt owns these paths. The
        # normal pipeline can finish or rebuild them; do not tag them complete.
        return False
    destination_prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix, target in zip(suffixes, destinations):
        source = Path(str(source_prefix) + suffix)
        if not source.is_file():
            raise ValueError(f"Staged artifact missing: {source}")
        try:
            os.link(source, target)
        except FileExistsError:
            return False
    return True


def ready_cases(manifest, limit):
    raw, _, _ = specialists.jobs(manifest)
    entries = {p["refit_set"]: p for p in manifest["periods"]}
    ready = []
    for spec in raw:
        name, folder, dataset, horizon, origin, _, _ = spec
        run = Path(folder) / f"{dataset}_{horizon:03d}_7{origin}"
        if not (run / "run_summary.json").exists():
            continue
        trace = STAGING / name / f"{dataset}_{horizon:03d}{origin}.done.json"
        if not trace.exists():
            ready.append((spec, entries[name], run, trace))
    return ready[:limit]


def fit_case(spec, entry, run, trace, manifest):
    name, folder, dataset, horizon, origin, data_path, count = spec
    replay.verify_frozen_sources()
    started = time.time()
    stem = f"{dataset}_{horizon:03d}{origin}"
    extra = Path(folder) / "extra" / f"{stem}.csv"
    stage_extra = STAGING / name / "extra"
    stage_extra.mkdir(parents=True, exist_ok=True)
    if not extra.exists():
        ex.process(run, dataset, data_path, count, stage_extra)
        if not commit_bundle(stage_extra / stem, extra.with_suffix(""), (".csv",)):
            return False
    canonical_refit = rf.OUT
    canonical_cap = cap.OUT
    canonical_global, canonical_local = wm.OUT, lm.OUT
    previous_sets = dict(wm.RECORD_SETS)
    try:
        rf.OUT = STAGING / "refit"
        print(rf.job(spec), flush=True)
        if not commit_bundle(rf.OUT / name / stem, canonical_refit / name / stem, (".csv", ".json")):
            return False
        if horizon == 1:
            cap.OUT = STAGING / "treecap"
            print(cap.job(spec), flush=True)
            if not commit_bundle(cap.OUT / name / stem, canonical_cap / name / stem,
                                 ("_original.csv", "_refit.csv", ".json")):
                return False
        if horizon == 168:
            wm.RECORD_SETS[name] = (Path(folder), {d: tuple(f) for d, f in manifest["files"].items()})
            wm.OUT, lm.OUT = STAGING / "global", STAGING / "local"
            wm.run(dataset, origin, name, variants=("direct",))
            lm.run(dataset, origin, name)
            week_stem = f"{dataset}_168{origin or '_later'}"
            if not commit_bundle(wm.OUT / name / f"{week_stem}_direct",
                                 canonical_global / name / f"{week_stem}_direct", (".csv", ".json")):
                return False
            if not commit_bundle(lm.OUT / name / f"{week_stem}_local",
                                 canonical_local / name / f"{week_stem}_local", (".csv", ".json")):
                return False
    finally:
        rf.OUT, cap.OUT, wm.OUT, lm.OUT = canonical_refit, canonical_cap, canonical_global, canonical_local
        wm.RECORD_SETS.clear()
        wm.RECORD_SETS.update(previous_sets)
    replay.verify_frozen_sources()
    atomic_json(trace, dict(spec=spec, seconds=round(time.time() - started, 1),
                            manifest_sha256=digest(FINAL / "manifest.json"),
                            models_changed=False, benchmark_errors_computed=False,
                            extra_sha256=digest(extra)))
    print(f"Prefetched {name}/{stem}", flush=True)
    return True


def main(limit):
    manifest = json.loads((FINAL / "manifest.json").read_text())
    if not manifest.get("external_use_provenance_resolved"):
        raise ValueError("Confirmation provenance is unresolved")
    for audit in manifest["source_audit"].values():
        if digest(ROOT / "data" / audit["file"]) != audit["sha256"]:
            raise ValueError("Final source changed")
    STAGING.mkdir(exist_ok=True)
    lock = FINAL / "prefetch.lock"
    descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        cases = ready_cases(manifest, limit)
        print(f"Precomputing {len(cases)} already-prescribed completed-seed cases", flush=True)
        for spec, entry, run, trace in cases:
            if len(list(FINAL.glob("p*/*/run_summary.json"))) >= 180:
                print("Base grid complete; leaving further work to the main controller", flush=True)
                break
            fit_case(spec, entry, run, trace, manifest)
    finally:
        lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=6)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    main(args.limit)
