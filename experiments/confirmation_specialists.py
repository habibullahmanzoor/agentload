"""Fit the fixed specialist artifacts for a manifest after base expert runs.

Existing fitters keep their original output roots. New record-set names isolate
the confirmation artifacts from every previously saved experiment.
"""
import argparse
import json
from pathlib import Path

import confirmation_replay as replay
import refit_lgbm as rf
import treecap_lgbm as cap
import week_models as wm
import local_week_models as lm

ROOT = rf.ROOT


def jobs(manifest):
    raw, capped, weekly = [], [], []
    sets = set()
    for entry in manifest["periods"]:
        name, origin = entry["refit_set"], entry["origin"]
        if name in sets:
            raise ValueError("Each confirmation period requires a distinct record-set name")
        sets.add(name)
        records = ROOT / entry["records"]
        for dataset, (filename, count) in manifest["files"].items():
            for horizon in (1, 24, 168):
                spec = (name, str(records), dataset, horizon, origin, str(ROOT / "data" / filename), count)
                raw.append(spec)
                if horizon == 1:
                    capped.append(spec)
            weekly.append((dataset, origin, name))
    return raw, capped, weekly


def run(manifest, execute=False):
    replay.verify_frozen_sources()
    raw, capped, weekly = jobs(manifest)
    report = dict(raw_refit_jobs=len(raw), capped_1h_jobs=len(capped),
                  global_week_jobs=len(weekly), local_week_jobs=len(weekly),
                  execute=execute, day_residual_fit="Performed causally by confirmation_replay")
    print(json.dumps(report), flush=True)
    if not execute:
        return
    if not manifest.get("development_only", False) and not manifest.get("external_use_provenance_resolved", False):
        raise ValueError("Final-cohort provenance is unresolved")
    expected_roots = dict(refit_root=rf.OUT, treecap_root=cap.OUT, global_root=wm.OUT, local_root=lm.OUT)
    for field, value in expected_roots.items():
        if (ROOT / manifest[field]).resolve() != value.resolve():
            raise ValueError(f"Use the fitter's unchanged output root for {field}")
    files = {d: tuple(f) for d, f in manifest["files"].items()}
    previous = dict(wm.RECORD_SETS)
    try:
        for entry in manifest["periods"]:
            identity = (ROOT / entry["records"], files)
            name = entry["refit_set"]
            if name in wm.RECORD_SETS and not manifest.get("development_only", False):
                raise ValueError(f"Confirmation record-set name collides with an earlier experiment: {name}")
            wm.RECORD_SETS[name] = identity
        for spec in raw:
            print(rf.job(spec), flush=True)
        for spec in capped:
            print(cap.job(spec), flush=True)
        for dataset, origin, name in weekly:
            wm.run(dataset, origin, name, variants=("direct",))
            lm.run(dataset, origin, name)
    finally:
        wm.RECORD_SETS.clear()
        wm.RECORD_SETS.update(previous)
    replay.verify_frozen_sources()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest", type=Path)
    group.add_argument("--dryrun-test4", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Without this option only count jobs")
    args = parser.parse_args()
    manifest = replay.test4_manifest() if args.dryrun_test4 else json.loads(args.manifest.read_text())
    run(manifest, args.execute)
