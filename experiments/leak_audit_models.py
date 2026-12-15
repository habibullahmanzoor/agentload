"""Finite-load perturbations and frozen feature checks for audit attempt 2."""
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

import final_confirmation_setup as setup
import refit_lgbm as rf
from leak_audit_final_intake import CUTS

ROOT = setup.ROOT
OUT = ROOT / "results/v21_leak_audit/attempt2"
MANIFEST = json.loads((setup.FINAL / "manifest.json").read_text())
PROPOSAL = json.loads((setup.RESEARCH / "FINAL_TEST_PROPOSAL.json").read_text())
HOUR = 3600000000000


@contextmanager
def output_intake():
    old = setup.ROOT
    setup.ROOT = OUT
    try:
        yield
    finally:
        setup.ROOT = old


def perturbed_source(observed, source, cut, mode, path):
    changed = observed.copy()
    mask = changed.index > cut
    if mode == "d":
        mask = (changed.index >= cut - pd.Timedelta(hours=24)) & (changed.index < cut)
    factor = 1000 if mode == "b" else np.random.default_rng(43197).uniform(
        0.5, 2, (int(mask.sum()), len(changed.columns)))
    changed.loc[mask] *= factor
    with output_intake():
        setup.write_completed_source(changed, path, PROPOSAL, source)
    return path


def record(name, source, period, cut, mode, stamps, differences, early):
    differences = np.asarray(differences)
    maximum = float(differences[early].max())
    changed = differences > 1e-9
    first = pd.Series(stamps)[changed].min() if changed.any() else None
    if mode == "d":
        detectable = bool(changed.any())
        status = "PASS" if detectable else "INVALID"
    else:
        status = "PASS" if maximum < 1e-9 else "FAIL"
        detectable = bool(changed[~early].any())
        if mode == "a" and not detectable and status == "PASS":
            status = "INVALID"
    result = dict(component=name, source=source, period=period, cut=str(cut),
                  perturbation=mode, compared=int(early.sum()), maximum=maximum,
                  first_difference=str(first) if first is not None else None,
                  control_detected=detectable, status=status)
    with (OUT / "checks.jsonl").open("a") as log:
        log.write(json.dumps(result) + "\n")
    print(result, flush=True)
    return status


def fill_check(observed, source, period, cut):
    first = observed.index[0]
    end = cut - pd.Timedelta(days=180)
    start = max(first, end - pd.Timedelta(days=30))
    filled = []
    for name in observed.columns:
        series = observed[name].copy()
        series.loc[start:end] = np.nan
        series.iloc[0] = observed[name].iloc[0]
        before = setup.opsd_convert.fill_from_past(series)
        series.loc[series.index > cut] = np.nan
        after = setup.opsd_convert.fill_from_past(series)
        prefix = series.index <= cut
        independent = setup.opsd_convert.fill_from_past(series.loc[prefix])
        filled.append(np.maximum(abs(before[prefix] - after[prefix]),
                                 abs(independent - after[prefix])))
    stamps = observed.index[observed.index <= cut]
    return record("past-only fill", source, period, cut, "c", stamps,
                  np.max(filled, axis=0), np.ones(len(stamps), dtype=bool))


def main():
    (OUT / "data").mkdir(exist_ok=True)
    for (source, period), cuts in CUTS.items():
        file, count = MANIFEST["files"][source]
        original = ROOT / "data" / file
        observed = pd.read_csv(original.with_suffix(".observed.csv"), index_col="timestamp",
                               parse_dates=True)
        records = setup.FINAL / period
        reference = {}
        for horizon in (1, 24, 168):
            run = records / f"{source}_{horizon:03}_7"
            reference[horizon], _ = rf.prepare(run, source, str(original), count)
        for cut in map(pd.Timestamp, cuts):
            fill_check(observed, source, period, cut)
            for mode in ("a", "b", "d"):
                path = OUT / "data" / f"{source}_{period}_{cut:%Y%m%d_%H}_{mode}.tsf"
                perturbed_source(observed, source, cut, mode, path)
                for horizon, baseline in reference.items():
                    run = records / f"{source}_{horizon:03}_7"
                    test, _ = rf.prepare(run, source, str(path), count)
                    excluded = ["target", "target_norm"]
                    left = baseline.drop(columns=excluded).reset_index(drop=True)
                    right = test.drop(columns=excluded).reset_index(drop=True)
                    if not left[["series_id", "timestamp"]].equals(right[["series_id", "timestamp"]]):
                        raise ValueError("Feature row alignment differs")
                    numeric = left.select_dtypes(include="number").columns
                    lnum, rnum = left[numeric].to_numpy(float), right[numeric].to_numpy(float)
                    difference = np.where(lnum == rnum, 0, np.abs(lnum - rnum))
                    difference[np.isnan(lnum) & np.isnan(rnum)] = 0
                    difference[~np.isfinite(difference)] = np.inf
                    other = left.columns.difference(numeric)
                    difference = np.maximum(np.max(difference, axis=1),
                                            (~left[other].eq(right[other])).any(axis=1))
                    status = record(f"feature frame {horizon}h", source, period, cut, mode,
                                    left.timestamp, difference, (left.timestamp <= cut).to_numpy())
                    if status == "FAIL":
                        raise SystemExit(2)


if __name__ == "__main__":
    main()
