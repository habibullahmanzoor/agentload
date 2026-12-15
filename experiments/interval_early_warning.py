"""Development screen for early-warning intervals (results/v24_interval_dev/RULE.md). Point forecasts unchanged."""
import inspect
import json
import pickle

import numpy as np
import pandas as pd
from numba import njit

import agentload_compact as six
import agentload_horizon_specialists as prototype
import agentload_v2 as v2
import confirmation_replay as cr
import lgbm_correction_check as lc
import metrics as mt
import screen_v5 as sc
import treecap_report as tc

ROOT = sc.ROOT
OUT = ROOT / "results/v24_interval_dev"
CONF = ROOT / "results/v20_confirmation/point_summary"


def build():
    """Rebuild the confirmed point forecasts on calibration and test rows (needed to start the intervals)."""
    cache = OUT / "cache.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    manifest = json.loads((CONF / "manifest.json").read_text())
    checked = cr.verify_frozen_sources()
    cases = cr.load_cases(manifest)
    current = six.forecast(cases)[1]
    with cr.locations(manifest):
        low_cap = lc.versions("manifest", cases)
    entries = {p["name"]: p for p in manifest["periods"]}
    for key, case in cases.items():
        dataset, horizon, period, _ = key
        entry = entries[period]
        if horizon == 24:
            case["X"]["day_anchor"] = low_cap["refit, raw"][key]
        if horizon == 168:
            suffix = entry["origin"] or "_later"
            for feature, root, variant in (("week_global", manifest["global_root"], "direct"),
                                           ("week_local", manifest["local_root"], "local")):
                path = ROOT / root / entry["refit_set"] / f"{dataset}_168{suffix}_{variant}.csv"
                frame = pd.read_csv(path, parse_dates=["timestamp"]).rename(columns={"prediction": "pred_lgbm"})
                value = current[key].copy()
                test = case["test"]
                value[test] = tc.series_values(frame, case, test) / case["scale"][test]
                case["X"][feature] = value
    point = prototype.forecast(cases)[1]
    assert cr.verify_frozen_sources() == checked
    slim = {k: {n: c[n] for n in ("y", "issue", "target", "series", "release", "test", "context")}
            for k, c in cases.items()}
    cache.write_bytes(pickle.dumps((slim, point)))
    return slim, point


def check_against_stored(cases, point):
    stored = pd.read_csv(CONF / "prototype_forecasts.csv.gz")
    worst = 0.0
    for (dataset, horizon, period, seed), group in stored.groupby(["dataset", "horizon", "period", "seed"]):
        key = (dataset, horizon, period, seed)
        test = cases[key]["test"]
        assert np.array_equal(cases[key]["issue"][test], group.issue_hour.to_numpy())
        worst = max(worst, float(np.max(np.abs(point[key][test] - group.prediction_normalized.to_numpy()))))
    return worst


def signal(case, source, source_point, window):
    """Mean absolute error of the source forecasts observed in the last `window` hours before each issue time."""
    out = np.full(len(case["y"]), np.nan)
    error = np.abs(source["y"] - source_point)
    for s in np.unique(case["series"]):
        rows = source["series"] == s
        first = source["target"][rows].min()
        size = int(max(source["target"][rows].max(), case["issue"].max()) - first) + 1
        total, count = np.zeros(size + 1), np.zeros(size + 1)
        np.add.at(total, source["target"][rows] - first + 1, error[rows])
        np.add.at(count, source["target"][rows] - first + 1, 1)
        total, count = total.cumsum(), count.cumsum()
        mine = np.where(case["series"] == s)[0]
        end = np.clip(case["issue"][mine] - first + 1, 0, size)      # includes target == issue (already observed)
        start = np.clip(end - window, 0, size)
        n = count[end] - count[start]
        out[mine] = np.where(n > 0, (total[end] - total[start]) / np.maximum(n, 1), np.nan)
        known = out[mine][~case["test"][mine]]
        typical = np.nanmedian(known)
        out[mine] = np.maximum(np.where(np.isnan(out[mine]), typical, out[mine]), 0.05 * typical)
    return out


def scaled_intervals(case, point, scale, function):
    lower, upper = function((case["y"] - point) / scale, case)
    return point + lower * scale, point + upper * scale


def make(step):
    source = inspect.getsource(sc.aci.py_func)
    assert source.count("0.005 * (0.10 - missed)") == 1
    space = dict(np=np, njit=njit)
    exec(source.replace("0.005 * (0.10 - missed)", f"{step} * (0.10 - missed)").replace("@njit(cache=True)", "@njit"),
         space)
    return space["aci"]


def runner(aci):
    return lambda residual, c: aci(np.zeros(len(residual)), residual, c["issue"], c["target"], c["release"],
                                   c["series"], c["context"]["hour"], c["test"], v2.INTERVAL_MODE)


def variants(horizon):
    for window in (24, 168):
        for power in (0.5, 1.0):
            for source in (1, 24):
                if source < horizon:
                    yield f"early {source}h W{window} g{power}", source, window, power
            yield f"own W{window} g{power}", horizon, window, power


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases, point = build()
    worst = check_against_stored(cases, point)
    print(f"largest difference from the stored confirmation forecasts: {worst:.3g}", flush=True)
    assert worst < 5e-3
    base = runner(sc.aci)
    steps = {f"step {s}": runner(make(s)) for s in (0.02, 0.05)}
    rows = []
    for key, case in cases.items():
        dataset, horizon, period, seed = key
        if horizon == 1:
            continue
        p = point[key]
        ones = np.ones(len(p))
        results = {"current": scaled_intervals(case, p, ones, base)}
        direct = v2.intervals(case, p)
        assert np.allclose(results["current"][0][case["test"]], direct[0][case["test"]])
        for name, function in steps.items():
            results[name] = scaled_intervals(case, p, ones, function)
        for name, source, window, power in variants(horizon):
            other = (dataset, source, period, seed)
            scale = signal(case, cases[other], point[other], window) ** power
            results[name] = scaled_intervals(case, p, scale, base)
        for name, (lower, upper) in results.items():
            rows.append(dict(dataset=dataset, horizon=horizon, period=period, seed=seed, method=name,
                             **mt.interval_metrics(case, lower, upper)))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "blocks.csv", index=False)
    report(table)
    causality(cases, point)


def report(table):
    blocks = table.groupby(["horizon", "method", "dataset", "period"])[["coverage", "winkler", "width"]].mean()
    out = []
    for horizon in (24, 168):
        current = blocks.loc[(horizon, "current")]
        for method in blocks.loc[horizon].index.get_level_values(0).unique():
            mine = blocks.loc[(horizon, method)]
            ratio = np.log(mine.winkler / current.winkler)
            width = np.log(mine.width / current.width)
            row = dict(horizon=horizon, method=method, coverage=mine.coverage.mean(),
                       winkler_change=100 * np.expm1(ratio.mean()), width_change=100 * np.expm1(width.mean()))
            for source, value in ratio.groupby(level="dataset").mean().items():
                row[f"winkler_{source}"] = 100 * np.expm1(value)
            out.append(row)
    summary = pd.DataFrame(out)
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    for horizon in (24, 168):
        print(f"\n=== {horizon} h ===")
        print(summary[summary.horizon == horizon].drop(columns="horizon").sort_values("winkler_change")
              .round(2).to_string(index=False))
    week = summary[summary.horizon == 168].set_index("method")
    controls = week[~week.index.str.startswith("early") & (week.index != "current")].winkler_change.min()
    early = week[week.index.str.startswith("early")]
    passing = early[(early.winkler_change <= -2)
                    & (early[["winkler_AUS", "winkler_EUR", "winkler_UCI"]].max(axis=1) <= 0)
                    & ((early.coverage - 90).abs() < abs(week.loc["current", "coverage"] - 90))
                    & (early.winkler_change < controls)]
    print(f"\nbest control {controls:.2f} %; passing candidates:", list(passing.index))
    if len(passing):
        print("chosen:", passing.winkler_change.idxmin())


def causality(cases, point):
    """Change every load after a cut time; intervals issued up to the cut must stay the same."""
    key = ("EUR", 168, "p1", 7)
    case = cases[key]
    cut = int(np.quantile(case["issue"][case["test"]], 0.5))
    for source in (1, 24):
        other = (key[0], source, key[2], key[3])
        results = []
        for shift in (0.0, 0.5):
            moved = {k: dict(cases[k], y=cases[k]["y"] + shift * (cases[k]["target"] > cut)) for k in (key, other)}
            scale = signal(moved[key], moved[other], point[other], 24)
            results.append(scaled_intervals(moved[key], point[key], scale, runner(sc.aci)))
        before = case["test"] & (case["issue"] <= cut)
        gap = max(float(np.max(np.abs(results[0][i][before] - results[1][i][before]))) for i in (0, 1))
        print(f"causality check, signal {source} h: largest change before the cut {gap:.3g}")
        assert gap == 0


if __name__ == "__main__":
    main()
