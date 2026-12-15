"""Apply results/v8_posthoc/SENSITIVITY_RULE.md (development data only; AgentLoad unchanged)."""
from pathlib import Path
import inspect
import re
import sys

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentload_compact as six  # noqa: E402
import agentload_v4 as v4  # noqa: E402
import metrics as mt  # noqa: E402
import screen_v5 as sc  # noqa: E402
from analyse_confirm import SEEDS  # noqa: E402
from confirm2_setup import CONFIRM2, FILES2  # noqa: E402
from confirm3_setup import CONFIRM3, FILES3  # noqa: E402
from screen_v5_round3 import load_set  # noqa: E402

OUT = sc.ROOT / "results" / "v8_posthoc" / "sensitivity"
TESTS = ("test1", "test2", "test3")


def rebuild(func, replacements, compiled=True, live=False):
    """A copy of func with literals replaced; each (old, new, count) must occur exactly count times."""
    source = inspect.getsource(getattr(func, "py_func", func))
    source = re.sub(r"^@njit\(cache=True\)\n", "", source)
    for old, new, count in replacements:
        assert source.count(old) == count, (func, old, source.count(old))
        source = source.replace(old, new)
    space = vars(sc) if live else dict(vars(sc))  # live: sees later changes to the data folders
    exec(source, space)
    made = space[source.split("def ", 1)[1].split("(", 1)[0]]
    return njit(made) if compiled else made


ORIGINAL = dict(aggregate=sc.aggregate, residual_agent=sc.residual_agent, aci=sc.aci, load_case=sc.load_case)
COMBINERS = dict(sc.COMBINERS)
BUILT = {}


def residual_with(forget=0.998, huber=0.05, prior=0.01, limit=0.5):
    return rebuild(ORIGINAL["residual_agent"], [
        ("0.998 *", f"{forget!r} *", 2), ("0.05 / max", f"{huber!r} / max", 1),
        ("+ 0.01", f"+ {prior!r}", 2), ("max(-0.5, min(0.5,", f"max({-limit!r}, min({limit!r},", 1)])


def aggregate_with(floor=0.02):
    return rebuild(ORIGINAL["aggregate"], [("0.02)", f"{floor!r})", 1)])


def aci_with(per_hour=56, fallback=672, step=0.005, minimum=20):
    return rebuild(ORIGINAL["aci"], [("W, WH = 672, 56", f"W, WH = {fallback}, {per_hour}", 1),
                                     ("0.005 * (0.10 - missed)", f"{step!r} * (0.10 - missed)", 1),
                                     (">= 20:", f">= {minimum}:", 1)])


# load_case with the raw drift value kept, so the threshold can be changed afterwards
sc.load_case = rebuild(ORIGINAL["load_case"], [("context=context, test=",
                       "context=context, drift_raw=frame['drift'].to_numpy(float), test=", 1)], compiled=False, live=True)


def load(test):
    if test == "test1":
        return load_set("B")
    folder, files = {"test2": (CONFIRM2, FILES2), "test3": (CONFIRM3, FILES3)}[test]
    return v4.load(folder, files, folder / "chronos", folder / "extra", seeds=SEEDS)


def point_variants():
    out = {}
    for label, kw in [("forgetting 0.996", dict(forget=0.996)), ("forgetting 0.999", dict(forget=0.999)),
                      ("robust threshold 0.025", dict(huber=0.025)), ("robust threshold 0.1", dict(huber=0.1)),
                      ("prior 0.005", dict(prior=0.005)), ("prior 0.02", dict(prior=0.02)),
                      ("size limit 0.25", dict(limit=0.25)), ("size limit 1.0", dict(limit=1.0))]:
        out[f"correction: {label}"] = dict(residual_agent=residual_with(**kw))
    for name, label, lam, alpha in [("ladridge_a1_l998", "fast ridge", 0.998, 1.0),
                                    ("ladridge_a10_l999", "slow ridge", 0.999, 10.0)]:
        for new_lam in (1 - 2 * (1 - lam), 1 - 0.5 * (1 - lam)):
            out[f"{label}: forgetting {new_lam:.4f}"] = dict(combiner=(name, (10, round(new_lam, 6), alpha)))
        for factor in (0.5, 2):
            out[f"{label}: penalty {alpha * factor:g}"] = dict(combiner=(name, (10, lam, alpha * factor)))
    for floor in (0.01, 0.04):
        out[f"ridge residual floor {floor}"] = dict(aggregate=aggregate_with(floor))
    for factor in (0.8, 1.2):
        out[f"drift threshold {1.35 * factor:.2f}"] = dict(drift=1.35 * factor)
    return out


def forecast(cases, change):
    sc.aggregate = change.get("aggregate", ORIGINAL["aggregate"])
    sc.residual_agent = change.get("residual_agent", ORIGINAL["residual_agent"])
    sc.COMBINERS.update(COMBINERS)
    if "combiner" in change:
        sc.COMBINERS[change["combiner"][0]] = change["combiner"][1]
    if "drift" in change:
        cases = {k: dict(c, context=dict(c["context"], drift=(c["drift_raw"] > change["drift"]).astype(np.int64)))
                 for k, c in cases.items()}
    try:
        return six.forecast(cases)
    finally:
        sc.aggregate, sc.residual_agent = ORIGINAL["aggregate"], ORIGINAL["residual_agent"]
        sc.COMBINERS.update(COMBINERS)


def ratios(mine, other):
    overall, per, _, _ = sc.change(mine, other)
    return dict(overall=overall, h1=per[1], h24=per[24], h168=per[168])


def interval_table(cases, outputs, function):
    rows = []
    for key, case in cases.items():
        lo, hi = function(case, outputs[key])
        rows.append(dict(dataset=key[0], horizon=key[1], origin=key[2] or "later", seed=key[3],
                         **mt.interval_metrics(case, lo, hi)))
    return pd.DataFrame(rows).groupby(["dataset", "horizon", "origin"]).mean(numeric_only=True).drop(columns="seed")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    points = point_variants()
    base_checks = dict(aggregate=aggregate_with(), residual_agent=residual_with(), drift=1.35)
    same_aci = aci_with()
    ranges = {f"errors per hour {n}": aci_with(per_hour=n) for n in (28, 112)}
    ranges.update({f"fallback window {n}": aci_with(fallback=n) for n in (336, 1344)})
    ranges.update({f"level step {n}": aci_with(step=n) for n in (0.0025, 0.01)})
    ranges.update({f"minimum errors per hour {n}": aci_with(minimum=n) for n in (10, 40)})
    rows, interval_rows = [], []
    for test in TESTS:
        cases = load(test)
        scores, outputs = six.forecast(cases)
        checked = forecast(cases, base_checks)[1]
        gap = max(float(np.max(np.abs(checked[k] - outputs[k]))) for k in cases)
        for key, case in cases.items():
            lo, hi = v4.intervals(case, outputs[key])
            lo2, hi2 = same_aci(outputs[key], case["y"], case["issue"], case["target"], case["release"],
                                case["series"], case["context"]["hour"], case["test"], 2)
            gap = max(gap, float(np.nanmax(np.abs(lo - lo2))), float(np.nanmax(np.abs(hi - hi2))))
        print(f"{test}: {len(cases)} cases; unchanged values reproduce AgentLoad, max difference {gap:.1e}", flush=True)
        assert gap == 0.0
        for name, change in points.items():
            changed = forecast(cases, change)[0]
            rows.append(dict(test=test, setting=name, **ratios(changed, scores)))
        base_int = interval_table(cases, outputs, v4.intervals)
        for name, function in ranges.items():
            wrap = lambda case, p, f=function: f(p, case["y"], case["issue"], case["target"], case["release"],
                                                 case["series"], case["context"]["hour"], case["test"], 2)
            table = interval_table(cases, outputs, wrap)
            ratio = np.log(table["winkler"] / base_int["winkler"])
            row = dict(test=test, setting=name, overall=100 * (np.exp(ratio.mean()) - 1),
                       coverage_change=float((table["coverage"] - base_int["coverage"]).mean()))
            row.update({f"h{h}": 100 * (np.exp(ratio.xs(h, level="horizon").mean()) - 1) for h in sc.HORIZONS})
            interval_rows.append(row)
        print(f"{test} done", flush=True)

    for label, data in (("point", pd.DataFrame(rows)), ("ranges", pd.DataFrame(interval_rows))):
        data.to_csv(OUT / f"{label}_by_test.csv", index=False)
        value = [c for c in data.columns if c not in ("test", "setting")]
        mean = data.groupby("setting", sort=False)[value].mean()
        mean["overall_lowest_test"] = data.groupby("setting", sort=False)["overall"].min()
        mean["overall_highest_test"] = data.groupby("setting", sort=False)["overall"].max()
        mean.to_csv(OUT / f"{label}_summary.csv")
        what = "nMAE" if label == "point" else "Winkler"
        print(f"\n{what}: % change when one number is changed (positive = worse than AgentLoad); mean of 3 tests")
        print(mean.round(3).to_string())
    print("SENSITIVITY FINISHED")


if __name__ == "__main__":
    main()
