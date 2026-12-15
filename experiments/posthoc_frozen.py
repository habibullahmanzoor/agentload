"""Normal AgentLoad against AgentLoad that stops learning after calibration (FROZEN_LEARNING_RULE.md)."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentload_compact as six  # noqa: E402
import agentload_v2 as v2  # noqa: E402
import agentload_v4 as v4  # noqa: E402
import metrics as mt  # noqa: E402
import posthoc_justify as pj  # noqa: E402
import screen_v5 as sc  # noqa: E402
from analyse_confirm import holm, issue_loss  # noqa: E402
from analyse_internal_review import dm  # noqa: E402
from screen_v5_round2 import RIDGES, supervise  # noqa: E402

NEVER = 10 ** 12


def no_test_feedback(case):
    """Same case, but outcomes of test-period forecasts never become available to a learner."""
    target = np.where(case["test"], NEVER + case["target"], case["target"])
    release = np.lexsort((np.arange(len(target)), target)).astype(np.int64)
    return dict(case, target=target.astype(np.int64), release=release)


def correction(case, p, learn_in_test):
    """screen_v5.residual_agent, with an option to stop updating the coefficients on test outcomes.
    Its inputs (latest observed error, and latest at this hour) keep updating in both modes."""
    y, issue, target, release, series = (case[k] for k in ("y", "issue", "target", "release", "series"))
    hour, test = case["context"]["hour"], case["test"]
    n, s_count = len(p), series.max() + 1
    last, same = np.zeros(s_count), np.zeros((s_count, 24))
    a, b = np.zeros((s_count, 2, 2)), np.zeros((s_count, 2))
    features, used, out = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros(n)
    pointer = 0
    for i in range(n):
        while pointer < n and target[release[pointer]] <= issue[i]:
            j = release[pointer]
            s = series[j]
            error = y[j] - p[j]
            if learn_in_test or not test[j]:
                miss = abs(error - (used[j, 0] * features[j, 0] + used[j, 1] * features[j, 1]))
                weight = min(1.0, 0.05 / max(miss, 1e-12))
                for row in range(2):
                    b[s, row] = 0.998 * b[s, row] + weight * features[j, row] * error
                    for col in range(2):
                        a[s, row, col] = 0.998 * a[s, row, col] + weight * features[j, row] * features[j, col]
            last[s] = error
            same[s, hour[j]] = error
            pointer += 1
        s = series[i]
        features[i] = last[s], same[s, hour[i]]
        m00, m01, m11 = a[s, 0, 0] + 0.01, a[s, 0, 1], a[s, 1, 1] + 0.01
        det = m00 * m11 - m01 * m01
        phi0 = (m11 * b[s, 0] - m01 * b[s, 1]) / det
        phi1 = (m00 * b[s, 1] - m01 * b[s, 0]) / det
        used[i] = phi0, phi1
        out[i] = p[i] + max(-0.5, min(0.5, phi0 * features[i, 0] + phi1 * features[i, 1]))
    return out


def run(cases, frozen):
    stopped = {k: no_test_feedback(c) for k, c in cases.items()} if frozen else cases
    runner = v2.Tools(stopped)
    outputs = {}
    for d, o, s in runner.groups:
        produced = {}
        for h in sc.HORIZONS:
            key = (d, h, o, s)
            learner = stopped[key]
            source = None
            if h > 1:
                src = 1 if h == 24 else 24
                source = (stopped[(d, src, o, s)], *produced[src])
            base, weights = sc.run_design(learner, six.CORE, source)
            made = [base, correction(cases[key], base, learn_in_test=not frozen),
                    *[runner.ridge(key, six.CORE["pool"], r) for r in RIDGES]]
            final = supervise(learner, made, v4.SUPERVISOR)
            produced[h] = (final, weights)
            outputs[key] = final
    return outputs


def frozen_ranges(case, p):
    """Per series and target hour: 90% conformal quantile of the last calibration errors; never updated."""
    hour, series, test = case["context"]["hour"], case["series"], case["test"]
    order = case["release"]
    errors = np.abs(case["y"] - p)
    calib = order[~test[order]]  # calibration rows in the order their outcomes arrive
    q = np.zeros((series.max() + 1, 24))
    for s in range(series.max() + 1):
        for h in range(24):
            pool = errors[calib[(series[calib] == s) & (hour[calib] == h)]][-56:]
            if len(pool) < 20:
                pool = errors[calib[series[calib] == s]][-672:]
            ordered = np.sort(pool)
            q[s, h] = ordered[min(len(ordered), int(np.ceil((len(ordered) + 1) * 0.9))) - 1]
    width = q[series, hour]
    return p - width, p + width


def main():
    rows, cells = [], []
    for test in pj.TESTS:
        cases = pj.load(test)
        normal = run(cases, frozen=False)
        official = six.forecast(cases)[1]
        assert max(float(np.max(np.abs(normal[k] - official[k]))) for k in cases) == 0.0, "normal run differs"
        frozen = run(cases, frozen=True)
        # up to the end of calibration the two must be identical
        assert max(float(np.max(np.abs(normal[k] - frozen[k])[~cases[k]["test"]])) for k in cases) == 0.0
        scores = {n: {k: sc.nmae(cases[k], p[k]) for k in cases} for n, p in
                  [("normal", normal), ("frozen", frozen)]}
        wink = {"normal": {k: mt.interval_metrics(c, *v4.intervals(c, normal[k])) for k, c in cases.items()},
                "frozen": {k: mt.interval_metrics(c, *frozen_ranges(c, frozen[k])) for k, c in cases.items()}}
        for measure, new, old in [("error", scores["frozen"], scores["normal"]),
                                  ("range score", {k: v["winkler"] for k, v in wink["frozen"].items()},
                                   {k: v["winkler"] for k, v in wink["normal"].items()})]:
            overall, per, wins, losses = sc.change(new, old)
            rows.append(dict(test=test, measure=measure, overall=overall, h1=per[1], h24=per[24], h168=per[168],
                             blocks_learning_better=losses if False else int(
                                 (np.log(sc.blocks(new) / sc.blocks(old)) > 0).sum()), blocks=18))
        for label, store in wink.items():
            for h in sc.HORIZONS:
                rows.append(dict(test=test, measure=f"coverage {label} {h}h", overall=float(np.mean(
                    [v["coverage"] for k, v in store.items() if k[1] == h]))))
        for d in sorted({k[0] for k in cases}):
            for h in sc.HORIZONS:
                diffs = [issue_loss(cases, frozen, d, h, o) - issue_loss(cases, normal, d, h, o)
                         for o in ("_earlier", "")]
                delta, _, p = dm(diffs, h)
                cells.append(dict(test=test, source=d, horizon=h, delta=delta, p=p))
        print(test, "done", flush=True)
    table, tests = pd.DataFrame(rows), pd.DataFrame(cells)
    tests["p_holm"] = holm(tests["p"].to_numpy())
    table.to_csv(pj.OUT / "frozen_learning.csv", index=False)
    tests.to_csv(pj.OUT / "frozen_learning_dm.csv", index=False)
    print("\nPositive = learning during testing HELPS (frozen is worse)")
    for measure in ("error", "range score"):
        g = table[table.measure == measure]
        for r in g.itertuples():
            print(f"  {measure:11s} {r.test}{' (final)' if r.test == 'test4' else '        '}: all {r.overall:+6.2f}%  "
                  f"1h {r.h1:+6.2f}  24h {r.h24:+6.2f}  168h {r.h168:+6.2f}  learning better in "
                  f"{int(r.blocks_learning_better)}/18 blocks")
        for column, label in [("overall", "all leads"), ("h1", "1 h"), ("h24", "24 h"), ("h168", "168 h")]:
            positive, mean = int((g[column] > 0).sum()), g[column].mean()
            print(f"  -> {measure} {label:9s}: mean {mean:+.2f}%, positive on {positive}/4 => "
                  f"{'LEARNING MATTERS' if positive >= 3 and mean >= 0.10 else 'does not pass'}")
    sig = tests.p_holm < 0.05
    for h in sc.HORIZONS:
        t = tests.horizon == h
        print(f"  significant at {h:3d} h: learning better {int((sig & t & (tests.delta > 0)).sum())}, "
              f"worse {int((sig & t & (tests.delta < 0)).sum())} of {int(t.sum())}")
    final = tests.test == "test4"
    print(f"  all cells: better {int((sig & (tests.delta > 0)).sum())}, worse {int((sig & (tests.delta < 0)).sum())} of "
          f"{len(tests)}; final test only: better {int((sig & final & (tests.delta > 0)).sum())}, worse "
          f"{int((sig & final & (tests.delta < 0)).sum())} of {int(final.sum())}")
    cov = table[table.measure.str.startswith("coverage")].groupby("measure")["overall"].mean()
    print(cov.round(1).to_string())
    print("FROZEN CHECK FINISHED")


if __name__ == "__main__":
    main()
