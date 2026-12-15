"""Pre-specified analysis of the FIFTH test (frozen before any run; see PREREGISTRATION_5.md).

    python analyse_confirm5.py            the fifth test (run once)
    python analyse_confirm5.py dryrun     the same code on the already used test-4 data; not a result
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentload_compact as six  # noqa: E402
import agentload_v2 as v2  # noqa: E402
import agentload_v4 as v4  # noqa: E402
import comparators  # noqa: E402
import cost_measures as cm  # noqa: E402
import metrics as mt  # noqa: E402
import posthoc_frozen as pf  # noqa: E402
import posthoc_justify as pj  # noqa: E402
import screen_v5 as sc  # noqa: E402
from analyse_confirm import holm  # noqa: E402
from analyse_confirm3 import compare, line  # noqa: E402
from analyse_internal_review import dm  # noqa: E402
from confirm4_setup import CONFIRM4, FILES4  # noqa: E402
from confirm5_setup import BLOCKS, CONFIRM5, FILES5  # noqa: E402

# The two building-block groups of posthoc_groups.py (copied: that script runs on import).
GROUPS = {
    "long-lead refinement (2 ridge tools + messages)": dict(core=dict(six.CORE, cross="none"),
                                                            tools=["core", "core_res"]),
    "classical family (long, short, seasonal)": dict(
        core=dict(six.CORE, pool=[n for n in six.POOL if n not in ("long", "short", "seasonal")])),
}

SEEDS = [7, 11, 23, 42, 101]
LEADS = ("h1", "h24", "h168")
P3 = ["ML-Poly", "ML-Poly+residual", "Static ensemble"]
HELPS = 0.10  # a part or group "helps" if removing it raises error by at least this much (%)
FAULT_LIMIT = 0.25  # sensitivity: actual load below this share of the training median counts as faulty


def load_blocks():
    """All four periods, keyed (data set, lead, 'p1'..'p4', seed)."""
    cases = {}
    for block, names in BLOCKS.items():
        root = CONFIRM5 / block
        loaded = v4.load(root, FILES5, root / "chronos", root / "extra", seeds=SEEDS)
        for (d, h, o, s), case in loaded.items():
            key = (d, h, names[o], s)
            cases[key] = dict(case, key=key)
    return cases


def load_dryrun():
    loaded = v4.load(CONFIRM4, FILES4, CONFIRM4 / "chronos", CONFIRM4 / "extra", seeds=SEEDS)
    names = {"_earlier": "p1", "": "p2"}
    return {(d, h, names[o], s): dict(c, key=(d, h, names[o], s)) for (d, h, o, s), c in loaded.items()}


def issue_loss(cases, outputs, dataset, horizon, period):
    """Per-issue-time scaled absolute error, averaged over series and seeds."""
    total = 0.0
    for seed in SEEDS:
        key = (dataset, horizon, period, seed)
        case, p = cases[key], outputs[key]
        t = case["test"]
        loss = pd.Series(100 * np.abs(case["y"][t] - p[t])).groupby(case["issue"][t]).mean()
        total = total + loss
    return (total / len(SEEDS)).to_numpy()


def dm_cells(cases, mine, other, periods, files):
    cells = []
    for d in files:
        for h in sc.HORIZONS:
            diffs = [issue_loss(cases, mine, d, h, o) - issue_loss(cases, other, d, h, o) for o in periods]
            delta, _, p = dm(diffs, h)
            cells.append(dict(dataset=d, horizon=h, delta=delta, p=p))
    for cell, value in zip(cells, holm([c["p"] for c in cells])):
        cell["p_holm"] = float(value)
    return cells


def counts(cells):
    """(cells significant with the first forecast better, significant worse)."""
    return (sum(c["p_holm"] < 0.05 and c["delta"] < 0 for c in cells),
            sum(c["p_holm"] < 0.05 and c["delta"] > 0 for c in cells))


def main(mode):
    dry = mode == "dryrun"
    files = FILES4 if dry else FILES5
    out = sc.ROOT / "results" / "v9_dryrun" if dry else CONFIRM5 / "summary"
    out.mkdir(parents=True, exist_ok=True)
    cases = load_dryrun() if dry else load_blocks()
    periods = sorted({k[2] for k in cases})
    assert len(cases) == 3 * 3 * len(periods) * len(SEEDS) and len(periods) == (2 if dry else 4)
    print(f"loaded {len(cases)} cases, periods {periods}", flush=True)

    scores, agent = six.forecast(cases)
    others = comparators.build(cases, list(six.CORE["pool"]))
    methods = {"AgentLoad": agent, **others,
               "Chronos-Bolt alone": {k: c["X"]["chronos"] for k, c in cases.items()},
               "Weekly naive": {k: c["X"]["nv_week"] for k, c in cases.items()}}
    nmae = {n: {k: sc.nmae(cases[k], p[k]) for k in cases} for n, p in methods.items()}
    assert max(abs(nmae["AgentLoad"][k] - scores[k]) for k in cases) < 1e-9
    pd.DataFrame({n: sc.blocks(v) for n, v in nmae.items()}).to_csv(out / "blocks.csv")
    pd.DataFrame({n: pd.Series(v) for n, v in nmae.items()}).to_csv(out / "seed_scores.csv")

    # ------------------------------------------------------------ accuracy and DM tests
    points = {n: compare(scores, v) for n, v in nmae.items() if n != "AgentLoad"}
    print("\nnMAE change of AgentLoad against each method (negative = AgentLoad better)")
    for name, v in points.items():
        print(line(name, v), flush=True)
    tests = []
    for name, ref in methods.items():
        if name != "AgentLoad":
            tests += [dict(comparator=name, **c) for c in dm_cells(cases, agent, ref, periods, files)]
    dmf = pd.DataFrame(tests)
    dmf.to_csv(out / "dm.csv", index=False)
    print("\nDM cells (of 9) significant for / against AgentLoad")
    for name, g in dmf.groupby("comparator", sort=False):
        better, worse = counts(g.to_dict("records"))
        print(f"{name:28s} better {better}/9, worse {worse}/9")

    # ------------------------------------------------------------ all measures and ranges
    blocks = mt.table(cases, methods, files, intervals=v4.intervals)
    levels, changes = mt.summarise(blocks, "AgentLoad", (*mt.POINT, "winkler", "pinball"))
    blocks.to_csv(out / "metric_blocks.csv")
    levels.to_csv(out / "metric_levels.csv")
    changes.to_csv(out / "metric_changes.csv", index=False)
    print("\nmean level per lead")
    print(levels[[*mt.POINT, "Bias", "R2", "coverage", "width", "winkler", "pinball",
                  "mape_excluded_rows"]].round(3).to_string())
    print("\n% change by measure (negative = AgentLoad better)")
    print(changes.drop(columns="reference").round(2).to_string(index=False), flush=True)

    # ------------------------------------------------------------ pre-set data-fault sensitivity (scoring only)
    # Same forecasts; hours whose actual load is below 25% of the series' training median are not scored.
    masked = {k: dict(c, test=c["test"] & (c["y"] >= FAULT_LIMIT)) for k, c in cases.items()}
    skipped = sum(int((cases[k]["test"] & ~masked[k]["test"]).sum()) for k in cases if k[3] == SEEDS[0])
    clean_nmae = {n: {k: sc.nmae(masked[k], p[k]) for k in cases} for n, p in methods.items()}
    clean = {n: compare(clean_nmae["AgentLoad"], v) for n, v in clean_nmae.items() if n != "AgentLoad"}
    clean_blocks = mt.table(masked, methods, files)
    clean_levels, clean_changes = mt.summarise(clean_blocks, "AgentLoad")
    pd.DataFrame(clean).T.to_csv(out / "sensitivity_faults_nmae.csv")
    clean_levels.to_csv(out / "sensitivity_faults_levels.csv")
    clean_changes.to_csv(out / "sensitivity_faults_changes.csv", index=False)
    print(f"\nwithout faulty-load hours (forecast rows not scored, all data sets and leads: {skipped})")
    for name, v in clean.items():
        print(line(name, v))
    print(clean_levels[["nMAE", "MAPE"]].round(3).to_string(), flush=True)

    # ------------------------------------------------------------ reserve cost
    chosen = {n: methods[n] for n in ("AgentLoad", *others)}
    cost = cm.table(cases, chosen, v4.intervals)
    cost_change = cm.changes(cost)
    cost.to_csv(out / "cost_blocks.csv")
    cost_change.to_csv(out / "cost_changes.csv", index=False)
    cost.groupby(level=["method", "horizon"], sort=False).mean().to_csv(out / "cost_levels.csv")
    print("\nreserve and cost, % change (negative = AgentLoad better)")
    print(cost_change.round(2).to_string(index=False), flush=True)

    # ------------------------------------------------------------ pre-set targets
    wink = changes[changes.metric == "winkler"].set_index("against")
    r10 = cost_change[cost_change.measure == "cost_r10"].set_index("against")
    hits = lambda names: sum(points[n][k] < 0 for n in names for k in LEADS)
    verdict = dict(
        P1={n: all(points[n][k] < 0 for k in LEADS) for n in comparators.FIVE},
        P1_targets=int(hits(comparators.FIVE)),
        P2={n: all(points[n][k] < 0 for k in LEADS) for n in comparators.NINE},
        P2_targets=int(hits(comparators.NINE)),
        P3={n: bool(wink.loc[n, "overall"] < 0) for n in P3},
        P4={n: bool(r10.loc[n, "overall"] < 0) for n in others},
    )
    print(f"\nP1 {verdict['P1_targets']}/15 targets: {verdict['P1']}")
    print(f"P2 {verdict['P2_targets']}/27 targets: {verdict['P2']}")
    print(f"P3: {verdict['P3']}")
    print(f"P4: {sum(verdict['P4'].values())}/14: {verdict['P4']}", flush=True)

    # ------------------------------------------------------------ per period and subsets
    rows = []
    for period in periods:
        cut = lambda s: {k: v for k, v in s.items() if k[2] == period}
        rows += [dict(subset=period, against=n, **compare(cut(scores), cut(nmae[n]))) for n in others]
    for label, keep in [("without UCI", ("AUS", "EUR")), ("Australia only", ("AUS",)),
                        ("European national loads only", ("EUR",)), ("UCI only", ("UCI",))]:
        cut = lambda s: {k: v for k, v in s.items() if k[0] in keep}
        rows += [dict(subset=label, against=n, **compare(cut(scores), cut(nmae[n]))) for n in others]
    parts = pd.DataFrame(rows)
    parts.to_csv(out / "subsets.csv", index=False)
    print("\nper period and per data subset, against the five original comparisons")
    print(parts[parts.against.isin(comparators.FIVE)].round(2).to_string(index=False), flush=True)

    # ------------------------------------------------------------ secondary: parts and building blocks
    runner = v2.Tools(cases)
    full = pj.chain(cases, runner)
    assert max(float(np.max(np.abs(full[k] - agent[k]))) for k in cases) == 0.0, "chain differs"
    rows, part_cells = [], []
    for kind, changes_of in (("single part", pj.variants()), ("group", GROUPS)):
        for name, change in changes_of.items():
            other = pj.chain(cases, runner, **change)
            v = compare({k: sc.nmae(cases[k], other[k]) for k in cases}, scores)  # removed against full
            cells = dm_cells(cases, full, other, periods, files)
            better, worse = counts(cells)
            rows.append(dict(kind=kind, part=name, **v, helps_overall=bool(v["overall"] >= HELPS),
                             helps_h1=bool(v["h1"] >= HELPS), helps_h24=bool(v["h24"] >= HELPS),
                             helps_h168=bool(v["h168"] >= HELPS), sig_full_better=better, sig_full_worse=worse))
            part_cells += [dict(part=name, **c) for c in cells]
    score = {"agent": {}, "simple": {}}
    for key, case in cases.items():
        score["agent"][key] = mt.interval_metrics(case, *v4.intervals(case, full[key]))["winkler"]
        score["simple"][key] = mt.interval_metrics(case, *sc.fixed_calibration_scores(case, full[key]))["winkler"]
    v = compare(score["simple"], score["agent"])
    rows.append(dict(kind="range score", part="interval module -> calibration-error ranges", **v,
                     helps_overall=bool(v["overall"] >= HELPS)))
    table = pd.DataFrame(rows)
    table.to_csv(out / "parts.csv", index=False)
    pd.DataFrame(part_cells).to_csv(out / "parts_dm.csv", index=False)
    print("\nerror change when a part or group is removed or replaced (positive = full AgentLoad better)")
    print(table.drop(columns=["wins", "losses"]).round(2).to_string(index=False), flush=True)

    # ------------------------------------------------------------ secondary: stop learning after calibration
    frozen = pf.run(cases, frozen=True)
    assert max(float(np.max(np.abs(agent[k] - frozen[k])[~cases[k]["test"]])) for k in cases) == 0.0
    rows = []
    v = compare({k: sc.nmae(cases[k], frozen[k]) for k in cases}, scores)
    rows.append(dict(measure="error", **v))
    frozen_wink = {k: mt.interval_metrics(c, *pf.frozen_ranges(c, frozen[k]))["winkler"] for k, c in cases.items()}
    rows.append(dict(measure="range score", **compare(frozen_wink, score["agent"])))
    learning = pd.DataFrame(rows)
    learning.to_csv(out / "frozen_learning.csv", index=False)
    cells = dm_cells(cases, agent, frozen, periods, files)
    pd.DataFrame(cells).to_csv(out / "frozen_learning_dm.csv", index=False)
    print("\nstop learning after calibration (positive = learning helps)")
    print(learning.round(2).to_string(index=False))
    print("DM cells (of 9): learning better {}, worse {}".format(*counts(cells)))

    verdict["points"] = points
    (out / "report.json").write_text(json.dumps(verdict, indent=2, default=float), encoding="utf-8")
    print("FIFTH TEST ANALYSIS FINISHED", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test5")
