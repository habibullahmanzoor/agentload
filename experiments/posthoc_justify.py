"""Apply results/v8_posthoc/JUSTIFICATION_RULE.md (written before this script first ran)."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentload_compact as six  # noqa: E402
import agentload_v2 as v2  # noqa: E402
import agentload_v4 as v4  # noqa: E402
import metrics as mt  # noqa: E402
import screen_v5 as sc  # noqa: E402
from analyse_confirm import SEEDS, holm, issue_loss  # noqa: E402
from analyse_internal_review import dm  # noqa: E402
from confirm2_setup import CONFIRM2, FILES2  # noqa: E402
from confirm3_setup import CONFIRM3, FILES3  # noqa: E402
from confirm4_setup import CONFIRM4, FILES4  # noqa: E402
from screen_v5_round2 import RIDGES, residual, supervise  # noqa: E402
from screen_v5_round3 import load_set  # noqa: E402

OUT = sc.ROOT / "results" / "v8_posthoc"
TESTS = ("test1", "test2", "test3", "test4")
ALL_TOOLS = ["core", "core_res", *RIDGES]


def load(test):
    if test == "test1":
        return load_set("B")
    folder, files = {"test2": (CONFIRM2, FILES2), "test3": (CONFIRM3, FILES3), "test4": (CONFIRM4, FILES4)}[test]
    return v4.load(folder, files, folder / "chronos", folder / "extra", seeds=SEEDS)


def chain(cases, runner, core=six.CORE, tools=ALL_TOOLS, combine="supervisor", replace_core=None):
    """AgentLoad with one part changed. Returns forecasts for every case."""
    outputs = {}
    for d, o, s in runner.groups:
        produced = {}
        for h in sc.HORIZONS:
            key = (d, h, o, s)
            case = cases[key]
            if replace_core is None:
                source = None
                if core["cross"] != "none" and h > 1:
                    src = 1 if h == 24 else 24
                    source = (cases[(d, src, o, s)], *produced[src])
                base, weights = sc.run_design(case, core, source)
            else:
                base, weights = replace_core(case), None
            made = {"core": base, "core_res": residual(case, base)}
            for name in RIDGES:
                if name in tools:
                    made[name] = runner.ridge(key, core["pool"], name)
            options = [made[n] for n in tools]
            if combine == "supervisor":
                final = supervise(case, options, v4.SUPERVISOR)
            elif combine == "equal":
                final = np.mean(options, axis=0)
            else:  # the horizon agent's forecast only
                final = base
            produced[h] = (final, weights)
            outputs[key] = final
    return outputs


def variants():
    core = six.CORE
    out = {
        "horizon agent -> equal average": dict(replace_core=lambda c: np.mean([c["X"][n] for n in six.POOL], axis=0)),
        "horizon agent -> LightGBM": dict(replace_core=lambda c: c["X"]["lgbm"]),
        "memories (hour, day type, drift)": dict(core=dict(core, groups=["global"])),
        "messages": dict(core=dict(core, cross="none")),
        "correction tool": dict(tools=["core", *RIDGES]),
        "fast ridge tool": dict(tools=["core", "core_res", RIDGES[1]]),
        "slow ridge tool": dict(tools=["core", "core_res", RIDGES[0]]),
        "supervisor -> equal weights": dict(combine="equal"),
        "supervisor -> horizon agent only": dict(combine="core"),
    }
    out.update({f"forecaster: {n}": dict(core=dict(core, pool=[m for m in core["pool"] if m != n])) for n in six.POOL})
    return out


def main():
    rows, cells = [], []
    for test in TESTS:
        cases = load(test)
        runner = v2.Tools(cases)
        full = chain(cases, runner)
        official = six.forecast(cases)[1]
        assert max(float(np.max(np.abs(full[k] - official[k]))) for k in cases) == 0.0, "chain differs"
        full_scores = {k: sc.nmae(cases[k], full[k]) for k in cases}
        sources = sorted({k[0] for k in cases})
        for name, change in variants().items():
            other = chain(cases, runner, **change)
            overall, per, wins, losses = sc.change({k: sc.nmae(cases[k], other[k]) for k in cases}, full_scores)
            rows.append(dict(part=name, test=test, overall=overall, h1=per[1], h24=per[24], h168=per[168]))
            for d in sources:
                for h in sc.HORIZONS:
                    diffs = [issue_loss(cases, other, d, h, o) - issue_loss(cases, full, d, h, o)
                             for o in ("_earlier", "")]
                    delta, _, p = dm(diffs, h)
                    cells.append(dict(part=name, test=test, source=d, horizon=h, delta=delta, p=p))
        # interval agent: same point forecasts, Winkler score of the simpler method against the agent's
        score = {"agent": {}, "simple": {}}
        for key, case in cases.items():
            score["agent"][key] = mt.interval_metrics(case, *v4.intervals(case, full[key]))["winkler"]
            score["simple"][key] = mt.interval_metrics(case, *sc.fixed_calibration_scores(case, full[key]))["winkler"]
        overall, per, _, _ = sc.change(score["simple"], score["agent"])
        rows.append(dict(part="interval agent -> calibration-error ranges", test=test, overall=overall, h1=per[1],
                         h24=per[24], h168=per[168]))
        print(test, "done", flush=True)
    detail = pd.DataFrame(rows)
    detail.to_csv(OUT / "justify_by_test.csv", index=False)
    tests = pd.DataFrame(cells)
    for part, g in tests.groupby("part"):
        tests.loc[g.index, "p_holm"] = holm(g["p"].to_numpy())
    tests.to_csv(OUT / "justify_dm.csv", index=False)

    summary = []
    for part, g in detail.groupby("part", sort=False):
        row = dict(part=part)
        for column in ("overall", "h1", "h24", "h168"):
            row[column] = g[column].mean()
            row[f"{column}_positive_in"] = int((g[column] > 0).sum())
            row[f"{column}_passes"] = bool((g[column] > 0).sum() >= 3 and g[column].mean() >= 0.10)
        leads = [x for x, c in (("1 h", "h1"), ("24 h", "h24"), ("168 h", "h168")) if row[f"{c}_passes"]]
        row["verdict"] = ("NEEDED" if row["overall_passes"] else
                          f"NEEDED ONLY AT {', '.join(leads)}" if leads else "NOT JUSTIFIED")
        t = tests[tests.part == part]
        if len(t):
            sig = t.p_holm < 0.05
            row["sig_full_better"] = int((sig & (t.delta > 0)).sum())
            row["sig_full_worse"] = int((sig & (t.delta < 0)).sum())
            row["cells"] = len(t)
        summary.append(row)
    table = pd.DataFrame(summary)
    table.to_csv(OUT / "justify_summary.csv", index=False)
    pd.set_option("display.width", 250)
    for _, r in table.iterrows():
        sig = "" if pd.isna(r.get("cells")) else f"| significant: better {int(r.sig_full_better)}, worse {int(r.sig_full_worse)} of {int(r.cells)}"
        print(f"{r.part:44s} all {r.overall:+6.2f} ({r.overall_positive_in}/4)  1h {r.h1:+6.2f} ({r.h1_positive_in}/4)  "
              f"24h {r.h24:+6.2f} ({r.h24_positive_in}/4)  168h {r.h168:+6.2f} ({r.h168_positive_in}/4) {sig}  => {r.verdict}")
    print("JUSTIFICATION CHECK FINISHED")


if __name__ == "__main__":
    main()
