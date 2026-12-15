"""Pre-specified analysis of the THIRD (final) test (frozen before any run; see PREREGISTRATION_3.md)."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentload_v2 as v2  # noqa: E402
import agentload_v3 as v3  # noqa: E402
import agentload_v4 as al  # noqa: E402
import metrics as mt  # noqa: E402
import screen_v5 as sc  # noqa: E402
from analyse_confirm import SEEDS, holm, issue_loss  # noqa: E402
from analyse_internal_review import dm  # noqa: E402
from confirm3_setup import CONFIRM3, FILES3  # noqa: E402
from screen_v5_round2 import RIDGES, residual  # noqa: E402

OUT = CONFIRM3 / "summary"
P1 = ["ML-Poly", "ML-Poly+residual", "ML-Poly per hour", "Static ensemble", "LightGBM"]
P2 = ["ML-Poly", "ML-Poly+residual", "Static ensemble"]
LEADS = ("h1", "h24", "h168")


def uniform_tools(cases, core):
    runner = v2.Tools(cases)
    scores = {}
    for d, o, s in runner.groups:
        produced = {}
        for h in sc.HORIZONS:
            key = (d, h, o, s)
            case = cases[key]
            source = None
            if core["cross"] != "none" and h > 1:
                src = 1 if h == 24 else 24
                source = (cases[(d, src, o, s)], *produced[src])
            base, weights = sc.run_design(case, core, source)
            made = [base, residual(case, base), *[runner.ridge(key, core["pool"], r) for r in RIDGES]]
            final = np.mean(made, axis=0)
            produced[h] = (final, weights)
            scores[key] = sc.nmae(case, final)
    return scores


def compare(scores, other):
    overall, per, wins, losses = sc.change(scores, other)
    return dict(overall=overall, h1=per[1], h24=per[24], h168=per[168], wins=wins, losses=losses)


def line(label, v):
    return (f"{label:44s} all {v['overall']:+6.2f}%  h1 {v['h1']:+6.2f}  h24 {v['h24']:+6.2f}  "
            f"h168 {v['h168']:+6.2f}  W/L {v['wins']}/{v['losses']}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = al.load(CONFIRM3, FILES3, CONFIRM3 / "chronos", CONFIRM3 / "extra", seeds=SEEDS)
    print(f"loaded {len(cases)} cases", flush=True)
    plain = sc.Evaluator(cases)
    report = {}
    for variant in ("chronos", "clean"):
        role = "PRIMARY" if variant == al.PRIMARY else "secondary"
        tag = f"[{variant} {role}]"
        scores, outputs = al.forecast(cases, variant)
        pool = al.CORE[variant]["pool"]
        base = dict(pool=pool, combiner="mlpoly", groups=["global"], residual=False, guard=False, cross="none")
        same = plain.run(base)[1]
        full = dict(base, pool=v3.CORE[variant]["pool"])
        full_same = plain.run(full)[1]
        stream = lambda name: {k: c["X"][name] for k, c in cases.items()}
        methods = {
            "AgentLoad": outputs,
            # primary comparators, on exactly AgentLoad's experts
            "ML-Poly": same, "ML-Poly+residual": {k: residual(cases[k], same[k]) for k in cases},
            "ML-Poly per hour": plain.run(dict(base, groups=["hour"]))[1],
            "Static ensemble": stream("ensemble"), "LightGBM": stream("lgbm"),
            # secondary comparators
            "ML-Poly (with naive variants)": full_same,
            "ML-Poly+residual (with naive variants)": {k: residual(cases[k], full_same[k]) for k in cases},
            "ML-Poly per hour (with naive variants)": plain.run(dict(full, groups=["hour"]))[1],
            "ML-Poly (original AgentLoad streams)": plain.run(dict(base, pool=sc.V4_STREAMS))[1],
            "AgentLoad v3": v3.forecast(cases, variant)[1], "Chronos-Bolt alone": stream("chronos"),
            "Weekly naive": stream("nv_week"),
        }
        nmae = {name: {k: sc.nmae(cases[k], p[k]) for k in cases} for name, p in methods.items()}
        assert max(abs(nmae["AgentLoad"][k] - scores[k]) for k in cases) < 1e-9
        points = {name: compare(scores, ref) for name, ref in nmae.items() if name != "AgentLoad"}
        for name, v in points.items():
            print(f"{tag} nMAE vs {line(name, v)}", flush=True)

        # Diebold-Mariano tests, Holm-adjusted within comparator.
        tests = []
        for name, ref in methods.items():
            if name == "AgentLoad":
                continue
            cells = []
            for d in FILES3:
                for h in sc.HORIZONS:
                    diffs = [issue_loss(cases, outputs, d, h, o) - issue_loss(cases, ref, d, h, o)
                             for o in ("_earlier", "")]
                    delta, _, p = dm(diffs, h)
                    cells.append(dict(comparator=name, dataset=d, horizon=h, delta=delta, p=p))
            for cell, value in zip(cells, holm([c["p"] for c in cells])):
                cell["p_holm"] = float(value)
            tests += cells
        dmf = pd.DataFrame(tests)
        dmf.to_csv(OUT / f"dm_{variant}.csv", index=False)
        for name, g in dmf.groupby("comparator", sort=False):
            sig = g["p_holm"] < 0.05
            print(f"{tag} DM vs {name:40s} significant for AgentLoad {int((sig & (g.delta < 0)).sum())}/9, "
                  f"against {int((sig & (g.delta > 0)).sum())}/9", flush=True)

        # All metrics, same per-hour conformal interval method for every forecaster.
        blocks = mt.table(cases, methods, FILES3, intervals=al.intervals)
        levels, changes = mt.summarise(blocks, "AgentLoad", (*mt.POINT, "winkler", "pinball"))
        blocks.to_csv(OUT / f"metric_blocks_{variant}.csv")
        levels.to_csv(OUT / f"metric_levels_{variant}.csv")
        changes.to_csv(OUT / f"metric_changes_{variant}.csv", index=False)
        print(f"{tag} mean level per lead")
        print(levels[[*mt.POINT, "Bias", "R2", "coverage", "width", "winkler", "pinball",
                      "mape_excluded_rows"]].round(3).to_string())
        print(f"{tag} AgentLoad % change by metric (negative = AgentLoad better)")
        print(changes.drop(columns="reference").round(2).to_string(index=False), flush=True)

        table = pd.DataFrame({name: sc.blocks(v) for name, v in nmae.items()})
        table.to_csv(OUT / f"blocks_{variant}.csv")
        pd.DataFrame({name: pd.Series(v) for name, v in nmae.items()}).to_csv(OUT / f"seed_scores_{variant}.csv")

        # Pre-declared source subsets (Chronos-Bolt: UCI was in its training corpus).
        subsets = {}
        for label, keep in [("without UCI", ("AUS", "GEF")), ("Australia only", ("AUS",))]:
            cut = lambda s: {k: v for k, v in s.items() if k[0] in keep}
            subsets[label] = {name: compare(cut(scores), cut(nmae[name])) for name in P1}
            for name, v in subsets[label].items():
                print(f"{tag} {label}: vs {line(name, v)}", flush=True)

        winkler = changes[changes.metric == "winkler"].set_index("against")
        p1 = {n: all(points[n][k] < 0 for k in LEADS) for n in P1}
        p2 = {n: bool(winkler.loc[n, "overall"] < 0) for n in P2}
        verdict = "meets all primary criteria" if all(p1.values()) and all(p2.values()) else \
            "does not meet all primary criteria"
        report[variant] = dict(role=role, points=points, P1=p1, P2=p2, subsets=subsets, verdict=verdict)
        print(f"{tag} P1 {p1}\n{tag} P2 {p2}\n{tag} VERDICT: {verdict}", flush=True)

        # Pre-declared ablations (both variants).
        core = al.CORE[variant]
        drop = lambda names: dict(core, pool=[n for n in core["pool"] if n not in names])
        ablations = {
            "no_lgbm": dict(core=drop(["lgbm"])), "no_holiday_naive": dict(core=drop(["nv_holiday"])),
            "no_rule_expert": dict(core=drop(["rule_agent"])), "no_messages": dict(core=dict(core, cross="none")),
            "global_memory_only": dict(core=dict(core, groups=["global"])),
            "no_residual_tool": dict(tools=["core", *RIDGES]), "no_ridge_tools": dict(tools=["core", "core_res"]),
            "no_supervisor_core_only": dict(tools=["core"], supervisor=None),
            "add_back_naive_variants": dict(core=dict(core, pool=[*core["pool"], *sc.NAIVE])),
            "add_back_guard": dict(core=dict(core, guard=True)),
        }
        results = {}
        for name, change in ablations.items():
            results[name] = compare(scores, al.forecast(cases, variant, **change)[0])
        results["uniform_instead_of_supervisor"] = compare(scores, uniform_tools(cases, core))
        for name, v in results.items():
            print(f"{tag} ablation: full vs {line(name, v)}", flush=True)
        report[variant]["ablations_full_vs_ablated"] = results
    (OUT / "confirm_report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print("THIRD TEST ANALYSIS FINISHED", flush=True)


if __name__ == "__main__":
    main()
