"""Pre-specified analysis of the confirmation grid (frozen before the runs; see PREREGISTRATION.md)."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentload_v2 as al  # noqa: E402
import screen_v5 as sc  # noqa: E402
from analyse_internal_review import dm  # noqa: E402
from confirm_setup import CONFIRM, FILES  # noqa: E402
from screen_v5_round2 import residual, supervise, RIDGES  # noqa: E402

OUT = CONFIRM / "summary"
SEEDS = [7, 11, 23, 42, 101]
PRIMARY_P1 = ["mlpoly_same_pool", "mlpoly_same_pool+residual", "mlpoly_hour_same_pool", "static_ensemble"]
PRIMARY_P2 = ["mlpoly_same_pool|aci_hour", "mlpoly_same_pool+residual|aci_hour", "static_ensemble|v4_aci"]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def uniform_tools(cases, core):
    """Ablation: replace the supervisor by an equal-weight average of the tools."""
    runner = al.Tools(cases)
    scores, outputs = {}, {}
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
            made = {"core": base, "core_res": residual(case, base)}
            for name in RIDGES:
                made[name] = runner.ridge(key, core["pool"], name)
            final = np.mean([made[t] for t in al.TOOLS], axis=0)
            produced[h] = (final, weights)
            scores[key], outputs[key] = sc.nmae(case, final), final
    return scores, outputs


def interval_rows(cases, outputs, label):
    rows = []
    for key, case in cases.items():
        t = case["test"]
        if label.endswith("v4_aci"):
            lo, hi = sc.fixed_calibration_scores(case, outputs[key])
        else:
            lo, hi = al.intervals(case, outputs[key])
        y, lo, hi = case["y"][t], lo[t], hi[t]
        score = (hi - lo) + 2 / sc.ALPHA * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
        rows.append(dict(method=label, dataset=key[0], horizon=key[1], origin=key[2], seed=key[3],
                         coverage=100 * float(np.mean((lo <= y) & (y <= hi))),
                         width=100 * float(np.mean(hi - lo)), winkler=100 * float(score.mean())))
    return rows


def issue_loss(cases, outputs, dataset, horizon, origin):
    """Per-issue-time scaled absolute error, averaged over series and seeds."""
    total = 0.0
    for seed in SEEDS:
        key = (dataset, horizon, origin, seed)
        case, p = cases[key], outputs[key]
        t = case["test"]
        loss = pd.Series(100 * np.abs(case["y"][t] - p[t])).groupby(case["issue"][t]).mean()
        total = total + loss
    return (total / len(SEEDS)).to_numpy()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    al.configure(CONFIRM, FILES, CONFIRM / "chronos")
    cases = {(d, h, o, s): sc.load_case(d, h, o, s)
             for d in FILES for h in sc.HORIZONS for o in sc.ORIGINS for s in SEEDS}
    print(f"loaded {len(cases)} cases", flush=True)
    plain = sc.Evaluator(cases)
    base = dict(pool=sc.V4_STREAMS, combiner="mlpoly", groups=["global"], residual=False, guard=False, cross="none")
    report = {}
    for variant in ("clean", "chronos"):
        scores, outputs = al.forecast(cases, variant)
        pool = al.CORE[variant]["pool"]
        refs = {"mlpoly_v4_streams": plain.run(base), "mlpoly_same_pool": plain.run(dict(base, pool=pool)),
                "mlpoly_hour_same_pool": plain.run(dict(base, pool=pool, groups=["hour"]))}
        same_out = refs["mlpoly_same_pool"][1]
        res_out = {k: residual(cases[k], same_out[k]) for k in cases}
        refs["mlpoly_same_pool+residual"] = ({k: sc.nmae(cases[k], res_out[k]) for k in cases}, res_out)
        for name, stream in [("static_ensemble", "ensemble"), ("weekly_naive", "nv_week"),
                             ("chronos_alone", "chronos")]:
            outs = {k: c["X"][stream] for k, c in cases.items()}
            refs[name] = ({k: sc.nmae(cases[k], outs[k]) for k in cases}, outs)

        points = {}
        for name, (ref_scores, _) in refs.items():
            overall, per, wins, losses = sc.change(scores, ref_scores)
            points[name] = dict(overall=overall, h1=per[1], h24=per[24], h168=per[168], wins=wins, losses=losses)
        tests = []
        for name, (_, ref_out) in refs.items():
            cells = []
            for d in FILES:
                for h in sc.HORIZONS:
                    diffs = [issue_loss(cases, outputs, d, h, o) - issue_loss(cases, ref_out, d, h, o)
                             for o in ("_earlier", "")]
                    delta, stat, p = dm(diffs, h)
                    cells.append(dict(comparator=name, dataset=d, horizon=h, delta=delta, p=p))
            adjusted = holm([c["p"] for c in cells])
            for cell, value in zip(cells, adjusted):
                cell["p_holm"] = float(value)
            tests += cells
        pd.DataFrame(tests).to_csv(OUT / f"dm_{variant}.csv", index=False)

        rows = interval_rows(cases, outputs, "AgentLoad|aci_hour")
        rows += interval_rows(cases, refs["mlpoly_same_pool"][1], "mlpoly_same_pool|aci_hour")
        rows += interval_rows(cases, res_out, "mlpoly_same_pool+residual|aci_hour")
        rows += interval_rows(cases, refs["static_ensemble"][1], "static_ensemble|v4_aci")
        intervals = pd.DataFrame(rows)
        intervals.to_csv(OUT / f"intervals_{variant}.csv", index=False)
        block = intervals.groupby(["method", "dataset", "horizon", "origin"])[["coverage", "width", "winkler"]].mean()
        summary = {}
        for method, g in block.groupby(level=0):
            g = g.droplevel(0)
            ratio = np.log(block.loc["AgentLoad|aci_hour"]["winkler"] / g["winkler"])
            summary[method] = dict(
                coverage=float(g["coverage"].mean()), width=float(g["width"].mean()),
                winkler=float(g["winkler"].mean()),
                agent_vs_this_overall=100 * float(np.exp(ratio.mean()) - 1),
                agent_vs_this={h: 100 * float(np.exp(ratio.xs(h, level="horizon").mean()) - 1) for h in sc.HORIZONS})

        table = pd.DataFrame({"AgentLoad": sc.blocks(scores), **{k: sc.blocks(v[0]) for k, v in refs.items()}})
        table.to_csv(OUT / f"blocks_{variant}.csv")
        pd.Series(scores).rename("nmae").to_csv(OUT / f"seed_scores_{variant}.csv")

        p1 = {name: all(points[name][k] < 0 for k in ("h1", "h24", "h168")) for name in PRIMARY_P1}
        p2 = {name: summary[name]["agent_vs_this_overall"] < 0 for name in PRIMARY_P2}
        report[variant] = dict(points=points, intervals=summary, P1=p1, P2=p2,
                               verdict="meets all primary criteria" if all(p1.values()) and all(p2.values())
                               else "does not meet all primary criteria")
        for name, v in points.items():
            print(f"[{variant}] vs {name:28s} all {v['overall']:+6.2f}%  h1 {v['h1']:+6.2f}  h24 {v['h24']:+6.2f}  "
                  f"h168 {v['h168']:+6.2f}  W/L {v['wins']}/{v['losses']}", flush=True)
        dmf = pd.DataFrame(tests)
        for name, g in dmf.groupby("comparator", sort=False):
            sig = g["p_holm"] < 0.05
            print(f"[{variant}] DM vs {name:28s} significant for AgentLoad {int((sig & (g.delta < 0)).sum())}/9, "
                  f"against {int((sig & (g.delta > 0)).sum())}/9", flush=True)
        for method, v in summary.items():
            print(f"[{variant}] interval {method:36s} coverage {v['coverage']:.1f}  width {v['width']:.2f}  "
                  f"winkler {v['winkler']:.2f}  AgentLoad vs this {v['agent_vs_this_overall']:+.2f}%", flush=True)
        print(f"[{variant}] P1 {p1}\n[{variant}] P2 {p2}\n[{variant}] VERDICT: {report[variant]['verdict']}", flush=True)

        if variant == "clean":
            core = al.CORE["clean"]
            ablations = {
                "no_messages": dict(core=dict(core, cross="none")),
                "no_hour_memory": dict(core=dict(core, groups=["global"])),
                "no_guard": dict(core=dict(core, guard=False)),
                "no_naive_experts": dict(core=dict(core, pool=sc.V4_STREAMS)),
                "no_rule_expert": dict(core=dict(core, pool=[n for n in core["pool"] if n != "rule_agent"])),
                "no_residual_tool": dict(tools=["core", *RIDGES]),
                "no_ridge_tools": dict(tools=["core", "core_res"]),
                "no_supervisor_core_only": dict(tools=["core"], supervisor=None),
            }
            table = {}
            for name, change in ablations.items():
                a_scores, _ = al.forecast(cases, "clean", **change)
                overall, per, wins, losses = sc.change(scores, a_scores)
                table[name] = dict(overall=overall, h1=per[1], h24=per[24], h168=per[168], wins=wins, losses=losses)
            u_scores, _ = uniform_tools(cases, core)
            overall, per, wins, losses = sc.change(scores, u_scores)
            table["uniform_instead_of_supervisor"] = dict(overall=overall, h1=per[1], h24=per[24], h168=per[168],
                                                          wins=wins, losses=losses)
            for name, v in table.items():
                print(f"[ablation] full vs {name:30s} all {v['overall']:+6.2f}%  h1 {v['h1']:+6.2f}  "
                      f"h24 {v['h24']:+6.2f}  h168 {v['h168']:+6.2f}  W/L {v['wins']}/{v['losses']}", flush=True)
            report["ablations_full_vs_ablated"] = table
    (OUT / "confirm_report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print("CONFIRM ANALYSIS FINISHED", flush=True)


if __name__ == "__main__":
    main()
