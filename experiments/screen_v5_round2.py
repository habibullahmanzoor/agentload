"""Round 2 (FINAL development round): a supervisor agent chooses among tools.

DEVELOPMENT DATA ONLY. Written before any round-2 result was seen:
  * Tools: the round-1 AgentLoad design ("core"), core + residual correction, and
    optionally two online LAD-ridge combiners over the same pool.
  * Supervisors, all using only matured outcomes: ML-Poly (global), ML-Poly
    (global + per target hour), and "recent leader" (the tool with the lowest mean
    error over its last 168 matured forecasts).
  * 2 tool sets x 3 supervisors = 6 candidates per track. Adoption rule as round 1,
    relative to the round-1 final design: 18-block geometric mean at least 0.1% lower
    and no lead more than 0.5% worse; the lowest qualifying value is adopted.
  * GO = G1 and G2 as in round 1. G3, reported alongside: ML-Poly over the same pool
    with the same residual correction always on.
  * Cross-horizon messages take the shorter-lead supervisor's own final output.
No further development rounds follow this one.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import screen_v5 as sc  # noqa: E402

OUT = sc.OUT
RIDGES = ["ladridge_a1_l998", "ladridge_a10_l999"]
TOOLSETS = {"core+residual": ["core", "core_res"],
            "core+residual+ridge": ["core", "core_res", *RIDGES]}
SUPERVISORS = ["mlpoly", "mlpoly_hour", "leader"]


@njit(cache=True)
def leader(T, y, issue, target, release, series):
    """Pick, per series, the tool with the lowest mean error over its last 168 matured forecasts."""
    N, M = T.shape
    S = series.max() + 1
    buf = np.zeros((S, 168, M))
    n = np.zeros(S, np.int64)
    out = np.zeros(N)
    choice = np.zeros(N, np.int64)
    pointer = 0
    for i in range(N):
        while pointer < N and target[release[pointer]] <= issue[i]:
            j = release[pointer]
            s = series[j]
            for m in range(M):
                buf[s, n[s] % 168, m] = abs(y[j] - T[j, m])
            n[s] += 1
            pointer += 1
        s = series[i]
        k = min(n[s], 168)
        best = 0
        if k > 0:
            low = 1e300
            for m in range(M):
                value = 0.0
                for r in range(k):
                    value += buf[s, r, m]
                if value < low:
                    low = value
                    best = m
        choice[i] = best
        out[i] = T[i, best]
    return out, choice


def supervise(case, tools, kind):
    T = np.column_stack(tools)
    args = (case["y"], case["issue"], case["target"], case["release"], case["series"])
    if kind == "leader":
        return leader(T, *args)[0]
    groups = ["global"] if kind == "mlpoly" else ["global", "hour"]
    context = np.column_stack([case["context"][g] for g in groups]).astype(np.int64)
    sizes = np.array([sc.GROUP_SIZE[g] for g in groups], dtype=np.int64)
    nothing = np.full(len(case["y"]), np.nan)
    return sc.aggregate(T, *args, context, sizes, sc.MLPOLY, 0.0, 0.0, nothing, 0)[0]


def residual(case, p):
    return sc.residual_agent(p, case["y"], case["issue"], case["target"], case["release"], case["series"],
                             case["context"]["hour"])


class Tools:
    """Evaluates a supervisor design on all cases; shorter leads run first as message sources."""

    def __init__(self, cases):
        self.cases = cases
        self.groups = sorted({(d, o, s) for d, _, o, s in cases})
        self.ridge_cache = {}

    def ridge(self, key, pool, name):
        cache_key = (key, tuple(pool), name)
        if cache_key not in self.ridge_cache:
            design = dict(pool=pool, combiner=name, groups=["global"], residual=False, guard=False, cross="none")
            self.ridge_cache[cache_key] = sc.run_design(self.cases[key], design)[0]
        return self.ridge_cache[cache_key]

    def run(self, core, tool_names, supervisor):
        scores, outputs = {}, {}
        for d, o, s in self.groups:
            produced = {}
            for h in sc.HORIZONS:
                key = (d, h, o, s)
                case = self.cases[key]
                source = None
                if core["cross"] != "none" and h > 1:
                    src_h = 1 if h == 24 else 24
                    source = (self.cases[(d, src_h, o, s)], *produced[src_h])
                base, weights = sc.run_design(case, core, source)
                if tool_names == ["core"]:
                    final = base
                else:
                    made = {"core": base, "core_res": residual(case, base)}
                    for name in RIDGES:
                        if name in tool_names:
                            made[name] = self.ridge(key, core["pool"], name)
                    final = supervise(case, [made[n] for n in tool_names], supervisor)
                produced[h] = (final, weights)
                scores[key] = sc.nmae(case, final)
                outputs[key] = final
        return scores, outputs


def main():
    report1 = json.loads((OUT / "screen_report.json").read_text())
    cases = {(d, h, o, s): sc.load_case(d, h, o, s)
             for d in sc.DATASETS for h in sc.HORIZONS for o in sc.ORIGINS for s in sc.SEEDS}
    print("loaded", flush=True)
    tools = Tools(cases)
    plain = sc.Evaluator(cases)
    base = dict(pool=sc.V4_STREAMS, combiner="mlpoly", groups=["global"], residual=False, guard=False, cross="none")
    mlpoly_v4, mlpoly_v4_out = plain.run(base)
    round1 = pd.read_csv(OUT / "screen_blocks.csv", index_col=[0, 1, 2])
    log, report, final_outputs = [], {"comparisons": {}, "go": {}, "chosen": {}}, {}
    for track in ("clean", "chronos"):
        core = report1["final"][track]
        core_scores, core_out = tools.run(core, ["core"], None)
        # Reproduction check against the round-1 table.
        mine = sc.blocks(core_scores)
        theirs = round1[f"{track}:AgentLoad"]
        gap = float(np.max(np.abs(np.sort(mine.to_numpy()) - np.sort(theirs.to_numpy()))))
        assert gap < 1e-9, gap
        print(f"[{track}] reproduces round-1 design (max gap {gap:.1e})", flush=True)
        best = None
        for set_name, names in TOOLSETS.items():
            for sup in SUPERVISORS:
                scores, outputs = tools.run(core, names, sup)
                overall, per, wins, losses = sc.change(scores, core_scores)
                ok = overall <= -0.1 and max(per.values()) <= 0.5
                log.append(dict(track=track, toolset=set_name, supervisor=sup, overall=overall, h1=per[1],
                                h24=per[24], h168=per[168], wins=wins, losses=losses, qualifies=ok))
                print(f"[{track}] {set_name:22s} {sup:12s} all {overall:+6.2f}%  h1 {per[1]:+6.2f}  "
                      f"h24 {per[24]:+6.2f}  h168 {per[168]:+6.2f}  W/L {wins}/{losses}  "
                      f"{'QUALIFIES' if ok else ''}", flush=True)
                if ok and (best is None or overall < best[0]):
                    best = (overall, set_name, sup, scores, outputs)
        if best is None:
            print(f"[{track}] nothing qualifies: keep the round-1 design", flush=True)
            final, final_out, chosen = core_scores, core_out, "round-1 design"
        else:
            final, final_out, chosen = best[3], best[4], f"{best[1]} / {best[2]}"
            print(f"[{track}] ADOPT {chosen}", flush=True)
        report["chosen"][track] = chosen
        final_outputs[track] = final_out

        pool = core["pool"]
        same, same_out = plain.run(dict(base, pool=pool))
        same_hour, _ = plain.run(dict(base, pool=pool, groups=["hour"]))
        same_res_out = {k: residual(cases[k], same_out[k]) for k in cases}
        same_res = {k: sc.nmae(cases[k], same_res_out[k]) for k in cases}
        references = {
            "mlpoly_v4_all": mlpoly_v4, "mlpoly_same_pool": same, "mlpoly_same_pool+residual": same_res,
            "mlpoly_hour_same_pool": same_hour,
            "static_ensemble": {k: sc.nmae(c, c["X"]["ensemble"]) for k, c in cases.items()},
            "weekly_naive": {k: sc.nmae(c, c["X"]["nv_week"]) for k, c in cases.items()},
            "chronos_alone": {k: sc.nmae(c, c["X"]["chronos"]) for k, c in cases.items()},
        }
        rows = {}
        for label, ref in references.items():
            overall, per, wins, losses = sc.change(final, ref)
            rows[label] = dict(overall=overall, h1=per[1], h24=per[24], h168=per[168], wins=wins, losses=losses)
            print(f"[{track}] FINAL vs {label:28s} all {overall:+6.2f}%  h1 {per[1]:+6.2f}  h24 {per[24]:+6.2f}"
                  f"  h168 {per[168]:+6.2f}  W/L {wins}/{losses}", flush=True)
        report["comparisons"][track] = rows
        passed = {g: all(rows[r][k] < 0 for k in ("h1", "h24", "h168")) for g, r in
                  [("G1", "mlpoly_v4_all"), ("G2", "mlpoly_same_pool"), ("G3", "mlpoly_same_pool+residual")]}
        report["go"][track] = passed
        print(f"[{track}] GO: " + "  ".join(f"{g}={v}" for g, v in passed.items()), flush=True)
        table = pd.DataFrame({"AgentLoad": sc.blocks(final), **{k: sc.blocks(v) for k, v in references.items()}})
        table.to_csv(OUT / f"round2_blocks_{track}.csv")

        # Intervals: the same per-hour methods for AgentLoad and for the ML-Poly baselines.
        interval_rows = []
        for label, outs in [("AgentLoad", final_out), ("mlpoly_same_pool", same_out),
                            ("mlpoly_same_pool+residual", same_res_out),
                            ("static_ensemble_v4ACI", None)]:
            for key, case in cases.items():
                t = case["test"]
                p = case["X"]["ensemble"] if outs is None else outs[key]
                modes = [("aci_fixed", None)] if outs is None else [("aci_hour", 2), ("aci_hour_asym", 3)]
                for mode_name, mode in modes:
                    if mode is None:
                        lo, hi = sc.fixed_calibration_scores(case, p)
                    else:
                        lo, hi = sc.aci(p, case["y"], case["issue"], case["target"], case["release"],
                                        case["series"], case["context"]["hour"], t, mode)
                    y, lo, hi = case["y"][t], lo[t], hi[t]
                    score = (hi - lo) + 2 / sc.ALPHA * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
                    interval_rows.append(dict(forecast=label, method=mode_name, dataset=key[0], horizon=key[1],
                                              origin=key[2], seed=key[3],
                                              coverage=100 * float(np.mean((lo <= y) & (y <= hi))),
                                              winkler=100 * float(score.mean())))
        frame = pd.DataFrame(interval_rows)
        frame.to_csv(OUT / f"round2_intervals_{track}.csv", index=False)
        b = frame.groupby(["forecast", "method", "dataset", "horizon", "origin"])[["winkler", "coverage"]].mean()
        ref = b.loc[("static_ensemble_v4ACI", "aci_fixed")]
        for (f, m), g in b.groupby(level=[0, 1]):
            g = g.droplevel([0, 1])
            ratio = np.log(g["winkler"] / ref["winkler"])
            per = "  ".join(f"h{h} {100 * (np.exp(ratio.xs(h, level='horizon').mean()) - 1):+6.2f}"
                            for h in sc.HORIZONS)
            print(f"[{track}] interval {f:26s} {m:14s} vs v4 ACI all {100 * (np.exp(ratio.mean()) - 1):+6.2f}%  "
                  f"{per}  coverage {g['coverage'].mean():.1f}", flush=True)
    report["log"] = log
    (OUT / "round2_report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print("ROUND 2 FINISHED", flush=True)


if __name__ == "__main__":
    main()
