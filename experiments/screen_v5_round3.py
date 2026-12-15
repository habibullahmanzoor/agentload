"""Round 3: improvements, developed only on data already used.

Development sets: A = the v4 development grid (160-day training); B = the first
confirmation grid (two-year training). B stops being confirmatory from now on; its
frozen v2 result is kept and reported. A second, untouched confirmation grid follows.

Written before any round-3 result:
  * S1 pool: add holiday-aware naive, global LightGBM, or both (all comparators get
    the same new experts).
  * S2 supervisor tools: add the static ensemble; same-pool ML-Poly; same-pool ML-Poly
    and per-hour ML-Poly; or all three.
  * Start from the frozen v2 design. Adopt the best candidate of each step only if the
    36-block geometric mean falls by at least 0.1% AND no lead gets more than 0.5%
    worse on either development set separately.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentload_v2 as al  # noqa: E402
import screen_v5 as sc  # noqa: E402
from confirm_setup import CONFIRM, FILES  # noqa: E402
from run_internal_review import DATASETS as DEV_DATASETS  # noqa: E402
from screen_v5_round2 import RIDGES, residual, supervise  # noqa: E402

ROOT = sc.ROOT
OUT = ROOT / "results" / "v5_round3"
SEEDS = [7, 11, 23, 42, 101]
SETS = {
    "A": dict(records=ROOT / "results" / "v4", chronos=ROOT / "results" / "v5_dev",
              extra=ROOT / "results" / "v5_dev" / "extra_v4",
              files={d: (v[0], v[1]) for d, v in DEV_DATASETS.items()}),
    "B": dict(records=CONFIRM, chronos=CONFIRM / "chronos", extra=CONFIRM / "extra", files=FILES),
}
EXTRA = ["lgbm", "nv_holiday"]
NEW_TOOLS = {"static": None, "mlpoly_same": ["global"], "mlpoly_hour": ["hour"]}


def attach_extra(case, records, extra_dir, dataset, horizon, origin, seed):
    path = records / f"{dataset}_{horizon:03d}_{seed}{origin}"
    cal = pd.read_csv(path / "calibration_records.csv", parse_dates=["timestamp"],
                      usecols=["timestamp", "series_id", "target", "series_scale"])
    ids = np.sort(cal["series_id"].unique())
    extra = pd.read_csv(extra_dir / f"{dataset}_{horizon:03d}{origin}.csv", parse_dates=["timestamp"])
    joined = cal.merge(extra[extra["part"] == "calib"], on=["timestamp", "series_id"], how="left")
    hours = (extra["timestamp"].astype("datetime64[ns]").astype("int64") // 3_600_000_000_000).to_numpy()
    table = {(int(s), int(t)): i for i, (s, t) in enumerate(zip(extra["series_id"], hours))}
    rows = np.array([table[(int(ids[s]), int(t))] for s, t in zip(case["series"], case["issue"])])
    for name in EXTRA:
        bias = (joined["target"] - joined[f"pred_{name}"]).groupby(joined["series_id"]).median()
        values = extra[f"pred_{name}"].to_numpy()[rows] + bias.reindex(ids[case["series"]]).to_numpy()
        assert np.isfinite(values).all()
        case["X"][name] = values / case["scale"]
    return case


def load_set(label):
    spec = SETS[label]
    al.configure(spec["records"], spec["files"], spec["chronos"])
    cases = {}
    for d in spec["files"]:
        for h in sc.HORIZONS:
            for o in sc.ORIGINS:
                for s in SEEDS:
                    case = sc.load_case(d, h, o, s)
                    cases[(f"{label}_{d}", h, o, s)] = attach_extra(case, spec["records"], spec["extra"], d, h, o, s)
        print(f"loaded set {label} {d}", flush=True)
    return cases


class Runner:
    """AgentLoad with optional extra supervisor tools; shorter leads feed messages."""

    def __init__(self, cases):
        self.cases = cases
        self.base = al.Tools(cases)
        self.cache = {}

    def aggregate(self, key, pool, groups):
        cache_key = (key, tuple(pool), tuple(groups))
        if cache_key not in self.cache:
            design = dict(pool=pool, combiner="mlpoly", groups=groups, residual=False, guard=False, cross="none")
            self.cache[cache_key] = sc.run_design(self.cases[key], design)[0]
        return self.cache[cache_key]

    def run(self, core, extra_tools=()):
        scores, outputs = {}, {}
        for d, o, s in self.base.groups:
            produced = {}
            for h in sc.HORIZONS:
                key = (d, h, o, s)
                case = self.cases[key]
                source = None
                if core["cross"] != "none" and h > 1:
                    src = 1 if h == 24 else 24
                    source = (self.cases[(d, src, o, s)], *produced[src])
                base, weights = sc.run_design(case, core, source)
                made = [base, residual(case, base)]
                made += [self.base.ridge(key, core["pool"], r) for r in RIDGES]
                for tool in extra_tools:
                    made.append(case["X"]["ensemble"] if tool == "static"
                                else self.aggregate(key, core["pool"], NEW_TOOLS[tool]))
                final = supervise(case, made, al.SUPERVISOR)
                produced[h] = (final, weights)
                scores[key], outputs[key] = sc.nmae(case, final), final
        return scores, outputs


def subset(scores, label):
    return {k: v for k, v in scores.items() if k[0].startswith(label + "_")}


def judge(new, old):
    overall = sc.change(new, old)[0]
    per_set = {label: sc.change(subset(new, label), subset(old, label)) for label in SETS}
    worst = max(max(per_set[label][1].values()) for label in SETS)
    return overall, per_set, overall <= -0.1 and worst <= 0.5


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = {**load_set("A"), **load_set("B")}
    runner = Runner(cases)
    log, report = [], {"final": {}, "comparisons": {}}
    for variant in ("clean", "chronos"):
        core = dict(al.CORE[variant])
        tools = []
        current, current_out = runner.run(core, tools)

        def step(name, options):
            nonlocal core, tools, current, current_out
            best = None
            for label, new_core, new_tools in options:
                scores, outputs = runner.run(new_core, new_tools)
                overall, per_set, ok = judge(scores, current)
                text = "  ".join(f"{k}: " + " ".join(f"h{h} {v:+.2f}" for h, v in per_set[k][1].items())
                                 for k in SETS)
                log.append(dict(variant=variant, step=name, candidate=label, overall=overall,
                                **{f"{k}_h{h}": per_set[k][1][h] for k in SETS for h in sc.HORIZONS},
                                qualifies=ok))
                print(f"[{variant}] {name} {label:34s} all {overall:+6.2f}%  {text}  {'QUALIFIES' if ok else ''}",
                      flush=True)
                if ok and (best is None or overall < best[0]):
                    best = (overall, label, new_core, new_tools, scores, outputs)
            if best:
                core, tools, current, current_out = best[2], best[3], best[4], best[5]
                print(f"[{variant}] {name}: ADOPT {best[1]}", flush=True)
            else:
                print(f"[{variant}] {name}: keep current", flush=True)

        with_pool = lambda names: dict(core, pool=[*core["pool"], *names])
        step("S1 pool", [(" + ".join(n), with_pool(n), tools) for n in (["nv_holiday"], ["lgbm"], EXTRA)])
        step("S2 tools", [(" + ".join(n), core, n) for n in
                          (["static"], ["mlpoly_same"], ["mlpoly_same", "mlpoly_hour"],
                           ["static", "mlpoly_same", "mlpoly_hour"])])
        pool = core["pool"]
        same = {k: runner.aggregate(k, pool, ["global"]) for k in cases}
        hourly = {k: runner.aggregate(k, pool, ["hour"]) for k in cases}
        refs = {
            "mlpoly_same_pool": same, "mlpoly_same_pool+residual": {k: residual(cases[k], same[k]) for k in cases},
            "mlpoly_hour_same_pool": hourly, "static_ensemble": {k: c["X"]["ensemble"] for k, c in cases.items()},
            "lgbm_alone": {k: c["X"]["lgbm"] for k, c in cases.items()},
            "weekly_naive": {k: c["X"]["nv_week"] for k, c in cases.items()},
        }
        v2 = al.Tools(cases).run(al.CORE[variant], al.TOOLS, al.SUPERVISOR)[0]
        refs_scores = {n: {k: sc.nmae(cases[k], p[k]) for k in cases} for n, p in refs.items()}
        refs_scores["agentload_v2"] = v2
        comparisons = {}
        for name, ref in refs_scores.items():
            for label in SETS:
                overall, per, wins, losses = sc.change(subset(current, label), subset(ref, label))
                comparisons[f"{label}|{name}"] = dict(overall=overall, h1=per[1], h24=per[24], h168=per[168],
                                                      wins=wins, losses=losses)
                print(f"[{variant}] set {label} FINAL vs {name:28s} all {overall:+6.2f}%  h1 {per[1]:+6.2f}  "
                      f"h24 {per[24]:+6.2f}  h168 {per[168]:+6.2f}  W/L {wins}/{losses}", flush=True)
        # Intervals with the same per-hour conformal method for AgentLoad and ML-Poly.
        rows = []
        for label_, outs in [("agentload", current_out), ("mlpoly_same_pool", same),
                             ("mlpoly_same_pool+residual", refs["mlpoly_same_pool+residual"])]:
            for key, case in cases.items():
                lo, hi = al.intervals(case, outs[key])
                t = case["test"]
                y, lo, hi = case["y"][t], lo[t], hi[t]
                score = (hi - lo) + 20 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
                rows.append(dict(method=label_, set=key[0][0], dataset=key[0], horizon=key[1], origin=key[2],
                                 seed=key[3], winkler=100 * score.mean(),
                                 coverage=100 * np.mean((lo <= y) & (y <= hi))))
        frame = pd.DataFrame(rows)
        block = frame.groupby(["method", "set", "dataset", "horizon", "origin"])[["winkler", "coverage"]].mean()
        for label in SETS:
            a = block.loc["agentload"].loc[label]
            for method in ("mlpoly_same_pool", "mlpoly_same_pool+residual"):
                ratio = np.log(a["winkler"] / block.loc[method].loc[label]["winkler"])
                print(f"[{variant}] set {label} interval vs {method:26s} {100 * (np.exp(ratio.mean()) - 1):+6.2f}%  "
                      + " ".join(f"h{h} {100 * (np.exp(ratio.xs(h, level='horizon').mean()) - 1):+.2f}"
                                 for h in sc.HORIZONS) + f"  coverage {a['coverage'].mean():.1f}", flush=True)
        report["final"][variant] = dict(core=core, extra_tools=tools)
        report["comparisons"][variant] = comparisons
    report["log"] = log
    (OUT / "round3_report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print("ROUND 3 FINISHED", flush=True)


if __name__ == "__main__":
    main()
