"""Round 4: the LAST change round, on USED data only (sets A, B, C are all spent).

Candidates were fixed before this script ran, in this order:
  S1 remove the five naive-variant experts (the holiday expert stays)
  S2 remove the anchor guard
  S3 give the supervisor two ML-Poly 'fallback' tools (whole-day and per-hour)
Rule (decided on sets B and C, which were run exactly like a new test): keep a step only if the pooled
B+C error falls by at least 0.1% and no lead of B or of C gets worse by more than 0.5%. Set A is reported.
"""
from pathlib import Path
import json
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentload_v3 as al  # noqa: E402
import screen_v5 as sc  # noqa: E402
from analyse_confirm import SEEDS  # noqa: E402
from confirm2_setup import CONFIRM2, FILES2  # noqa: E402
from screen_v5_round3 import Runner, load_set  # noqa: E402

OUT = sc.ROOT / "results" / "v7_round4"
SETS = ("A", "B", "C")


def load_all():
    cases = {**load_set("A"), **load_set("B")}
    third = al.load(CONFIRM2, FILES2, CONFIRM2 / "chronos", CONFIRM2 / "extra", seeds=SEEDS)
    cases.update({(f"C_{d}", h, o, s): c for (d, h, o, s), c in third.items()})
    return cases


def subset(scores, labels):
    return {k: v for k, v in scores.items() if k[0].split("_")[0] in labels}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = load_all()
    print(f"loaded {len(cases)} used cases", flush=True)
    runner = Runner(cases)
    log, final = [], {}
    for variant in ("clean", "chronos"):
        core, tools = dict(al.CORE[variant]), []
        current = runner.run(core, tools)[0]
        steps = [
            ("S1 remove naive variants", lambda c, t: (dict(c, pool=[n for n in c["pool"] if n not in sc.NAIVE]), t)),
            ("S2 remove guard", lambda c, t: (dict(c, guard=False), t)),
            ("S3 ML-Poly fallback tools", lambda c, t: (c, [*t, "mlpoly_same", "mlpoly_hour"])),
        ]
        adopted = []
        for name, change in steps:
            new_core, new_tools = change(core, tools)
            if new_core == core and new_tools == tools:
                print(f"[{variant}] {name}: already so", flush=True)
                continue
            scores = runner.run(new_core, new_tools)[0]
            pooled = sc.change(subset(scores, ("B", "C")), subset(current, ("B", "C")))[0]
            row = dict(variant=variant, step=name, pooled_BC=pooled)
            for label in SETS:
                _, per, _, _ = sc.change(subset(scores, (label,)), subset(current, (label,)))
                row.update({f"{label}_h{h}": per[h] for h in sc.HORIZONS})
            keep = pooled <= -0.1 and max(row[f"{s}_h{h}"] for s in ("B", "C") for h in sc.HORIZONS) <= 0.5
            row["kept"] = keep
            log.append(row)
            text = "  ".join(f"{s}: " + "/".join(f"{row[f'{s}_h{h}']:+.2f}" for h in sc.HORIZONS) for s in SETS)
            print(f"[{variant}] {name:28s} B+C {pooled:+.2f}%  {text}  {'KEEP' if keep else 'reject'}", flush=True)
            if keep:
                core, tools, current = new_core, new_tools, scores
                adopted.append(name)
        final[variant] = dict(core=core, extra_tools=tools, adopted=adopted)
        # Where the final design stands against baselines on exactly the same experts.
        pool = core["pool"]
        from screen_v5_round2 import residual
        same = {k: runner.aggregate(k, pool, ["global"]) for k in cases}
        refs = {
            "mlpoly": same, "mlpoly+residual": {k: residual(cases[k], same[k]) for k in cases},
            "mlpoly_hour": {k: runner.aggregate(k, pool, ["hour"]) for k in cases},
            "static": {k: c["X"]["ensemble"] for k, c in cases.items()},
            "lgbm": {k: c["X"]["lgbm"] for k, c in cases.items()},
        }
        for ref, outputs in refs.items():
            ref_scores = {k: sc.nmae(cases[k], p) for k, p in outputs.items()} if hasattr(outputs, "items") else None
            for label in SETS:
                _, per, wins, losses = sc.change(subset(current, (label,)), subset(ref_scores, (label,)))
                print(f"[{variant}] set {label} final vs {ref:16s} " +
                      "/".join(f"{per[h]:+.2f}" for h in sc.HORIZONS) + f"  W/L {wins}/{losses}", flush=True)
    pd.DataFrame(log).to_csv(OUT / "round4_steps.csv", index=False)
    (OUT / "round4_report.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print("ROUND 4 FINISHED", flush=True)


if __name__ == "__main__":
    main()
