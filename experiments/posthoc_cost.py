"""Practical value on the final test (post-hoc), following results/v8_posthoc/COST_RULE.md."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentload_compact as six  # noqa: E402
import agentload_v4 as v4  # noqa: E402
import comparators  # noqa: E402
import cost_measures as cm  # noqa: E402
import screen_v5 as sc  # noqa: E402
from analyse_confirm import SEEDS  # noqa: E402
from confirm4_setup import CONFIRM4, FILES4  # noqa: E402


def main():
    out = sc.ROOT / "results" / "v8_posthoc" / "cost"
    out.mkdir(parents=True, exist_ok=True)
    cases = v4.load(CONFIRM4, FILES4, CONFIRM4 / "chronos", CONFIRM4 / "extra", seeds=SEEDS)
    methods = {"AgentLoad": six.forecast(cases)[1], **comparators.build(cases, list(six.CORE["pool"]))}
    blocks = cm.table(cases, methods, v4.intervals)
    change = cm.changes(blocks)
    levels = blocks.groupby(level=["method", "horizon"], sort=False).mean()
    units = blocks.groupby(level=["method", "dataset", "horizon"], sort=False)["mae_units"].mean()
    blocks.to_csv(out / "blocks.csv")
    change.to_csv(out / "changes.csv", index=False)
    levels.to_csv(out / "levels.csv")
    units.to_csv(out / "mae_units.csv")
    print("% change in each measure, AgentLoad against each method (negative = AgentLoad better)")
    print(change.round(2).to_string(index=False))
    print("\nmean levels (% of series median; shortfall_hours in %)")
    print(levels[["reserve", "shortfall", "shortfall_hours", "cost_r5", "cost_r10", "cost_r20"]].round(3).to_string())
    wins = change.assign(**{h: change[h] < 0 for h in ("overall", "h1", "h24", "h168")})
    print("\nnumber of the 14 methods AgentLoad beats")
    print(wins.groupby("measure", sort=False)[["overall", "h1", "h24", "h168"]].sum().to_string())
    mean_units = units.unstack("method")
    best_other = mean_units.drop(columns="AgentLoad").min(axis=1)
    print("\nmean absolute error per series, physical units: AgentLoad, best of the 14, difference")
    print(pd.DataFrame(dict(AgentLoad=mean_units["AgentLoad"], best_other=best_other,
                            reduction=best_other - mean_units["AgentLoad"],
                            ML_Poly=mean_units["ML-Poly"], static=mean_units["Static ensemble"])).round(2).to_string())
    print("COST FINISHED")


if __name__ == "__main__":
    main()
