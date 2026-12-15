"""Reserve-cost measures of results/v8_posthoc/COST_RULE.md."""
import numpy as np
import pandas as pd

import screen_v5 as sc

RATIOS = (5, 10, 20)
MEASURES = ["reserve", "shortfall", *[f"cost_r{r}" for r in RATIOS]]


def one_case(case, point, upper):
    """Mean over series of each measure (% of the series' training median; physical MAE in data units)."""
    t = np.where(case["test"])[0]
    per_series = []
    for code in range(case["series"].max() + 1):
        r = t[case["series"][t] == code]
        y, f, u, scale = case["y"][r], point[r], upper[r], case["scale"][r]
        reserve = 100 * np.mean(np.maximum(u - f, 0))
        shortfall = 100 * np.mean(np.maximum(y - u, 0))
        row = dict(reserve=reserve, shortfall=shortfall, shortfall_hours=100 * np.mean(y > u),
                   mae_units=np.mean(np.abs(y - f) * scale))
        row.update({f"cost_r{k}": reserve + k * shortfall for k in RATIOS})
        per_series.append(row)
    return {k: float(np.mean([m[k] for m in per_series])) for k in per_series[0]}


def table(cases, methods, intervals):
    rows = []
    for name, outputs in methods.items():
        for (d, h, o, s), case in cases.items():
            upper = intervals(case, outputs[(d, h, o, s)])[1]
            rows.append(dict(method=name, dataset=d, horizon=h, origin=o or "later", seed=s,
                             **one_case(case, outputs[(d, h, o, s)], upper)))
    frame = pd.DataFrame(rows)
    return frame.groupby(["method", "dataset", "horizon", "origin"], sort=False).mean(numeric_only=True).drop(
        columns="seed")


def changes(blocks, reference="AgentLoad"):
    mine, rows = blocks.loc[reference], []
    for method in blocks.index.get_level_values("method").unique():
        if method == reference:
            continue
        for measure in MEASURES:
            ratio = np.log(mine[measure] / blocks.loc[method][measure])
            row = dict(against=method, measure=measure, overall=100 * (np.exp(ratio.mean()) - 1))
            row.update({f"h{h}": 100 * (np.exp(ratio.xs(h, level="horizon").mean()) - 1) for h in sc.HORIZONS})
            rows.append(row)
    return pd.DataFrame(rows)
