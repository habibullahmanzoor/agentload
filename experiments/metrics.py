"""Point and interval metrics in addition to nMAE.

Per case: each metric is computed per series in that series' own units, then averaged over series.
  nMAE, nRMSE  error / series training median, %
  MAPE         mean |e| / |actual|, %   (observations with |actual| <= 1e-9 are excluded and counted; negative loads are kept)
  sMAPE        mean 2|e| / (|actual| + |forecast|), %
  WAPE         sum |e| / sum |actual|, %
  MASE         MAE / in-sample weekly-naive MAE over the 2 years before the first forecast issue
  Bias         mean (forecast - actual) / mean actual, %
  R2           coefficient of determination
  P95          95th percentile of |e| / training median, %
  PeakAPE      error of the forecast daily peak against the actual daily peak, %
Intervals: coverage %, width, Winkler and pinball (5% and 95%), all / training median, x100.
"""
import numpy as np
import pandas as pd

import screen_v5 as sc

POINT = ["nMAE", "nRMSE", "MAPE", "sMAPE", "WAPE", "MASE", "PeakAPE", "P95"]
HOUR_NS = 3_600_000_000_000


def raw_tables(data_files):
    """{dataset: [ (hours, load) per series code ]} from the untouched source files."""
    tables = {}
    for dataset, (filename, n_series) in data_files.items():
        frame = sc.sim.load_real_electricity_dataset(sc.sim.SimulationConfig(
            dataset="real", data_path=str(sc.ROOT / "data" / filename), n_series=n_series, window_end="2100-01-01"))
        tables[dataset] = []
        for _, g in frame.sort_values(["series_id", "timestamp"]).groupby("series_id", sort=True):
            hours = g["timestamp"].astype("datetime64[ns]").astype("int64").to_numpy() // HOUR_NS
            tables[dataset].append(pd.Series(g["load"].to_numpy(float), index=hours))
    return tables


def mase_scales(case, table):
    first = int(case["issue"].min())
    out = []
    for series in table:
        history = series[(series.index <= first) & (series.index > first - 24 * 730)]
        lagged = series.reindex(history.index - 168).to_numpy()
        out.append(float(np.nanmean(np.abs(history.to_numpy() - lagged))))
    return np.array(out)


def check_alignment(case, table):
    """The evaluation targets must equal the raw source values at the target hour."""
    test = np.where(case["test"])[0]
    for code, series in enumerate(table):
        rows = test[case["series"][test] == code]
        raw = series.reindex(case["target"][rows]).to_numpy()
        np.testing.assert_allclose(case["y"][rows] * case["scale"][rows], raw, rtol=1e-6, atol=1e-6)


def point_metrics(case, p, mase_scale):
    rows_test = np.where(case["test"])[0]
    per_series, excluded = [], 0
    for code in range(case["series"].max() + 1):
        r = rows_test[case["series"][rows_test] == code]
        scale = case["scale"][r]
        y, f = case["y"][r] * scale, p[r] * scale
        e = f - y
        z, ze = case["y"][r], p[r] - case["y"][r]
        keep = np.abs(y) > 1e-9
        excluded += int((~keep).sum())
        days = pd.DataFrame(dict(day=case["target"][r] // 24, y=y, f=f)).groupby("day").agg(
            y=("y", "max"), f=("f", "max"), n=("y", "size"))
        days = days[days["n"] == 24]
        per_series.append(dict(
            nMAE=100 * np.mean(np.abs(ze)), nRMSE=100 * np.sqrt(np.mean(ze ** 2)),
            MAPE=100 * np.mean(np.abs(e[keep] / y[keep])),
            sMAPE=200 * np.mean(np.abs(e[keep]) / (np.abs(y[keep]) + np.abs(f[keep]))),
            WAPE=100 * np.abs(e).sum() / np.abs(y).sum(), MASE=np.mean(np.abs(e)) / mase_scale[code],
            PeakAPE=100 * np.mean(np.abs(days["f"] - days["y"]) / np.abs(days["y"])),
            P95=100 * np.quantile(np.abs(ze), 0.95),
            Bias=100 * e.mean() / np.abs(y).mean(), R2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)))
    out = {k: float(np.mean([m[k] for m in per_series])) for k in per_series[0]}
    out["mape_excluded_rows"] = excluded
    return out


def interval_metrics(case, lower, upper):
    t = case["test"]
    y, lo, hi = case["y"][t], lower[t], upper[t]
    pinball = lambda q, f: np.mean(np.maximum(q * (y - f), (q - 1) * (y - f)))
    winkler = (hi - lo) + 20 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return dict(coverage=100 * float(np.mean((lo <= y) & (y <= hi))), width=100 * float(np.mean(hi - lo)),
                winkler=100 * float(winkler.mean()), pinball=100 * float(0.5 * (pinball(0.05, lo) + pinball(0.95, hi))))


def table(cases, methods, data_files, intervals=None):
    """Long table of block-level metrics (averaged over seeds). methods: {name: {key: forecast}}."""
    tables = raw_tables(data_files)
    for key, case in cases.items():
        check_alignment(case, tables[key[0]])
    scales = {key: mase_scales(case, tables[key[0]]) for key, case in cases.items()}
    rows = []
    for name, outputs in methods.items():
        for (d, h, o, s), case in cases.items():
            row = dict(method=name, dataset=d, horizon=h, origin=o or "later", seed=s,
                       **point_metrics(case, outputs[(d, h, o, s)], scales[(d, h, o, s)]))
            if intervals is not None:
                lo, hi = intervals(case, outputs[(d, h, o, s)])
                row.update(interval_metrics(case, lo, hi))
            rows.append(row)
    frame = pd.DataFrame(rows)
    return frame.groupby(["method", "dataset", "horizon", "origin"], sort=False).mean(numeric_only=True).drop(
        columns="seed")


def summarise(blocks, reference, columns=tuple(POINT)):
    """Mean level per method and lead, and geometric-mean % change of `reference` against each method."""
    levels = blocks.groupby(level=["method", "horizon"], sort=False).mean()
    changes = []
    mine = blocks.loc[reference]
    for method in blocks.index.get_level_values("method").unique():
        if method == reference:
            continue
        for metric in columns:
            ratio = np.log(mine[metric] / blocks.loc[method][metric])
            row = dict(reference=reference, against=method, metric=metric,
                       overall=100 * (np.exp(ratio.mean()) - 1))
            row.update({f"h{h}": 100 * (np.exp(ratio.xs(h, level="horizon").mean()) - 1) for h in sc.HORIZONS})
            changes.append(row)
    return levels, pd.DataFrame(changes)
