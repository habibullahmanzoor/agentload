"""Kalman benchmarks and the scoring of all new benchmarks (rules: results/v23_new_benchmarks/RULE.md).
AgentLoad's saved forecasts are used unchanged. No setting is chosen from test outcomes.

    python new_benchmarks_score.py                 everything that has its forecasts
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentload_compact as six  # noqa: E402
import analyse_confirm5 as ac  # noqa: E402
import confirmation_replay as cr  # noqa: E402
import extra_benchmarks_final as extra  # noqa: E402
import metrics as mt  # noqa: E402
import screen_v5 as sc  # noqa: E402
from screen_v5_round2 import residual  # noqa: E402

ROOT = sc.ROOT
OUT = ROOT / "results" / "v23_new_benchmarks"
QS = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
KEYS = ["timestamp", "series_id"]


# ------------------------------------------------------------------ Kalman filters (delayed feedback)
@njit(cache=True)
def kalman(x, y, issue, target, release, state, n_states, start, q):
    n, p = x.shape
    theta = np.zeros((n_states, p))
    cov = np.zeros((n_states, p, p))
    for s in range(n_states):
        theta[s] = start
        for j in range(p):
            cov[s, j, j] = 1.0
    out = np.zeros(n)
    pointer = 0
    for i in range(n):  # rows are in issue order
        while pointer < n and target[release[pointer]] <= issue[i]:
            r = release[pointer]
            s = state[r]
            P = cov[s].copy()
            for j in range(p):
                P[j, j] += q
            v = x[r].copy()
            Pv = P @ v
            gain = Pv / (v @ Pv + 1.0)
            theta[s] = theta[s] + gain * (y[r] - v @ theta[s])
            cov[s] = P - np.outer(gain, Pv)
            pointer += 1
        out[i] = x[i] @ theta[state[i]]
    return out


def kalman_forecasts(cases, lags, design):
    """design 'regression' (LightGBM and two lags) or 'combination' (six forecasts); q chosen on calibration rows."""
    runs, errors = {}, {}
    for key, case in cases.items():
        assert np.all(np.diff(case["issue"]) >= 0)
        if design == "regression":
            # latest available same hour: nv_alt, except at 168 h where nv_alt is two weeks back and nv_week is known
            latest = lags["nv_alt"][key] if case["horizon"] < 168 else lags["nv_week"][key]
            x = np.column_stack([np.ones(len(case["y"])), case["X"]["lgbm"], latest, lags["nv_week"][key]])
            start = np.array([0.0, 1.0, 0.0, 0.0])
        else:
            x = np.column_stack([np.ones(len(case["y"]))] + [case["X"][n] for n in six.POOL])
            start = np.array([0.0] + [1.0 / len(six.POOL)] * len(six.POOL))
        state = (case["series"] * 24 + case["context"]["hour"]).astype(np.int64)
        release = case["release"]
        assert np.all(np.diff(case["target"][release]) >= 0)
        for q in QS:
            p = kalman(x, case["y"], case["issue"], case["target"], release, state, int(state.max()) + 1, start, q)
            runs[(key, q)] = p
            calib = ~case["test"]
            errors.setdefault((key[0], key[1], key[2], q), []).append(float(np.mean(np.abs(case["y"][calib] - p[calib]))))
    chosen = {}
    for dataset, horizon, period in sorted({k[:3] for k in errors}):
        chosen[(dataset, horizon, period)] = min(QS, key=lambda q: np.mean(errors[(dataset, horizon, period, q)]))
    return {k: runs[(k, chosen[k[:3]])] for k in cases}, chosen


# ------------------------------------------------------------------ saved forecasts of the other benchmarks
def hours(series):
    return series.astype("datetime64[ns]").astype("int64") // 3_600_000_000_000


def to_case(case, table, column):
    """Put a (series_id, timestamp) table onto the rows of a case, in series-scale units."""
    t = table.copy()
    t["issue"] = hours(t["timestamp"])
    t["series"] = pd.factorize(t["series_id"], sort=True)[0]
    found = t.set_index(["issue", "series"])[column].reindex(pd.MultiIndex.from_arrays([case["issue"], case["series"]]))
    values = found.to_numpy(float) / case["scale"]
    assert np.isfinite(values).all()
    return values


def constant_for(case, run, table, column):
    """Per-series median calibration error, as the loader does for AgentLoad's own inputs, in series-scale units."""
    cal = pd.read_csv(run / "calibration_records.csv", usecols=["timestamp", "series_id", "target"],
                      parse_dates=["timestamp"])
    merged = cal.merge(table[[*KEYS, column]], on=KEYS, how="left", validate="one_to_one")
    assert merged[column].notna().all()
    bias = (merged["target"] - merged[column]).groupby(merged["series_id"]).median()
    codes = {i: s for i, s in enumerate(sorted(cal["series_id"].unique()))}
    return np.array([bias.loc[codes[int(c)]] for c in case["series"]]) / case["scale"]


def run_folder(manifest, key):
    dataset, horizon, period, seed = key
    entry = {p["name"]: p for p in manifest["periods"]}[period]
    return ROOT / entry["records"] / f"{dataset}_{horizon:03d}_{seed}{entry['origin']}"


def foundation(manifest, cases, name):
    out, cache = {"unadjusted": {}, "adjusted": {}}, {}
    for key, case in cases.items():
        dataset, horizon, period, _ = key
        path = OUT / "forecasts" / f"{name}_{period}_{dataset}.csv"
        if (path, horizon) not in cache:
            table = pd.read_csv(path, parse_dates=["timestamp"])
            raw = to_case(case, table, f"q50_{horizon}")
            cache[(path, horizon)] = (table, raw)
        table, raw = cache[(path, horizon)]
        raw = to_case(case, table, f"q50_{horizon}")
        out["unadjusted"][key] = raw
        out["adjusted"][key] = raw + constant_for(case, run_folder(manifest, key), table, f"q50_{horizon}")
    return out


def trees(manifest, cases, library):
    out = {(s, f): {} for s in ("once", "monthly") for f in ("unadjusted", "adjusted")}
    for key, case in cases.items():
        dataset, horizon, period, _ = key
        table = pd.read_csv(OUT / "trees" / f"{library}_{period}_{dataset}_{horizon:03d}.csv",
                            parse_dates=["timestamp"])
        once = table[table.schedule == "once"]
        monthly = pd.concat([once[once.part == "calib"], table[table.schedule == "monthly"]])
        constant = constant_for(case, run_folder(manifest, key), once, "prediction")
        for schedule, frame in (("once", once), ("monthly", monthly)):
            raw = to_case(case, frame, "prediction")
            out[(schedule, "unadjusted")][key] = raw
            out[(schedule, "adjusted")][key] = raw + constant
    return out


# ------------------------------------------------------------------ scoring
def main():
    rule = hashlib.sha256((OUT / "RULE.md").read_bytes()).hexdigest()
    checked = cr.verify_frozen_sources()
    manifest = json.loads((ROOT / "results" / "v20_confirmation" / "manifest.json").read_text())
    cases = cr.load_cases(manifest)
    mine = extra.saved_agentload(cases)
    mine_blocks = sc.blocks({k: sc.nmae(cases[k], mine[k]) for k in cases})
    published = pd.read_csv(ROOT / "results" / "v20_confirmation" / "point_summary" / "blocks.csv")
    published = published[published.against == "refit, raw"].set_index(["dataset", "horizon", "period"]).candidate_nmae
    assert float(np.max(np.abs(mine_blocks.loc[published.index].to_numpy() - published.to_numpy()))) < 1e-9
    print("AgentLoad block errors equal the published ones", flush=True)

    forms, missing = {}, []

    def add(name, form, values):
        forms[(name, form)] = values
        forms[(name, form + " + correction")] = {k: residual(cases[k], values[k]) for k in cases}

    for name in ("chronos2", "timesfm"):
        try:
            made = foundation(manifest, cases, name)
        except FileNotFoundError as error:
            missing.append((name, str(error)))
            continue
        for form, values in made.items():
            add(name, form, values)
        print(f"{name} loaded", flush=True)
    for library in ("xgboost", "catboost"):
        try:
            made = trees(manifest, cases, library)
        except FileNotFoundError as error:
            missing.append((library, str(error)))
            continue
        for (schedule, form), values in made.items():
            add(f"{library}_{schedule}", form, values)
        print(f"{library} loaded", flush=True)
    lags = extra.unadjusted_naive(manifest, cases)
    chosen_all = {}
    for design, name in (("regression", "kalman_regression"), ("combination", "kalman_combination")):
        values, chosen = kalman_forecasts(cases, lags, design)
        add(name, "plain", values)
        chosen_all[name] = {"|".join(map(str, k)): v for k, v in chosen.items()}
        print(f"{name} done", flush=True)

    periods = [p["name"] for p in manifest["periods"]]
    rows, blocks, tests = [], [], []
    for (name, form), values in forms.items():
        other = sc.blocks({k: sc.nmae(cases[k], values[k]) for k in cases})
        ratio = mine_blocks / other
        assert np.isfinite(ratio).all() and (ratio > 0).all()
        cells = ac.dm_cells(cases, mine, values, periods, manifest["files"])
        tests += [dict(forecaster=name, form=form, **c) for c in cells]
        for horizon in sc.HORIZONS:
            part = ratio.xs(horizon, level="horizon")
            at = [c for c in cells if c["horizon"] == horizon]
            for source in ("all", "AUS", "UCI", "EUR"):
                subset = part if source == "all" else part.xs(source, level="dataset")
                level = other if source == "all" else other[other.index.get_level_values("dataset") == source]
                row = dict(forecaster=name, form=form, horizon=horizon, source=source,
                           change_pct=float(100 * np.expm1(np.log(subset).mean())),
                           nmae=float(level.xs(horizon, level="horizon").mean()))
                if source == "all":
                    row.update(sig_better=ac.counts(at)[0], sig_worse=ac.counts(at)[1])
                rows.append(row)
        for key, value in ratio.items():
            blocks.append(dict(forecaster=name, form=form, dataset=key[0], horizon=key[1], period=key[2], ratio=float(value)))
    table, blocks = pd.DataFrame(rows), pd.DataFrame(blocks)
    table.to_csv(OUT / "comparisons.csv", index=False)
    blocks.to_csv(OUT / "blocks.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "dm.csv", index=False)

    pooled = table[table.source == "all"]
    strongest = pooled.loc[pooled.groupby(["forecaster", "horizon"], sort=False).change_pct.idxmax()]
    strongest.to_csv(OUT / "strongest_form.csv", index=False)
    methods = {"AgentLoad": mine}
    for _, row in strongest.iterrows():
        methods[f"{row.forecaster}|{row.form}"] = forms[(row.forecaster, row.form)]
    measured = mt.table(cases, methods, manifest["files"])
    _, changes = mt.summarise(measured, "AgentLoad", tuple(mt.POINT))
    use = []
    for _, row in strongest.iterrows():
        c = changes[changes.against == f"{row.forecaster}|{row.form}"]
        use += [dict(forecaster=row.forecaster, form=row.form, horizon=row.horizon, metric=m,
                     change_pct=float(c[c.metric == m][f"h{row.horizon}"].iloc[0])) for m in mt.POINT]
    use = pd.DataFrame(use)
    use.to_csv(OUT / "metric_changes_strongest.csv", index=False)
    assert cr.verify_frozen_sources() == checked
    summary = dict(
        post_hoc=True, rule_sha256=rule, benchmarks=sorted({n for n, _ in forms}), missing=missing, forms=len(forms),
        aggregate_comparisons=len(pooled), aggregate_wins=int((pooled.change_pct < 0).sum()),
        source_comparisons=int((table.source != "all").sum()),
        source_wins=int(((table.source != "all") & (table.change_pct < 0)).sum()),
        block_comparisons=len(blocks), block_losses=int((blocks.ratio >= 1).sum()),
        dm_cells=len(tests), dm_significant_better=int(sum(c["p_holm"] < .05 and c["delta"] < 0 for c in tests)),
        dm_significant_worse=int(sum(c["p_holm"] < .05 and c["delta"] > 0 for c in tests)),
        point_measure_comparisons=len(use), point_measure_wins=int((use.change_pct < 0).sum()),
        kalman_q=chosen_all)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k != "kalman_q"}, indent=2, default=float), flush=True)
    print(strongest[["forecaster", "form", "horizon", "change_pct", "nmae", "sig_better", "sig_worse"]]
          .round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
