"""Post hoc: score every other forecaster saved in the final test as a stand-alone benchmark against AgentLoad.
Rules: results/v22_extra_benchmarks/RULE.md. No model is trained and AgentLoad is not changed.

    python experiments/extra_benchmarks_final.py
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse_confirm5 as ac  # noqa: E402
import confirmation_replay as cr  # noqa: E402
import metrics as mt  # noqa: E402
import screen_v5 as sc  # noqa: E402
from screen_v5_round2 import residual  # noqa: E402

ROOT = sc.ROOT
OUT = ROOT / "results" / "v22_extra_benchmarks"
SUM = ROOT / "results" / "v20_confirmation" / "point_summary"
NEURAL = ["ann", "cnn", "rnn", "lstm", "dlinear", "nbeats", "patchtst"]
NAIVE = ["nv_week", "nv_alt", "nv_mean4", "nv_med4", "nv_adj", "nv_holiday"]
ALL = [*NEURAL, "rule_agent", *NAIVE]
KEYS = ["timestamp", "target_timestamp", "series_id"]


def unadjusted_neural(manifest, cases):
    """Rebuild each neural forecast without the calibration constant from the saved raw prediction files."""
    out = {name: {} for name in NEURAL}
    periods = {p["name"]: p for p in manifest["periods"]}
    for (dataset, horizon, period, seed), case in cases.items():
        entry = periods[period]
        folder = ROOT / entry["records"] / f"{dataset}_{horizon:03d}_{seed}{entry['origin']}"
        raw = pd.concat([pd.read_csv(folder / "deep_baseline_calibration_predictions.csv", parse_dates=KEYS[:2]),
                         pd.read_csv(folder / "deep_baseline_predictions.csv", parse_dates=KEYS[:2])])
        raw = raw.drop_duplicates(KEYS, keep="last")
        raw["issue"] = raw["timestamp"].astype("datetime64[ns]").astype("int64") // 3_600_000_000_000
        raw["series"] = pd.factorize(raw["series_id"], sort=True)[0]
        raw = raw.set_index(["issue", "series"])
        index = pd.MultiIndex.from_arrays([case["issue"], case["series"]])
        found = raw.reindex(index)
        for name in NEURAL:
            values = found[f"pred_{name}"].to_numpy(float) / case["scale"]
            assert np.isfinite(values).all(), (dataset, horizon, period, seed, name)
            # check: the saved adjusted forecast is this one plus a single constant per series
            gap = case["X"][name] - values
            for s in np.unique(case["series"]):
                part = gap[case["series"] == s]
                assert np.ptp(part) < 1e-6, (dataset, horizon, period, seed, name, np.ptp(part))
            out[name][(dataset, horizon, period, seed)] = values
    return out


def unadjusted_naive(manifest, cases):
    """Rebuild the six naive references without the calibration constant, from the source load and the saved files."""
    tables = mt.raw_tables(manifest["files"])
    periods = {p["name"]: p for p in manifest["periods"]}
    out = {name: {} for name in NAIVE}
    for key, case in cases.items():
        dataset, horizon, period, seed = key
        values = {name: np.full(len(case["y"]), np.nan) for name in NAIVE}
        for code, series in enumerate(tables[dataset]):
            rows = np.flatnonzero(case["series"] == code)
            hourly = series.reindex(np.arange(series.index.min(), series.index.max() + 1))
            mean24 = hourly.rolling(24, min_periods=12).mean()
            target, issue = case["target"][rows], case["issue"][rows]
            weeks = np.vstack([hourly.reindex(target - 168 * k).to_numpy() for k in (1, 2, 3, 4)])
            back = 24 * int(np.ceil(horizon / 24)) if horizon < 168 else 336
            assert (target - back <= issue).all() and (target - 168 <= issue).all()
            change = mean24.reindex(issue).to_numpy() - mean24.reindex(issue - 168).to_numpy()
            made = dict(nv_week=weeks[0], nv_alt=hourly.reindex(target - back).to_numpy(),
                        nv_mean4=np.nanmean(weeks, axis=0), nv_med4=np.nanmedian(weeks, axis=0),
                        nv_adj=weeks[0] + np.nan_to_num(change))
            for name, v in made.items():
                values[name][rows] = np.where(np.isfinite(v), v, weeks[0]) / case["scale"][rows]
        entry = periods[period]
        extra = pd.read_csv(ROOT / entry["records"] / "extra" / f"{dataset}_{horizon:03d}{entry['origin']}.csv",
                            parse_dates=["timestamp"])
        extra = extra.drop_duplicates(["timestamp", "series_id"], keep="last")
        extra["issue"] = extra["timestamp"].astype("datetime64[ns]").astype("int64") // 3_600_000_000_000
        extra["series"] = pd.factorize(extra["series_id"], sort=True)[0]
        found = extra.set_index(["issue", "series"]).reindex(pd.MultiIndex.from_arrays([case["issue"], case["series"]]))
        values["nv_holiday"] = found["pred_nv_holiday"].to_numpy(float) / case["scale"]
        for name in NAIVE:
            assert np.isfinite(values[name]).all(), (key, name)
            gap = case["X"][name] - values[name]
            for code in np.unique(case["series"]):
                assert np.ptp(gap[case["series"] == code]) < 1e-6, (key, name, np.ptp(gap[case["series"] == code]))
            out[name][key] = values[name]
    return out


def saved_agentload(cases):
    frame = pd.read_csv(SUM / "prototype_forecasts.csv.gz")
    out = {}
    for key, group in frame.groupby(["dataset", "horizon", "period", "seed"]):
        case = cases[key]
        values = np.full(len(case["y"]), np.nan)
        position = pd.Series(np.arange(len(case["y"])), index=pd.MultiIndex.from_arrays([case["issue"], case["series"]]))
        at = position.loc[list(zip(group.issue_hour, group.series))].to_numpy()
        assert np.array_equal(np.sort(at), np.flatnonzero(case["test"]))
        assert np.max(np.abs(case["y"][at] - group.target_normalized.to_numpy())) < 1e-9
        values[at] = group.prediction_normalized.to_numpy()
        out[key] = values
    assert len(out) == len(cases)
    return out


def main():
    rule = hashlib.sha256((OUT / "RULE.md").read_bytes()).hexdigest()
    checked = cr.verify_frozen_sources()
    manifest = json.loads((ROOT / "results" / "v20_confirmation" / "manifest.json").read_text())
    cases = cr.load_cases(manifest)
    print(f"loaded {len(cases)} cases; frozen files verified: {checked}", flush=True)
    mine = saved_agentload(cases)
    mine_blocks = sc.blocks({k: sc.nmae(cases[k], mine[k]) for k in cases})
    published = pd.read_csv(SUM / "blocks.csv")
    published = published[published.against == "refit, raw"].set_index(["dataset", "horizon", "period"]).candidate_nmae
    difference = float(np.max(np.abs(mine_blocks.loc[published.index].to_numpy() - published.to_numpy())))
    assert difference < 1e-9, difference
    print(f"AgentLoad block errors equal the published ones (max difference {difference:.1e})", flush=True)

    raw = {**unadjusted_neural(manifest, cases), **unadjusted_naive(manifest, cases)}
    forms = {}
    for name in ALL:
        # the rule-based selector combines already adjusted forecasts, so it has a single form "as saved"
        base = {"as saved" if name == "rule_agent" else "adjusted": {k: c["X"][name] for k, c in cases.items()}}
        if name in raw:
            base["unadjusted"] = raw[name]
        for label, values in base.items():
            forms[(name, label)] = values
            forms[(name, label + " + correction")] = {k: residual(cases[k], values[k]) for k in cases}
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
                row = dict(forecaster=name, form=form, horizon=horizon, source=source,
                           change_pct=float(100 * np.expm1(np.log(subset).mean())),
                           nmae=float((other if source == "all" else other[other.index.get_level_values("dataset") == source])
                                      .xs(horizon, level="horizon").mean()))
                if source == "all":
                    row.update(sig_better=ac.counts(at)[0], sig_worse=ac.counts(at)[1])
                rows.append(row)
        for key, value in ratio.items():
            blocks.append(dict(forecaster=name, form=form, dataset=key[0], horizon=key[1], period=key[2], ratio=float(value)))
        print(f"{name:11s} {form:24s} " + "  ".join(
            f"h{r['horizon']}: {r['change_pct']:+.2f}%" for r in rows[-12:] if r["source"] == "all"), flush=True)
    table, blocks = pd.DataFrame(rows), pd.DataFrame(blocks)
    table.to_csv(OUT / "comparisons.csv", index=False)
    blocks.to_csv(OUT / "blocks.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "dm.csv", index=False)

    pooled = table[table.source == "all"]
    strongest = pooled.loc[pooled.groupby(["forecaster", "horizon"], sort=False).change_pct.idxmax()]
    strongest.to_csv(OUT / "strongest_form.csv", index=False)

    # other point measures against each forecaster's strongest form
    methods = {"AgentLoad": mine}
    for _, row in strongest.iterrows():
        methods[f"{row.forecaster}|{row.form}"] = forms[(row.forecaster, row.form)]
    measured = mt.table(cases, methods, manifest["files"])
    _, changes = mt.summarise(measured, "AgentLoad", tuple(mt.POINT))
    changes.to_csv(OUT / "metric_changes.csv", index=False)
    use = []
    for _, row in strongest.iterrows():
        c = changes[changes.against == f"{row.forecaster}|{row.form}"]
        use += [dict(forecaster=row.forecaster, form=row.form, horizon=row.horizon, metric=m,
                     change_pct=float(c[c.metric == m][f"h{row.horizon}"].iloc[0])) for m in mt.POINT]
    use = pd.DataFrame(use)
    use.to_csv(OUT / "metric_changes_strongest.csv", index=False)

    assert cr.verify_frozen_sources() == checked
    summary = dict(
        post_hoc=True, rule_sha256=rule, forecasters=len(ALL), forms=len(forms),
        aggregate_comparisons=len(pooled), aggregate_wins=int((pooled.change_pct < 0).sum()),
        source_comparisons=int((table.source != "all").sum()),
        source_wins=int(((table.source != "all") & (table.change_pct < 0)).sum()),
        block_comparisons=len(blocks), block_losses=int((blocks.ratio >= 1).sum()),
        dm_cells=len(tests), dm_significant_better=int(sum(c["p_holm"] < .05 and c["delta"] < 0 for c in tests)),
        dm_significant_worse=int(sum(c["p_holm"] < .05 and c["delta"] > 0 for c in tests)),
        point_measure_comparisons=len(use), point_measure_wins=int((use.change_pct < 0).sum()),
        closest={str(h): strongest[strongest.horizon == h].sort_values("change_pct", ascending=False)
                 .iloc[0][["forecaster", "form", "change_pct"]].to_dict() for h in sc.HORIZONS})
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float), flush=True)


if __name__ == "__main__":
    main()
