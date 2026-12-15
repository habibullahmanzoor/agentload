"""AgentLoad against the 30-day refitted LightGBM (tests 4 and 5). Rule: results/v10_refit_lgbm/REFIT_RULE.md."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentload_compact as six  # noqa: E402
import agentload_v4 as v4  # noqa: E402
import analyse_confirm5 as ac  # noqa: E402
import cost_measures as cm  # noqa: E402
import metrics as mt  # noqa: E402
import screen_v5 as sc  # noqa: E402
from analyse_confirm3 import compare, line  # noqa: E402
from confirm4_setup import CONFIRM4  # noqa: E402

OUT = sc.ROOT / "results" / "v10_refit_lgbm"
NAME, RAW = "LightGBM refit", "LightGBM refit, no correction"
HOUR = 3_600_000_000_000


def source(test, period):
    """(folder with the original extra forecasts, folder name of the refits, origin tag)."""
    if test == "test4":
        return CONFIRM4, "test4", {"p1": "_earlier", "p2": ""}[period]
    for block, names in ac.BLOCKS.items():
        for origin, p in names.items():
            if p == period:
                return ac.CONFIRM5 / block, f"test5_{block}", origin
    raise KeyError(period)


def lookup(path, case, original):
    frame = pd.read_csv(path, parse_dates=["timestamp"])
    if original:
        frame = frame[frame["part"] == "test"]
    hours = frame["timestamp"].astype("datetime64[ns]").astype("int64") // HOUR
    values = pd.Series(frame["pred_lgbm"].to_numpy(), index=pd.MultiIndex.from_arrays([hours, frame["series_id"]]))
    t = case["test"]
    found = values.reindex(pd.MultiIndex.from_arrays([case["issue"][t], case["series"][t]])).to_numpy()
    assert np.isfinite(found).all(), f"missing rows in {path}"
    return found / case["scale"][t]


def refitted(test, cases):
    """{version: forecasts}. NAME adds the original comparator's per-series constants; RAW does not."""
    out = {NAME: {}, RAW: {}}
    for key, case in cases.items():
        d, h, period, _ = key
        folder, name, origin = source(test, period)
        stem = f"{d}_{h:03d}{origin}.csv"
        t = case["test"]
        offset = case["X"]["lgbm"][t] - lookup(folder / "extra" / stem, case, original=True)
        for s in np.unique(case["series"][t]):  # the loader's correction is one constant per series
            assert np.ptp(offset[case["series"][t] == s]) < 1e-9, f"row mapping wrong {key}"
        raw = lookup(OUT / name / stem, case, original=False)
        for version, values in ((NAME, raw + offset), (RAW, raw)):
            p = case["X"]["lgbm"].copy()  # calibration rows stay original
            p[t] = values
            out[version][key] = p
    return out


def run(test):
    cases = ac.load_blocks() if test == "test5" else ac.load_dryrun()
    files = ac.FILES5 if test == "test5" else ac.FILES4
    periods = sorted({k[2] for k in cases})
    out = OUT / f"report_{test}"
    out.mkdir(exist_ok=True)
    agent = six.forecast(cases)[1]
    methods = {"AgentLoad": agent, "LightGBM": {k: c["X"]["lgbm"] for k, c in cases.items()},
               **refitted(test, cases)}
    nmae = {n: {k: sc.nmae(cases[k], p[k]) for k in cases} for n, p in methods.items()}
    pd.DataFrame({n: sc.blocks(v) for n, v in nmae.items()}).to_csv(out / "blocks.csv")
    if test == "test5":
        stored = pd.read_csv(ac.CONFIRM5 / "summary" / "blocks.csv", index_col=[0, 1, 2])
        for n in ("AgentLoad", "LightGBM"):
            assert np.max(np.abs(sc.blocks(nmae[n]).reindex(stored.index) - stored[n])) < 1e-9, n
        print("AgentLoad and original LightGBM match the stored test-5 results")

    print("=====", test, "nMAE change, % (negative = first is lower)")
    print(line("AgentLoad vs original", compare(nmae["AgentLoad"], nmae["LightGBM"])))
    for version in (NAME, RAW):
        print(line(f"AgentLoad vs {version}", compare(nmae["AgentLoad"], nmae[version])))
        print(line(f"{version} vs original", compare(nmae[version], nmae["LightGBM"])))
    for other, tag in (("LightGBM", "original"), (NAME, "refit"), (RAW, "refit_raw")):
        cells = ac.dm_cells(cases, agent, methods[other], periods, files)
        better, worse = ac.counts(cells)
        pd.DataFrame(cells).to_csv(out / f"dm_vs_{tag}.csv", index=False)
        print(f"DM against {other}: AgentLoad better {better}/9, worse {worse}/9")
        if other != "LightGBM":
            for c in cells:
                print(f"   {c['dataset']} {c['horizon']:>3}h  delta {c['delta']:+.4f}  p_holm {c['p_holm']:.3f}")

    blocks = mt.table(cases, methods, files, intervals=v4.intervals)
    levels, changes = mt.summarise(blocks, "AgentLoad", (*mt.POINT, "winkler", "pinball"))
    levels.to_csv(out / "metric_levels.csv")
    changes.to_csv(out / "metric_changes.csv", index=False)
    print("levels")
    print(levels[["nMAE", "MAPE", "nRMSE", "coverage", "width", "winkler"]].round(3).to_string())
    print("% change of AgentLoad by measure (negative = AgentLoad better)")
    print(changes[changes.against.isin([NAME, RAW])].drop(columns="reference").round(2).to_string(index=False))

    cost = cm.table(cases, methods, v4.intervals)
    cost_change = cm.changes(cost)
    cost_change.to_csv(out / "cost_changes.csv", index=False)
    print("reserve cost, % change (negative = AgentLoad better)")
    print(cost_change[cost_change.against.isin([NAME, RAW])].round(2).to_string(index=False))

    rows = []
    for version in (NAME, RAW):
        for column, values in ((2, periods), (0, list(files))):
            for value in values:
                cut = lambda s: {k: v for k, v in s.items() if k[column] == value}
                rows.append(dict(against=version, subset=value,
                                 **compare(cut(nmae["AgentLoad"]), cut(nmae[version]))))
    subsets = pd.DataFrame(rows)
    subsets.to_csv(out / "subsets.csv", index=False)
    print("AgentLoad vs refit by period and data source")
    print(subsets.round(2).to_string(index=False))

    table = pd.DataFrame({n: sc.blocks(v) for n, v in nmae.items()}).groupby(level=[0, 1]).mean()
    print("mean nMAE by data source and lead")
    print(table.round(3).to_string())
    if test == "test5":
        heat = pd.read_csv(sc.ROOT / "99_OLD_PAPERS" / "paper_final" / "figures_test5" / "heatmap_values.csv",
                           header=[0, 1], index_col=0)
        columns = [(d, int(h)) for d, h in heat.columns]
        mine = table.reindex(pd.MultiIndex.from_tuples(columns))
        assert np.max(np.abs(mine["LightGBM"].to_numpy() - heat.loc["lgbm"].to_numpy())) < 1e-9
        for version, tag in ((NAME, "refit"), (RAW, "refit_raw")):
            more = heat.copy()
            more.loc[f"lgbm_{tag}"] = mine[version].to_numpy()
            gap = 100 * (more / more.min() - 1)
            summary = pd.DataFrame(dict(mean_gap=gap.mean(axis=1), worst_gap=gap.max(axis=1),
                                        best_in=(gap < 1e-9).sum(axis=1))).sort_values("mean_gap")
            summary.to_csv(out / f"gap_table_{tag}.csv")
            print("nine-case gap table, 21 methods, with", version)
            print(summary.head(6).round(2).to_string())


if __name__ == "__main__":
    for name in sys.argv[1:] or ["test4", "test5"]:
        run(name)
