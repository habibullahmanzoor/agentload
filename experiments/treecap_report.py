"""AgentLoad against LightGBM with a 10,000-tree limit. Rule: results/v11_treecap/TREECAP_RULE.md."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentload_compact as six  # noqa: E402
import analyse_confirm5 as ac  # noqa: E402
import screen_v5 as sc  # noqa: E402
import refit_lgbm_report as r  # noqa: E402
import lgbm_correction_check as lc  # noqa: E402
from analyse_confirm3 import compare  # noqa: E402
from screen_v5_round2 import residual  # noqa: E402

OUT = sc.ROOT / "results" / "v11_treecap"
HOUR = 3_600_000_000_000


def series_values(frame, case, rows):
    """Raw-unit forecasts of `frame` aligned to the chosen case rows."""
    hours = frame["timestamp"].astype("datetime64[ns]").astype("int64") // HOUR
    values = pd.Series(frame["pred_lgbm"].to_numpy(), index=pd.MultiIndex.from_arrays([hours, frame["series_id"]]))
    found = values.reindex(pd.MultiIndex.from_arrays([case["issue"][rows], case["series"][rows]])).to_numpy()
    assert np.isfinite(found).all(), "missing rows"
    return found


def constants(folder, key, calib_frame, case):
    """The loader's per-series constant (raw units, one per case row), as in attach_extra."""
    d, h, period, seed = key
    origin = key_origin[key]
    cal = pd.read_csv(folder / f"{d}_{h:03d}_{seed}{origin}" / "calibration_records.csv", parse_dates=["timestamp"],
                      usecols=["timestamp", "series_id", "target", "series_scale"])
    ids = np.sort(cal["series_id"].unique())
    joined = cal.merge(calib_frame, on=["timestamp", "series_id"], how="left")
    assert joined["pred_lgbm"].notna().all()
    bias = (joined["target"] - joined["pred_lgbm"]).groupby(joined["series_id"]).median()
    return bias.reindex(ids[case["series"]]).to_numpy()


key_origin = {}


def new_versions(test, cases, old):
    """The four LightGBM versions with 1 h forecasts from the higher limit; 24 h and 168 h unchanged."""
    out = {name: dict(forecasts) for name, forecasts in old.items()}
    for key, case in cases.items():
        d, h, period, _ = key
        if h != 1:
            continue
        folder, name, origin = r.source(test, period)
        key_origin[key] = origin
        stored = pd.read_csv(folder / "extra" / f"{d}_001{origin}.csv", parse_dates=["timestamp"])
        everything = np.ones(len(case["y"]), bool)
        test_rows = case["test"]

        def parts(frame):
            return np.where(test_rows, np.nan, 0.0), frame[frame["part"] == "calib"], frame[frame["part"] == "test"]

        def aligned(frame):
            values = np.empty(len(everything))
            values[~test_rows] = series_values(frame[frame["part"] == "calib"], case, ~test_rows)
            values[test_rows] = series_values(frame[frame["part"] == "test"], case, test_rows)
            return values

        # the constant formula must reproduce the forecasts used so far
        again = (aligned(stored) + constants(folder, key, stored[stored["part"] == "calib"], case)) / case["scale"]
        assert np.max(np.abs(again - case["X"]["lgbm"])) < 1e-9, f"constant formula differs {key}"
        base = OUT / name / f"{d}_001{origin}"
        new = pd.read_csv(base.with_name(base.name + "_original.csv"), parse_dates=["timestamp"])
        shift = constants(folder, key, new[new["part"] == "calib"], case)
        raw = aligned(new)
        refit = pd.read_csv(base.with_name(base.name + "_refit.csv"), parse_dates=["timestamp"])
        refit_raw = raw.copy()
        refit_raw[test_rows] = series_values(refit, case, test_rows)
        refit_shift = np.where(test_rows, refit_raw + shift, raw + shift)
        for version, values in (("original, constant", raw + shift), ("original, raw", raw),
                                ("refit, constant", refit_shift), ("refit, raw", refit_raw)):
            out[version][key] = values / case["scale"]
    return out


def fit_table():
    rows = []
    for meta in sorted(OUT.glob("test*/*.json")):
        m = json.loads(meta.read_text())
        entries = [("original", m["old_original_trees"], m["original"])]
        entries += [(f"refit {k}", m["old_trees"][k], s) for k, s in enumerate(m["refit"])]
        for model, old, new in entries:
            rows.append(dict(set=meta.parent.name, period=meta.stem, model=model, old_trees=old, **new))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "fits.csv", index=False)
    change = 100 * (t.valid_cap / t.valid_3000 - 1)
    near = t.old_trees >= 2995
    print(f"{len(t)} early-stopped models; {int(near.sum())} had been near 3,000; "
          f"{int((t.trees >= 9995).sum())} reach 10,000; median trees {t.trees.median():.0f}, max {t.trees.max()}")
    print(f"validation MAE change from the higher limit: all {change.mean():+.2f}%, "
          f"near-limit models {change[near].mean():+.2f}%; total fit time {t.seconds.sum() / 3600:.1f} h")


def main():
    fit_table()
    for test in ("test4", "test5"):
        cases = ac.load_blocks() if test == "test5" else ac.load_dryrun()
        files = ac.FILES5 if test == "test5" else ac.FILES4
        periods = sorted({k[2] for k in cases})
        agent = six.forecast(cases)[1]
        score = lambda f: {k: sc.nmae(cases[k], f[k]) for k in cases}
        mine = score(agent)
        old = lc.versions(test, cases)
        new = new_versions(test, cases, old)
        rows = []
        for corrected in (False, True):
            for name in new:
                before, after = old[name], new[name]
                label = name + (" + correction" if corrected else "")
                if corrected:
                    before = {k: residual(cases[k], before[k]) for k in cases}
                    after = {k: residual(cases[k], after[k]) for k in cases}
                a, b = compare(mine, score(after)), compare(mine, score(before))
                effect = compare(score(after), score(before))
                cells = ac.dm_cells(cases, agent, after, periods, files)
                better, worse = ac.counts([c for c in cells if c["horizon"] == 1])
                rows.append({"version": label, "overall": a["overall"], "h1": a["h1"], "h24": a["h24"],
                             "h168": a["h168"], "h1 at 3000": b["h1"], "overall at 3000": b["overall"],
                             "LightGBM 1h change": effect["h1"], "DM1h better": better, "DM1h worse": worse})
        table = pd.DataFrame(rows)
        table.to_csv(OUT / f"agent_vs_lgbm_{test}.csv", index=False)
        print("=====", test, "AgentLoad nMAE change, % (negative = AgentLoad lower);",
              "'LightGBM 1h change' negative = higher limit helped LightGBM")
        print(table.round(2).to_string(index=False))
        strongest = table.loc[table.h1.idxmax()]
        print(f"strongest at 1 h: {strongest.version}: AgentLoad {strongest.h1:+.2f}%")
        print("AgentLoad lower at all three leads against all 8:",
              bool((table[["h1", "h24", "h168"]] < 0).all().all()))


if __name__ == "__main__":
    main()
