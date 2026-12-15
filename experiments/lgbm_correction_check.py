"""AgentLoad against LightGBM + causal residual correction. Rule: results/v10_refit_lgbm/LGBM_CORRECTION_RULE.md."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentload_compact as six  # noqa: E402
import analyse_confirm5 as ac  # noqa: E402
import screen_v5 as sc  # noqa: E402
import refit_lgbm_report as r  # noqa: E402
from analyse_confirm3 import compare, line  # noqa: E402
from screen_v5_round2 import residual  # noqa: E402


def versions(test, cases):
    original = {k: c["X"]["lgbm"] for k, c in cases.items()}
    raw = {}
    for key, case in cases.items():
        d, h, period, _ = key
        folder, _, origin = r.source(test, period)
        p = case["X"]["lgbm"].copy()
        shift = p[case["test"]] - r.lookup(folder / "extra" / f"{d}_{h:03d}{origin}.csv", case, original=True)
        p[case["test"]] -= shift
        for s in np.unique(case["series"]):  # calibration rows: remove the same per-series constant
            p[~case["test"] & (case["series"] == s)] -= shift[case["series"][case["test"]] == s][0]
        raw[key] = p
    refit = r.refitted(test, cases)
    refit_raw = refit[r.RAW]
    for key, case in cases.items():  # "no correction" versions have raw calibration rows too
        refit_raw[key] = np.where(case["test"], refit_raw[key], raw[key])
    return {"original, constant": original, "original, raw": raw,
            "refit, constant": refit[r.NAME], "refit, raw": refit_raw}


def main():
    for test in ("test4", "test5"):
        cases = ac.load_blocks() if test == "test5" else ac.load_dryrun()
        files = ac.FILES5 if test == "test5" else ac.FILES4
        periods = sorted({k[2] for k in cases})
        agent = six.forecast(cases)[1]
        score = lambda f: {k: sc.nmae(cases[k], f[k]) for k in cases}
        mine = score(agent)
        rows = []
        print("=====", test, "AgentLoad nMAE change, % (negative = AgentLoad lower)")
        for name, forecast in versions(test, cases).items():
            fixed = {k: residual(cases[k], forecast[k]) for k in cases}
            plain, corrected = score(forecast), score(fixed)
            a, gain = compare(mine, corrected), compare(corrected, plain)
            print(line(f"vs {name} + correction", a))
            print(line(f"   correction on {name}", gain))
            cells = ac.dm_cells(cases, agent, fixed, periods, files)
            better, worse = ac.counts(cells)
            by_lead = {h: ac.counts([c for c in cells if c["horizon"] == h]) for h in sc.HORIZONS}
            print(f"   DM: AgentLoad better {better}/9, worse {worse}/9; by lead (better, worse) {by_lead}")
            rows.append(dict(version=name, **a))
        pd.DataFrame(rows).to_csv(r.OUT / f"report_{test}" / "agent_vs_lgbm_corrected.csv", index=False)


if __name__ == "__main__":
    main()
