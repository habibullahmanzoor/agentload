"""Perturb the online frozen 1h path while holding trained expert streams fixed."""
import numpy as np
import pandas as pd

from leak_audit_models import CUTS, MANIFEST, OUT, ROOT
from leak_audit_specialists import compare
import confirmation_replay as replay


def main():
    import json
    import sys
    modes = tuple(sys.argv[1:]) or ("a", "b", "d")
    final = ROOT / "results/v20_confirmation"
    saved = pd.read_csv(final / "point_summary/prototype_forecasts.csv.gz")
    saved = saved[(saved.seed == 7) & (saved.horizon == 1)]
    for (source, period), cuts in CUTS.items():
        file, count = MANIFEST["files"][source]
        folder = final / period
        key = (source, 1, period, 7)

        def load(path):
            cases = replay.v4.load(folder, {source: (str(path), count)},
                                  folder / "chronos", folder / "extra",
                                  seeds=[7], origins=("",))
            return {(d, h, period, seed): case for (d, h, _, seed), case in cases.items()}

        cases = load(ROOT / "data" / file)
        case = cases[key]
        _, original = replay.six.forecast(cases)
        rows = case["test"]
        reference = saved[(saved.dataset == source) & (saved.period == period)]
        keys = pd.MultiIndex.from_arrays([case["issue"][rows], case["series"][rows]])
        baseline = original[key].copy()
        baseline[rows] = reference.set_index(["issue_hour", "series"]).prediction_normalized.reindex(keys)
        np.testing.assert_allclose(original[key][rows], baseline[rows], atol=1e-9, rtol=0)
        target_times = pd.to_datetime(case["target"], unit="h")
        for cut in map(pd.Timestamp, cuts):
            for mode in modes:
                path = OUT / "data" / f"{source}_{period}_{cut:%Y%m%d_%H}_{mode}.tsf"
                updated = load(path)
                altered = updated[key]
                table, _ = replay.sc.Raw.get(source)
                target = case["y"].copy()
                change = target_times > cut
                if mode == "d":
                    change = (target_times >= cut - pd.Timedelta(hours=24)) & (target_times < cut)
                for s, observations in table.items():
                    select = (case["series"] == s) & change
                    target[select] = observations.load.reindex(target_times[select]).to_numpy() / case["scale"][select]
                altered["y"] = target
                _, prediction = replay.six.forecast(updated)
                compare("1h online replay (cached base experts)", source, period, cut, mode,
                        case, baseline, prediction[key])
                if mode == "d":
                    after = case["test"] & (pd.to_datetime(case["issue"], unit="h") >= cut)
                    maximum = float(np.max(np.abs(baseline[after] - prediction[key][after])))
                    with (OUT / "online_past_controls.jsonl").open("a") as log:
                        log.write(json.dumps(dict(source=source, period=period,
                                                  cut=str(cut), later_maximum=maximum,
                                                  detected=maximum > 1e-9)) + "\n")


if __name__ == "__main__":
    main()
