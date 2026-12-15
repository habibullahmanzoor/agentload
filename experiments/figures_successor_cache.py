"""Build Figure 5's nine traces from saved confirmation forecasts."""
from pathlib import Path

import numpy as np
import pandas as pd

import confirmation_replay as replay
from figures_paper import week_slice

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results/v20_confirmation"
CACHE = ROOT / "figure_inputs/cache"


def main():
    import json
    manifest = json.loads((FINAL / "manifest.json").read_text())
    manifest["seeds"] = [7]
    manifest["periods"] = [next(entry for entry in manifest["periods"] if entry["name"] == "p4")]
    replay.verify_frozen_sources()
    cases = replay.load_cases(manifest)
    saved = pd.read_csv(FINAL / "point_summary/prototype_forecasts.csv.gz")
    saved = saved[(saved.period == "p4") & (saved.seed == 7)]
    design = dict(pool=replay.six.POOL, combiner="mlpoly", groups=["global"],
                  residual=False, guard=False, cross="none")
    with replay.locations(manifest):
        refit = replay.tc.new_versions("manifest", cases, replay.lc.versions("manifest", cases))["refit, raw"]
    traces = []
    for key, case in cases.items():
        source, horizon, _, _ = key
        rows = week_slice(case, 0, 14)
        scale = case["scale"][rows]
        index = pd.MultiIndex.from_arrays([case["issue"][rows], case["series"][rows]])
        reference = saved[(saved.dataset == source) & (saved.horizon == horizon)]
        reference = reference.set_index(["issue_hour", "series"]).reindex(index)
        np.testing.assert_allclose(reference.target_normalized, case["y"][rows], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(reference.target_hour, case["target"][rows])
        np.testing.assert_array_equal(reference.scale, scale)
        pred, _ = replay.sc.run_design(case, design)
        traces.append(pd.DataFrame(dict(dataset=source, horizon=horizon,
            target_hour=case["target"][rows], observed=case["y"][rows] * scale,
            agentload=reference.prediction_normalized.to_numpy() * scale,
            mlpoly=pred[rows] * scale, lightgbm_refit=refit[key][rows] * scale)))
    result = pd.concat(traces, ignore_index=True)
    assert len(result.groupby(["dataset", "horizon"])) == 9
    assert result.groupby(["dataset", "horizon"]).size().eq(168).all()
    assert np.isfinite(result.select_dtypes(include="number")).all().all()
    result.to_csv(CACHE / "example_week.csv", index=False)


if __name__ == "__main__":
    main()
