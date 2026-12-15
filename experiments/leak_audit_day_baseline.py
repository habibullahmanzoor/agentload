"""Reconcile the unperturbed specialist replay to the saved 24h blend."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from leak_audit_models import CUTS, MANIFEST, OUT, ROOT
import confirmation_replay as replay
import residual_pilot as day


def main():
    saved = pd.read_csv(ROOT / "results/v20_confirmation/point_summary/prototype_forecasts.csv.gz")
    saved = saved[(saved.seed == 7) & (saved.horizon == 24)]
    results = []
    for source, period in CUTS:
        entry = next(x for x in MANIFEST["periods"] if x["name"] == period)
        manifest = dict(MANIFEST, files={source: MANIFEST["files"][source]}, periods=[entry], seeds=[7])
        cases = replay.load_cases(manifest)
        original = replay.six.forecast(cases)[1]
        key = (source, 24, period, 7)
        case = cases[key]
        with replay.locations(manifest):
            anchor = replay.lc.versions("manifest", {key: case})["refit, raw"][key]
        with threadpool_limits(limits=2):
            prediction, _ = day.predict(case, anchor)
        issued = case["test"]
        reference = saved[(saved.dataset == source) & (saved.period == period)]
        labels = pd.MultiIndex.from_arrays([case["issue"][issued], case["series"][issued]])
        exact = reference.set_index(["issue_hour", "series"]).prediction_normalized.reindex(labels).to_numpy()
        difference = np.max(np.abs((prediction[issued] + original[key][issued]) / 2 - exact))
        assert difference < 1e-9
        results.append(dict(source=source, period=period, compared=int(issued.sum()), maximum=float(difference)))
        print(results[-1], flush=True)
    (OUT / "day_baseline_reproduction.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
