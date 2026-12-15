"""Replay the day learner with perturbed labels and a saved, fixed anchor."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from leak_audit_models import CUTS, HOUR, MANIFEST, OUT, ROOT
from leak_audit_specialists import compare, planted_check
import confirmation_replay as replay
import residual_pilot as day


def main():
    import sys
    modes = tuple(sys.argv[1:]) or ("a", "b", "d")
    final = ROOT / "results/v20_confirmation"
    replay.verify_frozen_sources()
    for (source, period), cuts in CUTS.items():
        entry = next(p for p in MANIFEST["periods"] if p["name"] == period)
        files = {source: tuple(MANIFEST["files"][source])}
        folder = final / period
        manifest = dict(MANIFEST, files=files, periods=[entry], seeds=[7])
        loaded = replay.v4.load(folder, files, folder / "chronos", folder / "extra",
                                seeds=[7], horizons=(24,), origins=("",))
        key = (source, 24, period, 7)
        case = loaded[(source, 24, "", 7)]
        with replay.locations(manifest):
            anchor = replay.lc.versions("manifest", {key: case})["refit, raw"][key]
        case["X"]["day_anchor"] = anchor
        with threadpool_limits(limits=2):
            baseline, logs = day.predict(case, anchor)
        (OUT / f"day_fit_windows_{source}_{period}.json").write_text(json.dumps(logs, indent=2))
        assert all(fit["last_target"] <= fit["issue"] for fit in logs)
        file, _ = files[source]
        original = pd.read_csv((ROOT / "data" / file).with_suffix(".observed.csv"),
                               index_col="timestamp", parse_dates=True)
        names = sorted(original.columns)
        stamps = pd.to_datetime(case["target"], unit="h")
        assert np.isfinite(baseline).all()
        for cut in map(pd.Timestamp, cuts):
            for mode in modes:
                altered = pd.read_csv(OUT / "data" / f"{source}_{period}_{cut:%Y%m%d_%H}_{mode}.observed.csv",
                                      index_col="timestamp", parse_dates=True)
                left = original.reindex(stamps)[names].to_numpy()[np.arange(len(stamps)), case["series"]]
                right = altered.reindex(stamps)[names].to_numpy()[np.arange(len(stamps)), case["series"]]
                np.testing.assert_allclose(left / case["scale"], case["y"], rtol=0, atol=1e-8)
                changed = dict(case, y=np.where(left == right, case["y"], right / case["scale"]))
                if mode == "a" and not (OUT / "planted_control.json").exists():
                    planted_check(case, changed, cut, source, period)
                with threadpool_limits(limits=2):
                    forecast, _ = day.predict(changed, anchor)
                compare("24h learner (fixed saved inputs)", source, period, cut, mode,
                        case, baseline, forecast)
                if mode == "d":
                    after = case["test"] & (case["issue"] >= cut.value // HOUR)
                    delta = float(np.max(np.abs(baseline[after] - forecast[after])))
                    with (OUT / "day_past_controls.jsonl").open("a") as log:
                        log.write(json.dumps(dict(source=source, period=period,
                                                  cut=str(cut), later_maximum=delta,
                                                  detected=delta > 1e-9)) + "\n")


if __name__ == "__main__":
    main()
