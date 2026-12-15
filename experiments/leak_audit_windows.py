"""Compare the actual neural sequence builder and Chronos context slices."""
import json
import ast

import numpy as np
import pandas as pd

from leak_audit_models import CUTS, MANIFEST, OUT, ROOT, record, rf

SIM = rf.sim
CHRONOS_CONTEXT = next(
    ast.literal_eval(node.value)
    for node in ast.parse((ROOT / "experiments/chronos_generic_v8.py").read_text()).body
    if isinstance(node, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "CONTEXT" for t in node.targets)
)


def relative_timestamp(hour):
    return pd.Timestamp(hour).to_datetime64()


def raw(path, config, window=True):
    full = SIM.load_real_electricity_dataset(SIM.SimulationConfig(
        data_path=str(path), n_series=config["n_series"], window_end=config["window_end"]))
    if not window:
        return full
    end = pd.Timestamp(config["window_end"])
    return full.loc[(full.timestamp > end - pd.Timedelta(hours=config["n_hours"]))
                    & (full.timestamp <= end)]


def main():
    for (source, period), cuts in CUTS.items():
        file, count = MANIFEST["files"][source]
        for horizon in (1, 24, 168):
            run = ROOT / f"results/v20_confirmation/{period}/{source}_{horizon:03}_7"
            config = json.loads((run / "run_summary.json").read_text())["config"]
            reference = raw(ROOT / "data" / file, config)
            features, _ = rf.prepare(run, source, str(ROOT / "data" / file), count)
            scales = features.groupby("series_id").series_scale.first().to_dict()

            def neural(frame):
                splits = SIM.build_deep_sequence_splits(frame, scales,
                    relative_timestamp(config["calib_start"]), relative_timestamp(config["test_start"]),
                    SIM.resolve_deep_context(horizon, config["deep_context"]), horizon)
                return pd.concat(splits.values(), ignore_index=True)

            baseline = neural(reference)
            for cut in map(pd.Timestamp, cuts):
                for mode in ("a", "b"):
                    path = OUT / "data" / f"{source}_{period}_{cut:%Y%m%d_%H}_{mode}.tsf"
                    changed = neural(raw(path, config))
                    assert baseline[["timestamp", "series_id", "scale"]].equals(
                        changed[["timestamp", "series_id", "scale"]])
                    difference = abs(np.stack(baseline.x) - np.stack(changed.x)).max(axis=1)
                    if record(f"neural sequence {horizon}h", source, period, cut, mode,
                              baseline.timestamp, difference, baseline.timestamp <= cut) == "FAIL":
                        raise SystemExit(2)
                    if horizon != 1:
                        continue
                    original = raw(ROOT / "data" / file, config, window=False)
                    altered = raw(path, config, window=False)
                    assert original[["timestamp", "series_id"]].equals(altered[["timestamp", "series_id"]])
                    values = []
                    for series, base in original.groupby("series_id"):
                        other = altered[altered.series_id == series]
                        delta = abs(base.load.to_numpy(np.float32) - other.load.to_numpy(np.float32))
                        maximum = pd.Series(delta).rolling(CHRONOS_CONTEXT, min_periods=1).max()
                        values.append(pd.DataFrame(dict(timestamp=base.timestamp.to_numpy(), difference=maximum)))
                    context = pd.concat(values, ignore_index=True)
                    if record("Chronos context", source, period, cut, mode, context.timestamp,
                              context.difference, context.timestamp <= cut) == "FAIL":
                        raise SystemExit(2)


if __name__ == "__main__":
    main()
