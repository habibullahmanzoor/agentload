"""30-day refitted LightGBM for tests 4 and 5. Rule: results/v10_refit_lgbm/REFIT_RULE.md (written first).

    python refit_lgbm.py            all periods, 3 at a time
Finished periods are skipped, so an interrupted run restarts with the same command.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extra_experts_v8 as ex  # noqa: E402  (adds pydeps and the project root to the path)
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import agentic_load_forecasting_simulation as sim  # noqa: E402
from confirm4_setup import CONFIRM4, FILES4  # noqa: E402
from confirm5_setup import BLOCKS, CONFIRM5, FILES5  # noqa: E402
from thermal import wait_until_cool  # noqa: E402

ROOT = ex.ROOT
OUT = ROOT / "results" / "v10_refit_lgbm"
SETS = {"test4": (CONFIRM4, FILES4), **{f"test5_{b}": (CONFIRM5 / b, FILES5) for b in BLOCKS}}
STEP, STOP_WINDOW = pd.Timedelta(days=30), pd.Timedelta(days=90)
COLUMNS = ex.FEATURES + ex.HOLIDAY_FEATURES


def prepare(run, dataset, data_path, n_series):
    """Features and scales exactly as in extra_experts_v8.process."""
    saved = json.loads((run / "run_summary.json").read_text())["config"]
    config = sim.SimulationConfig(**{k: v for k, v in saved.items() if k in sim.SimulationConfig.__dataclass_fields__})
    config.data_path, config.n_series, config.dataset = data_path, n_series, "real"
    raw = sim.load_real_electricity_dataset(config)
    end = pd.Timestamp(config.window_end)
    raw = raw.loc[(raw["timestamp"] > end - pd.Timedelta(hours=config.n_hours))
                  & (raw["timestamp"] <= end)].reset_index(drop=True)
    features = sim.add_group_features(raw, config)
    if "series_name" not in features.columns:
        names = raw.drop_duplicates("series_id").set_index("series_id")["series_name"]
        features["series_name"] = features["series_id"].map(names)
    train_end, test_start = pd.Timestamp(config.calib_start), pd.Timestamp(config.test_start)
    years = list(range(features["timestamp"].min().year - 1, features["target_timestamp"].max().year + 2))
    calendar = ex.holiday_days(dataset, features["series_name"].unique(), years)
    features = ex.add_holiday_features(features, calendar)
    original_train = features[(features["timestamp"] < train_end) & (features["target_timestamp"] <= train_end)]
    scales = sim.fit_series_scales(original_train)
    features = sim.add_scaled_columns(features.reset_index(drop=True), scales)
    return features, test_start


def early_stopped(features, t):
    cut = t - STOP_WINDOW
    train = features[(features["timestamp"] < cut) & (features["target_timestamp"] <= cut)]
    valid = features[(features["timestamp"] >= cut) & (features["timestamp"] < t)
                     & (features["target_timestamp"] <= t)]
    return lgb.train(ex.PARAMS, lgb.Dataset(train[COLUMNS], train["target_norm"]), num_boost_round=3000,
                     valid_sets=[lgb.Dataset(valid[COLUMNS], valid["target_norm"])],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def job(spec):
    name, folder, dataset, horizon, origin, data_path, n_series = spec
    target = OUT / name / f"{dataset}_{horizon:03d}{origin}.csv"
    meta = target.with_suffix(".json")
    if meta.exists():
        return f"{name} {target.stem}: already done"
    wait_until_cool(f"{name} {target.stem}")
    started = time.time()
    run = Path(folder) / f"{dataset}_{horizon:03d}_7{origin}"
    features, test_start = prepare(run, dataset, data_path, n_series)
    test = features[features["timestamp"] >= test_start]
    stored = pd.read_csv(Path(folder) / "extra" / f"{dataset}_{horizon:03d}{origin}.csv", parse_dates=["timestamp"])
    stored = stored[stored["part"] == "test"][["timestamp", "series_id", "pred_lgbm"]]
    times = [test_start + STEP * k for k in range(3)]
    pieces, trees, check = [], [], None
    for k, t in enumerate(times):
        first = early_stopped(features, t)
        if k == 0:  # must reproduce the stored model
            frame = test[["timestamp", "series_id", "series_scale"]].copy()
            frame["again"] = first.predict(test[COLUMNS], num_iteration=first.best_iteration)
            merged = stored.merge(frame, on=["timestamp", "series_id"], validate="one_to_one")
            assert len(merged) == len(stored), "rows differ"
            check = float(np.max(np.abs(merged["again"] - merged["pred_lgbm"] / merged["series_scale"])))
            assert check < 1e-6, f"original model not reproduced: {check}"
        known = features[features["target_timestamp"] <= t]
        full = lgb.train(ex.PARAMS, lgb.Dataset(known[COLUMNS], known["target_norm"]),
                         num_boost_round=first.best_iteration)
        upto = times[k + 1] if k + 1 < len(times) else pd.Timestamp.max
        rows = test[(test["timestamp"] >= t) & (test["timestamp"] < upto)]
        assert known["target_timestamp"].max() <= rows["timestamp"].min()
        pieces.append(pd.DataFrame(dict(timestamp=rows["timestamp"], series_id=rows["series_id"],
                                        pred_lgbm=full.predict(rows[COLUMNS]) * rows["series_scale"].to_numpy(),
                                        refit=k)))
        trees.append(int(first.best_iteration))
    result = pd.concat(pieces)
    assert len(result) == len(test) and not result.duplicated(["timestamp", "series_id"]).any()
    target.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(target, index=False)
    meta.write_text(json.dumps(dict(trees=trees, reproduction_max_difference=check,
                                    seconds=round(time.time() - started, 1))))
    return f"{name} {target.stem}: trees {trees}, check {check:.2e}, {time.time() - started:.0f} s"


def jobs():
    out = []
    for name, (folder, files) in SETS.items():
        for dataset, (data_file, n_series) in files.items():
            for run in sorted(folder.glob(f"{dataset}_*_7*")):
                parts = run.name.split("_")
                if parts[2] != "7":
                    continue
                origin = "_earlier" if run.name.endswith("_earlier") else ""
                out.append((name, str(folder), dataset, int(parts[1]), origin, str(ROOT / "data" / data_file),
                            n_series))
    return out


def main():
    todo = jobs()
    assert len(todo) == 18 + 36, len(todo)
    print(f"{len(todo)} periods", flush=True)
    failed = []
    with ProcessPoolExecutor(max_workers=3) as pool:  # lowered from 6 for CPU heat; results do not depend on it
        futures = {pool.submit(job, s): s for s in todo}
        for count, future in enumerate(as_completed(futures), 1):
            try:
                print(f"[{count}/{len(todo)}] {future.result()}", flush=True)
            except Exception as error:
                failed.append(futures[future][:5])
                print(f"[{count}/{len(todo)}] FAILED {futures[future][0]} {futures[future][2:5]}: {error!r}", flush=True)
    print(f"REFIT FINISHED, {len(failed)} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
