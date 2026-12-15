"""XGBoost and CatBoost forecasts for the post hoc comparison (rules: results/v23_new_benchmarks/RULE.md).

Same inputs, rows, scaling and early stopping as the LightGBM forecaster; fitted once per period and refitted every
30 days. Finished parts are skipped, so an interrupted run restarts with the same command.

    python new_benchmarks_trees.py xgboost catboost
"""
from pathlib import Path
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import new_benchmarks_foundation as base  # noqa: E402  (paths, temperature pause)
import refit_lgbm as ref  # noqa: E402  (features, scales and refit schedule of the LightGBM versions)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT, OUT = base.ROOT, base.OUT / "trees"


def fit(library, train, valid, trees, horizon):
    """Fit with early stopping when valid is given, else with exactly `trees` rounds. Returns (predict, rounds)."""
    base.cool(f"{library} fit {horizon}")
    columns = ref.COLUMNS
    x, y = train[columns].to_numpy(np.float32), train["target_norm"].to_numpy(np.float32)
    cap = trees if trees else (10000 if horizon == 1 else 3000)
    stop = valid is not None
    if stop:
        vx, vy = valid[columns].to_numpy(np.float32), valid["target_norm"].to_numpy(np.float32)
    if library == "xgboost":
        import xgboost as xgb
        model = xgb.XGBRegressor(objective="reg:absoluteerror", eval_metric="mae", learning_rate=0.03,
                                 tree_method="hist", device="cuda", grow_policy="lossguide", max_leaves=63,
                                 max_depth=0, min_child_weight=50, subsample=0.8, colsample_bytree=0.8,
                                 reg_lambda=1.0, random_state=7, n_estimators=cap, n_jobs=4,
                                 early_stopping_rounds=100 if stop else None)
        model.fit(x, y, eval_set=[(vx, vy)] if stop else None, verbose=False)
        rounds = int(model.best_iteration) + 1 if stop else cap
        return lambda f: model.predict(f[columns].to_numpy(np.float32), iteration_range=(0, rounds)), rounds
    from catboost import CatBoostRegressor
    model = CatBoostRegressor(loss_function="MAE", eval_metric="MAE", learning_rate=0.03, depth=6, l2_leaf_reg=1.0,
                              bootstrap_type="Bernoulli", subsample=0.8, random_seed=7, iterations=cap,
                              task_type="CPU", rsm=0.8, thread_count=4,
                              early_stopping_rounds=100 if stop else None, use_best_model=stop, verbose=False,
                              allow_writing_files=False)
    model.fit(x, y, eval_set=(vx, vy) if stop else None)
    rounds = int(model.get_best_iteration()) + 1 if stop else cap
    return lambda f: model.predict(f[columns].to_numpy(np.float32)), rounds


def job(library, label, run, data_path, n_series, dataset, horizon):
    target = OUT / f"{library}_{label}_{horizon:03d}.csv"
    meta = target.with_suffix(".json")
    if meta.exists():
        return
    base.cool(f"{library} {label} {horizon}")
    started = time.time()
    features, test_start = ref.prepare(run, dataset, str(ROOT / "data" / data_path), n_series)
    calib_start = pd.Timestamp(json.loads((run / "run_summary.json").read_text())["config"]["calib_start"])
    train = features[(features["timestamp"] < calib_start) & (features["target_timestamp"] <= calib_start)]
    calib = features[(features["timestamp"] >= calib_start) & (features["timestamp"] < test_start)
                     & (features["target_timestamp"] <= test_start)]
    test = features[features["timestamp"] >= test_start]

    def out(frame, predict, part, schedule):
        return pd.DataFrame(dict(part=part, schedule=schedule, timestamp=frame["timestamp"],
                                 series_id=frame["series_id"],
                                 prediction=predict(frame) * frame["series_scale"].to_numpy()))

    predict, rounds = fit(library, train, calib, None, horizon)
    pieces = [out(calib, predict, "calib", "once"), out(test, predict, "test", "once")]
    trees = {"once": rounds, "monthly": []}
    times = [test_start + ref.STEP * k for k in range(3)]
    for k, t in enumerate(times):
        cut = t - ref.STOP_WINDOW
        early = features[(features["timestamp"] < cut) & (features["target_timestamp"] <= cut)]
        valid = features[(features["timestamp"] >= cut) & (features["timestamp"] < t)
                         & (features["target_timestamp"] <= t)]
        _, best = fit(library, early, valid, None, horizon)
        known = features[features["target_timestamp"] <= t]
        full, _ = fit(library, known, None, best, horizon)
        upto = times[k + 1] if k + 1 < len(times) else pd.Timestamp.max
        rows = test[(test["timestamp"] >= t) & (test["timestamp"] < upto)]
        assert known["target_timestamp"].max() <= rows["timestamp"].min()
        pieces.append(out(rows, full, "test", "monthly"))
        trees["monthly"].append(best)
    result = pd.concat(pieces)
    assert np.isfinite(result["prediction"]).all()
    monthly = result[(result.schedule == "monthly")]
    assert len(monthly) == len(test) and not monthly.duplicated(["timestamp", "series_id"]).any()
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(target, index=False)
    cap = 10000 if horizon == 1 else 3000
    meta.write_text(json.dumps(dict(trees=trees, cap=cap, fits_at_cap=sum(t >= cap for t in
                                    [trees["once"], *trees["monthly"]]), seconds=round(time.time() - started, 1))))
    print(f"{library} {label} {horizon:3d}h: trees {trees}, {time.time() - started:.0f} s", flush=True)


def main(libraries):
    for library in libraries:
        for label, runs, data_path, n_series in base.final_jobs():
            dataset = label.split("_")[1]
            for run in runs:
                job(library, label, run, data_path, n_series, dataset, int(run.name.split("_")[1]))
        print(f"{library} FINISHED", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
