"""1 h LightGBM with a 10,000-tree limit, tests 4 and 5. Rule: results/v11_treecap/TREECAP_RULE.md.

Finished periods are skipped, so an interrupted run restarts with the same command.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refit_lgbm as rf  # noqa: E402
import extra_experts_v8 as ex  # noqa: E402
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from thermal import wait_until_cool  # noqa: E402

ROOT = ex.ROOT
OUT = ROOT / "results" / "v11_treecap"
CAP = 10000
COLUMNS = rf.COLUMNS


def fit(train, rounds, valid=None):
    wait_until_cool("tree-limit fit")
    started = time.time()
    history = {}
    callbacks = []
    sets = None
    if valid is not None:
        sets = [lgb.Dataset(valid[COLUMNS], valid["target_norm"])]
        callbacks = [lgb.early_stopping(100, verbose=False), lgb.record_evaluation(history)]
    model = lgb.train(ex.PARAMS, lgb.Dataset(train[COLUMNS], train["target_norm"]), num_boost_round=rounds,
                      valid_sets=sets, callbacks=callbacks)
    return model, history, time.time() - started


def validation(history):
    """(best validation MAE within the first 3000 trees, best overall)."""
    curve = next(iter(history.values()))["l1"]
    return float(min(curve[:3000])), float(min(curve))


def job(spec):
    name, folder, dataset, horizon, origin, data_path, n_series = spec
    target = OUT / name / f"{dataset}_{horizon:03d}{origin}"
    meta = target.with_suffix(".json")
    if meta.exists():
        return f"{name} {target.stem}: already done"
    run = Path(folder) / f"{dataset}_{horizon:03d}_7{origin}"
    old_meta = json.loads((ROOT / "results" / "v10_refit_lgbm" / name / f"{target.name}.json").read_text())
    features, test_start = rf.prepare(run, dataset, data_path, n_series)
    config = json.loads((run / "run_summary.json").read_text())["config"]
    calib_start = pd.Timestamp(config["calib_start"])
    test = features[features["timestamp"] >= test_start]

    # ---------------- original per-period model, split exactly as extra_experts_v8.process
    train = features[(features["timestamp"] < calib_start) & (features["target_timestamp"] <= calib_start)]
    calib = features[(features["timestamp"] >= calib_start) & (features["timestamp"] < test_start)
                     & (features["target_timestamp"] <= test_start)]
    model, history, seconds = fit(train, CAP, calib)
    stored = pd.read_csv(Path(folder) / "extra" / f"{target.name}.csv", parse_dates=["timestamp"])
    old_trees = old_meta["trees"][0]  # the first refit step reproduced the original model
    check = 0.0
    for part, frame in (("calib", calib), ("test", test)):
        again = frame[["timestamp", "series_id", "series_scale"]].copy()
        again["again"] = model.predict(frame[COLUMNS], num_iteration=old_trees)
        saved = stored[stored["part"] == part]
        merged = saved.merge(again, on=["timestamp", "series_id"], validate="one_to_one")
        assert len(merged) == len(saved), "rows differ"
        check = max(check, float(np.max(np.abs(merged["again"] - merged["pred_lgbm"] / merged["series_scale"]))))
    assert check < 1e-6, f"stored model not reproduced: {check}"
    rows = [pd.DataFrame(dict(part=part, timestamp=frame["timestamp"], series_id=frame["series_id"],
                              pred_lgbm=model.predict(frame[COLUMNS], num_iteration=model.best_iteration)
                              * frame["series_scale"].to_numpy()))
            for part, frame in (("calib", calib), ("test", test))]
    original = dict(trees=int(model.best_iteration), valid_3000=validation(history)[0],
                    valid_cap=validation(history)[1], seconds=round(seconds, 1))

    # ---------------- 30-day refit, as in refit_lgbm.job with the higher limit
    times = [test_start + rf.STEP * k for k in range(3)]
    pieces, steps = [], []
    for k, t in enumerate(times):
        cut = t - rf.STOP_WINDOW
        early = features[(features["timestamp"] < cut) & (features["target_timestamp"] <= cut)]
        valid = features[(features["timestamp"] >= cut) & (features["timestamp"] < t)
                         & (features["target_timestamp"] <= t)]
        first, history, s1 = fit(early, CAP, valid)
        known = features[features["target_timestamp"] <= t]
        full, _, s2 = fit(known, first.best_iteration)
        upto = times[k + 1] if k + 1 < len(times) else pd.Timestamp.max
        block = test[(test["timestamp"] >= t) & (test["timestamp"] < upto)]
        assert known["target_timestamp"].max() <= block["timestamp"].min()
        pieces.append(pd.DataFrame(dict(timestamp=block["timestamp"], series_id=block["series_id"],
                                        pred_lgbm=full.predict(block[COLUMNS]) * block["series_scale"].to_numpy(),
                                        refit=k)))
        a, b = validation(history)
        steps.append(dict(trees=int(first.best_iteration), valid_3000=a, valid_cap=b, seconds=round(s1 + s2, 1)))
    refit = pd.concat(pieces)
    assert len(refit) == len(test) and not refit.duplicated(["timestamp", "series_id"]).any()
    target.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(target.with_name(target.name + "_original.csv"), index=False)
    refit.to_csv(target.with_name(target.name + "_refit.csv"), index=False)
    meta.write_text(json.dumps(dict(original=original, refit=steps, old_trees=old_meta["trees"],
                                    old_original_trees=old_trees, reproduction_max_difference=check)))
    return (f"{name} {target.name}: original {old_trees}->{original['trees']}, refit "
            f"{old_meta['trees']}->{[s['trees'] for s in steps]}, check {check:.1e}, "
            f"{(original['seconds'] + sum(s['seconds'] for s in steps)) / 60:.1f} min")


def main():
    todo = [s for s in rf.jobs() if s[3] == 1]
    assert len(todo) == 18, len(todo)
    print(f"{len(todo)} periods", flush=True)
    failed = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(job, s): s for s in todo}
        for count, future in enumerate(as_completed(futures), 1):
            try:
                print(f"[{count}/{len(todo)}] {future.result()}", flush=True)
            except Exception as error:
                failed.append(futures[future][:5])
                print(f"[{count}/{len(todo)}] FAILED {futures[future][0]} {futures[future][2:5]}: {error!r}", flush=True)
    print(f"TREE CHECK FINISHED, {len(failed)} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
