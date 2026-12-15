"""Dedicated 168 h base models. Exploratory rule in results/v14_week_models."""
from pathlib import Path
import argparse
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refit_lgbm as refit
import extra_experts_v8 as ex
import numpy as np
import pandas as pd
from confirm_setup import CONFIRM, FILES
from confirm2_setup import CONFIRM2, FILES2
from confirm3_setup import CONFIRM3, FILES3

OUT = ex.ROOT / "results" / "v14_week_models"
VARIANTS = ("weekly_residual", "relative_level", "direct")
RECORD_SETS = dict(refit.SETS, test1=(CONFIRM, FILES), test2=(CONFIRM2, FILES2),
                   test3=(CONFIRM3, FILES3))


def save_result(frame, metadata, prefix):
    """Commit predictions before the completion marker so interrupted fits resume."""
    csv_path = prefix.with_suffix(".csv")
    csv_temp = prefix.with_suffix(".csv.tmp")
    json_path = prefix.with_suffix(".json")
    json_temp = prefix.with_suffix(".json.tmp")
    frame.to_csv(csv_temp, index=False)
    csv_temp.replace(csv_path)
    json_temp.write_text(json.dumps(metadata, indent=2))
    json_temp.replace(json_path)


def enrich(frame):
    """All extra values depend on load at or before issue time."""
    frame = frame.copy()
    # The legacy GEF loader includes observed issue-time weather. This successor
    # uses load and calendar only, consistently with the current task.
    frame[[c for c in refit.COLUMNS if "temp" in c]] = 0.0
    history = frame[["current_load_norm", "lag_168_norm", "lag_336_norm", "lag_504_norm"]]
    frame["week_median"] = history.median(axis=1)
    frame["week_spread"] = history.max(axis=1) - history.min(axis=1)
    frame["recent_level"] = frame["rolling_mean_168_norm"].clip(lower=0.05)
    frame["series_id"] = frame["series_id"].astype("category")
    return frame


def representation(frame, variant):
    columns = refit.COLUMNS + ["week_median", "week_spread", "recent_level"]
    matrix = frame[columns].copy()
    offset = np.zeros(len(frame))
    multiplier = np.ones(len(frame))
    if variant == "weekly_residual":
        offset = frame["week_median"].to_numpy()
    if variant == "relative_level":
        multiplier = frame["recent_level"].to_numpy()
        load_columns = [c for c in columns if c.endswith("_norm") or c in ("week_median", "week_spread")]
        matrix[load_columns] = matrix[load_columns].div(multiplier, axis=0)
    target = (frame["target_norm"].to_numpy() - offset) / multiplier
    assert np.isfinite(offset).all() and np.isfinite(multiplier).all()
    return matrix, target, offset, multiplier


def fit_predict(frame, start, variant):
    matrix, target, offset, multiplier = representation(frame, variant)
    cut = start - pd.Timedelta(days=90)
    train = (frame["timestamp"] < cut) & (frame["target_timestamp"] <= cut)
    valid = ((frame["timestamp"] >= cut) & (frame["timestamp"] < start)
             & (frame["target_timestamp"] <= start))
    known = frame["target_timestamp"] <= start
    issued = (frame["timestamp"] >= start) & (frame["timestamp"] < start + pd.Timedelta(days=30))
    assert train.sum() and valid.sum() and issued.sum()
    assert frame.loc[known, "target_timestamp"].max() <= frame.loc[issued, "timestamp"].min()
    params = dict(ex.PARAMS, num_threads=2)
    dataset = lambda rows: ex.lgb.Dataset(matrix.loc[rows], target[rows], weight=multiplier[rows])
    model = ex.lgb.train(params, dataset(train), num_boost_round=3000,
                         valid_sets=[dataset(valid)],
                         callbacks=[ex.lgb.early_stopping(100, verbose=False)])
    trees = model.best_iteration
    full = ex.lgb.train(params, dataset(known), num_boost_round=trees)
    prediction = full.predict(matrix.loc[issued]) * multiplier[issued] + offset[issued]
    result = frame.loc[issued, ["timestamp", "target_timestamp", "series_id", "target", "series_scale"]].copy()
    result["prediction"] = prediction * result["series_scale"].to_numpy()
    assert np.isfinite(result["prediction"]).all()
    audit = dict(refit_time=str(start), train_last_target=str(frame.loc[train, "target_timestamp"].max()),
                 validation_last_target=str(frame.loc[valid, "target_timestamp"].max()),
                 known_last_target=str(frame.loc[known, "target_timestamp"].max()),
                 first_issue=str(result.timestamp.min()), trees=int(trees), validation_mae=float(model.best_score["valid_0"]["l1"]))
    return result, audit


def run(dataset, origin, record_set="test4", variants=VARIANTS):
    suffix = origin or "_later"
    name = f"{dataset}_168{suffix}"
    records, files = RECORD_SETS[record_set]
    folder = OUT / record_set
    folder.mkdir(parents=True, exist_ok=True)
    if all((folder / f"{name}_{v}.json").exists() for v in variants):
        print(f"Already complete {name}", flush=True)
        return
    path, count = files[dataset]
    run_path = records / f"{dataset}_168_7{origin}"
    features, test_start = refit.prepare(run_path, dataset, str(ex.ROOT / "data" / path), count)
    features = enrich(features)
    expected = pd.read_csv(run_path / "forecast_records.csv", usecols=["timestamp", "target_timestamp", "series_id", "target"])
    for variant in variants:
        target_file = folder / f"{name}_{variant}"
        if target_file.with_suffix(".json").exists():
            continue
        started = time.time()
        pieces, audit = [], []
        for step in range(3):
            checkpoint = folder / f"{name}_{variant}_step{step}"
            if checkpoint.with_suffix(".json").exists():
                prediction = pd.read_csv(checkpoint.with_suffix(".csv"), parse_dates=["timestamp", "target_timestamp"])
                fitted = json.loads(checkpoint.with_suffix(".json").read_text())
            else:
                prediction, fitted = fit_predict(features, test_start + pd.Timedelta(days=30 * step), variant)
                save_result(prediction, fitted, checkpoint)
            pieces.append(prediction)
            audit.append(fitted)
            print(f"{name} {variant} refit {step}: {fitted['trees']} trees, {time.time()-started:.1f}s", flush=True)
        result = pd.concat(pieces, ignore_index=True)
        expected["timestamp"] = pd.to_datetime(expected["timestamp"])
        expected["target_timestamp"] = pd.to_datetime(expected["target_timestamp"])
        aligned = expected.merge(result, on=["timestamp", "target_timestamp", "series_id"], validate="one_to_one")
        assert len(aligned) == len(expected) == len(result)
        np.testing.assert_allclose(aligned.target_x, aligned.target_y, atol=1e-6, rtol=0)
        save_result(result, dict(dataset=dataset, origin=origin, variant=variant,
                                 seconds=time.time()-started, audit=audit), target_file)
        print(f"DONE {name} {variant}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=("EUR", "AUS", "UCI", "GEF"))
    parser.add_argument("--record-sets", nargs="+", choices=RECORD_SETS, default=["test4"])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = parser.parse_args()
    for record_set in args.record_sets:
        datasets = args.datasets or list(RECORD_SETS[record_set][1])
        for dataset in datasets:
            for origin in ("_earlier", ""):
                run(dataset, origin, record_set, args.variants)
