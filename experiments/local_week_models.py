"""Per-series specialist and equal global/local blend, development only."""
import json
import argparse
import time
import pandas as pd
import week_models as wm

OUT = wm.ex.ROOT / "results" / "v15_local_week"


def run(dataset, origin, record_set="test4"):
    suffix = origin or "_later"
    name = f"{dataset}_168{suffix}"
    records, files = wm.RECORD_SETS[record_set]
    folder = OUT / record_set
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / f"{name}_local"
    if final.with_suffix(".json").exists():
        print(f"Already complete {name}", flush=True)
        return
    path, count = files[dataset]
    run_path = records / f"{dataset}_168_7{origin}"
    features, test_start = wm.refit.prepare(run_path, dataset, str(wm.ex.ROOT / "data" / path), count)
    features = wm.enrich(features)
    pieces, audits = [], []
    started = time.time()
    for series in sorted(features.series_id.unique()):
        local = features[features.series_id == series].copy()
        for step in range(3):
            checkpoint = folder / f"{name}_s{series}_step{step}"
            if checkpoint.with_suffix(".json").exists():
                prediction = pd.read_csv(checkpoint.with_suffix(".csv"), parse_dates=["timestamp", "target_timestamp"])
                audit = json.loads(checkpoint.with_suffix(".json").read_text())
            else:
                prediction, audit = wm.fit_predict(local, test_start + pd.Timedelta(days=30 * step), "direct")
                audit["series"] = int(series)
                wm.save_result(prediction, audit, checkpoint)
            pieces.append(prediction)
            audits.append(audit)
        print(f"{name} series {series} complete, {time.time()-started:.1f}s", flush=True)
    result = pd.concat(pieces, ignore_index=True).sort_values(["timestamp", "series_id"])
    expected = pd.read_csv(run_path / "forecast_records.csv", usecols=["timestamp", "series_id"])
    expected["timestamp"] = pd.to_datetime(expected.timestamp)
    assert len(result) == len(expected)
    assert len(expected.merge(result, on=["timestamp", "series_id"], validate="one_to_one")) == len(expected)
    wm.save_result(result, dict(audit=audits, seconds=time.time()-started), final)
    print(f"DONE {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-sets", nargs="+", choices=wm.RECORD_SETS, default=["test4"])
    args = parser.parse_args()
    for record_set in args.record_sets:
        for dataset in wm.RECORD_SETS[record_set][1]:
            for origin in ("_earlier", ""):
                run(dataset, origin, record_set)
