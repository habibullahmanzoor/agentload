"""Chronos-2 and TimesFM 2.5 forecasts for the post hoc comparison (rules: results/v23_new_benchmarks/RULE.md).

    python -I new_benchmarks_foundation.py trial chronos2        timing only, development data (test 4), no accuracy
    python -I new_benchmarks_foundation.py full  chronos2        all final-test contexts; finished parts are skipped
Every forecast sees only loads up to and including its issue time. GPU memory is capped because another job shares
the card, and the run waits whenever the laptop is hot.
"""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(USE_TF="0", USE_TORCH="1", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
import site  # noqa: E402

sys.path.append(site.getusersitepackages())  # -I hides it; the current and script folders stay off the path
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT))

import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import agentic_load_forecasting_simulation as sim  # noqa: E402
from thermal import read as read_temperature  # noqa: E402

OUT = ROOT / "results" / "v23_new_benchmarks"
CONTEXT, STEPS, HORIZONS = 2048, 168, (1, 24, 168)
MEMORY_SHARE = 0.35  # of 12 GB


def cool(label):
    """Wait while the graphics card is at 83 C or more, or the processor is at 99 C or throttling.

    The processor already reads about 90 C with this script idle (other work on the laptop), so a lower processor limit
    would stop a graphics-card run for reasons it does not cause.
    """
    hot = lambda r, gpu, cpu: r["gpu_c"] >= gpu or r["cpu_c"] >= cpu or r["cpu_throttle_flags"] or r["gpu_thermal_throttle"]
    try:
        now = read_temperature()
        if hot(now, 83, 99):
            print(f"HOT before {label}: cpu {now['cpu_c']} C, gpu {now['gpu_c']} C; waiting", flush=True)
            while hot(now, 76, 96):
                time.sleep(30)
                now = read_temperature()
            print(f"COOL again: cpu {now['cpu_c']} C, gpu {now['gpu_c']} C", flush=True)
    except Exception as error:
        print(f"temperature sensor unavailable: {error}", flush=True)


def load_model(name, batch):
    if name == "chronos2":
        from chronos import Chronos2Pipeline
        pipeline = Chronos2Pipeline.from_pretrained(str(ROOT / "models" / "chronos2_weights"), device_map="cuda",
                                                    torch_dtype=torch.float32)

        def predict(contexts):
            inputs = [torch.tensor(c, dtype=torch.float32)[None, :] for c in contexts]  # one variable each
            quantiles, _ = pipeline.predict_quantiles(inputs=inputs, prediction_length=STEPS, quantile_levels=[0.5],
                                                      batch_size=batch)
            return np.stack([q[0, :, 0].float().cpu().numpy() for q in quantiles])
    else:
        import timesfm
        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", local_files_only=True,
                                                              token=False, torch_compile=False)
        model.compile(timesfm.ForecastConfig(max_context=CONTEXT, max_horizon=STEPS, normalize_inputs=True,
                                             per_core_batch_size=batch))

        def predict(contexts):
            point, _ = model.forecast(horizon=STEPS, inputs=[np.asarray(c, dtype=np.float32) for c in contexts])
            return np.asarray(point, dtype=np.float32)
    return predict


def contexts_for(records, data_path, n_series):
    """(series, issue time) pairs needed by the saved calibration and test rows, with their load windows."""
    frame = sim.load_real_electricity_dataset(sim.SimulationConfig(
        dataset="real", data_path=str(ROOT / "data" / data_path), n_series=n_series, window_end="2100-01-01"))
    raw = {int(s): g.set_index("timestamp")["load"].sort_index() for s, g in frame.groupby("series_id")}
    need = set()
    for run in records:
        for name in ("calibration_records.csv", "forecast_records.csv"):
            d = pd.read_csv(run / name, usecols=["timestamp", "target_timestamp", "series_id", "target"],
                            parse_dates=["timestamp", "target_timestamp"])
            for s, g in d.groupby("series_id"):
                truth = raw[int(s)].reindex(g["target_timestamp"]).to_numpy()
                np.testing.assert_allclose(truth, g["target"].to_numpy(), rtol=0, atol=1e-6)
                need.update((int(s), t) for t in g["timestamp"])
    keys = sorted(need)
    position = {s: {t: i for i, t in enumerate(series.index)} for s, series in raw.items()}

    def window(key):
        s, t = key
        i = position[s][t]
        part = raw[s].iloc[max(0, i - CONTEXT + 1): i + 1]
        assert part.index[-1] == t and np.isfinite(part.to_numpy()).all()
        return part.to_numpy(dtype=np.float32)

    return keys, window


def final_jobs():
    manifest = json.loads((ROOT / "results" / "v20_confirmation" / "manifest.json").read_text())
    for entry in manifest["periods"]:
        for dataset, (data_path, n_series) in manifest["files"].items():
            runs = sorted((ROOT / entry["records"]).glob(f"{dataset}_*_7{entry['origin']}"))
            runs = [r for r in runs if r.name.split("_")[2] == "7"]
            assert len(runs) == 3, (entry["name"], dataset, runs)
            yield f"{entry['name']}_{dataset}", runs, data_path, n_series


def run_trial(name):
    from confirm4_setup import CONFIRM4, FILES4
    dataset, (data_path, n_series) = "AUS", FILES4["AUS"]
    runs = [r for r in sorted(CONFIRM4.glob(f"{dataset}_*_7")) if r.name.split("_")[2] == "7"]
    keys, window = contexts_for(runs, data_path, n_series)
    keys = keys[:768]
    torch.cuda.set_per_process_memory_fraction(MEMORY_SHARE)
    results = []
    for batch in [int(b) for b in sys.argv[3:]] or (32, 128):
        started = time.time()
        predict = load_model(name, batch)
        loaded = time.time() - started
        predict([window(k) for k in keys[:batch]])  # warm-up, not timed
        torch.cuda.reset_peak_memory_stats()
        started, done = time.time(), 0
        for first in range(0, len(keys), batch):
            out = predict([window(k) for k in keys[first:first + batch]])
            assert out.shape[1] == STEPS and np.isfinite(out).all()
            done += len(out)
        seconds = time.time() - started
        temp = read_temperature()
        results.append(dict(model=name, batch=batch, load_seconds=round(loaded, 1), windows=done,
                            seconds=round(seconds, 1), windows_per_second=round(done / seconds, 1),
                            peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                            gpu_c=temp["gpu_c"], cpu_c=temp["cpu_c"]))
        print(json.dumps(results[-1]), flush=True)
        del predict
        torch.cuda.empty_cache()
    (OUT / f"trial_{name}.json").write_text(json.dumps(results, indent=2))


def run_full(name, batch):
    folder = OUT / "forecasts"
    folder.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(MEMORY_SHARE)
    predict = load_model(name, batch)
    for label, runs, data_path, n_series in final_jobs():
        target = folder / f"{name}_{label}.csv"
        if target.exists():
            print(f"{label}: already done", flush=True)
            continue
        keys, window = contexts_for(runs, data_path, n_series)
        started, rows = time.time(), []
        for count, first in enumerate(range(0, len(keys), batch)):
            if count % 20 == 0:
                cool(f"{name} {label}")
            chunk = keys[first:first + batch]
            out = predict([window(k) for k in chunk])
            assert np.isfinite(out).all()
            rows += [dict(series_id=s, timestamp=t, **{f"q50_{h}": float(out[j, h - 1]) for h in HORIZONS})
                     for j, (s, t) in enumerate(chunk)]
        pd.DataFrame(rows).to_csv(target.with_suffix(".part"), index=False)
        target.with_suffix(".part").replace(target)
        print(f"{label}: {len(keys)} windows in {time.time() - started:.0f} s", flush=True)
    print(f"{name} FINISHED", flush=True)


if __name__ == "__main__":
    mode, model_name = sys.argv[1], sys.argv[2]
    assert mode in ("trial", "full", "count") and model_name in ("chronos2", "timesfm")
    if mode == "count":
        total = 0
        for label, runs, data_path, n_series in final_jobs():
            keys, _ = contexts_for(runs, data_path, n_series)
            total += len(keys)
            print(label, len(keys), flush=True)
        print("TOTAL", total)
    elif mode == "trial":
        run_trial(model_name)
    else:
        run_full(model_name, int(sys.argv[3]))
