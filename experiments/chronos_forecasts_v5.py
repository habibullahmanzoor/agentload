"""Chronos-Bolt forecasts for every (dataset, series, issue time) in the v4 runs.

Each forecast sees only the 2048 hourly loads up to and including the issue time.
Raw data are first checked against the v4 targets so the alignment is exact.
Run with the isolated environment:  .venv_chronos\\Scripts\\python.exe
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(USE_TF="0", USE_TORCH="1", HF_HOME=str(ROOT / "models" / "hf_cache"),
                  HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_OFFLINE="1")

import json
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import agentic_load_forecasting_simulation as sim  # noqa: E402
from run_v4 import DATASETS  # noqa: E402
from chronos import BaseChronosPipeline  # noqa: E402

OUT = ROOT / "results" / "v5_dev"
MODEL = "amazon/chronos-bolt-base"
CONTEXT = 2048
HORIZONS = (1, 24, 168)


def raw_series(dataset):
    filename, n_series, _, _ = DATASETS[dataset]
    config = sim.SimulationConfig(dataset="real", data_path=str(ROOT / "data" / filename), n_series=n_series,
                                  window_end="2100-01-01")
    frame = sim.load_real_electricity_dataset(config)
    return {int(s): g.set_index("timestamp")["load"].sort_index() for s, g in frame.groupby("series_id")}


def needed_contexts(dataset, raw):
    """Unique issue times per series, with the longest lead any v4 block needs; verifies alignment."""
    need = {}
    for horizon in HORIZONS:
        for suffix in ("", "_earlier"):
            run = ROOT / "results" / "v4" / f"{dataset}_{horizon:03d}_7{suffix}"
            for name in ("calibration_records.csv", "forecast_records.csv"):
                d = pd.read_csv(run / name, usecols=["timestamp", "target_timestamp", "series_id", "target"],
                                parse_dates=["timestamp", "target_timestamp"])
                for s, g in d.groupby("series_id"):
                    truth = raw[int(s)].reindex(g["target_timestamp"]).to_numpy()
                    np.testing.assert_allclose(truth, g["target"].to_numpy(), rtol=0, atol=1e-6)
                    for t in g["timestamp"]:
                        key = (int(s), t)
                        need[key] = max(need.get(key, 0), horizon)
    return need


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = BaseChronosPipeline.from_pretrained(MODEL, device_map=device, torch_dtype=torch.float32)
    snapshot = next((ROOT / "models" / "hf_cache" / "hub" / f"models--{MODEL.replace('/', '--')}" / "snapshots").iterdir())
    for dataset in DATASETS:
        target = OUT / f"chronos_{dataset}.csv"
        if target.exists():
            continue
        raw = raw_series(dataset)
        need = needed_contexts(dataset, raw)
        print(f"{dataset}: alignment verified; {len(need)} contexts, "
              f"{sum(v == 168 for v in need.values())} need 168 steps", flush=True)
        positions = {s: {t: i for i, t in enumerate(series.index)} for s, series in raw.items()}
        rows, start = [], time.time()
        for steps, batch in ((168, 24), (24, 192)):
            keys = sorted(k for k, v in need.items() if (v == 168) == (steps == 168))
            for first in range(0, len(keys), batch):
                chunk = keys[first:first + batch]
                contexts = []
                for s, t in chunk:
                    i = positions[s][t]
                    window = raw[s].iloc[max(0, i - CONTEXT + 1): i + 1]
                    assert window.index[-1] == t
                    contexts.append(torch.tensor(window.to_numpy(), dtype=torch.float32))
                quantiles, _ = pipeline.predict_quantiles(inputs=contexts, prediction_length=steps,
                                                          quantile_levels=[0.1, 0.5, 0.9])
                q = quantiles.cpu().numpy()
                for j, (s, t) in enumerate(chunk):
                    row = dict(series_id=s, timestamp=t)
                    for h in HORIZONS:
                        if h <= steps:
                            row.update({f"q10_{h}": q[j, h - 1, 0], f"q50_{h}": q[j, h - 1, 1],
                                        f"q90_{h}": q[j, h - 1, 2]})
                    rows.append(row)
                if (first // batch) % 50 == 0:
                    print(f"  {dataset} steps={steps}: {first + len(chunk)}/{len(keys)} "
                          f"({time.time() - start:.0f}s)", flush=True)
        pd.DataFrame(rows).sort_values(["series_id", "timestamp"]).to_csv(target, index=False)
        print(f"{dataset} done in {time.time() - start:.0f}s", flush=True)
    meta = dict(model=MODEL, snapshot=snapshot.name, context=CONTEXT, device=device, torch=torch.__version__)
    (OUT / "chronos_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("CHRONOS FINISHED", flush=True)


if __name__ == "__main__":
    main()
