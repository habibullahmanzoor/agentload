"""Chronos-Bolt forecasts for any record set. Run with .venv_chronos. v8 = v5 plus the EUR source.

usage: chronos_generic_v5.py <records_dir> <out_dir> <dataset>=<data file path> ...
Every forecast sees only loads up to and including its issue time; raw data are
checked against the record targets first.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(USE_TF="0", USE_TORCH="1", HF_HOME=str(ROOT / "models" / "hf_cache"),
                  HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_OFFLINE="1")

import json
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(ROOT))
import agentic_load_forecasting_simulation as sim  # noqa: E402
from chronos import BaseChronosPipeline  # noqa: E402

MODEL = "amazon/chronos-bolt-base"
CONTEXT = 2048
HORIZONS = (1, 24, 168)
SERIES = {"AUS": 5, "UCI": 6, "GEF": 1, "EUR": int(os.environ.get("N_EUR_SERIES", "6"))}


def main(records, out, files):
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = BaseChronosPipeline.from_pretrained(MODEL, device_map=device, torch_dtype=torch.float32)
    for dataset, data_path in files.items():
        frame = sim.load_real_electricity_dataset(sim.SimulationConfig(
            dataset="real", data_path=data_path, n_series=SERIES[dataset], window_end="2100-01-01"))
        raw = {int(s): g.set_index("timestamp")["load"].sort_index() for s, g in frame.groupby("series_id")}
        need = {}
        runs = sorted(p.parent for p in records.glob(f"{dataset}_*/run_summary.json"))
        assert runs, f"no records for {dataset}"
        for run in runs:
            horizon = int(run.name.split("_")[1])
            for name in ("calibration_records.csv", "forecast_records.csv"):
                d = pd.read_csv(run / name, usecols=["timestamp", "target_timestamp", "series_id", "target"],
                                parse_dates=["timestamp", "target_timestamp"])
                for s, g in d.groupby("series_id"):
                    truth = raw[int(s)].reindex(g["target_timestamp"]).to_numpy()
                    np.testing.assert_allclose(truth, g["target"].to_numpy(), rtol=0, atol=1e-6)
                    for t in g["timestamp"]:
                        key = (int(s), t)
                        need[key] = max(need.get(key, 0), horizon)
        print(f"{dataset}: alignment verified; {len(need)} contexts", flush=True)
        position = {s: {t: i for i, t in enumerate(series.index)} for s, series in raw.items()}
        rows = []
        for steps, batch in ((168, 24), (24, 192)):
            keys = sorted(k for k, v in need.items() if (v == 168) == (steps == 168))
            for first in range(0, len(keys), batch):
                chunk = keys[first:first + batch]
                contexts = []
                for s, t in chunk:
                    i = position[s][t]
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
        pd.DataFrame(rows).sort_values(["series_id", "timestamp"]).to_csv(out / f"chronos_{dataset}.csv",
                                                                         index=False)
        print(f"{dataset} done", flush=True)
    (out / "chronos_meta.json").write_text(json.dumps(dict(model=MODEL, context=CONTEXT, device=device)),
                                           encoding="utf-8")
    print("CHRONOS FINISHED", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(),
         dict(item.split("=", 1) for item in sys.argv[3:]))
