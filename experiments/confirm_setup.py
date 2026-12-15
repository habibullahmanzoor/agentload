"""Fixed definition of the confirmation data (written before any confirmation result).

UCI: 6 clients drawn with seed 20261127 from all clients that are (a) not among the
first six used in development and (b) have fewer than 1% zero hours in 2011-2013.
Windows: 90 test days, preceded by 90 calibration days and about 2 years of training;
all leads share the same calibration and test start times.
"""
from pathlib import Path
import io
import json
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import agentic_load_forecasting_simulation as sim  # noqa: E402

CONFIRM = ROOT / "results" / "v5_confirm"
DATA = ROOT / "data" / "confirm"
UCI_FILE = DATA / "electricityloaddiagrams20112014_confirm.zip"
SOURCE_UCI = ROOT / "data" / "electricityloaddiagrams20112014.zip"
UCI_SEED = 20261127
ENDS = {"AUS": ("2011-06-30 00:00", "2012-12-31 00:00"),   # (earlier, later)
        "UCI": ("2013-06-30 00:00", "2013-12-31 00:00"),
        "GEF": ("2007-12-31 00:00", "2010-09-30 00:00")}
FILES = {"AUS": ("australian_electricity_demand_dataset.zip", 5),
         "UCI": ("confirm/electricityloaddiagrams20112014_confirm.zip", 6),
         "GEF": ("gefcom2014_l1_train.csv", 1)}
TEST_DAYS = CALIB_DAYS = 90
TRAIN_DAYS, WARMUP_DAYS = 730, 45


def window(dataset, origin):
    end = pd.Timestamp(ENDS[dataset][0 if origin == "_earlier" else 1])
    test_start = end - pd.Timedelta(days=TEST_DAYS)
    calib_start = test_start - pd.Timedelta(days=CALIB_DAYS)
    hours = 24 * (TRAIN_DAYS + CALIB_DAYS + TEST_DAYS + WARMUP_DAYS)
    return dict(end=str(end), calib_start=str(calib_start), test_start=str(test_start), n_hours=hours)


def draw_uci():
    with zipfile.ZipFile(SOURCE_UCI) as zf:
        name = [n for n in zf.namelist() if n.lower().endswith("ld2011_2014.txt")][0]
        with zf.open(name) as handle:
            wide = pd.read_csv(handle, sep=";", decimal=",")
    stamp = pd.to_datetime(wide.iloc[:, 0])
    span = (stamp > "2011-01-01") & (stamp <= "2014-01-01")
    hourly = wide.loc[span].iloc[:, 1:].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    hourly = hourly.groupby((stamp[span] - pd.Timedelta(seconds=1)).dt.floor("h")).mean()
    zero_share = (hourly == 0).mean()
    columns = list(wide.columns[1:])
    eligible = [c for c in columns[6:] if zero_share[c] < 0.01]
    chosen = sorted(np.random.default_rng(UCI_SEED).choice(eligible, size=6, replace=False).tolist())
    DATA.mkdir(parents=True, exist_ok=True)
    subset = wide[[wide.columns[0], *chosen]]
    buffer = io.StringIO()
    subset.to_csv(buffer, sep=";", decimal=",", index=False)
    with zipfile.ZipFile(UCI_FILE, "w", zipfile.ZIP_DEFLATED) as out:
        out.writestr("LD2011_2014.txt", buffer.getvalue())
    return eligible, chosen


if __name__ == "__main__":
    eligible, chosen = draw_uci()
    spec = dict(uci_seed=UCI_SEED, uci_eligible=len(eligible), uci_clients=chosen,
                windows={f"{d}{o or '_later'}": window(d, o) for d in ENDS for o in ("", "_earlier")})
    (DATA / "confirm_data.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(json.dumps(spec, indent=2))
    frame = sim.load_real_electricity_dataset(sim.SimulationConfig(
        dataset="real", data_path=str(UCI_FILE), n_series=6, window_end="2100-01-01"))
    print("UCI confirm file loads:", frame.series_name.unique().tolist())
