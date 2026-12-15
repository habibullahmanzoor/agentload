"""Final confirmation data (written before any final result).

No block here was used as test or calibration data in any earlier step.
UCI: 6 more clients, drawn with seed 20261128 from clients outside both earlier
draws with fewer than 1% zero hours in 2012-2014.
"""
from pathlib import Path
import io
import json
import zipfile

import numpy as np
import pandas as pd

from confirm_setup import CALIB_DAYS, FILES, ROOT, SOURCE_UCI, TEST_DAYS, TRAIN_DAYS, WARMUP_DAYS

CONFIRM2 = ROOT / "results" / "v6_confirm"
DATA = ROOT / "data" / "confirm2"
UCI_SEED = 20261128
ENDS2 = {"AUS": ("2007-06-30 00:00", "2008-06-30 00:00"),
         "UCI": ("2014-06-30 00:00", "2014-12-31 00:00"),
         "GEF": ("2008-06-30 00:00", "2010-03-31 00:00")}
FILES2 = dict(FILES, UCI=("confirm2/electricityloaddiagrams20112014_confirm2.zip", 6))


def window2(dataset, origin):
    end = pd.Timestamp(ENDS2[dataset][0 if origin == "_earlier" else 1])
    test_start = end - pd.Timedelta(days=TEST_DAYS)
    calib_start = test_start - pd.Timedelta(days=CALIB_DAYS)
    hours = 24 * (TRAIN_DAYS + CALIB_DAYS + TEST_DAYS + WARMUP_DAYS)
    return dict(end=str(end), calib_start=str(calib_start), test_start=str(test_start), n_hours=hours)


def draw_uci2():
    used = set(json.loads((ROOT / "data" / "confirm" / "confirm_data.json").read_text())["uci_clients"])
    with zipfile.ZipFile(SOURCE_UCI) as zf:
        name = [n for n in zf.namelist() if n.lower().endswith("ld2011_2014.txt")][0]
        with zf.open(name) as handle:
            wide = pd.read_csv(handle, sep=";", decimal=",")
    stamp = pd.to_datetime(wide.iloc[:, 0])
    span = (stamp > "2012-01-01") & (stamp <= "2015-01-01")
    hourly = wide.loc[span].iloc[:, 1:].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    hourly = hourly.groupby((stamp[span] - pd.Timedelta(seconds=1)).dt.floor("h")).mean()
    zero_share = (hourly == 0).mean()
    eligible = [c for c in list(wide.columns[1:])[6:] if c not in used and zero_share[c] < 0.01]
    chosen = sorted(np.random.default_rng(UCI_SEED).choice(eligible, size=6, replace=False).tolist())
    DATA.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    wide[[wide.columns[0], *chosen]].to_csv(buffer, sep=";", decimal=",", index=False)
    with zipfile.ZipFile(DATA / "electricityloaddiagrams20112014_confirm2.zip", "w", zipfile.ZIP_DEFLATED) as out:
        out.writestr("LD2011_2014.txt", buffer.getvalue())
    return eligible, chosen, used


if __name__ == "__main__":
    eligible, chosen, used = draw_uci2()
    assert not set(chosen) & used
    spec = dict(uci_seed=UCI_SEED, uci_eligible=len(eligible), uci_clients=chosen,
                windows={f"{d}{o or '_later'}": window2(d, o) for d in ENDS2 for o in ("", "_earlier")})
    (DATA / "confirm2_data.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(json.dumps(spec, indent=2))
