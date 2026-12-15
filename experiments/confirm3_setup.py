"""Third and final test data (written before any result on it).

No TEST period here was ever a test or calibration period for the same series.
UCI: 6 more clients, drawn with seed 20261129 from clients in none of the three earlier
draws with fewer than 1% zero hours over the whole span these windows use.
"""
import io
import json
import zipfile

import numpy as np
import pandas as pd

from confirm_setup import CALIB_DAYS, FILES, ROOT, SOURCE_UCI, TEST_DAYS, TRAIN_DAYS, WARMUP_DAYS

CONFIRM3 = ROOT / "results" / "v7_confirm"
DATA = ROOT / "data" / "confirm3"
UCI_SEED = 20261129
ENDS3 = {"AUS": ("2009-12-31 00:00", "2013-06-30 00:00"),   # (earlier, later)
         "UCI": ("2014-03-31 00:00", "2014-09-30 00:00"),
         "GEF": ("2008-12-31 00:00", "2009-08-28 00:00")}
FILES3 = dict(FILES, UCI=("confirm3/electricityloaddiagrams20112014_confirm3.zip", 6))
SPAN_HOURS = 24 * (TRAIN_DAYS + CALIB_DAYS + TEST_DAYS + WARMUP_DAYS)


def window3(dataset, origin):
    end = pd.Timestamp(ENDS3[dataset][0 if origin == "_earlier" else 1])
    test_start = end - pd.Timedelta(days=TEST_DAYS)
    calib_start = test_start - pd.Timedelta(days=CALIB_DAYS)
    return dict(end=str(end), calib_start=str(calib_start), test_start=str(test_start), n_hours=SPAN_HOURS)


def draw_uci3():
    used = set()
    for folder, name in [("confirm", "confirm_data.json"), ("confirm2", "confirm2_data.json")]:
        used |= set(json.loads((ROOT / "data" / folder / name).read_text())["uci_clients"])
    with zipfile.ZipFile(SOURCE_UCI) as zf:
        name = [n for n in zf.namelist() if n.lower().endswith("ld2011_2014.txt")][0]
        with zf.open(name) as handle:
            wide = pd.read_csv(handle, sep=";", decimal=",")
    stamp = pd.to_datetime(wide.iloc[:, 0])
    first = pd.Timestamp(ENDS3["UCI"][0]) - pd.Timedelta(hours=SPAN_HOURS)
    span = (stamp > first) & (stamp <= pd.Timestamp(ENDS3["UCI"][1]) + pd.Timedelta(days=1))
    hourly = wide.loc[span].iloc[:, 1:].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    hourly = hourly.groupby((stamp[span] - pd.Timedelta(seconds=1)).dt.floor("h")).mean()
    zero_share = (hourly == 0).mean()
    # The first six columns were the development clients of v4.
    eligible = [c for c in list(wide.columns[1:])[6:] if c not in used and zero_share[c] < 0.01]
    chosen = sorted(np.random.default_rng(UCI_SEED).choice(eligible, size=6, replace=False).tolist())
    DATA.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    wide[[wide.columns[0], *chosen]].to_csv(buffer, sep=";", decimal=",", index=False)
    with zipfile.ZipFile(DATA / "electricityloaddiagrams20112014_confirm3.zip", "w", zipfile.ZIP_DEFLATED) as out:
        out.writestr("LD2011_2014.txt", buffer.getvalue())
    return eligible, chosen, used


if __name__ == "__main__":
    eligible, chosen, used = draw_uci3()
    assert not set(chosen) & used
    spec = dict(uci_seed=UCI_SEED, uci_eligible=len(eligible), uci_clients=chosen, previously_drawn=sorted(used),
                windows={f"{d}{o or '_later'}": window3(d, o) for d in ENDS3 for o in ("", "_earlier")})
    (DATA / "confirm3_data.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(json.dumps(spec, indent=2))
