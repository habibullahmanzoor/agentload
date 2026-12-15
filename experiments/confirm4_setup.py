"""Fourth test data. Every pick is drawn with seed 20261130, stated to the user before the draw.

  AUS  2 of the 28 non-overlapping 90-day test periods that no earlier run used for test or calibration
  UCI  6 clients never used before; tests end 2013-09-30 and 2014-06-30
  EUR  6 national loads (Open Power System Data; replaces GEFCom, which has no unused period);
       tests end 2018-06-30 and 2019-09-30
Run with:  python -I confirm4_setup.py   (it reads the downloaded files)
"""
from pathlib import Path
import io
import json
import site
import sys
import zipfile

site.addsitedir(site.getusersitepackages())
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from confirm_setup import CALIB_DAYS, FILES, SOURCE_UCI, TEST_DAYS, TRAIN_DAYS, WARMUP_DAYS  # noqa: E402
import opsd_convert  # noqa: E402

SEED = 20261130
CONFIRM4 = ROOT / "results" / "v8_confirm"
DATA = ROOT / "data" / "confirm4"
OPSD = ROOT / "data" / "opsd_2020-10-06" / "time_series_60min_singleindex.csv"
SPAN_HOURS = 24 * (TRAIN_DAYS + CALIB_DAYS + TEST_DAYS + WARMUP_DAYS)
# From the inventory of all saved runs (scan of every results folder, 2026-11-28).
AUS_FREE_ENDS = """2004-08-14 2004-11-12 2005-02-10 2005-05-11 2005-08-09 2005-11-07 2006-02-05 2006-05-06
2006-08-04 2006-11-02 2007-09-28 2007-12-27 2008-09-28 2008-12-27 2009-03-27 2009-06-25 2010-03-31
2010-06-29 2010-09-27 2010-12-26 2011-09-28 2011-12-27 2012-03-26 2012-06-24 2013-09-28 2013-12-27
2014-03-27 2014-06-25""".split()
UCI_ENDS = ("2013-09-30", "2014-06-30")
EUR_ENDS = ("2018-06-30", "2019-09-30")
# Whole countries with complete data in the quality check; ES (Spanish load is in Chronos's training
# corpus) and PT (kept apart from the UCI Portuguese source) are excluded.
EUR_POOL = "AT BE BG CH DE DK EE FI FR GR HR HU IE IT LV NL PL SI SK".split()
FILES4 = {"AUS": FILES["AUS"], "UCI": ("confirm4/electricityloaddiagrams20112014_confirm4.zip", 6),
          "EUR": ("confirm4/opsd_load_6countries.tsf", 6)}


def ends4():
    """{dataset: (earlier end, later end)} as drawn."""
    spec = json.loads((DATA / "confirm4_data.json").read_text())
    return {d: tuple(v) for d, v in spec["test_ends"].items()}


def window4(dataset, origin):
    end = pd.Timestamp(ends4()[dataset][0 if origin == "_earlier" else 1])
    test_start = end - pd.Timedelta(days=TEST_DAYS)
    calib_start = test_start - pd.Timedelta(days=CALIB_DAYS)
    return dict(end=str(end), calib_start=str(calib_start), test_start=str(test_start), n_hours=SPAN_HOURS)


def draw_aus(rng):
    return sorted(rng.choice(AUS_FREE_ENDS, size=2, replace=False).tolist())


def draw_uci(rng):
    used = set()
    for folder, name in [("confirm", "confirm_data.json"), ("confirm2", "confirm2_data.json"),
                         ("confirm3", "confirm3_data.json")]:
        used |= set(json.loads((ROOT / "data" / folder / name).read_text())["uci_clients"])
    with zipfile.ZipFile(SOURCE_UCI) as zf:
        name = [n for n in zf.namelist() if n.lower().endswith("ld2011_2014.txt")][0]
        with zf.open(name) as handle:
            wide = pd.read_csv(handle, sep=";", decimal=",")
    stamp = pd.to_datetime(wide.iloc[:, 0])
    first = pd.Timestamp(UCI_ENDS[0]) - pd.Timedelta(hours=SPAN_HOURS)
    span = (stamp > first) & (stamp <= pd.Timestamp(UCI_ENDS[1]) + pd.Timedelta(days=1))
    hourly = wide.loc[span].iloc[:, 1:].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    hourly = hourly.groupby((stamp[span] - pd.Timedelta(seconds=1)).dt.floor("h")).mean()
    zero_share = (hourly == 0).mean()
    eligible = [c for c in list(wide.columns[1:])[6:] if c not in used and zero_share[c] < 0.01]
    chosen = sorted(rng.choice(eligible, size=6, replace=False).tolist())
    DATA.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    wide[[wide.columns[0], *chosen]].to_csv(buffer, sep=";", decimal=",", index=False)
    with zipfile.ZipFile(DATA / "electricityloaddiagrams20112014_confirm4.zip", "w", zipfile.ZIP_DEFLATED) as out:
        out.writestr("LD2011_2014.txt", buffer.getvalue())
    return eligible, chosen, used


def draw_eur(rng):
    source = opsd_convert.read_source(OPSD, EUR_POOL)
    # Data-quality rule: no missing hour inside either test window (so no filled value is ever scored).
    eligible, gaps = [], {}
    for country in EUR_POOL:
        series = source[country]
        scored = sum(int(series.loc[pd.Timestamp(e) - pd.Timedelta(days=TEST_DAYS):
                                    pd.Timestamp(e) + pd.Timedelta(days=1)].isna().sum()) for e in EUR_ENDS)
        gaps[country] = int(series.isna().sum())
        if scored == 0:
            eligible.append(country)
    chosen = sorted(rng.choice(eligible, size=6, replace=False).tolist())
    opsd_convert.write_tsf(source[chosen], DATA / "opsd_load_6countries.tsf")
    return eligible, chosen, {c: gaps[c] for c in chosen}


def main():
    assert not (DATA / "confirm4_data.json").exists(), "already drawn; a second draw is not allowed"
    DATA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    aus = draw_aus(rng)
    uci_eligible, uci, used = draw_uci(rng)
    eur_eligible, eur, eur_gaps = draw_eur(rng)
    assert not set(uci) & used
    spec = dict(seed=SEED, test_ends=dict(AUS=aus, UCI=list(UCI_ENDS), EUR=list(EUR_ENDS)),
                uci_eligible=len(uci_eligible), uci_clients=uci, eur_pool=EUR_POOL, eur_eligible=eur_eligible,
                eur_countries=eur, eur_filled_hours_2015_2019=eur_gaps)
    (DATA / "confirm4_data.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    spec["windows"] = {f"{d}{o or '_later'}": window4(d, o) for d in FILES4 for o in ("", "_earlier")}
    (DATA / "confirm4_data.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(json.dumps(spec, indent=2))


if __name__ == "__main__":
    main()
