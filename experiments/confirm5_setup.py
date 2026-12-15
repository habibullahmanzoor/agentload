"""Fifth test data. Every pick is drawn with seed 20261201, stated to the user before the draw.

Four back-to-back 90-day test periods per source (p1 is the earliest).
  AUS  4 consecutive periods from the run of 10 never-used periods ending Aug 2004 to Nov 2006
  UCI  6 clients never used before; periods end at 2014-12-31 and every 90 days before it
  EUR  6 national loads not used in test 4; periods end at 2019-09-30 and every 90 days before it
For training the four periods are stored as two blocks of two ('early' = p1, p2; 'late' = p3, p4),
so the training code of test 4 runs unchanged.
Run once with:  python -I confirm5_setup.py   (it reads the downloaded files)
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

from confirm4_setup import AUS_FREE_ENDS, EUR_POOL, OPSD, SPAN_HOURS  # noqa: E402
from confirm_setup import CALIB_DAYS, FILES, SOURCE_UCI, TEST_DAYS  # noqa: E402
import opsd_convert  # noqa: E402

SEED = 20261201
CONFIRM5 = ROOT / "results" / "v9_confirm"
DATA = ROOT / "data" / "confirm5"
AUS_RUN = AUS_FREE_ENDS[:10]  # 2004-08-14 ... 2006-11-02, each 90 days apart


def back_from(last):
    """Four period ends, 90 days apart, finishing at `last` (earliest first)."""
    return [str((pd.Timestamp(last) - pd.Timedelta(days=TEST_DAYS * k)).date()) for k in (3, 2, 1, 0)]


UCI_ENDS = back_from("2014-12-31")
EUR_ENDS = back_from("2019-09-30")
FILES5 = {"AUS": FILES["AUS"], "UCI": ("confirm5/electricityloaddiagrams20112014_confirm5.zip", 6),
          "EUR": ("confirm5/opsd_load_6countries_test5.tsf", 6)}
# block -> origin tag used by the (unchanged) training code -> period name
BLOCKS = {"early": {"_earlier": "p1", "": "p2"}, "late": {"_earlier": "p3", "": "p4"}}


def spec_of_data():
    return json.loads((DATA / "confirm5_data.json").read_text())


def window_for(end):
    end = pd.Timestamp(end)
    test_start = end - pd.Timedelta(days=TEST_DAYS)
    calib_start = test_start - pd.Timedelta(days=CALIB_DAYS)
    return dict(end=str(end), calib_start=str(calib_start), test_start=str(test_start), n_hours=SPAN_HOURS)


def window5(dataset, block, origin):
    period = BLOCKS[block][origin]
    return window_for(spec_of_data()["test_ends"][dataset][int(period[1]) - 1])


def draw_aus(rng):
    days = np.diff(pd.to_datetime(AUS_RUN)).astype("timedelta64[D]").astype(int)
    assert len(AUS_RUN) == 10 and (days == TEST_DAYS).all()
    start = int(rng.integers(len(AUS_RUN) - 3))
    return AUS_RUN[start:start + 4]


def draw_uci(rng):
    used = set()
    for folder, name in [("confirm", "confirm_data.json"), ("confirm2", "confirm2_data.json"),
                         ("confirm3", "confirm3_data.json"), ("confirm4", "confirm4_data.json")]:
        used |= set(json.loads((ROOT / "data" / folder / name).read_text())["uci_clients"])
    with zipfile.ZipFile(SOURCE_UCI) as zf:
        name = [n for n in zf.namelist() if n.lower().endswith("ld2011_2014.txt")][0]
        with zf.open(name) as handle:
            wide = pd.read_csv(handle, sep=";", decimal=",")
    stamp = pd.to_datetime(wide.iloc[:, 0])
    first = pd.Timestamp(UCI_ENDS[0]) - pd.Timedelta(hours=SPAN_HOURS)
    span = (stamp > first) & (stamp <= pd.Timestamp(UCI_ENDS[-1]) + pd.Timedelta(days=1))
    hourly = wide.loc[span].iloc[:, 1:].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    hourly = hourly.groupby((stamp[span] - pd.Timedelta(seconds=1)).dt.floor("h")).mean()
    zero_share = (hourly == 0).mean()
    # the first six columns were used in development
    eligible = [c for c in list(wide.columns[1:])[6:] if c not in used and zero_share[c] < 0.01]
    chosen = sorted(rng.choice(eligible, size=6, replace=False).tolist())
    assert not set(chosen) & used
    buffer = io.StringIO()
    wide[[wide.columns[0], *chosen]].to_csv(buffer, sep=";", decimal=",", index=False)
    with zipfile.ZipFile(DATA / "electricityloaddiagrams20112014_confirm5.zip", "w", zipfile.ZIP_DEFLATED) as out:
        out.writestr("LD2011_2014.txt", buffer.getvalue())
    return eligible, chosen


def draw_eur(rng):
    used = set(json.loads((ROOT / "data" / "confirm4" / "confirm4_data.json").read_text())["eur_countries"])
    pool = [c for c in EUR_POOL if c not in used]
    source = opsd_convert.read_source(OPSD, pool)
    # Same data-quality rule as test 4: no missing hour inside any test period.
    eligible, gaps = [], {}
    for country in pool:
        series = source[country]
        scored = sum(int(series.loc[pd.Timestamp(e) - pd.Timedelta(days=TEST_DAYS):
                                    pd.Timestamp(e) + pd.Timedelta(days=1)].isna().sum()) for e in EUR_ENDS)
        gaps[country] = int(series.isna().sum())
        if scored == 0:
            eligible.append(country)
    assert len(eligible) >= 6, f"only {len(eligible)} eligible countries"
    chosen = sorted(rng.choice(eligible, size=6, replace=False).tolist())
    opsd_convert.write_tsf(source[chosen], DATA / "opsd_load_6countries_test5.tsf")
    return pool, eligible, chosen, {c: gaps[c] for c in chosen}


def main():
    assert not (DATA / "confirm5_data.json").exists(), "already drawn; a second draw is not allowed"
    DATA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    aus = draw_aus(rng)
    uci_eligible, uci = draw_uci(rng)
    eur_pool, eur_eligible, eur, eur_gaps = draw_eur(rng)
    spec = dict(seed=SEED, test_ends=dict(AUS=aus, UCI=UCI_ENDS, EUR=EUR_ENDS),
                uci_eligible=len(uci_eligible), uci_clients=uci, eur_pool=eur_pool, eur_eligible=eur_eligible,
                eur_countries=eur, eur_filled_hours_2015_2019=eur_gaps)
    spec["windows"] = {f"{d}_p{i + 1}": window_for(e) for d, ends in spec["test_ends"].items()
                       for i, e in enumerate(ends)}
    (DATA / "confirm5_data.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(json.dumps(spec, indent=2))


if __name__ == "__main__":
    main()
