"""v8 = extra_experts_v5.py plus a holiday calendar per country for the EUR source; nothing else differs.

Two new expert agents: a holiday-aware naive forecast and a global LightGBM model.

Settings fixed before any result. Both use only information available at issue time;
public-holiday calendars for the target day are known in advance. LightGBM is trained
on the training split of the same window, with early stopping on calibration MAE.

usage: extra_experts_v5.py <records_dir> <out_dir> <dataset>=<data file under data/>:<n_series> ...
"""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pydeps"))
sys.path.insert(0, str(ROOT))
import holidays  # noqa: E402
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import agentic_load_forecasting_simulation as sim  # noqa: E402

AUS_STATES = {"T1_NSW": "NSW", "T2_VIC": "VIC", "T3_QUN": "QLD", "T4_SA": "SA", "T5_TAS": "TAS"}
FEATURES = [
    "series_id", "future_hour", "future_dayofweek", "future_dayofyear", "future_month", "future_weekofyear",
    "future_hour_of_week", "future_is_weekend", "future_sin_dayofyear", "future_cos_dayofyear",
    "future_sin_month", "future_cos_month", "current_load_norm", "lag_1_norm", "lag_2_norm", "lag_3_norm",
    "lag_6_norm", "lag_12_norm", "lag_23_norm", "lag_24_norm", "lag_25_norm", "lag_48_norm", "lag_72_norm",
    "lag_96_norm", "lag_167_norm", "lag_168_norm", "lag_169_norm", "lag_336_norm", "lag_504_norm",
    "lag_720_norm", "aligned_day_norm", "aligned_2day_norm", "aligned_week_norm", "aligned_2week_norm",
    "aligned_4week_norm", "rolling_mean_6_norm", "rolling_std_6_norm", "rolling_mean_12_norm",
    "rolling_mean_24_norm", "rolling_std_24_norm", "rolling_mean_168_norm", "rolling_std_168_norm",
    "rolling_mean_336_norm", "rolling_mean_720_norm", "rolling_median_24_norm", "rolling_median_168_norm",
    "level_delta", "level_ratio", "weekly_ratio", "daily_ratio", "volatility_ratio", "diff_24_norm",
    "diff_168_norm", "daily_change_norm", "weekly_change_norm", "temperature", "temp_roll_168", "temp_anomaly",
    "temp_anomaly_long", "sin_hour", "cos_hour",
]
HOLIDAY_FEATURES = ["hol_target", "hol_target_prev", "hol_target_next", "hol_issue", "hol_week_before",
                    "hol_day_before"]
PARAMS = dict(objective="mae", learning_rate=0.03, num_leaves=63, min_data_in_leaf=50, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, seed=7, deterministic=True,
              force_row_wise=True, num_threads=4, verbosity=-1)


def holiday_days(dataset, names, years):
    """{series_name: set of public-holiday dates}."""
    out = {}
    for name in names:
        if dataset == "AUS":
            calendar = holidays.country_holidays("AU", subdiv=AUS_STATES[name], years=years)
        elif dataset == "UCI":
            calendar = holidays.country_holidays("PT", years=years)
        elif dataset == "EUR":  # series name is the ISO country code
            calendar = holidays.country_holidays(name, years=years)
        else:  # GEFCom2014 zone is anonymised: US federal holidays
            calendar = holidays.country_holidays("US", years=years)
        out[name] = set(calendar.keys())
    return out


def add_holiday_features(frame, calendar):
    stamps = {"hol_target": frame["target_timestamp"], "hol_issue": frame["timestamp"],
              "hol_target_prev": frame["target_timestamp"] - pd.Timedelta(days=1),
              "hol_target_next": frame["target_timestamp"] + pd.Timedelta(days=1),
              "hol_week_before": frame["target_timestamp"] - pd.Timedelta(days=7),
              "hol_day_before": frame["target_timestamp"] - pd.Timedelta(days=2)}
    names = frame["series_name"].to_numpy()
    for column, values in stamps.items():
        days = values.dt.date.to_numpy()
        frame[column] = np.array([d in calendar[n] for d, n in zip(days, names)], dtype=np.int8)
    return frame


def holiday_naive(frame, load, calendar):
    """Same hour on the latest comparable day already observed at issue time.

    A holiday target copies the latest observed Sunday or holiday; a normal target
    copies the latest same weekday that was not a holiday.
    """
    out = np.full(len(frame), np.nan)
    names = frame["series_name"].to_numpy()
    series = frame["series_id"].to_numpy()
    issue = pd.DatetimeIndex(frame["timestamp"])
    target = pd.DatetimeIndex(frame["target_timestamp"])
    for i in range(len(frame)):
        days = calendar[names[i]]
        values = load[int(series[i])]
        target_holiday = target[i].date() in days
        for back in range(1, 71):
            candidate = target[i] - pd.Timedelta(days=back)
            if candidate > issue[i]:
                continue
            holiday = candidate.date() in days
            comparable = (holiday or candidate.dayofweek == 6) if target_holiday else (
                not holiday and candidate.dayofweek == target[i].dayofweek)
            if comparable:
                value = values.get(candidate, np.nan)
                if np.isfinite(value):
                    out[i] = value
                    break
    return out


def process(run, dataset, data_path, n_series, out_dir):
    horizon = int(run.name.split("_")[1])
    origin = "_earlier" if run.name.endswith("_earlier") else ""
    target = out_dir / f"{dataset}_{horizon:03d}{origin}.csv"
    if target.exists():
        return
    saved = json.loads((run / "run_summary.json").read_text())["config"]
    config = sim.SimulationConfig(**{k: v for k, v in saved.items() if k in sim.SimulationConfig.__dataclass_fields__})
    config.data_path, config.n_series, config.dataset = data_path, n_series, "real"
    raw = sim.load_real_electricity_dataset(config)
    if config.window_end:
        end = pd.Timestamp(config.window_end)
        raw = raw.loc[(raw["timestamp"] > end - pd.Timedelta(hours=config.n_hours))
                      & (raw["timestamp"] <= end)].reset_index(drop=True)
    features = sim.add_group_features(raw, config)
    if "series_name" not in features.columns:
        names = raw.drop_duplicates("series_id").set_index("series_id")["series_name"]
        features["series_name"] = features["series_id"].map(names)
    times = np.array(sorted(features["timestamp"].unique()))
    train_end, calib_end = times[int(len(times) * 0.55)], times[int(len(times) * 0.75)]
    if config.calib_start:
        train_end = np.datetime64(pd.Timestamp(config.calib_start), "ns")
        calib_end = np.datetime64(pd.Timestamp(config.test_start), "ns")
    years = list(range(features["timestamp"].min().year - 1, features["target_timestamp"].max().year + 2))
    calendar = holiday_days(dataset, features["series_name"].unique(), years)
    features = add_holiday_features(features, calendar)
    split = {
        "train": features[(features["timestamp"] < train_end) & (features["target_timestamp"] <= train_end)],
        "calib": features[(features["timestamp"] >= train_end) & (features["timestamp"] < calib_end)
                          & (features["target_timestamp"] <= calib_end)],
        "test": features[features["timestamp"] >= calib_end],
    }
    scales = sim.fit_series_scales(split["train"])
    split = {k: sim.add_scaled_columns(v.reset_index(drop=True), scales) for k, v in split.items()}
    keys = ["timestamp", "target_timestamp", "series_id", "target"]
    for part, name in [("calib", "calibration_records"), ("test", "forecast_records")]:
        saved_rows = pd.read_csv(run / f"{name}.csv", usecols=keys, parse_dates=keys[:2])
        merged = saved_rows.merge(split[part][keys], on=keys[:3], how="left", suffixes=("", "_new"))
        np.testing.assert_allclose(merged["target"], merged["target_new"], rtol=0, atol=1e-6)
    columns = FEATURES + HOLIDAY_FEATURES
    train, calib = split["train"], split["calib"]
    booster = lgb.train(PARAMS, lgb.Dataset(train[columns], train["target_norm"]), num_boost_round=3000,
                        valid_sets=[lgb.Dataset(calib[columns], calib["target_norm"])],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
    load = {int(s): g.set_index("timestamp")["load"] for s, g in raw.groupby("series_id")}
    rows = []
    for part in ("calib", "test"):
        frame = split[part]
        prediction = booster.predict(frame[columns], num_iteration=booster.best_iteration)
        naive = holiday_naive(frame, load, calendar)
        fallback = frame["aligned_week"].to_numpy()
        rows.append(pd.DataFrame(dict(part=part, timestamp=frame["timestamp"], series_id=frame["series_id"],
                                      pred_lgbm=prediction * frame["series_scale"].to_numpy(),
                                      pred_nv_holiday=np.where(np.isfinite(naive), naive, fallback))))
    pd.concat(rows).to_csv(target, index=False)
    print(f"{dataset}_{horizon:03d}{origin}: LightGBM trees {booster.best_iteration}", flush=True)


def main(records, out_dir, specs):
    out_dir.mkdir(parents=True, exist_ok=True)
    for dataset, (data_path, n_series) in specs.items():
        runs = sorted(p.parent for p in records.glob(f"{dataset}_*_7*/run_summary.json")
                      if p.parent.name.split("_")[2] == "7")
        assert runs, dataset
        for run in runs:
            process(run, dataset, data_path, n_series, out_dir)
    print("EXTRA EXPERTS FINISHED", flush=True)


if __name__ == "__main__":
    parsed = {}
    for item in sys.argv[3:]:
        dataset, rest = item.split("=", 1)
        path, n = rest.rsplit(":", 1)
        parsed[dataset] = (str(ROOT / "data" / path), int(n))
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), parsed)
