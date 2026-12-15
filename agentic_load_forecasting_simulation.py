from __future__ import annotations

import argparse
import io
import json
import math
import pickle
import random
import time
import urllib.request
import zipfile
from heapq import heappop, heappush
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


DESIRED_COVERAGE = 0.90
MIN_INTERVAL_FRACTION = 0.001
DEFAULT_REAL_DATA_URL = "https://zenodo.org/records/4656140/files/electricity_hourly_dataset.zip?download=1"


@dataclass
class SimulationConfig:
    seed: int = 7
    n_series: int = 12
    n_hours: int = 24 * 160
    horizon: int = 24
    output_dir: str = "results/latest_run"
    dataset: str = "synthetic"
    data_path: Optional[str] = None
    compare_deep: bool = False
    deep_context: int = 168
    deep_epochs: int = 8
    deep_batch_size: int = 256
    use_deep_agent: bool = False
    optional_gate_ablation: bool = False
    optional_meta_ablation: bool = False
    gate_epochs: int = 18
    gate_batch_size: int = 256
    gate_hidden_size: int = 96
    review: bool = False
    window_end: Optional[str] = None
    calib_start: Optional[str] = None
    test_start: Optional[str] = None
    neural_device: str = "cpu"
    experts_only: bool = False
    classical_cache: Optional[str] = None


def issue_order(frame: pd.DataFrame) -> np.ndarray:
    return frame.reset_index(drop=True).sort_values(["timestamp", "series_id"], kind="stable").index.to_numpy()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred) + 1e-8
    return float(np.mean(200.0 * np.abs(y_true - y_pred) / denom))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, floor: float = 10.0) -> float:
    denom = np.maximum(np.abs(y_true), floor)
    return float(np.mean(100.0 * np.abs(y_true - y_pred) / denom))


def coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def interval_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean(upper - lower))


def make_output_dir(path: str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def timed_call(fn, repeats: int = 1, warmup: bool = False):
    if warmup:
        fn()
    result = None
    durations: List[float] = []
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        result = fn()
        durations.append(time.perf_counter() - start)
    return result, float(np.mean(durations))


def serialized_size_bytes(obj: object) -> int:
    if obj is None:
        return 0
    if isinstance(obj, nn.Module):
        buffer = io.BytesIO()
        torch.save(obj.state_dict(), buffer)
        return int(buffer.tell())
    return int(len(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)))


def bytes_to_megabytes(size_bytes: int) -> float:
    return float(size_bytes) / float(1024 ** 2)


def torch_parameter_count(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def display_dataset_label(config: SimulationConfig) -> str:
    if config.dataset == "synthetic":
        return "synthetic"
    if config.data_path:
        name = Path(config.data_path).stem
    else:
        name = "electricity_hourly"
    for suffix in ["_dataset_with_missing_values", "_dataset"]:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name.replace("_", " ")


def resolve_deep_context(horizon: int, requested_context: int) -> int:
    if horizon <= 6:
        recommended = 168
    elif horizon <= 24:
        recommended = 336
    elif horizon <= 168:
        recommended = 720
    else:
        recommended = 720
    if requested_context <= 0:
        return recommended
    return max(requested_context, recommended)


def shift_label(index: int, series_id: int, test_start: int, n_series: int) -> str:
    if index < test_start + 120:
        return "stable"
    if test_start + 120 <= index < test_start + 240 and series_id < n_series // 2:
        return "mean_shift"
    if test_start + 260 <= index < test_start + 420 and series_id >= n_series // 3:
        return "peak_shift"
    if test_start + 440 <= index < test_start + 560:
        return "volatility_burst"
    if test_start + 580 <= index < test_start + 720 and series_id % 2 == 0:
        return "scale_shift"
    if test_start + 760 <= index < test_start + 860 and series_id % 3 == 0:
        return "sensor_gap"
    return "stable"


def synthetic_temperature(timestamps: pd.DatetimeIndex) -> np.ndarray:
    hour = timestamps.hour.to_numpy()
    day_number = np.arange(len(timestamps))
    daily_cycle = 2.2 * np.sin(2 * np.pi * hour / 24.0 - 0.5)
    slow_cycle = 7.0 * np.sin(2 * np.pi * day_number / (24.0 * 45.0) - 0.9)
    weekend_cool = np.where(timestamps.dayofweek.to_numpy() >= 5, -0.8, 0.0)
    noise = np.random.normal(0, 0.45, len(timestamps))
    return 17.0 + daily_cycle + slow_cycle + weekend_cool + noise


def temperature_proxy(timestamps: pd.DatetimeIndex) -> np.ndarray:
    return synthetic_temperature(timestamps)


def ensure_real_dataset(local_path: Optional[str]) -> Path:
    if local_path:
        path = Path(local_path)
        if not path.exists():
            raise FileNotFoundError(f"Real dataset path not found: {path}")
        return path

    preferred_paths = [
        Path("data") / "electricity_hourly_dataset.zip",
        Path("electricity_hourly_dataset.zip"),
    ]
    for preferred_path in preferred_paths:
        if preferred_path.exists():
            return preferred_path

    default_path = Path("data") / "electricity_hourly_dataset.zip"
    default_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading real dataset from {DEFAULT_REAL_DATA_URL}")
    urllib.request.urlretrieve(DEFAULT_REAL_DATA_URL, default_path)
    return default_path


def monash_frequency_to_periods_per_hour(frequency: str) -> int:
    normalized = frequency.strip().lower().replace('-', '_')
    mapping = {
        'hourly': 1,
        'half_hourly': 2,
        '30_minutes': 2,
        '30_minutely': 2,
        '15_minutes': 4,
        '15_minutely': 4,
        'quarter_hourly': 4,
        '10_minutes': 6,
        '10_minutely': 6,
        '5_minutes': 12,
        '5_minutely': 12,
        'minutely': 60,
    }
    if normalized not in mapping:
        raise ValueError(f'Unsupported dataset frequency for hourly benchmarking: {frequency}')
    return mapping[normalized]


def finalize_real_dataset(df: pd.DataFrame, max_hours: Optional[int]) -> pd.DataFrame:
    df = df.sort_values(['series_id', 'timestamp']).reset_index(drop=True)
    if max_hours is not None:
        df = (
            df.groupby('series_id', group_keys=False)
            .tail(max_hours)
            .reset_index(drop=True)
        )
    if 'temperature' not in df:
        df['temperature'] = 0.0
    df['shift_type'] = 'real_world'
    df['sensor_gap'] = 0
    return df


def resample_real_dataset_to_hourly(df: pd.DataFrame, frequency: str) -> pd.DataFrame:
    periods_per_hour = monash_frequency_to_periods_per_hour(frequency)
    if periods_per_hour == 1:
        return df.sort_values(['series_id', 'timestamp']).reset_index(drop=True)

    work = df.sort_values(['series_id', 'timestamp']).copy()
    work['hour_bucket'] = (pd.to_datetime(work['timestamp']) - pd.Timedelta(seconds=1)).dt.floor('h')
    hourly = (
        work.groupby(['series_id', 'series_name', 'hour_bucket'], as_index=False)
        .agg(load=('load', 'mean'), obs_count=('load', 'count'))
    )
    hourly = hourly[hourly['obs_count'] >= periods_per_hour].copy()
    hourly = hourly.rename(columns={'hour_bucket': 'timestamp'})
    hourly['timestamp'] += pd.Timedelta(hours=1)
    return hourly[['timestamp', 'series_id', 'series_name', 'load']].reset_index(drop=True)


def parse_monash_tsf_lines(handle, max_series: int) -> Tuple[pd.DataFrame, str]:
    in_data = False
    attribute_names: List[str] = []
    frequency = 'hourly'
    series_frames: List[pd.DataFrame] = []
    series_count = 0

    for raw_line in handle:
        line = raw_line.decode('utf-8', errors='replace').strip()
        if not line or line.startswith('#'):
            continue

        lower = line.lower()
        if lower.startswith('@attribute'):
            parts = line.split()
            if len(parts) >= 3:
                attribute_names.append(parts[1])
            continue
        if lower.startswith('@frequency'):
            frequency = line.split(None, 1)[1].strip().lower()
            continue
        if lower == '@data':
            in_data = True
            continue
        if not in_data or line.startswith('@'):
            continue

        field_count = len(attribute_names)
        parts = line.split(':')
        if len(parts) < field_count + 1:
            continue

        fields = parts[:field_count]
        values_text = ':'.join(parts[field_count:])
        try:
            start_idx = attribute_names.index('start_timestamp')
        except ValueError as exc:
            raise ValueError('Monash TSF file is missing start_timestamp attribute.') from exc

        identifier_parts = [fields[idx] for idx, attr in enumerate(attribute_names) if attr != 'start_timestamp']
        series_name = '_'.join(identifier_parts) if identifier_parts else f'series_{series_count}'
        start_text = fields[start_idx]
        raw_values = values_text.replace('?', 'nan')
        values = np.fromstring(raw_values, sep=',', dtype=float)
        start = pd.to_datetime(start_text, format='%Y-%m-%d %H-%M-%S')

        periods_per_hour = monash_frequency_to_periods_per_hour(frequency)
        offset_minutes = max(1, int(round(60 / periods_per_hour)))
        timestamps = pd.date_range(start, periods=len(values), freq=pd.Timedelta(minutes=offset_minutes))
        frame = pd.DataFrame(
            {
                'timestamp': timestamps,
                'series_id': series_count,
                'series_name': series_name,
                'load': values,
            }
        )
        series_frames.append(frame)
        series_count += 1
        if series_count >= max_series:
            break

    if not series_frames:
        raise ValueError('No time series were parsed from the TSF dataset.')

    return pd.concat(series_frames, ignore_index=True), frequency


def load_uci_electricity_dataset(path: Path, max_series: int) -> pd.DataFrame:
    with zipfile.ZipFile(path) as zf:
        txt_names = [name for name in zf.namelist() if name.lower().endswith('ld2011_2014.txt')]
        if not txt_names:
            raise ValueError('Expected LD2011_2014.txt inside the UCI electricity archive.')
        txt_name = txt_names[0]
        with zf.open(txt_name) as handle:
            header_df = pd.read_csv(handle, sep=';', decimal=',', nrows=0)
        columns = header_df.columns.tolist()
        usecols = columns[: max_series + 1]
        with zf.open(txt_name) as handle:
            wide_df = pd.read_csv(handle, sep=';', decimal=',', usecols=usecols)

    timestamp_col = wide_df.columns[0]
    wide_df = wide_df.rename(columns={timestamp_col: 'timestamp'})
    wide_df['timestamp'] = pd.to_datetime(wide_df['timestamp'])
    long_df = wide_df.melt(id_vars='timestamp', var_name='series_name', value_name='load')
    unique_names = list(dict.fromkeys(long_df['series_name'].tolist()))
    name_to_id = {name: idx for idx, name in enumerate(unique_names)}
    long_df['series_id'] = long_df['series_name'].map(name_to_id).astype(int)
    long_df['load'] = pd.to_numeric(long_df['load'], errors='coerce').fillna(0.0)
    return long_df[['timestamp', 'series_id', 'series_name', 'load']].reset_index(drop=True)


def load_real_electricity_dataset(config: SimulationConfig) -> pd.DataFrame:
    data_path = ensure_real_dataset(config.data_path)
    lower_name = data_path.name.lower()
    max_hours = None if config.window_end else config.n_hours

    if lower_name == 'gefcom2014_l1_train.csv':
        observations = pd.read_csv(data_path).dropna(subset=["LOAD"])
        # Verify all original unpadded date labels against the competition's hourly clock.
        clock = pd.date_range("2005-01-01 01:00", periods=len(observations), freq="h")
        labels = observations["TIMESTAMP"].str.split(expand=True)
        valid_dates = [
            raw in {f"{day.month}{day.day}{day.year}", f"{day.month:02d}{day.day:02d}{day.year}",
                    f"{day.month}{day.day:02d}{day.year}", f"{day.month:02d}{day.day}{day.year}"}
            for raw, day in zip(labels[0], clock)
        ]
        if not all(valid_dates) or not np.array_equal(labels[1].str.split(":").str[0].astype(int), clock.hour):
            raise ValueError("GEFCom2014 timestamps do not match the expected hourly clock.")
        frame = pd.DataFrame({
            "timestamp": clock, "series_id": 0, "series_name": "GEFCom2014 zone 1",
            "load": observations["LOAD"].to_numpy(),
            "temperature": observations.filter(regex=r"^w\d+$").mean(axis=1).to_numpy(),
        })
        return finalize_real_dataset(frame, max_hours)

    if lower_name.startswith('electricityloaddiagrams20112014'):
        raw_df = load_uci_electricity_dataset(data_path, config.n_series)
        hourly_df = resample_real_dataset_to_hourly(raw_df, '15_minutes')
        return finalize_real_dataset(hourly_df, max_hours)

    if data_path.suffix.lower() == '.zip':
        with zipfile.ZipFile(data_path) as zf:
            tsf_names = [name for name in zf.namelist() if name.lower().endswith('.tsf')]
            if not tsf_names:
                raise ValueError('No supported real dataset format found inside the archive.')
            with zf.open(tsf_names[0]) as handle:
                raw_df, frequency = parse_monash_tsf_lines(handle, config.n_series)
        hourly_df = resample_real_dataset_to_hourly(raw_df, frequency)
        return finalize_real_dataset(hourly_df, max_hours)

    if data_path.suffix.lower() == '.tsf':
        with data_path.open('rb') as handle:
            raw_df, frequency = parse_monash_tsf_lines(handle, config.n_series)
        hourly_df = resample_real_dataset_to_hourly(raw_df, frequency)
        return finalize_real_dataset(hourly_df, max_hours)

    raise ValueError(f'Unsupported real dataset format: {data_path.suffix}')


def generate_synthetic_load(config: SimulationConfig) -> pd.DataFrame:
    timestamps = pd.date_range("2024-01-01", periods=config.n_hours, freq="h")
    global_temp = synthetic_temperature(timestamps)
    test_start = int(config.n_hours * 0.75)
    rows: List[Dict[str, float | int | str | pd.Timestamp]] = []

    for series_id in range(config.n_series):
        base_level = 250 + 18 * series_id + np.random.normal(0, 8)
        daily_amp = 55 + 2.8 * series_id + np.random.normal(0, 3)
        evening_amp = 26 + 1.2 * series_id
        weekly_scale = 0.89 + 0.03 * np.sin(series_id)
        cold_sensitivity = 2.0 + 0.4 * (series_id % 4)
        heat_sensitivity = 1.2 + 0.3 * ((series_id + 1) % 3)
        local_peak_shift = (series_id % 4) - 1
        ar_noise = 0.0

        for index, ts in enumerate(timestamps):
            label = shift_label(index, series_id, test_start, config.n_series)
            hour = ts.hour
            dayofweek = ts.dayofweek
            shifted_hour = hour
            scale_multiplier = 1.0
            mean_add = 0.0
            noise_scale = 4.0 + 0.35 * series_id
            sensor_gap = 0

            if label == "peak_shift":
                shifted_hour = (hour + 3 + local_peak_shift) % 24
            if label == "scale_shift":
                scale_multiplier = 1.18
            if label == "mean_shift":
                mean_add = 32 + 2 * series_id
            if label == "volatility_burst":
                noise_scale *= 2.8
            if label == "sensor_gap":
                sensor_gap = 1

            daily = (
                daily_amp * (0.65 + 0.35 * np.sin(2 * np.pi * (shifted_hour - 7) / 24.0))
                + evening_amp * max(0.0, np.sin(2 * np.pi * (shifted_hour - 15) / 24.0))
            )
            daily *= scale_multiplier
            weekend_factor = weekly_scale if dayofweek >= 5 else 1.0
            temp = global_temp[index] + np.random.normal(0, 0.25)
            cold_load = cold_sensitivity * max(0.0, 18.0 - temp) ** 1.15
            heat_load = heat_sensitivity * max(0.0, temp - 22.0) ** 1.08
            trend = 0.012 * index
            ar_noise = 0.62 * ar_noise + np.random.normal(0, noise_scale)
            load = base_level + weekend_factor * daily + cold_load + heat_load + trend + mean_add + ar_noise

            rows.append(
                {
                    "timestamp": ts,
                    "series_id": series_id,
                    "load": max(30.0, load),
                    "temperature": temp,
                    "shift_type": label,
                    "sensor_gap": sensor_gap,
                }
            )

    return pd.DataFrame(rows)


def add_group_features(df: pd.DataFrame, config: SimulationConfig) -> pd.DataFrame:
    df = df.sort_values(["series_id", "timestamp"]).copy()
    grouped = df.groupby("series_id", group_keys=False)
    future_day_shift = max(24 - config.horizon, 0)
    future_two_day_shift = max(48 - config.horizon, 0)
    future_week_shift = max(168 - config.horizon, 0)
    future_two_week_shift = max(336 - config.horizon, 0)
    future_four_week_shift = max(672 - config.horizon, 0)

    df["hour"] = df["timestamp"].dt.hour
    df["dayofweek"] = df["timestamp"].dt.dayofweek
    df["dayofyear"] = df["timestamp"].dt.dayofyear
    df["month"] = df["timestamp"].dt.month
    df["weekofyear"] = df["timestamp"].dt.isocalendar().week.astype(int)
    df["hour_of_week"] = df["dayofweek"] * 24 + df["hour"]
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["sin_dayofyear"] = np.sin(2 * np.pi * df["dayofyear"] / 366.0)
    df["cos_dayofyear"] = np.cos(2 * np.pi * df["dayofyear"] / 366.0)
    df["sin_weekofyear"] = np.sin(2 * np.pi * df["weekofyear"] / 52.0)
    df["cos_weekofyear"] = np.cos(2 * np.pi * df["weekofyear"] / 52.0)
    df["sin_month"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["cos_month"] = np.cos(2 * np.pi * df["month"] / 12.0)

    df["lag_1"] = grouped["load"].shift(1)
    df["lag_2"] = grouped["load"].shift(2)
    df["lag_3"] = grouped["load"].shift(3)
    df["lag_6"] = grouped["load"].shift(6)
    df["lag_12"] = grouped["load"].shift(12)
    df["lag_24"] = grouped["load"].shift(24)
    df["lag_25"] = grouped["load"].shift(25)
    df["lag_23"] = grouped["load"].shift(23)
    df["lag_48"] = grouped["load"].shift(48)
    df["lag_72"] = grouped["load"].shift(72)
    df["lag_96"] = grouped["load"].shift(96)
    df["lag_168"] = grouped["load"].shift(168)
    df["lag_169"] = grouped["load"].shift(169)
    df["lag_167"] = grouped["load"].shift(167)
    df["lag_336"] = grouped["load"].shift(336)
    df["lag_504"] = grouped["load"].shift(504)
    df["lag_720"] = grouped["load"].shift(720)
    df["current_load"] = grouped["load"].shift(0)
    df["aligned_day"] = grouped["load"].shift(future_day_shift)
    df["aligned_2day"] = grouped["load"].shift(future_two_day_shift)
    df["aligned_week"] = grouped["load"].shift(future_week_shift)
    df["aligned_2week"] = grouped["load"].shift(future_two_week_shift)
    df["aligned_4week"] = grouped["load"].shift(future_four_week_shift)

    df["rolling_mean_6"] = grouped["load"].transform(lambda s: s.rolling(6, min_periods=3).mean())
    df["rolling_std_6"] = grouped["load"].transform(lambda s: s.rolling(6, min_periods=3).std())
    df["rolling_mean_12"] = grouped["load"].transform(lambda s: s.rolling(12, min_periods=6).mean())
    df["rolling_std_12"] = grouped["load"].transform(lambda s: s.rolling(12, min_periods=6).std())
    df["rolling_mean_24"] = grouped["load"].transform(lambda s: s.rolling(24, min_periods=12).mean())
    df["rolling_std_24"] = grouped["load"].transform(lambda s: s.rolling(24, min_periods=12).std())
    df["rolling_median_24"] = grouped["load"].transform(lambda s: s.rolling(24, min_periods=12).median())
    df["rolling_mean_168"] = grouped["load"].transform(lambda s: s.rolling(168, min_periods=48).mean())
    df["rolling_std_168"] = grouped["load"].transform(lambda s: s.rolling(168, min_periods=48).std())
    df["rolling_median_168"] = grouped["load"].transform(lambda s: s.rolling(168, min_periods=48).median())
    df["rolling_mean_336"] = grouped["load"].transform(lambda s: s.rolling(336, min_periods=96).mean())
    df["rolling_std_336"] = grouped["load"].transform(lambda s: s.rolling(336, min_periods=96).std())
    df["rolling_median_336"] = grouped["load"].transform(lambda s: s.rolling(336, min_periods=96).median())
    df["rolling_mean_720"] = grouped["load"].transform(lambda s: s.rolling(720, min_periods=168).mean())
    df["rolling_std_720"] = grouped["load"].transform(lambda s: s.rolling(720, min_periods=168).std())
    df["rolling_median_720"] = grouped["load"].transform(lambda s: s.rolling(720, min_periods=168).median())

    df["level_delta"] = (df["rolling_mean_24"] - df["rolling_mean_168"]) / (df["rolling_std_168"] + 1.0)
    df["level_ratio"] = df["rolling_mean_24"] / np.maximum(df["rolling_mean_168"], 1.0)
    df["weekly_ratio"] = df["current_load"] / np.maximum(df["lag_168"], 1.0)
    df["biweekly_ratio"] = df["current_load"] / np.maximum(df["lag_336"], 1.0)
    df["monthly_ratio"] = df["current_load"] / np.maximum(df["lag_720"], 1.0)
    df["daily_ratio"] = df["current_load"] / np.maximum(df["lag_24"], 1.0)
    df["volatility_ratio"] = (df["rolling_std_24"] + 1e-6) / (df["rolling_std_168"] + 1e-6)
    df["long_volatility_ratio"] = df["rolling_std_168"] / (df["rolling_std_720"] + 1.0)
    df["diff_24"] = df["current_load"] - df["lag_24"]
    df["diff_168"] = df["current_load"] - df["lag_168"]
    df["diff_336"] = df["current_load"] - df["lag_336"]
    df["diff_720"] = df["current_load"] - df["lag_720"]
    df["daily_change"] = df["lag_24"] - df["lag_48"]
    df["weekly_change"] = df["lag_168"] - df["lag_24"]
    df["seasonal_alignment"] = (df["lag_24"] + df["lag_168"]) / 2.0
    df["monthly_alignment"] = (df["lag_168"] + df["lag_336"] + df["lag_720"]) / 3.0
    df["day_week_gap"] = df["lag_24"] - df["lag_168"]
    df["aligned_gap"] = df["aligned_day"] - df["aligned_week"]
    df["aligned_level"] = (df["aligned_day"] + df["aligned_week"] + df["aligned_2week"]) / 3.0
    df["aligned_long_level"] = (df["aligned_week"] + df["aligned_2week"] + df["aligned_4week"]) / 3.0
    df["long_trend_delta"] = (df["rolling_mean_168"] - df["rolling_mean_720"]) / (df["rolling_std_720"] + 1.0)

    df["temp_roll_24"] = grouped["temperature"].transform(lambda s: s.rolling(24, min_periods=12).mean())
    df["temp_roll_168"] = grouped["temperature"].transform(lambda s: s.rolling(168, min_periods=48).mean())
    df["temp_roll_720"] = grouped["temperature"].transform(lambda s: s.rolling(720, min_periods=168).mean())
    df["temp_anomaly"] = df["temperature"] - df["temp_roll_24"]
    df["temp_anomaly_long"] = df["temperature"] - df["temp_roll_168"]

    df["target"] = grouped["load"].shift(-config.horizon)
    df["target_timestamp"] = grouped["timestamp"].shift(-config.horizon)
    df["target_shift_type"] = grouped["shift_type"].shift(-config.horizon)
    df["target_sensor_gap"] = grouped["sensor_gap"].shift(-config.horizon)
    df["temp_forecast"] = df["temperature"]
    df["future_hour"] = grouped["hour"].shift(-config.horizon)
    df["future_dayofweek"] = grouped["dayofweek"].shift(-config.horizon)
    df["future_dayofyear"] = grouped["dayofyear"].shift(-config.horizon)
    df["future_month"] = grouped["month"].shift(-config.horizon)
    df["future_weekofyear"] = grouped["weekofyear"].shift(-config.horizon)
    df["future_hour_of_week"] = grouped["hour_of_week"].shift(-config.horizon)
    df["future_is_weekend"] = grouped["is_weekend"].shift(-config.horizon)
    df["future_sin_dayofyear"] = grouped["sin_dayofyear"].shift(-config.horizon)
    df["future_cos_dayofyear"] = grouped["cos_dayofyear"].shift(-config.horizon)
    df["future_sin_month"] = grouped["sin_month"].shift(-config.horizon)
    df["future_cos_month"] = grouped["cos_month"].shift(-config.horizon)
    df = df.loc[df["target_timestamp"] - df["timestamp"] == pd.Timedelta(hours=config.horizon)].copy()

    sensor_gap_mask = df["shift_type"].eq("sensor_gap")
    df.loc[sensor_gap_mask, ["lag_1", "lag_2", "rolling_mean_6", "rolling_std_6", "current_load"]] = np.nan

    df["missing_recent"] = df[["lag_1", "lag_2", "rolling_mean_6", "rolling_std_6", "current_load"]].isna().sum(axis=1)

    if df["shift_type"].nunique() == 1 and df["shift_type"].iloc[0] == "real_world":
        real_labels = np.where(
            df["volatility_ratio"] > 1.65,
            "high_volatility",
            np.where(
                df["level_ratio"] > 1.10,
                "level_shift",
                np.where(df["future_is_weekend"] != df["is_weekend"], "week_boundary", "stable"),
            ),
        )
        df["shift_type"] = real_labels
        df["target_shift_type"] = df["shift_type"]
    df = df.dropna(
        subset=[
            "target",
            "lag_24",
            "lag_48",
            "lag_168",
            "rolling_mean_24",
            "rolling_mean_168",
            "temp_roll_24",
            "lag_12",
            "rolling_mean_12",
            "aligned_day",
            "aligned_week",
            "aligned_2week",
        ]
    )
    df = df.reset_index(drop=True)
    return df


def build_fill_values(df: pd.DataFrame, features: Sequence[str]) -> Dict[str, float]:
    fill_values: Dict[str, float] = {}
    for feature in features:
        series = df[feature]
        if series.notna().any():
            fill_values[feature] = float(series.median())
        else:
            fill_values[feature] = 0.0
    return fill_values


def prepare_matrix(df: pd.DataFrame, features: Sequence[str], fill_values: Dict[str, float]) -> pd.DataFrame:
    matrix = df.loc[:, features].copy()
    for feature in features:
        matrix[feature] = matrix[feature].fillna(fill_values[feature])
    return matrix


LOAD_COLUMNS_TO_SCALE = [
    "current_load",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "lag_23",
    "lag_24",
    "lag_25",
    "lag_48",
    "lag_72",
    "lag_96",
    "lag_167",
    "lag_168",
    "lag_169",
    "lag_336",
    "lag_504",
    "lag_720",
    "aligned_day",
    "aligned_2day",
    "aligned_week",
    "aligned_2week",
    "aligned_4week",
    "rolling_mean_6",
    "rolling_std_6",
    "rolling_mean_12",
    "rolling_std_12",
    "rolling_mean_24",
    "rolling_std_24",
    "rolling_median_24",
    "rolling_mean_168",
    "rolling_std_168",
    "rolling_median_168",
    "rolling_mean_336",
    "rolling_std_336",
    "rolling_median_336",
    "rolling_mean_720",
    "rolling_std_720",
    "rolling_median_720",
    "diff_24",
    "diff_168",
    "diff_336",
    "diff_720",
    "daily_change",
    "weekly_change",
    "seasonal_alignment",
    "monthly_alignment",
    "day_week_gap",
    "aligned_gap",
    "aligned_level",
    "aligned_long_level",
]


def fit_series_scales(train_df: pd.DataFrame) -> Dict[int, float]:
    grouped = train_df.groupby("series_id")["target"].median().abs()
    grouped = grouped.replace(0.0, np.nan).fillna(train_df["target"].abs().median()).clip(lower=10.0)
    return {int(series_id): float(value) for series_id, value in grouped.items()}


def add_scaled_columns(df: pd.DataFrame, scale_map: Dict[int, float]) -> pd.DataFrame:
    scaled = df.copy()
    global_scale = float(np.median(list(scale_map.values())))
    scale_series = scaled["series_id"].astype(int).map(scale_map).fillna(global_scale).astype(float)
    scaled["series_scale"] = scale_series
    for column in LOAD_COLUMNS_TO_SCALE:
        if column in scaled.columns:
            scaled[f"{column}_norm"] = scaled[column] / scale_series
    scaled["target_norm"] = scaled["target"] / scale_series
    return scaled


def train_models(
    train_df: pd.DataFrame,
    config: SimulationConfig,
) -> Dict[str, object]:
    long_features = [
        "series_id",
        "future_hour",
        "future_dayofweek",
        "future_dayofyear",
        "future_month",
        "future_weekofyear",
        "future_hour_of_week",
        "future_is_weekend",
        "future_sin_dayofyear",
        "future_cos_dayofyear",
        "future_sin_month",
        "future_cos_month",
        "lag_24_norm",
        "lag_48_norm",
        "lag_72_norm",
        "lag_96_norm",
        "lag_167_norm",
        "lag_168_norm",
        "lag_169_norm",
        "lag_336_norm",
        "lag_504_norm",
        "lag_720_norm",
        "aligned_day_norm",
        "aligned_2day_norm",
        "aligned_week_norm",
        "aligned_2week_norm",
        "aligned_4week_norm",
        "rolling_mean_24_norm",
        "rolling_mean_168_norm",
        "rolling_mean_336_norm",
        "rolling_mean_720_norm",
        "rolling_median_24_norm",
        "rolling_median_168_norm",
        "rolling_median_336_norm",
        "rolling_median_720_norm",
        "rolling_std_24_norm",
        "rolling_std_168_norm",
        "rolling_std_336_norm",
        "rolling_std_720_norm",
        "level_delta",
        "level_ratio",
        "weekly_ratio",
        "biweekly_ratio",
        "monthly_ratio",
        "daily_ratio",
        "volatility_ratio",
        "long_volatility_ratio",
        "diff_24_norm",
        "diff_168_norm",
        "diff_336_norm",
        "diff_720_norm",
        "day_week_gap_norm",
        "aligned_gap_norm",
        "aligned_level_norm",
        "aligned_long_level_norm",
        "monthly_alignment_norm",
        "long_trend_delta",
        "temp_forecast",
        "temp_roll_168",
        "temp_roll_720",
        "temp_anomaly_long",
        "sin_hour",
        "cos_hour",
        "sin_dayofyear",
        "cos_dayofyear",
        "sin_weekofyear",
        "cos_weekofyear",
        "sin_month",
        "cos_month",
    ]
    short_features = [
        "series_id",
        "future_hour",
        "future_dayofweek",
        "future_dayofyear",
        "future_month",
        "future_weekofyear",
        "future_hour_of_week",
        "future_is_weekend",
        "future_sin_dayofyear",
        "future_cos_dayofyear",
        "future_sin_month",
        "future_cos_month",
        "current_load_norm",
        "lag_1_norm",
        "lag_2_norm",
        "lag_3_norm",
        "lag_6_norm",
        "lag_12_norm",
        "lag_23_norm",
        "lag_24_norm",
        "lag_25_norm",
        "lag_168_norm",
        "lag_336_norm",
        "lag_720_norm",
        "aligned_day_norm",
        "aligned_2day_norm",
        "aligned_week_norm",
        "aligned_2week_norm",
        "aligned_4week_norm",
        "rolling_mean_6_norm",
        "rolling_std_6_norm",
        "rolling_mean_12_norm",
        "rolling_std_12_norm",
        "rolling_mean_24_norm",
        "rolling_std_24_norm",
        "rolling_mean_168_norm",
        "rolling_mean_336_norm",
        "level_delta",
        "level_ratio",
        "weekly_ratio",
        "biweekly_ratio",
        "monthly_ratio",
        "daily_ratio",
        "volatility_ratio",
        "long_volatility_ratio",
        "diff_24_norm",
        "diff_168_norm",
        "diff_336_norm",
        "daily_change_norm",
        "weekly_change_norm",
        "seasonal_alignment_norm",
        "monthly_alignment_norm",
        "aligned_gap_norm",
        "aligned_level_norm",
        "aligned_long_level_norm",
        "temperature",
        "temp_anomaly",
        "temp_anomaly_long",
        "missing_recent",
        "sin_hour",
        "cos_hour",
        "sin_dayofyear",
        "cos_dayofyear",
        "sin_month",
        "cos_month",
    ]

    long_fill_values = build_fill_values(train_df, long_features)
    short_fill_values = build_fill_values(train_df, short_features)

    X_long = prepare_matrix(train_df, long_features, long_fill_values)
    X_short = prepare_matrix(train_df, short_features, short_fill_values)
    y_train = train_df["target_norm"].to_numpy()

    long_model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=4.0)),
        ]
    )
    short_model = ExtraTreesRegressor(
        n_estimators=260,
        max_depth=22,
        min_samples_leaf=3,
        random_state=17,
        n_jobs=1,
    )
    boost_model = GradientBoostingRegressor(
        learning_rate=0.04,
        max_depth=3,
        n_estimators=260,
        min_samples_leaf=18,
        random_state=31,
        subsample=0.9,
    )
    aux_linear = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=2.5)),
        ]
    )

    fit_times: Dict[str, float] = {}

    start = time.perf_counter()
    long_model.fit(X_long, y_train)
    fit_times["long_model_seconds"] = float(time.perf_counter() - start)

    start = time.perf_counter()
    short_model.fit(X_short, y_train)
    fit_times["short_model_seconds"] = float(time.perf_counter() - start)

    start = time.perf_counter()
    boost_model.fit(X_long, y_train)
    fit_times["boost_model_seconds"] = float(time.perf_counter() - start)

    start = time.perf_counter()
    aux_linear.fit(X_short, y_train)
    fit_times["aux_linear_seconds"] = float(time.perf_counter() - start)

    return {
        "long_model": long_model,
        "short_model": short_model,
        "boost_model": boost_model,
        "aux_linear": aux_linear,
        "long_features": long_features,
        "short_features": short_features,
        "long_fill_values": long_fill_values,
        "short_fill_values": short_fill_values,
        "fit_times": fit_times,
    }


def choose_ensemble_members(
    calib_df: pd.DataFrame,
    base_predictions: Dict[str, np.ndarray],
    horizon: int,
) -> List[str]:
    model_names = list(base_predictions.keys())
    if len(model_names) <= 3:
        return model_names
    y_true = calib_df["target"].to_numpy(dtype=float)
    scored = sorted(
        (calibration_model_score(y_true, base_predictions[name], horizon), name)
        for name in model_names
    )
    classical_names = {"long", "short", "seasonal"}
    deep_scored = [(score, name) for score, name in scored if name not in classical_names]
    classical_scored = [(score, name) for score, name in scored if name in classical_names]
    if horizon >= 24 and deep_scored:
        best_deep = deep_scored[0][0]
        selected = [name for score, name in deep_scored if score <= best_deep * (1.12 if horizon <= 24 else 1.08)]
        limit = 4 if horizon <= 24 else 4
        if len(selected) < min(limit, len(deep_scored)):
            selected = [name for _, name in deep_scored[: min(limit, len(deep_scored))]]
        if classical_scored and classical_scored[0][0] <= best_deep * 1.02 and len(selected) < limit + 1:
            selected.append(classical_scored[0][1])
        return list(dict.fromkeys(selected))
    best_score = scored[0][0]
    selected = [name for score, name in scored if score <= best_score * 1.15]
    if len(selected) < min(5, len(scored)):
        selected = [name for _, name in scored[: min(5, len(scored))]]
    return list(dict.fromkeys(selected))


def default_stack_blend(horizon: int) -> float:
    if horizon <= 6:
        return 0.55
    if horizon <= 24:
        return 0.30
    if horizon <= 168:
        return 0.15
    return 0.10


def fit_weighted_ensemble_components(
    calib_df: pd.DataFrame,
    base_predictions: Dict[str, np.ndarray],
    model_names: Sequence[str],
    horizon: int,
    ridge_alpha: float = 1.0,
) -> Tuple[Dict[int, Dict[str, float]], Pipeline]:
    per_series_weights: Dict[int, Dict[str, float]] = {}

    for series_id, slice_df in calib_df.groupby("series_id"):
        idx = slice_df.index.to_numpy()
        raw_weights: Dict[str, float] = {}
        for model_name in model_names:
            error = calibration_model_score(
                slice_df["target"].to_numpy(dtype=float),
                base_predictions[model_name][idx],
                horizon,
            )
            raw_weights[model_name] = 1.0 / max(error, 1e-4)
        total = sum(raw_weights.values())
        per_series_weights[int(series_id)] = {
            name: value / total for name, value in raw_weights.items()
        }

    stacker = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=ridge_alpha)),
        ]
    )
    stack_matrix = np.column_stack([base_predictions[name] for name in model_names])
    stacker.fit(stack_matrix, calib_df["target"].to_numpy())
    return per_series_weights, stacker


def fit_weighted_ensemble(
    calib_df: pd.DataFrame,
    base_predictions: Dict[str, np.ndarray],
    horizon: int,
) -> Tuple[Dict[int, Dict[str, float]], Pipeline, List[str], float]:
    model_names = choose_ensemble_members(calib_df, base_predictions, horizon)
    per_series_weights, stacker = fit_weighted_ensemble_components(
        calib_df,
        base_predictions,
        model_names,
        horizon,
        ridge_alpha=1.0,
    )
    stack_blend = default_stack_blend(horizon)
    return per_series_weights, stacker, model_names, stack_blend


def weighted_ensemble_predict(
    frame: pd.DataFrame,
    base_predictions: Dict[str, np.ndarray],
    per_series_weights: Dict[int, Dict[str, float]],
    stacker: Optional[Pipeline],
    model_names: Sequence[str],
    stack_blend: float,
) -> np.ndarray:
    weighted = np.zeros(len(frame), dtype=float)
    for row_idx, (_, row) in enumerate(frame.reset_index(drop=True).iterrows()):
        weights = per_series_weights[int(row["series_id"])]
        weighted[row_idx] = sum(weights[name] * base_predictions[name][row_idx] for name in model_names)

    if stacker is None:
        return weighted

    stack_matrix = np.column_stack([base_predictions[name] for name in model_names])
    stacked = stacker.predict(stack_matrix)
    return stack_blend * stacked + (1.0 - stack_blend) * weighted


def fit_series_biases(calib_df: pd.DataFrame, predictions: Dict[str, np.ndarray]) -> Dict[str, Dict[int, float]]:
    biases: Dict[str, Dict[int, float]] = {}
    for model_name, preds in predictions.items():
        model_bias: Dict[int, float] = {}
        temp = calib_df[["series_id", "target"]].copy().reset_index(drop=True)
        temp["pred"] = preds
        temp["signed_error"] = temp["target"] - temp["pred"]
        for series_id, slice_df in temp.groupby("series_id"):
            model_bias[int(series_id)] = float(slice_df["signed_error"].median())
        biases[model_name] = model_bias
    return biases


def apply_series_biases(frame: pd.DataFrame, predictions: Dict[str, np.ndarray], biases: Dict[str, Dict[int, float]]) -> Dict[str, np.ndarray]:
    adjusted: Dict[str, np.ndarray] = {}
    series_ids = frame["series_id"].astype(int).to_numpy()
    for model_name, preds in predictions.items():
        correction = np.array([biases[model_name].get(int(series_id), 0.0) for series_id in series_ids], dtype=float)
        adjusted[model_name] = preds + correction
    return adjusted


def fit_agent_priors(
    calib_df: pd.DataFrame,
    predictions: Dict[str, np.ndarray],
) -> Tuple[Dict[str, float], Dict[int, Dict[str, float]]]:
    model_names = list(predictions.keys())
    global_scores: Dict[str, float] = {}
    per_series_priors: Dict[int, Dict[str, float]] = {}
    y_all = calib_df["target"].to_numpy()

    for model_name in model_names:
        residual = y_all - predictions[model_name]
        mae_score = float(np.mean(np.abs(residual)))
        p90_score = float(np.quantile(np.abs(residual), 0.90))
        bias_score = float(abs(np.median(residual)))
        global_scores[model_name] = 1.0 / max(1.0, mae_score + 0.25 * p90_score + 0.15 * bias_score)

    global_scores["seasonal"] *= 1.08
    global_scores["ensemble"] *= 1.04
    global_total = sum(global_scores.values())
    global_prior = {name: value / global_total for name, value in global_scores.items()}

    for series_id, slice_df in calib_df.groupby("series_id"):
        idx = slice_df.index.to_numpy()
        series_scores: Dict[str, float] = {}
        y_slice = slice_df["target"].to_numpy()
        for model_name in model_names:
            residual = y_slice - predictions[model_name][idx]
            mae_score = float(np.mean(np.abs(residual)))
            p90_score = float(np.quantile(np.abs(residual), 0.90))
            bias_score = float(abs(np.median(residual)))
            series_scores[model_name] = 1.0 / max(1.0, mae_score + 0.25 * p90_score + 0.15 * bias_score)

        series_scores["seasonal"] *= 1.08
        series_scores["ensemble"] *= 1.04
        total = sum(series_scores.values())
        per_series_priors[int(series_id)] = {
            name: value / total for name, value in series_scores.items()
        }

    return global_prior, per_series_priors


DEEP_AGENT_EXPERTS = ["long", "short", "seasonal", "ensemble"]
DEEP_AGENT_FEATURE_COLUMNS = [
    "future_hour",
    "future_dayofweek",
    "future_dayofyear",
    "future_month",
    "future_weekofyear",
    "future_hour_of_week",
    "future_is_weekend",
    "future_sin_dayofyear",
    "future_cos_dayofyear",
    "future_sin_month",
    "future_cos_month",
    "current_load_norm",
    "lag_1_norm",
    "lag_6_norm",
    "lag_24_norm",
    "lag_48_norm",
    "lag_168_norm",
    "lag_336_norm",
    "lag_720_norm",
    "aligned_day_norm",
    "aligned_week_norm",
    "aligned_2week_norm",
    "aligned_4week_norm",
    "rolling_mean_24_norm",
    "rolling_mean_168_norm",
    "rolling_mean_336_norm",
    "rolling_mean_720_norm",
    "rolling_std_24_norm",
    "rolling_std_168_norm",
    "rolling_std_336_norm",
    "rolling_std_720_norm",
    "level_delta",
    "level_ratio",
    "weekly_ratio",
    "biweekly_ratio",
    "monthly_ratio",
    "daily_ratio",
    "volatility_ratio",
    "long_volatility_ratio",
    "diff_24_norm",
    "diff_168_norm",
    "diff_336_norm",
    "diff_720_norm",
    "long_trend_delta",
    "temp_anomaly",
    "temp_anomaly_long",
    "missing_recent",
    "sin_hour",
    "cos_hour",
    "sin_dayofyear",
    "cos_dayofyear",
    "sin_month",
    "cos_month",
]


def build_deep_agent_features(
    frame: pd.DataFrame,
    predictions: Dict[str, np.ndarray],
    expert_names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    gate_expert_names = list(expert_names or DEEP_AGENT_EXPERTS)
    feature_frame = frame.loc[:, DEEP_AGENT_FEATURE_COLUMNS].copy().reset_index(drop=True)
    scale = frame["series_scale"].to_numpy(dtype=float)
    expert_norm = {
        name: predictions[name] / scale
        for name in gate_expert_names
    }
    for name in gate_expert_names:
        feature_frame[f"pred_{name}_norm"] = expert_norm[name]

    if all(name in expert_norm for name in ["long", "short", "seasonal", "ensemble"]):
        feature_frame["spread_long_short"] = expert_norm["long"] - expert_norm["short"]
        feature_frame["spread_long_seasonal"] = expert_norm["long"] - expert_norm["seasonal"]
        feature_frame["spread_short_seasonal"] = expert_norm["short"] - expert_norm["seasonal"]
        feature_frame["spread_ensemble_seasonal"] = expert_norm["ensemble"] - expert_norm["seasonal"]
        feature_frame["spread_ensemble_short"] = expert_norm["ensemble"] - expert_norm["short"]
    else:
        zeros = np.zeros(len(frame), dtype=float)
        feature_frame["spread_long_short"] = zeros
        feature_frame["spread_long_seasonal"] = zeros
        feature_frame["spread_short_seasonal"] = zeros
        feature_frame["spread_ensemble_seasonal"] = zeros
        feature_frame["spread_ensemble_short"] = zeros

    expert_matrix = np.column_stack(list(expert_norm.values()))
    feature_frame["expert_mean_norm"] = np.mean(expert_matrix, axis=1)
    feature_frame["expert_std_norm"] = np.std(expert_matrix, axis=1)
    feature_frame["expert_max_norm"] = np.max(expert_matrix, axis=1)
    feature_frame["expert_min_norm"] = np.min(expert_matrix, axis=1)
    return feature_frame


class DeepGatingAgent(nn.Module):
    def __init__(
        self,
        input_dim: int,
        n_series: int,
        n_experts: int,
        hidden_size: int,
        residual_scale: float = 0.18,
    ) -> None:
        super().__init__()
        embed_dim = min(12, max(4, hidden_size // 12))
        self.residual_scale = residual_scale
        self.series_embedding = nn.Embedding(n_series, embed_dim)
        self.backbone = nn.Sequential(
            nn.Linear(input_dim + embed_dim, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
            nn.Dropout(0.08),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
        )
        self.weight_head = nn.Linear(hidden_size // 2, n_experts)
        self.residual_head = nn.Linear(hidden_size // 2, 1)

    def forward(
        self,
        features: torch.Tensor,
        series_id: torch.Tensor,
        expert_preds: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        embedded = self.series_embedding(series_id)
        hidden = self.backbone(torch.cat([features, embedded], dim=1))
        weights = torch.softmax(self.weight_head(hidden), dim=1)
        residual = self.residual_scale * torch.tanh(self.residual_head(hidden)).squeeze(-1)
        pred = torch.sum(weights * expert_preds, dim=1) + residual
        return pred, weights


def make_deep_agent_dataset(
    frame: pd.DataFrame,
    predictions: Dict[str, np.ndarray],
    expert_names: Optional[Sequence[str]] = None,
    scaler: Optional[StandardScaler] = None,
    fill_values: Optional[Dict[str, float]] = None,
) -> Tuple[TensorDataset, StandardScaler, Dict[str, float]]:
    gate_expert_names = list(expert_names or DEEP_AGENT_EXPERTS)
    features = build_deep_agent_features(frame, predictions, gate_expert_names)
    feature_columns = list(features.columns)
    if fill_values is None:
        fill_values = build_fill_values(features, feature_columns)
    features = prepare_matrix(features, feature_columns, fill_values)
    if scaler is None:
        scaler = StandardScaler()
        x = scaler.fit_transform(features)
    else:
        x = scaler.transform(features)

    expert_matrix = np.column_stack(
        [predictions[name] / frame["series_scale"].to_numpy(dtype=float) for name in gate_expert_names]
    ).astype(np.float32)
    y = frame["target_norm"].to_numpy(dtype=np.float32)
    sid = frame["series_id"].astype(int).to_numpy(dtype=np.int64)
    dataset = TensorDataset(
        torch.from_numpy(x.astype(np.float32)),
        torch.from_numpy(expert_matrix),
        torch.from_numpy(y),
        torch.from_numpy(sid),
    )
    return dataset, scaler, fill_values


def predict_deep_agent_details(
    model: DeepGatingAgent,
    dataset: TensorDataset,
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds: List[np.ndarray] = []
    weights: List[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for batch_x, batch_expert, _, batch_sid in loader:
            batch_x = batch_x.to(device)
            batch_expert = batch_expert.to(device)
            batch_sid = batch_sid.to(device)
            pred, batch_weights = model(batch_x, batch_sid, batch_expert)
            preds.append(pred.detach().cpu().numpy().astype(np.float32))
            weights.append(batch_weights.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(preds, axis=0), np.concatenate(weights, axis=0)


def predict_deep_agent_model(
    model: DeepGatingAgent,
    dataset: TensorDataset,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    preds, _ = predict_deep_agent_details(model, dataset, batch_size, device)
    return preds


def deep_agent_selection_score(y_true: np.ndarray, y_pred: np.ndarray, horizon: int) -> float:
    return horizon_weighted_model_score(y_true, y_pred, horizon)


def deep_agent_entropy_weight(horizon: int) -> float:
    if horizon <= 6:
        return -0.0005
    if horizon <= 24:
        return 0.0008
    if horizon <= 168:
        return 0.0025
    return 0.0035


def deep_agent_alpha_grid(horizon: int) -> np.ndarray:
    if horizon <= 24:
        return np.linspace(0.10, 1.0, 19)
    if horizon <= 168:
        return np.linspace(0.0, 1.0, 21)
    return np.linspace(0.0, 1.0, 21)


def deep_agent_relative_loss_weight(horizon: int) -> float:
    if horizon <= 6:
        return 0.0
    if horizon <= 24:
        return 0.20
    if horizon <= 168:
        return 0.35
    return 0.45


def deep_agent_relative_loss_floor(horizon: int) -> float:
    if horizon <= 24:
        return 0.18
    if horizon <= 168:
        return 0.14
    return 0.12


def deep_agent_scale_grid(horizon: int) -> np.ndarray:
    if horizon <= 24:
        return np.linspace(0.88, 1.12, 17)
    if horizon <= 168:
        return np.linspace(0.82, 1.18, 19)
    return np.linspace(0.78, 1.22, 23)


def rank_fallback_candidates(
    y_true: np.ndarray,
    prediction_pool: Dict[str, np.ndarray],
    horizon: int,
) -> List[str]:
    if not prediction_pool:
        return []
    scored = sorted(
        (deep_agent_selection_score(y_true, preds, horizon), name)
        for name, preds in prediction_pool.items()
    )
    best_score = scored[0][0]
    threshold = 1.18 if horizon <= 24 else 1.10
    max_candidates = 5 if horizon <= 24 else 4
    classical_names = {"ensemble", "seasonal", "short", "long"}
    deep_scored = [(score, name) for score, name in scored if name not in classical_names]
    classical_scored = [(score, name) for score, name in scored if name in classical_names]
    if horizon >= 24 and deep_scored:
        best_deep = deep_scored[0][0]
        deep_selected = [name for score, name in deep_scored if score <= best_deep * threshold]
        if len(deep_selected) < min(max_candidates, len(deep_scored)):
            deep_selected = [name for _, name in deep_scored[: min(max_candidates, len(deep_scored))]]
        selected = list(deep_selected)
        if classical_scored and classical_scored[0][0] <= best_deep * 1.04 and len(selected) < max_candidates:
            selected.append(classical_scored[0][1])
        return selected
    selected = [name for score, name in scored if score <= best_score * threshold]
    if len(selected) < min(max_candidates, len(scored)):
        selected = [name for _, name in scored[: min(max_candidates, len(scored))]]
    return selected


def build_deep_agent_time_masks(calib_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    timestamps = pd.to_datetime(calib_df["timestamp"]).to_numpy()
    targets = pd.to_datetime(calib_df["target_timestamp"]).to_numpy()
    unique_times = np.array(sorted(pd.unique(timestamps)))
    if len(unique_times) < 6:
        train_mask = np.zeros(len(calib_df), dtype=bool)
        tune_mask = np.zeros(len(calib_df), dtype=bool)
        interval_mask = np.zeros(len(calib_df), dtype=bool)
        cutoff = unique_times[max(1, len(unique_times) // 2)] if len(unique_times) > 1 else unique_times[0]
        train_mask = (timestamps < cutoff) & (targets <= cutoff)
        tune_mask = ~train_mask
        interval_mask = tune_mask.copy()
        return train_mask, tune_mask, interval_mask

    candidate_fracs = [
        (0.55, 0.80),
        (0.60, 0.82),
        (0.50, 0.78),
        (0.50, 0.75),
    ]
    min_train_rows = 128
    min_tune_rows = 64
    min_interval_rows = 64

    for train_frac, interval_frac in candidate_fracs:
        train_idx = max(1, min(len(unique_times) - 2, int(len(unique_times) * train_frac)))
        interval_idx = max(train_idx + 1, min(len(unique_times) - 1, int(len(unique_times) * interval_frac)))
        train_cutoff = unique_times[train_idx]
        interval_cutoff = unique_times[interval_idx]
        train_mask = (timestamps < train_cutoff) & (targets <= train_cutoff)
        tune_mask = (timestamps >= train_cutoff) & (timestamps < interval_cutoff) & (targets <= interval_cutoff)
        interval_mask = timestamps >= interval_cutoff
        if (
            int(train_mask.sum()) >= min_train_rows
            and int(tune_mask.sum()) >= min_tune_rows
            and int(interval_mask.sum()) >= min_interval_rows
        ):
            return train_mask, tune_mask, interval_mask

    train_idx = max(1, min(len(unique_times) - 2, int(len(unique_times) * 0.60)))
    interval_idx = max(train_idx + 1, min(len(unique_times) - 1, int(len(unique_times) * 0.85)))
    train_cutoff = unique_times[train_idx]
    interval_cutoff = unique_times[interval_idx]
    train_mask = (timestamps < train_cutoff) & (targets <= train_cutoff)
    tune_mask = (timestamps >= train_cutoff) & (timestamps < interval_cutoff) & (targets <= interval_cutoff)
    interval_mask = timestamps >= interval_cutoff
    if int(tune_mask.sum()) < 32:
        tune_mask = ~train_mask
    if int(interval_mask.sum()) < 32:
        interval_mask = tune_mask.copy()
    return train_mask, tune_mask, interval_mask


def fit_deep_agent(
    calib_df: pd.DataFrame,
    calib_predictions: Dict[str, np.ndarray],
    config: SimulationConfig,
    expert_names: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    fit_start = time.perf_counter()
    gate_expert_names = list(expert_names or DEEP_AGENT_EXPERTS)
    train_mask, tune_mask, interval_mask = build_deep_agent_time_masks(calib_df)
    if int(train_mask.sum()) < 64 or int(tune_mask.sum()) < 64:
        train_mask = np.zeros(len(calib_df), dtype=bool)
        train_mask[: max(64, int(len(calib_df) * 0.7))] = True
        tune_mask = ~train_mask
        interval_mask = tune_mask.copy()

    gate_train_df = calib_df.loc[train_mask].reset_index(drop=True)
    gate_tune_df = calib_df.loc[tune_mask].reset_index(drop=True)

    train_predictions = {
        name: calib_predictions[name][np.where(train_mask)[0]]
        for name in gate_expert_names
    }
    tune_predictions = {
        name: calib_predictions[name][np.where(tune_mask)[0]]
        for name in gate_expert_names
    }

    train_dataset, scaler, fill_values = make_deep_agent_dataset(
        gate_train_df,
        train_predictions,
        gate_expert_names,
        scaler=None,
        fill_values=None,
    )
    tune_dataset, _, _ = make_deep_agent_dataset(
        gate_tune_df,
        tune_predictions,
        gate_expert_names,
        scaler=scaler,
        fill_values=fill_values,
    )

    device = torch.device("cpu")
    set_torch_seed(config.seed + 11)
    residual_scale = 0.18 if config.horizon <= 6 else (0.10 if config.horizon <= 24 else (0.05 if config.horizon <= 168 else 0.03))
    gate_hidden_size = config.gate_hidden_size if config.horizon <= 24 else int(round(config.gate_hidden_size * 1.25))
    model = DeepGatingAgent(
        input_dim=train_dataset.tensors[0].shape[1],
        n_series=int(calib_df["series_id"].max()) + 1,
        n_experts=len(gate_expert_names),
        hidden_size=gate_hidden_size,
        residual_scale=residual_scale,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-5)
    loss_fn = nn.SmoothL1Loss()
    train_loader = DataLoader(train_dataset, batch_size=config.gate_batch_size, shuffle=True)
    tune_loader = DataLoader(tune_dataset, batch_size=config.gate_batch_size, shuffle=False)
    entropy_weight = deep_agent_entropy_weight(config.horizon)
    relative_weight = deep_agent_relative_loss_weight(config.horizon)
    relative_floor = deep_agent_relative_loss_floor(config.horizon)

    best_state = None
    best_val = float("inf")
    patience = 0

    for _epoch in range(config.gate_epochs):
        model.train()
        for batch_x, batch_expert, batch_y, batch_sid in train_loader:
            batch_x = batch_x.to(device)
            batch_expert = batch_expert.to(device)
            batch_y = batch_y.to(device)
            batch_sid = batch_sid.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred, weights = model(batch_x, batch_sid, batch_expert)
            entropy = -torch.mean(torch.sum(weights * torch.log(weights + 1e-8), dim=1))
            smooth_loss = loss_fn(pred, batch_y)
            denom = torch.clamp(torch.abs(batch_y), min=relative_floor)
            relative_loss = torch.mean(torch.abs(pred - batch_y) / denom)
            loss = (1.0 - relative_weight) * smooth_loss + relative_weight * relative_loss - entropy_weight * entropy
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        tune_errors: List[float] = []
        with torch.no_grad():
            for batch_x, batch_expert, batch_y, batch_sid in tune_loader:
                batch_x = batch_x.to(device)
                batch_expert = batch_expert.to(device)
                batch_y = batch_y.to(device)
                batch_sid = batch_sid.to(device)
                pred, _ = model(batch_x, batch_sid, batch_expert)
                tune_errors.append(torch.mean(torch.abs(pred - batch_y)).item())

        tune_mae = float(np.mean(tune_errors))
        if tune_mae < best_val:
            best_val = tune_mae
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 4:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.cpu()

    tune_gate_norm, tune_weights = predict_deep_agent_details(model, tune_dataset, config.gate_batch_size, torch.device("cpu"))
    tune_scale = gate_tune_df["series_scale"].to_numpy(dtype=float)
    tune_gate = tune_gate_norm * tune_scale
    y_tune = gate_tune_df["target"].to_numpy(dtype=float)
    raw_fallback_predictions = {
        name: calib_predictions[name][np.where(tune_mask)[0]]
        for name in ["ensemble", "seasonal", "short", "long", "ann", "nbeats", "patchtst", "dlinear", "cnn", "rnn", "lstm"]
        if name in calib_predictions
    }
    candidate_fallbacks = rank_fallback_candidates(y_tune, raw_fallback_predictions, config.horizon)
    alpha_grid = deep_agent_alpha_grid(config.horizon)
    best_alpha = 1.0
    best_fallback = candidate_fallbacks[0] if candidate_fallbacks else gate_expert_names[0]
    best_score = deep_agent_selection_score(y_tune, tune_gate, config.horizon)
    best_mae = mae(y_tune, tune_gate)
    best_mape = mape(y_tune, tune_gate)
    for fallback_name in candidate_fallbacks:
        fallback_pred = raw_fallback_predictions[fallback_name]
        for alpha in alpha_grid:
            blended = alpha * tune_gate + (1.0 - alpha) * fallback_pred
            candidate_score = deep_agent_selection_score(y_tune, blended, config.horizon)
            candidate_mae = mae(y_tune, blended)
            candidate_mape = mape(y_tune, blended)
            better = candidate_score < best_score - 1e-9
            tie = math.isclose(candidate_score, best_score, rel_tol=1e-6, abs_tol=1e-6)
            if better or (tie and (candidate_mape < best_mape - 1e-9 or (math.isclose(candidate_mape, best_mape, rel_tol=1e-6, abs_tol=1e-6) and candidate_mae < best_mae - 1e-9))):
                best_score = candidate_score
                best_mae = candidate_mae
                best_mape = candidate_mape
                best_alpha = float(alpha)
                best_fallback = fallback_name

    per_series_alpha: Dict[int, float] = {}
    per_series_fallback: Dict[int, str] = {}
    tune_series_ids = gate_tune_df["series_id"].astype(int).to_numpy()
    tune_prediction_pool = {name: raw_fallback_predictions[name] for name in candidate_fallbacks}
    for series_id in sorted(np.unique(tune_series_ids)):
        mask = tune_series_ids == int(series_id)
        if mask.sum() < 24:
            continue
        y_series = y_tune[mask]
        gate_series = tune_gate[mask]
        series_best_alpha = best_alpha
        series_best_fallback = best_fallback
        if best_alpha < 0.999 and best_fallback in tune_prediction_pool:
            initial_pred = best_alpha * gate_series + (1.0 - best_alpha) * tune_prediction_pool[best_fallback][mask]
        else:
            initial_pred = gate_series
        series_best_score = deep_agent_selection_score(y_series, initial_pred, config.horizon)
        series_best_mae = mae(y_series, initial_pred)
        series_best_mape = mape(y_series, initial_pred)
        for fallback_name in candidate_fallbacks:
            fallback_series = tune_prediction_pool[fallback_name][mask]
            for alpha in alpha_grid:
                blended = alpha * gate_series + (1.0 - alpha) * fallback_series
                candidate_score = deep_agent_selection_score(y_series, blended, config.horizon)
                candidate_mae = mae(y_series, blended)
                candidate_mape = mape(y_series, blended)
                better = candidate_score < series_best_score - 1e-9
                tie = math.isclose(candidate_score, series_best_score, rel_tol=1e-6, abs_tol=1e-6)
                if better or (tie and (candidate_mape < series_best_mape - 1e-9 or (math.isclose(candidate_mape, series_best_mape, rel_tol=1e-6, abs_tol=1e-6) and candidate_mae < series_best_mae - 1e-9))):
                    series_best_score = candidate_score
                    series_best_mae = candidate_mae
                    series_best_mape = candidate_mape
                    series_best_alpha = float(alpha)
                    series_best_fallback = fallback_name
        per_series_alpha[int(series_id)] = series_best_alpha
        per_series_fallback[int(series_id)] = series_best_fallback

    row_alphas = np.array([float(per_series_alpha.get(int(series_id), best_alpha)) for series_id in tune_series_ids], dtype=float)
    row_fallbacks = np.array([str(per_series_fallback.get(int(series_id), best_fallback)) for series_id in tune_series_ids], dtype=object)
    tune_final = tune_gate.copy()
    for row_idx, fallback_name in enumerate(row_fallbacks):
        alpha = row_alphas[row_idx]
        if alpha < 0.999 and fallback_name in tune_prediction_pool:
            tune_final[row_idx] = alpha * tune_gate[row_idx] + (1.0 - alpha) * tune_prediction_pool[fallback_name][row_idx]

    scale_grid = deep_agent_scale_grid(config.horizon)
    best_scale = 1.0
    best_scaled_score = deep_agent_selection_score(y_tune, tune_final, config.horizon)
    for scale in scale_grid:
        candidate = tune_final * scale
        candidate_score = deep_agent_selection_score(y_tune, candidate, config.horizon)
        if candidate_score < best_scaled_score - 1e-9:
            best_scaled_score = candidate_score
            best_scale = float(scale)

    per_series_scale: Dict[int, float] = {}
    for series_id in sorted(np.unique(tune_series_ids)):
        mask = tune_series_ids == int(series_id)
        if mask.sum() < 24:
            continue
        y_series = y_tune[mask]
        pred_series = tune_final[mask]
        series_best_scale = best_scale
        series_best_score = deep_agent_selection_score(y_series, pred_series * best_scale, config.horizon)
        for scale in scale_grid:
            candidate_score = deep_agent_selection_score(y_series, pred_series * scale, config.horizon)
            if candidate_score < series_best_score - 1e-9:
                series_best_score = candidate_score
                series_best_scale = float(scale)
        per_series_scale[int(series_id)] = series_best_scale

    return {
        "model": model,
        "scaler": scaler,
        "fill_values": fill_values,
        "expert_names": gate_expert_names,
        "alpha": best_alpha,
        "fallback_name": best_fallback,
        "per_series_alpha": per_series_alpha,
        "per_series_fallback": per_series_fallback,
        "scale_factor": best_scale,
        "per_series_scale_factor": per_series_scale,
        "validation_gate_weights": tune_weights,
        "validation_score": best_score,
        "validation_mae": best_mae,
        "validation_mape": best_mape,
        "train_mask": train_mask,
        "tune_mask": tune_mask,
        "interval_mask": interval_mask,
        "training_seconds": float(time.perf_counter() - fit_start),
    }



def predict_deep_agent(
    bundle: Dict[str, object],
    frame: pd.DataFrame,
    predictions: Dict[str, np.ndarray],
    config: SimulationConfig,
) -> Dict[str, object]:
    gate_expert_names = list(bundle.get("expert_names", DEEP_AGENT_EXPERTS))
    dataset, _, _ = make_deep_agent_dataset(
        frame,
        predictions,
        gate_expert_names,
        scaler=bundle["scaler"],
        fill_values=bundle.get("fill_values"),
    )
    gate_norm, gate_weights = predict_deep_agent_details(bundle["model"], dataset, config.gate_batch_size, torch.device("cpu"))
    gate_pred = gate_norm * frame["series_scale"].to_numpy(dtype=float)
    global_alpha = float(bundle["alpha"])
    global_fallback = str(bundle["fallback_name"])
    per_series_alpha = bundle.get("per_series_alpha", {})
    per_series_fallback = bundle.get("per_series_fallback", {})
    global_scale_factor = float(bundle.get("scale_factor", 1.0))
    per_series_scale_factor = bundle.get("per_series_scale_factor", {})
    series_ids = frame["series_id"].astype(int).to_numpy()
    alpha_values = np.array([float(per_series_alpha.get(int(series_id), global_alpha)) for series_id in series_ids], dtype=float)
    fallback_values = np.array([str(per_series_fallback.get(int(series_id), global_fallback)) for series_id in series_ids], dtype=object)
    scale_values = np.array([float(per_series_scale_factor.get(int(series_id), global_scale_factor)) for series_id in series_ids], dtype=float)
    final_pred = gate_pred.copy()
    for row_idx, fallback_name in enumerate(fallback_values):
        alpha = alpha_values[row_idx]
        if alpha < 0.999:
            final_pred[row_idx] = alpha * gate_pred[row_idx] + (1.0 - alpha) * predictions[str(fallback_name)][row_idx]
    final_pred = final_pred * scale_values

    payload: Dict[str, object] = {
        "pred": final_pred,
        "gate_pred": gate_pred,
        "alpha": alpha_values,
        "fallback_name": fallback_values,
        "scale_factor": scale_values,
        "weights": gate_weights,
        "expert_names": gate_expert_names,
    }
    for idx, name in enumerate(gate_expert_names):
        payload[f"weight_{name}"] = gate_weights[:, idx]
    return payload


def fit_deep_agent_intervals(
    calib_df: pd.DataFrame,
    calib_pred: np.ndarray,
    base_half_width: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    if len(calib_df) == 0:
        return {
            "series_widths": {},
            "global_width": 20.0,
            "base_mix": 0.0,
            "global_scale": 1.0,
            "series_base_factors": {},
            "global_base_factor": 1.0,
            "min_base_share": 0.0,
            "interval_coverage": float("nan"),
            "mean_half_width": 20.0,
        }

    residual = np.abs(calib_df["target"].to_numpy(dtype=float) - np.asarray(calib_pred, dtype=float))
    global_width = max(1e-6, float(np.quantile(residual, DESIRED_COVERAGE)))
    base_mix = 0.22 if base_half_width is not None else 0.0
    series_widths: Dict[int, float] = {}
    series_base_factors: Dict[int, float] = {}
    global_base_factor = 1.0
    min_base_share = 0.0

    if base_half_width is not None:
        base_half_width = np.maximum(np.asarray(base_half_width, dtype=float), 1e-6)
        conservative_q = min(0.99, DESIRED_COVERAGE + 0.08)
        base_ratio = residual / base_half_width
        global_base_factor = float(np.clip(np.quantile(base_ratio, conservative_q) * 1.03, 0.60, 1.60))
        for candidate_share in np.linspace(0.55, 1.00, 10):
            candidate_coverage = float(np.mean(residual <= candidate_share * base_half_width))
            if candidate_coverage >= conservative_q - 1e-9:
                min_base_share = float(candidate_share)
                break
        if min_base_share <= 0.0:
            min_base_share = 1.0

    for series_id, slice_df in calib_df.groupby("series_id"):
        idx = slice_df.index.to_numpy()
        series_residual = residual[idx]
        local_width = float(np.quantile(series_residual, DESIRED_COVERAGE))
        if len(series_residual) >= 48:
            local_weight = 0.75
        elif len(series_residual) >= 24:
            local_weight = 0.55
        elif len(series_residual) >= 12:
            local_weight = 0.35
        else:
            local_weight = 0.0

        width = (1.0 - local_weight) * global_width + local_weight * local_width
        if base_half_width is not None:
            base_width = float(np.median(base_half_width[idx]))
            width = max(width, min(base_width * 0.72, global_width * 1.65))
            local_base_factor = float(np.quantile(series_residual / base_half_width[idx], conservative_q))
            base_factor = (1.0 - local_weight) * global_base_factor + local_weight * local_base_factor
            series_base_factors[int(series_id)] = float(np.clip(base_factor, 0.60, 1.60))
        series_widths[int(series_id)] = max(1e-6, float(width))

    row_width = np.array(
        [series_widths.get(int(series_id), global_width) for series_id in calib_df["series_id"].astype(int).to_numpy()],
        dtype=float,
    )
    if base_half_width is not None:
        row_width = (1.0 - base_mix) * row_width + base_mix * base_half_width

    ratios = residual / np.maximum(row_width, 1e-6)
    global_scale = float(np.quantile(ratios, DESIRED_COVERAGE))
    global_scale = float(np.clip(global_scale * 1.02, 0.90, 3.0))
    calibrated_half_width = np.maximum(1e-6, row_width * global_scale)
    if base_half_width is not None:
        row_base_factor = np.array(
            [
                series_base_factors.get(int(series_id), global_base_factor)
                for series_id in calib_df["series_id"].astype(int).to_numpy()
            ],
            dtype=float,
        )
        dynamic_base_half_width = np.maximum(row_base_factor, min_base_share) * base_half_width
        dynamic_base_half_width = np.maximum(dynamic_base_half_width, base_half_width)
        calibrated_half_width = np.maximum(calibrated_half_width, dynamic_base_half_width)

    return {
        "series_widths": series_widths,
        "global_width": global_width,
        "base_mix": base_mix,
        "global_scale": global_scale,
        "series_base_factors": series_base_factors,
        "global_base_factor": global_base_factor,
        "min_base_share": min_base_share,
        "interval_coverage": coverage(
            calib_df["target"].to_numpy(dtype=float),
            np.asarray(calib_pred, dtype=float) - calibrated_half_width,
            np.asarray(calib_pred, dtype=float) + calibrated_half_width,
        ),
        "mean_half_width": float(np.mean(calibrated_half_width)),
    }


def apply_deep_gate_controller(
    base_results_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    test_df: pd.DataFrame,
    all_calib_preds: Dict[str, np.ndarray],
    all_test_preds: Dict[str, np.ndarray],
    gate_expert_names: Sequence[str],
    config: SimulationConfig,
    calib_rule_preds: Dict[str, np.ndarray],
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    controller_train_start = time.perf_counter()
    deep_agent_bundle = fit_deep_agent(calib_df, all_calib_preds, config, expert_names=gate_expert_names)
    effective_gate_expert_names = list(deep_agent_bundle["expert_names"])
    interval_mask = np.asarray(deep_agent_bundle.get("interval_mask"), dtype=bool)
    if interval_mask.shape[0] != len(calib_df) or int(interval_mask.sum()) < 32:
        interval_mask = np.ones(len(calib_df), dtype=bool)
    interval_idx = np.where(interval_mask)[0]
    interval_df = calib_df.iloc[interval_idx].reset_index(drop=True)
    interval_predictions = {
        name: preds[interval_idx]
        for name, preds in all_calib_preds.items()
    }
    interval_deep_outputs = predict_deep_agent(deep_agent_bundle, interval_df, interval_predictions, config)
    base_rule_half_width = (
        (
            base_results_df["upper_agent"].to_numpy(dtype=float)
            - base_results_df["lower_agent"].to_numpy(dtype=float)
        )
        / 2.0
    )
    # Calibration-only reference widths: replay the rule controller on the interval rows,
    # seeded with calibration outcomes that matured before the first of them.
    # (Never use base_results_df here: it holds test-period, feedback-driven widths.)
    history_mask = (calib_df["target_timestamp"] <= interval_df["timestamp"].min()).to_numpy()
    history_df = calib_df.loc[history_mask].reset_index(drop=True)
    history_preds = {name: np.asarray(pred)[history_mask] for name, pred in calib_rule_preds.items()}
    replay = evaluate_agent(
        history_df,
        interval_df,
        history_preds,
        {name: np.asarray(pred)[interval_idx] for name, pred in calib_rule_preds.items()},
        *fit_agent_priors(history_df, history_preds),
    )
    base_interval_half_width = (replay["upper_agent"].to_numpy() - replay["lower_agent"].to_numpy()) / 2.0
    interval_bundle = fit_deep_agent_intervals(
        interval_df,
        interval_deep_outputs["pred"],
        base_half_width=base_interval_half_width,
    )
    deep_agent_bundle["controller_training_seconds"] = float(time.perf_counter() - controller_train_start)
    series_ids = test_df["series_id"].astype(int).to_numpy()
    static_half_width = np.array(
        [
            interval_bundle["series_widths"].get(int(series_id), float(interval_bundle["global_width"]))
            for series_id in series_ids
        ],
        dtype=float,
    )
    base_test_half_width = base_rule_half_width
    base_mix = float(interval_bundle.get("base_mix", 0.0))
    half_width = (1.0 - base_mix) * static_half_width + base_mix * base_test_half_width
    half_width = np.maximum(MIN_INTERVAL_FRACTION * test_df["series_scale"].to_numpy(), half_width * float(interval_bundle["global_scale"]))
    base_floor_factor = np.array(
        [
            interval_bundle["series_base_factors"].get(int(series_id), float(interval_bundle["global_base_factor"]))
            for series_id in series_ids
        ],
        dtype=float,
    )
    dynamic_floor_factor = np.maximum(base_floor_factor, float(interval_bundle.get("min_base_share", 0.0)))
    dynamic_floor_factor = np.maximum(dynamic_floor_factor, 1.0)
    half_width = np.maximum(half_width, dynamic_floor_factor * base_test_half_width)
    deep_agent_bundle["interval_calibration"] = interval_bundle

    test_deep_outputs, controller_inference_seconds = timed_call(
        lambda: predict_deep_agent(deep_agent_bundle, test_df, all_test_preds, config),
        repeats=1,
        warmup=False,
    )
    deep_agent_bundle["controller_inference_seconds"] = float(controller_inference_seconds)

    deep_results_df = base_results_df.copy()
    deep_results_df["pred_agent"] = test_deep_outputs["pred"]
    deep_results_df["pred_agent_gate"] = test_deep_outputs["gate_pred"]
    deep_results_df["agent_gate_alpha"] = test_deep_outputs["alpha"]
    deep_results_df["agent_gate_fallback"] = test_deep_outputs["fallback_name"]
    deep_results_df["agent_gate_scale_factor"] = test_deep_outputs["scale_factor"]
    for name in effective_gate_expert_names:
        deep_results_df[f"agent_gate_weight_{name}"] = test_deep_outputs[f"weight_{name}"]
    dominant_gate_idx = np.argmax(test_deep_outputs["weights"], axis=1)
    dominant_gate_names = [effective_gate_expert_names[int(idx)] for idx in dominant_gate_idx]
    deep_results_df["lower_agent"] = test_deep_outputs["pred"] - half_width
    deep_results_df["upper_agent"] = test_deep_outputs["pred"] + half_width
    deep_results_df["chosen_action"] = [f"deep_gate:{name}" for name in dominant_gate_names]
    return deep_results_df, deep_agent_bundle


def choose_meta_agent_candidates(
    calib_df: pd.DataFrame,
    prediction_pool: Dict[str, np.ndarray],
    horizon: int,
) -> List[str]:
    if not prediction_pool:
        return []

    candidate_metrics_df = build_meta_candidate_metrics(
        calib_df,
        prediction_pool,
        horizon,
        selected_names=[],
    )
    ranking_df = rank_meta_candidates_from_oof_metrics(candidate_metrics_df)
    ranked_names = ranking_df["model"].astype(str).tolist()
    limit = 8 if horizon <= 24 else 6
    selected = ranked_names[: min(limit, len(ranked_names))]
    must_keep = ["ensemble", "rule_agent"]
    for name in must_keep:
        if name in prediction_pool and name not in selected:
            selected.append(name)

    classical_names = {"rule_agent", "ensemble", "long", "short", "seasonal"}
    best_neural = next((name for name in ranked_names if name not in classical_names), None)
    best_classical = next((name for name in ranked_names if name in classical_names), None)
    for name in [best_classical, best_neural]:
        if name and name not in selected:
            selected.append(name)
    return list(dict.fromkeys(selected))


def blended_candidate_prediction(
    prediction_pool: Dict[str, np.ndarray],
    primary_name: str,
    secondary_name: str,
    alpha: float,
) -> np.ndarray:
    primary_pred = np.asarray(prediction_pool[primary_name], dtype=float)
    secondary_pred = np.asarray(prediction_pool[secondary_name], dtype=float)
    return alpha * primary_pred + (1.0 - alpha) * secondary_pred


def fit_best_meta_blend(
    y_true: np.ndarray,
    prediction_pool: Dict[str, np.ndarray],
    candidate_names: Sequence[str],
    horizon: int,
    series_ids: Optional[np.ndarray] = None,
    max_models_to_consider: int = 4,
) -> Dict[str, object]:
    frame = pd.DataFrame(
        {
            "target": np.asarray(y_true, dtype=float),
            "series_id": (
                np.asarray(series_ids, dtype=int)
                if series_ids is not None
                else np.arange(len(y_true), dtype=int)
            ),
        }
    )
    if "series_id" in prediction_pool:
        raise ValueError("Prediction pool must not contain a reserved 'series_id' key.")

    tail_len = min(len(frame), max(48, len(frame) // 3))
    tail_slice = slice(len(frame) - tail_len, len(frame))
    static_candidate_names = [name for name in candidate_names if name != "rule_agent"]

    def score_preds(preds: np.ndarray) -> Tuple[float, float, float]:
        preds = np.asarray(preds, dtype=float)
        overall_mape = mape(frame["target"].to_numpy(dtype=float), preds)
        tail_mape = mape(frame["target"].to_numpy(dtype=float)[tail_slice], preds[tail_slice])
        candidate_mae = mae(frame["target"].to_numpy(dtype=float), preds)
        ape = 100.0 * np.abs(frame["target"].to_numpy(dtype=float) - preds) / np.maximum(
            np.abs(frame["target"].to_numpy(dtype=float)),
            10.0,
        )
        p90_ape = float(np.quantile(ape, 0.90))
        series_mapes: List[float] = []
        for _, series_slice in frame.groupby("series_id"):
            idx = series_slice.index.to_numpy()
            if len(idx) >= 12:
                series_mapes.append(mape(frame["target"].to_numpy(dtype=float)[idx], preds[idx]))
        if series_mapes:
            p75_series_mape = float(np.quantile(series_mapes, 0.75))
            worst_series_mape = float(np.max(series_mapes))
        else:
            p75_series_mape = overall_mape
            worst_series_mape = overall_mape

        objective = (
            0.46 * overall_mape
            + 0.18 * tail_mape
            + 0.12 * p75_series_mape
            + 0.09 * worst_series_mape
            + 0.15 * p90_ape
        )
        return float(objective), float(overall_mape), float(candidate_mae)

    scored_rows: List[Tuple[float, float, float, str]] = []
    for name in candidate_names:
        objective, overall_mape, candidate_mae = score_preds(np.asarray(prediction_pool[name], dtype=float))
        scored_rows.append((objective, overall_mape, candidate_mae, name))
    scored_rows.sort()
    best_score, best_mape, best_mae, best_name = scored_rows[0]
    best_plan = {
        "primary": best_name,
        "secondary": best_name,
        "tertiary": best_name,
        "alpha": 1.0,
        "beta": 1.0,
        "score": float(best_score),
        "mape": float(best_mape),
        "mae": float(best_mae),
    }

    support_names = [name for _, _, _, name in scored_rows if name != best_name][:2]
    if not support_names:
        return best_plan

    support_scores = np.array(
        [
            max(
                1e-6,
                next(score for score, _, _, name in scored_rows if name == support_name),
            )
            for support_name in support_names
        ],
        dtype=float,
    )
    support_weights = (1.0 / support_scores) / np.sum(1.0 / support_scores)
    support_blend = np.zeros(len(frame), dtype=float)
    for weight, support_name in zip(support_weights, support_names):
        support_blend += float(weight) * np.asarray(prediction_pool[support_name], dtype=float)
    support_score, support_mape, support_mae = score_preds(support_blend)

    if best_name == "rule_agent":
        relative_gain = max(0.0, support_score - best_score) / max(support_score, 1e-6)
        alpha = float(np.clip(0.1 + 0.8 * (relative_gain / 0.05), 0.1, 0.9))
        blend_preds = float(alpha) * np.asarray(prediction_pool[best_name], dtype=float) + (1.0 - float(alpha)) * support_blend
        blend_score, blend_mape, blend_mae = score_preds(blend_preds)
        return {
            "primary": best_name,
            "secondary": support_names[0],
            "tertiary": support_names[1] if len(support_names) > 1 else support_names[0],
            "alpha": alpha,
            "beta": float(support_weights[0]),
            "score": float(blend_score),
            "mape": float(blend_mape),
            "mae": float(blend_mae),
        }

    for alpha in np.linspace(0.1, 0.9, 9):
        blend_preds = float(alpha) * np.asarray(prediction_pool[best_name], dtype=float) + (1.0 - float(alpha)) * support_blend
        blend_score, blend_mape, blend_mae = score_preds(blend_preds)
        better = blend_score < float(best_plan["score"]) - 1e-9
        tie = math.isclose(blend_score, float(best_plan["score"]), rel_tol=1e-6, abs_tol=1e-6)
        if better or (
            tie
            and (
                blend_mape < float(best_plan["mape"]) - 1e-9
                or (
                    math.isclose(blend_mape, float(best_plan["mape"]), rel_tol=1e-6, abs_tol=1e-6)
                    and blend_mae < float(best_plan["mae"]) - 1e-9
                )
            )
        ):
            best_plan = {
                "primary": best_name,
                "secondary": support_names[0],
                "tertiary": support_names[1] if len(support_names) > 1 else support_names[0],
                "alpha": float(alpha),
                "beta": float(support_weights[0]),
                "score": float(blend_score),
                "mape": float(blend_mape),
                "mae": float(blend_mae),
            }

    return best_plan


def fit_meta_agent_plans(
    calib_df: pd.DataFrame,
    prediction_pool: Dict[str, np.ndarray],
    candidate_names: Sequence[str],
    horizon: int,
) -> Tuple[Dict[int, Dict[str, object]], Dict[str, object]]:
    series_plans: Dict[int, Dict[str, object]] = {}
    for series_id, slice_df in calib_df.groupby("series_id"):
        idx = slice_df.index.to_numpy()
        if len(idx) < 12:
            continue
        slice_predictions = {
            name: np.asarray(prediction_pool[name], dtype=float)[idx]
            for name in candidate_names
        }
        series_plans[int(series_id)] = fit_best_meta_blend(
            y_true=slice_df["target"].to_numpy(dtype=float),
            prediction_pool=slice_predictions,
            candidate_names=candidate_names,
            horizon=horizon,
            series_ids=slice_df["series_id"].to_numpy(dtype=int),
        )

    global_plan = fit_best_meta_blend(
        y_true=calib_df["target"].to_numpy(dtype=float),
        prediction_pool={name: np.asarray(prediction_pool[name], dtype=float) for name in candidate_names},
        candidate_names=candidate_names,
        horizon=horizon,
        series_ids=calib_df["series_id"].to_numpy(dtype=int),
    )
    return series_plans, global_plan


def build_meta_agent_selection_masks(calib_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    history_mask, tune_mask, interval_mask = build_deep_agent_time_masks(calib_df)
    history_mask = np.asarray(history_mask, dtype=bool)
    selection_mask = np.asarray(tune_mask, dtype=bool) | np.asarray(interval_mask, dtype=bool)

    if (
        history_mask.shape[0] != len(calib_df)
        or selection_mask.shape[0] != len(calib_df)
        or int(history_mask.sum()) < 64
        or int(selection_mask.sum()) < 64
    ):
        timestamps = pd.to_datetime(calib_df["timestamp"]).to_numpy()
        unique_times = np.array(sorted(pd.unique(timestamps)))
        if len(unique_times) <= 2:
            history_mask = np.zeros(len(calib_df), dtype=bool)
            history_mask[: max(1, len(calib_df) // 2)] = True
            selection_mask = ~history_mask
        else:
            cutoff_idx = max(1, min(len(unique_times) - 1, int(round(len(unique_times) * 0.60))))
            cutoff = unique_times[cutoff_idx]
            history_mask = timestamps < cutoff
            selection_mask = ~history_mask
        if int(selection_mask.sum()) < 32:
            selection_mask = np.zeros(len(calib_df), dtype=bool)
            selection_mask[-max(32, len(calib_df) // 3) :] = True
            history_mask = ~selection_mask
        if int(history_mask.sum()) < 32:
            history_mask = np.zeros(len(calib_df), dtype=bool)
            history_mask[: max(32, len(calib_df) // 2)] = True
            selection_mask = ~history_mask

    return history_mask, selection_mask


def build_meta_agent_validation_folds(calib_df: pd.DataFrame) -> List[Tuple[np.ndarray, np.ndarray]]:
    timestamps = pd.to_datetime(calib_df["timestamp"]).to_numpy()
    unique_times = np.array(sorted(pd.unique(timestamps)))
    if len(unique_times) < 5:
        history_mask, selection_mask = build_meta_agent_selection_masks(calib_df)
        return [(history_mask, selection_mask)]

    time_chunks = [chunk for chunk in np.array_split(unique_times, 5) if len(chunk) > 0]
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for eval_chunk_pos in range(2, len(time_chunks)):
        eval_chunk = time_chunks[eval_chunk_pos]
        history_cutoff = eval_chunk[0]
        history_mask = (timestamps < history_cutoff) & (calib_df["target_timestamp"].to_numpy() <= history_cutoff)
        selection_mask = np.isin(timestamps, eval_chunk)
        if int(history_mask.sum()) >= 64 and int(selection_mask.sum()) >= 32:
            folds.append((history_mask, selection_mask))

    if not folds:
        history_mask, selection_mask = build_meta_agent_selection_masks(calib_df)
        folds.append((history_mask, selection_mask))
    return folds


def metric_summary_row(y_true: np.ndarray, y_pred: np.ndarray, horizon: int) -> Dict[str, float]:
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "smape": smape(y_true, y_pred),
        "mape": mape(y_true, y_pred),
        "objective": calibration_model_score(y_true, y_pred, horizon),
    }


def meta_stack_blend_grid(horizon: int) -> np.ndarray:
    if horizon <= 6:
        return np.linspace(0.15, 0.70, 12)
    if horizon <= 24:
        return np.linspace(0.05, 0.60, 12)
    if horizon <= 168:
        return np.linspace(0.0, 0.40, 9)
    return np.linspace(0.0, 0.30, 7)


def meta_stacker_alpha_grid(horizon: int) -> np.ndarray:
    if horizon <= 24:
        return np.array([0.25, 0.5, 1.0, 2.0, 4.0], dtype=float)
    if horizon <= 168:
        return np.array([0.5, 1.0, 2.0, 4.0, 8.0], dtype=float)
    return np.array([1.0, 2.0, 4.0, 8.0], dtype=float)


def build_meta_candidate_metrics(
    selection_df: pd.DataFrame,
    prediction_pool: Dict[str, np.ndarray],
    horizon: int,
    selected_names: Sequence[str],
) -> pd.DataFrame:
    fold_ids = (
        selection_df["meta_fold_id"].astype(int).to_numpy()
        if "meta_fold_id" in selection_df.columns
        else np.zeros(len(selection_df), dtype=int)
    )
    y_true = selection_df["target"].to_numpy(dtype=float)
    rows: List[Dict[str, object]] = []

    for model_name, preds in prediction_pool.items():
        preds = np.asarray(preds, dtype=float)
        overall = metric_summary_row(y_true, preds, horizon)
        rows.append(
            {
                "row_scope": "overall",
                "fold_id": -1,
                "model": str(model_name),
                "selected_for_meta": bool(model_name in selected_names),
                "n_rows": int(len(selection_df)),
                **overall,
            }
        )
        for fold_id in sorted(np.unique(fold_ids)):
            mask = fold_ids == int(fold_id)
            fold_metrics = metric_summary_row(y_true[mask], preds[mask], horizon)
            rows.append(
                {
                    "row_scope": "fold",
                    "fold_id": int(fold_id),
                    "model": str(model_name),
                    "selected_for_meta": bool(model_name in selected_names),
                    "n_rows": int(mask.sum()),
                    **fold_metrics,
                }
            )

    return pd.DataFrame(rows).sort_values(["row_scope", "mape", "mae", "model"]).reset_index(drop=True)


def rank_meta_candidates_from_oof_metrics(candidate_metrics_df: pd.DataFrame) -> pd.DataFrame:
    overall_df = candidate_metrics_df[candidate_metrics_df["row_scope"] == "overall"].copy()
    fold_df = candidate_metrics_df[candidate_metrics_df["row_scope"] == "fold"].copy()
    if overall_df.empty:
        return pd.DataFrame(columns=["model", "selection_score"])

    if fold_df.empty:
        ranking_df = overall_df[["model", "objective", "mape", "mae"]].copy()
        ranking_df["mean_fold_objective"] = ranking_df["objective"]
        ranking_df["p75_fold_objective"] = ranking_df["objective"]
        ranking_df["worst_fold_objective"] = ranking_df["objective"]
        ranking_df["std_fold_objective"] = 0.0
        ranking_df["fold_win_count"] = 0
    else:
        best_fold_objective = fold_df.groupby("fold_id")["objective"].transform("min")
        fold_df = fold_df.copy()
        fold_df["fold_win"] = np.isclose(
            fold_df["objective"].to_numpy(dtype=float),
            best_fold_objective.to_numpy(dtype=float),
            rtol=1e-6,
            atol=1e-6,
        ).astype(int)
        fold_summary = (
            fold_df.groupby("model", as_index=False)
            .agg(
                mean_fold_objective=("objective", "mean"),
                p75_fold_objective=("objective", lambda s: float(np.quantile(np.asarray(s, dtype=float), 0.75))),
                worst_fold_objective=("objective", "max"),
                std_fold_objective=("objective", lambda s: float(np.std(np.asarray(s, dtype=float), ddof=0))),
                fold_win_count=("fold_win", "sum"),
            )
        )
        ranking_df = overall_df[["model", "objective", "mape", "mae"]].merge(fold_summary, on="model", how="left")

    ranking_df["selection_score"] = (
        0.50 * ranking_df["objective"].astype(float)
        + 0.20 * ranking_df["mean_fold_objective"].astype(float)
        + 0.15 * ranking_df["p75_fold_objective"].astype(float)
        + 0.10 * ranking_df["worst_fold_objective"].astype(float)
        + 0.05 * ranking_df["std_fold_objective"].astype(float)
    )
    ranking_df = ranking_df.sort_values(
        ["selection_score", "mape", "mae", "fold_win_count", "model"],
        ascending=[True, True, True, False, True],
    ).reset_index(drop=True)
    ranking_df["rank"] = np.arange(1, len(ranking_df) + 1)
    return ranking_df


META_STATIC_ANCHOR_PRIORITY = ["ensemble", "short", "seasonal", "long"]


def choose_meta_static_anchor(
    ranking_df: pd.DataFrame,
    candidate_names: Sequence[str],
) -> Optional[str]:
    available_names = {str(name) for name in candidate_names}
    ranked_names = [
        str(name)
        for name in ranking_df["model"].astype(str).tolist()
        if str(name) in available_names
    ]
    for name in META_STATIC_ANCHOR_PRIORITY:
        if name in available_names and name in ranked_names:
            return name
    return next((name for name in ranked_names if name != "rule_agent"), None)


def meta_bundle_fold_profile(bundle: Dict[str, object]) -> Dict[str, float]:
    oof_metrics = dict(bundle.get("oof_meta_metrics", {}))
    fallback_objective = float(oof_metrics.get("objective", float("inf")))
    fallback_mape = float(oof_metrics.get("mape", float("inf")))
    tuning_df = bundle.get("tuning_df")
    if not isinstance(tuning_df, pd.DataFrame) or tuning_df.empty:
        return {
            "mean_fold_objective": fallback_objective,
            "p75_fold_objective": fallback_objective,
            "worst_fold_objective": fallback_objective,
            "std_fold_objective": 0.0,
            "mean_fold_mape": fallback_mape,
            "worst_fold_mape": fallback_mape,
        }

    fold_mask = tuning_df["row_scope"].eq("fold").to_numpy()
    hyperparameter_columns = {
        "ridge_alpha": "ridge_alpha",
        "stack_blend": "stack_blend",
        "shrink": "shrink",
        "gap_floor": "gap_floor",
    }
    for column_name, bundle_key in hyperparameter_columns.items():
        if column_name in tuning_df.columns and bundle_key in bundle:
            fold_mask = fold_mask & np.isclose(
                tuning_df[column_name].to_numpy(dtype=float),
                float(bundle[bundle_key]),
                rtol=1e-6,
                atol=1e-6,
            )
    fold_df = tuning_df.loc[fold_mask].copy()
    if fold_df.empty:
        return {
            "mean_fold_objective": fallback_objective,
            "p75_fold_objective": fallback_objective,
            "worst_fold_objective": fallback_objective,
            "std_fold_objective": 0.0,
            "mean_fold_mape": fallback_mape,
            "worst_fold_mape": fallback_mape,
        }

    fold_objectives = fold_df["objective"].to_numpy(dtype=float)
    fold_mapes = fold_df["mape"].to_numpy(dtype=float)
    return {
        "mean_fold_objective": float(np.mean(fold_objectives)),
        "p75_fold_objective": float(np.quantile(fold_objectives, 0.75)),
        "worst_fold_objective": float(np.max(fold_objectives)),
        "std_fold_objective": float(np.std(fold_objectives, ddof=0)),
        "mean_fold_mape": float(np.mean(fold_mapes)),
        "worst_fold_mape": float(np.max(fold_mapes)),
    }


def meta_bundle_stability_score(profile: Dict[str, float]) -> float:
    return float(
        0.55 * float(profile["worst_fold_objective"])
        + 0.30 * float(profile["p75_fold_objective"])
        + 0.15 * float(profile["std_fold_objective"])
    )


def meta_anchor_objective_tolerance(horizon: int) -> float:
    if horizon <= 24:
        return 3.0e-4
    if horizon <= 168:
        return 2.5e-4
    return 2.0e-4


def meta_anchor_mape_tolerance(horizon: int) -> float:
    if horizon <= 24:
        return 0.03
    if horizon <= 168:
        return 0.04
    return 0.05


def meta_anchor_stability_margin(horizon: int) -> float:
    if horizon <= 24:
        return 1.0e-4
    if horizon <= 168:
        return 8.0e-5
    return 6.0e-5


def should_prefer_meta_anchor_bundle(
    current_bundle: Dict[str, object],
    anchor_bundle: Dict[str, object],
    horizon: int,
) -> bool:
    current_metrics = dict(current_bundle["oof_meta_metrics"])
    anchor_metrics = dict(anchor_bundle["oof_meta_metrics"])
    current_profile = meta_bundle_fold_profile(current_bundle)
    anchor_profile = meta_bundle_fold_profile(anchor_bundle)
    current_stability = meta_bundle_stability_score(current_profile)
    anchor_stability = meta_bundle_stability_score(anchor_profile)
    objective_tolerance = meta_anchor_objective_tolerance(horizon)
    mape_tolerance = meta_anchor_mape_tolerance(horizon)
    stability_margin = meta_anchor_stability_margin(horizon)

    better_objective = float(anchor_metrics["objective"]) < float(current_metrics["objective"]) - 1e-9
    within_objective = float(anchor_metrics["objective"]) <= float(current_metrics["objective"]) + objective_tolerance
    not_worse_mape = float(anchor_metrics["mape"]) <= float(current_metrics["mape"]) + mape_tolerance
    better_mape = float(anchor_metrics["mape"]) < float(current_metrics["mape"]) - 1e-9
    better_stability = (
        anchor_stability < current_stability - stability_margin
        or float(anchor_profile["worst_fold_objective"]) < float(current_profile["worst_fold_objective"]) - stability_margin
        or float(anchor_profile["p75_fold_objective"]) < float(current_profile["p75_fold_objective"]) - stability_margin
    )
    return better_objective or (within_objective and not_worse_mape and (better_mape or better_stability))


def meta_guard_soft_ratio(horizon: int) -> float:
    if horizon <= 24:
        return 1.01
    if horizon <= 168:
        return 1.015
    return 1.02


def meta_guard_hard_ratio(horizon: int) -> float:
    if horizon <= 24:
        return 1.04
    if horizon <= 168:
        return 1.05
    return 1.06


def meta_guard_controller_floor(horizon: int) -> float:
    if horizon <= 24:
        return 0.0
    if horizon <= 168:
        return 0.10
    return 0.15


def build_meta_anchor_guard(
    selection_df: pd.DataFrame,
    controller_selection_pred: np.ndarray,
    anchor_selection_pred: np.ndarray,
    horizon: int,
) -> Dict[str, float]:
    if "series_scale" in selection_df.columns:
        scale = np.maximum(selection_df["series_scale"].to_numpy(dtype=float), 1.0)
    else:
        scale = np.ones(len(selection_df), dtype=float)
    gap_norm = np.abs(np.asarray(controller_selection_pred, dtype=float) - np.asarray(anchor_selection_pred, dtype=float)) / scale
    gap_q = 0.75 if horizon <= 24 else (0.80 if horizon <= 168 else 0.85)
    gap_threshold = float(np.quantile(gap_norm, gap_q)) if len(gap_norm) else 0.0
    return {
        "soft_ratio": float(meta_guard_soft_ratio(horizon)),
        "hard_ratio": float(meta_guard_hard_ratio(horizon)),
        "controller_floor": float(meta_guard_controller_floor(horizon)),
        "gap_threshold": max(0.0, gap_threshold),
    }


def apply_meta_online_anchor_guard(
    selection_df: pd.DataFrame,
    controller_selection_pred: np.ndarray,
    anchor_selection_pred: np.ndarray,
    test_df: pd.DataFrame,
    controller_test_pred: np.ndarray,
    anchor_test_pred: np.ndarray,
    horizon: int,
    guard_bundle: Dict[str, float],
    feedback: bool = True,
) -> Dict[str, object]:
    selection_order = issue_order(selection_df)
    selection_df = selection_df.iloc[selection_order]
    controller_selection_pred = np.asarray(controller_selection_pred)[selection_order]
    anchor_selection_pred = np.asarray(anchor_selection_pred)[selection_order]
    controller_selection_pred = np.asarray(controller_selection_pred, dtype=float)
    anchor_selection_pred = np.asarray(anchor_selection_pred, dtype=float)
    controller_test_pred = np.asarray(controller_test_pred, dtype=float)
    anchor_test_pred = np.asarray(anchor_test_pred, dtype=float)

    selection_target = selection_df["target"].to_numpy(dtype=float)
    global_controller_history = list(np.abs(selection_target - controller_selection_pred))
    global_anchor_history = list(np.abs(selection_target - anchor_selection_pred))

    selection_series_ids = selection_df["series_id"].astype(int).to_numpy()
    test_series_ids = test_df["series_id"].astype(int).to_numpy()
    all_series_ids = sorted(set(selection_series_ids.tolist()) | set(test_series_ids.tolist()))
    series_controller_history: Dict[int, List[float]] = {int(series_id): [] for series_id in all_series_ids}
    series_anchor_history: Dict[int, List[float]] = {int(series_id): [] for series_id in all_series_ids}
    for row_idx, series_id in enumerate(selection_series_ids):
        series_controller_history[int(series_id)].append(float(abs(selection_target[row_idx] - controller_selection_pred[row_idx])))
        series_anchor_history[int(series_id)].append(float(abs(selection_target[row_idx] - anchor_selection_pred[row_idx])))

    if "series_scale" in test_df.columns:
        test_scale = np.maximum(test_df["series_scale"].to_numpy(dtype=float), 1.0)
    else:
        test_scale = np.ones(len(test_df), dtype=float)

    soft_ratio = float(guard_bundle["soft_ratio"])
    hard_ratio = float(guard_bundle["hard_ratio"])
    controller_floor = float(guard_bundle["controller_floor"])
    gap_threshold = float(guard_bundle["gap_threshold"])

    guarded_pred = controller_test_pred.copy()
    controller_weight = np.ones(len(test_df), dtype=float)
    guard_mode = np.full(len(test_df), "controller", dtype=object)
    recent_ratio_values = np.ones(len(test_df), dtype=float)
    gap_norm_values = np.abs(controller_test_pred - anchor_test_pred) / test_scale

    test_df = test_df.reset_index(drop=True)
    target_order = test_df.sort_values(["target_timestamp", "series_id"], kind="stable").index.to_numpy()
    released = 0
    for row_idx in issue_order(test_df):
        row = test_df.iloc[row_idx]
        while feedback and released < len(target_order):
            settled_idx = target_order[released]
            settled = test_df.iloc[settled_idx]
            if settled["target_timestamp"] > row["timestamp"]:
                break
            sid = int(settled["series_id"])
            target = float(settled["target"])
            controller_error = abs(target - controller_test_pred[settled_idx])
            anchor_error = abs(target - anchor_test_pred[settled_idx])
            global_controller_history.append(controller_error)
            global_anchor_history.append(anchor_error)
            series_controller_history[sid].append(controller_error)
            series_anchor_history[sid].append(anchor_error)
            released += 1
        series_id = int(row["series_id"])
        global_controller_recent = recent_mean(global_controller_history, 1e6, window=144)
        global_anchor_recent = recent_mean(global_anchor_history, global_controller_recent, window=144)
        series_controller_recent = recent_mean(series_controller_history[series_id], global_controller_recent, window=48)
        series_anchor_recent = recent_mean(series_anchor_history[series_id], global_anchor_recent, window=48)

        local_weight = 0.30
        if len(series_controller_history[series_id]) >= 24:
            local_weight = 0.55
        if len(series_controller_history[series_id]) >= 72:
            local_weight = 0.70

        controller_recent = (1.0 - local_weight) * global_controller_recent + local_weight * series_controller_recent
        anchor_recent = (1.0 - local_weight) * global_anchor_recent + local_weight * series_anchor_recent
        recent_ratio = controller_recent / max(anchor_recent, 1e-6)
        recent_ratio_values[row_idx] = float(recent_ratio)

        weight = 1.0
        if recent_ratio >= hard_ratio:
            weight = controller_floor
        elif recent_ratio > soft_ratio:
            frac = (recent_ratio - soft_ratio) / max(hard_ratio - soft_ratio, 1e-6)
            weight = 1.0 - frac * (1.0 - controller_floor)

        if gap_norm_values[row_idx] > gap_threshold and recent_ratio > 1.0:
            weight = min(weight, max(controller_floor, 0.35))

        guarded_pred[row_idx] = weight * controller_test_pred[row_idx] + (1.0 - weight) * anchor_test_pred[row_idx]
        controller_weight[row_idx] = float(weight)
        if weight <= controller_floor + 1e-9:
            guard_mode[row_idx] = "anchor"
        elif weight < 0.999:
            guard_mode[row_idx] = "blend"

    return {
        "pred": guarded_pred,
        "controller_weight": controller_weight,
        "guard_mode": guard_mode,
        "recent_ratio": recent_ratio_values,
        "gap_norm": gap_norm_values,
        "soft_ratio": soft_ratio,
        "hard_ratio": hard_ratio,
        "controller_floor": controller_floor,
        "gap_threshold": gap_threshold,
        "anchor_share_mean": float(np.mean(1.0 - controller_weight)),
        "anchor_mode_rate": float(np.mean(guard_mode == "anchor")),
        "blend_mode_rate": float(np.mean(guard_mode == "blend")),
    }


META_REGIME_FEATURE_COLUMNS = [
    "series_id",
    "future_hour",
    "future_dayofweek",
    "future_dayofyear",
    "future_month",
    "future_weekofyear",
    "future_hour_of_week",
    "future_is_weekend",
    "current_load_norm",
    "lag_1_norm",
    "lag_24_norm",
    "lag_168_norm",
    "aligned_day_norm",
    "aligned_week_norm",
    "rolling_mean_24_norm",
    "rolling_mean_168_norm",
    "rolling_std_24_norm",
    "rolling_std_168_norm",
    "level_delta",
    "level_ratio",
    "daily_ratio",
    "weekly_ratio",
    "biweekly_ratio",
    "monthly_ratio",
    "volatility_ratio",
    "long_volatility_ratio",
    "diff_24_norm",
    "diff_168_norm",
    "temp_anomaly",
    "temp_anomaly_long",
    "missing_recent",
    "sin_hour",
    "cos_hour",
    "sin_dayofyear",
    "cos_dayofyear",
    "sin_month",
    "cos_month",
]


def build_meta_regime_features(
    frame: pd.DataFrame,
    primary_pred: np.ndarray,
    anchor_pred: np.ndarray,
) -> pd.DataFrame:
    work = frame.reset_index(drop=True)
    features = work.loc[:, [column for column in META_REGIME_FEATURE_COLUMNS if column in work.columns]].copy()
    if "series_scale" in work.columns:
        scale = np.maximum(work["series_scale"].to_numpy(dtype=float), 1.0)
    else:
        scale = np.ones(len(work), dtype=float)

    primary_pred = np.asarray(primary_pred, dtype=float)
    anchor_pred = np.asarray(anchor_pred, dtype=float)
    primary_norm = primary_pred / scale
    anchor_norm = anchor_pred / scale
    mean_norm = 0.5 * (primary_norm + anchor_norm)
    gap_norm = primary_norm - anchor_norm

    features["pred_primary_norm"] = primary_norm
    features["pred_anchor_norm"] = anchor_norm
    features["pred_mean_norm"] = mean_norm
    features["pred_gap_norm"] = gap_norm
    features["abs_pred_gap_norm"] = np.abs(gap_norm)
    features["pred_gap_ratio"] = gap_norm / np.maximum(np.abs(mean_norm), 0.20)
    features["pred_gap_sq_norm"] = gap_norm ** 2
    features["primary_above_anchor"] = (gap_norm >= 0.0).astype(float)

    if "current_load_norm" in work.columns:
        current_norm = work["current_load_norm"].to_numpy(dtype=float)
        features["primary_vs_current_norm"] = primary_norm - current_norm
        features["anchor_vs_current_norm"] = anchor_norm - current_norm
    if "lag_24_norm" in work.columns:
        lag_day_norm = work["lag_24_norm"].to_numpy(dtype=float)
        features["primary_vs_lag24_norm"] = primary_norm - lag_day_norm
        features["anchor_vs_lag24_norm"] = anchor_norm - lag_day_norm
    if "rolling_mean_24_norm" in work.columns:
        roll_day_norm = work["rolling_mean_24_norm"].to_numpy(dtype=float)
        features["primary_vs_roll24_norm"] = primary_norm - roll_day_norm
        features["anchor_vs_roll24_norm"] = anchor_norm - roll_day_norm
    if "level_delta" in work.columns:
        level_delta = work["level_delta"].to_numpy(dtype=float)
        features["gap_x_level_delta"] = gap_norm * level_delta
    if "volatility_ratio" in work.columns:
        volatility_ratio = work["volatility_ratio"].to_numpy(dtype=float)
        features["gap_x_volatility_ratio"] = gap_norm * volatility_ratio
    if "future_is_weekend" in work.columns:
        weekend = work["future_is_weekend"].to_numpy(dtype=float)
        features["gap_x_future_weekend"] = gap_norm * weekend
    return features.reset_index(drop=True)


def meta_regime_base_alpha_grid(horizon: int) -> np.ndarray:
    if horizon <= 24:
        return np.linspace(0.10, 0.90, 17)
    if horizon <= 168:
        return np.linspace(0.15, 0.85, 15)
    return np.linspace(0.20, 0.80, 13)


def meta_regime_shrink_grid(horizon: int) -> np.ndarray:
    if horizon <= 24:
        return np.array([0.35, 0.50, 0.65, 0.80, 0.92], dtype=float)
    if horizon <= 168:
        return np.array([0.30, 0.45, 0.60, 0.75, 0.88], dtype=float)
    return np.array([0.25, 0.40, 0.55, 0.70, 0.85], dtype=float)


def meta_regime_gap_floor_grid(horizon: int) -> np.ndarray:
    if horizon <= 24:
        return np.array([0.00, 0.01, 0.02, 0.04], dtype=float)
    if horizon <= 168:
        return np.array([0.00, 0.01, 0.03, 0.05], dtype=float)
    return np.array([0.00, 0.02, 0.04, 0.06], dtype=float)


def fit_meta_regime_base_alpha(
    y_true: np.ndarray,
    primary_pred: np.ndarray,
    anchor_pred: np.ndarray,
    horizon: int,
) -> float:
    best_alpha = 0.50
    best_score = float("inf")
    best_mape = float("inf")
    best_mae = float("inf")
    y_true = np.asarray(y_true, dtype=float)
    primary_pred = np.asarray(primary_pred, dtype=float)
    anchor_pred = np.asarray(anchor_pred, dtype=float)
    for alpha in meta_regime_base_alpha_grid(horizon):
        pred = float(alpha) * primary_pred + (1.0 - float(alpha)) * anchor_pred
        metrics = metric_summary_row(y_true, pred, horizon)
        better = float(metrics["objective"]) < best_score - 1e-9
        tie = math.isclose(float(metrics["objective"]), best_score, rel_tol=1e-6, abs_tol=1e-6)
        if better or (
            tie
            and (
                float(metrics["mape"]) < best_mape - 1e-9
                or (
                    math.isclose(float(metrics["mape"]), best_mape, rel_tol=1e-6, abs_tol=1e-6)
                    and float(metrics["mae"]) < best_mae - 1e-9
                )
            )
        ):
            best_alpha = float(alpha)
            best_score = float(metrics["objective"])
            best_mape = float(metrics["mape"])
            best_mae = float(metrics["mae"])
    return best_alpha


def fit_meta_regime_router_model(
    train_df: pd.DataFrame,
    primary_pred: np.ndarray,
    anchor_pred: np.ndarray,
    horizon: int,
) -> Dict[str, object]:
    y_true = train_df["target"].to_numpy(dtype=float)
    primary_pred = np.asarray(primary_pred, dtype=float)
    anchor_pred = np.asarray(anchor_pred, dtype=float)
    if "series_scale" in train_df.columns:
        scale = np.maximum(train_df["series_scale"].to_numpy(dtype=float), 1.0)
    else:
        scale = np.ones(len(train_df), dtype=float)

    base_alpha = fit_meta_regime_base_alpha(y_true, primary_pred, anchor_pred, horizon)
    feature_frame = build_meta_regime_features(train_df, primary_pred, anchor_pred)
    feature_columns = list(feature_frame.columns)
    fill_values = build_fill_values(feature_frame, feature_columns)
    x_train = prepare_matrix(feature_frame, feature_columns, fill_values)

    raw_gap = primary_pred - anchor_pred
    disagreement_norm = np.abs(raw_gap) / scale
    informative_mask = np.abs(raw_gap) >= np.maximum(scale * 0.002, 1.0)
    alpha_target = np.full(len(train_df), base_alpha, dtype=float)
    if informative_mask.any():
        alpha_target[informative_mask] = np.clip(
            (y_true[informative_mask] - anchor_pred[informative_mask]) / raw_gap[informative_mask],
            0.0,
            1.0,
        )
    alpha_target = 0.70 * alpha_target + 0.30 * base_alpha
    disagreement_scale = float(np.median(disagreement_norm[disagreement_norm > 0])) if np.any(disagreement_norm > 0) else 0.05
    sample_weight = 0.40 + np.clip(disagreement_norm / max(disagreement_scale, 1e-3), 0.0, 3.0)

    model = ExtraTreesRegressor(
        n_estimators=220,
        max_depth=10,
        min_samples_leaf=18,
        random_state=53,
        n_jobs=1,
    )
    model.fit(x_train, alpha_target, sample_weight=sample_weight)
    return {
        "model": model,
        "feature_columns": feature_columns,
        "fill_values": fill_values,
        "base_alpha": float(base_alpha),
    }


def predict_meta_regime_router(
    bundle: Dict[str, object],
    frame: pd.DataFrame,
    primary_pred: np.ndarray,
    anchor_pred: np.ndarray,
) -> Dict[str, np.ndarray]:
    primary_pred = np.asarray(primary_pred, dtype=float)
    anchor_pred = np.asarray(anchor_pred, dtype=float)
    feature_frame = build_meta_regime_features(frame, primary_pred, anchor_pred)
    x_frame = prepare_matrix(feature_frame, bundle["feature_columns"], bundle["fill_values"])
    raw_alpha = np.asarray(bundle["model"].predict(x_frame), dtype=float)
    base_alpha = float(bundle["base_alpha"])
    shrink = float(bundle["shrink"])
    gap_floor = float(bundle["gap_floor"])
    alpha = np.clip(raw_alpha, 0.02, 0.98)
    alpha = (1.0 - shrink) * base_alpha + shrink * alpha
    if "series_scale" in frame.columns:
        scale = np.maximum(frame["series_scale"].to_numpy(dtype=float), 1.0)
    else:
        scale = np.ones(len(frame), dtype=float)
    gap_norm = np.abs(primary_pred - anchor_pred) / scale
    alpha = np.where(gap_norm < gap_floor, base_alpha, alpha)
    pred = alpha * primary_pred + (1.0 - alpha) * anchor_pred
    return {
        "pred": pred.astype(float),
        "alpha_rule_agent": alpha.astype(float),
        "gap_norm": gap_norm.astype(float),
    }


def tune_meta_regime_router_with_oof(
    selection_df: pd.DataFrame,
    prediction_pool: Dict[str, np.ndarray],
    primary_name: str,
    anchor_name: str,
    horizon: int,
) -> Dict[str, object]:
    fold_ids = (
        selection_df["meta_fold_id"].astype(int).to_numpy()
        if "meta_fold_id" in selection_df.columns
        else np.zeros(len(selection_df), dtype=int)
    )
    unique_folds = sorted(np.unique(fold_ids))
    y_true = selection_df["target"].to_numpy(dtype=float)
    primary_pred_all = np.asarray(prediction_pool[primary_name], dtype=float)
    anchor_pred_all = np.asarray(prediction_pool[anchor_name], dtype=float)
    tuning_rows: List[Dict[str, object]] = []
    best_score = float("inf")
    best_mape = float("inf")
    best_mae = float("inf")
    best_config: Dict[str, float] = {
        "shrink": float(meta_regime_shrink_grid(horizon)[0]),
        "gap_floor": float(meta_regime_gap_floor_grid(horizon)[0]),
    }
    best_oof_pred = np.full(len(selection_df), np.nan, dtype=float)
    best_oof_alpha = np.full(len(selection_df), np.nan, dtype=float)

    for shrink in meta_regime_shrink_grid(horizon):
        for gap_floor in meta_regime_gap_floor_grid(horizon):
            oof_pred = np.full(len(selection_df), np.nan, dtype=float)
            oof_alpha = np.full(len(selection_df), np.nan, dtype=float)
            for fold_id in unique_folds:
                train_mask = fold_ids != int(fold_id)
                val_mask = fold_ids == int(fold_id)
                if int(train_mask.sum()) < 64 or int(val_mask.sum()) < 16:
                    continue
                train_df = selection_df.loc[train_mask].reset_index(drop=True)
                val_df = selection_df.loc[val_mask].reset_index(drop=True)
                train_bundle = fit_meta_regime_router_model(
                    train_df=train_df,
                    primary_pred=primary_pred_all[train_mask],
                    anchor_pred=anchor_pred_all[train_mask],
                    horizon=horizon,
                )
                train_bundle["shrink"] = float(shrink)
                train_bundle["gap_floor"] = float(gap_floor)
                val_payload = predict_meta_regime_router(
                    train_bundle,
                    val_df,
                    primary_pred_all[val_mask],
                    anchor_pred_all[val_mask],
                )
                fold_pred = np.asarray(val_payload["pred"], dtype=float)
                oof_pred[val_mask] = fold_pred
                oof_alpha[val_mask] = np.asarray(val_payload["alpha_rule_agent"], dtype=float)
                fold_metrics = metric_summary_row(
                    selection_df.loc[val_mask, "target"].to_numpy(dtype=float),
                    fold_pred,
                    horizon,
                )
                tuning_rows.append(
                    {
                        "row_scope": "fold",
                        "fold_id": int(fold_id),
                        "primary_name": str(primary_name),
                        "anchor_name": str(anchor_name),
                        "shrink": float(shrink),
                        "gap_floor": float(gap_floor),
                        "n_rows": int(val_mask.sum()),
                        "alpha_mean": float(np.mean(val_payload["alpha_rule_agent"])),
                        **fold_metrics,
                    }
                )

            valid_mask = np.isfinite(oof_pred)
            if int(valid_mask.sum()) == 0:
                continue
            overall_metrics = metric_summary_row(y_true[valid_mask], oof_pred[valid_mask], horizon)
            tuning_rows.append(
                {
                    "row_scope": "overall",
                    "fold_id": -1,
                    "primary_name": str(primary_name),
                    "anchor_name": str(anchor_name),
                    "shrink": float(shrink),
                    "gap_floor": float(gap_floor),
                    "n_rows": int(valid_mask.sum()),
                    "alpha_mean": float(np.mean(oof_alpha[valid_mask])),
                    **overall_metrics,
                }
            )
            better = float(overall_metrics["objective"]) < best_score - 1e-9
            tie = math.isclose(float(overall_metrics["objective"]), best_score, rel_tol=1e-6, abs_tol=1e-6)
            if better or (
                tie
                and (
                    float(overall_metrics["mape"]) < best_mape - 1e-9
                    or (
                        math.isclose(float(overall_metrics["mape"]), best_mape, rel_tol=1e-6, abs_tol=1e-6)
                        and float(overall_metrics["mae"]) < best_mae - 1e-9
                    )
                )
            ):
                best_score = float(overall_metrics["objective"])
                best_mape = float(overall_metrics["mape"])
                best_mae = float(overall_metrics["mae"])
                best_config = {
                    "shrink": float(shrink),
                    "gap_floor": float(gap_floor),
                }
                best_oof_pred = oof_pred.copy()
                best_oof_alpha = oof_alpha.copy()

    final_bundle = fit_meta_regime_router_model(
        train_df=selection_df,
        primary_pred=primary_pred_all,
        anchor_pred=anchor_pred_all,
        horizon=horizon,
    )
    final_bundle["primary_name"] = str(primary_name)
    final_bundle["anchor_name"] = str(anchor_name)
    final_bundle["shrink"] = float(best_config["shrink"])
    final_bundle["gap_floor"] = float(best_config["gap_floor"])

    best_valid_mask = np.isfinite(best_oof_pred)
    if int(best_valid_mask.sum()) == 0:
        fallback_payload = predict_meta_regime_router(final_bundle, selection_df, primary_pred_all, anchor_pred_all)
        best_oof_pred = np.asarray(fallback_payload["pred"], dtype=float)
        best_oof_alpha = np.asarray(fallback_payload["alpha_rule_agent"], dtype=float)
        oof_meta_metrics = metric_summary_row(y_true, best_oof_pred, horizon)
    else:
        oof_meta_metrics = metric_summary_row(y_true[best_valid_mask], best_oof_pred[best_valid_mask], horizon)

    tuning_df = pd.DataFrame(tuning_rows).sort_values(
        ["row_scope", "objective", "mape", "shrink", "gap_floor"]
    ).reset_index(drop=True)
    return {
        **final_bundle,
        "oof_pred": best_oof_pred,
        "oof_alpha_rule_agent": best_oof_alpha,
        "oof_meta_metrics": oof_meta_metrics,
        "tuning_df": tuning_df,
    }


def tune_meta_stacker_with_oof(
    selection_df: pd.DataFrame,
    prediction_pool: Dict[str, np.ndarray],
    model_names: Sequence[str],
    horizon: int,
    ridge_grid: Optional[Sequence[float]] = None,
    blend_grid: Optional[Sequence[float]] = None,
) -> Dict[str, object]:
    fold_ids = (
        selection_df["meta_fold_id"].astype(int).to_numpy()
        if "meta_fold_id" in selection_df.columns
        else np.zeros(len(selection_df), dtype=int)
    )
    unique_folds = sorted(np.unique(fold_ids))
    y_true = selection_df["target"].to_numpy(dtype=float)
    tuning_rows: List[Dict[str, object]] = []
    best_score = float("inf")
    best_mape = float("inf")
    best_mae = float("inf")
    best_config: Dict[str, float] = {
        "ridge_alpha": 1.0,
        "stack_blend": default_stack_blend(horizon),
    }
    best_oof_pred = np.zeros(len(selection_df), dtype=float)

    ridge_values = np.asarray(
        list(ridge_grid) if ridge_grid is not None else meta_stacker_alpha_grid(horizon),
        dtype=float,
    )
    blend_values = np.asarray(
        list(blend_grid) if blend_grid is not None else meta_stack_blend_grid(horizon),
        dtype=float,
    )

    for ridge_alpha in ridge_values:
        for stack_blend in blend_values:
            oof_pred = np.full(len(selection_df), np.nan, dtype=float)
            for fold_id in unique_folds:
                train_mask = fold_ids != int(fold_id)
                val_mask = fold_ids == int(fold_id)
                if int(train_mask.sum()) < 64 or int(val_mask.sum()) < 16:
                    continue

                train_df = selection_df.loc[train_mask].reset_index(drop=True)
                val_df = selection_df.loc[val_mask].reset_index(drop=True)
                train_predictions = {
                    name: np.asarray(prediction_pool[name], dtype=float)[train_mask]
                    for name in model_names
                }
                val_predictions = {
                    name: np.asarray(prediction_pool[name], dtype=float)[val_mask]
                    for name in model_names
                }
                fold_weights, fold_stacker = fit_weighted_ensemble_components(
                    train_df,
                    train_predictions,
                    model_names,
                    horizon,
                    ridge_alpha=float(ridge_alpha),
                )
                fold_pred = weighted_ensemble_predict(
                    val_df,
                    val_predictions,
                    fold_weights,
                    fold_stacker,
                    model_names,
                    float(stack_blend),
                )
                oof_pred[val_mask] = fold_pred
                fold_metrics = metric_summary_row(
                    selection_df.loc[val_mask, "target"].to_numpy(dtype=float),
                    fold_pred,
                    horizon,
                )
                tuning_rows.append(
                    {
                        "row_scope": "fold",
                        "fold_id": int(fold_id),
                        "ridge_alpha": float(ridge_alpha),
                        "stack_blend": float(stack_blend),
                        "n_rows": int(val_mask.sum()),
                        **fold_metrics,
                    }
                )

            valid_mask = np.isfinite(oof_pred)
            if int(valid_mask.sum()) == 0:
                continue
            overall_metrics = metric_summary_row(y_true[valid_mask], oof_pred[valid_mask], horizon)
            tuning_rows.append(
                {
                    "row_scope": "overall",
                    "fold_id": -1,
                    "ridge_alpha": float(ridge_alpha),
                    "stack_blend": float(stack_blend),
                    "n_rows": int(valid_mask.sum()),
                    **overall_metrics,
                }
            )
            better = overall_metrics["objective"] < best_score - 1e-9
            tie = math.isclose(overall_metrics["objective"], best_score, rel_tol=1e-6, abs_tol=1e-6)
            if better or (
                tie
                and (
                    overall_metrics["mape"] < best_mape - 1e-9
                    or (
                        math.isclose(overall_metrics["mape"], best_mape, rel_tol=1e-6, abs_tol=1e-6)
                        and overall_metrics["mae"] < best_mae - 1e-9
                    )
                )
            ):
                best_score = float(overall_metrics["objective"])
                best_mape = float(overall_metrics["mape"])
                best_mae = float(overall_metrics["mae"])
                best_config = {
                    "ridge_alpha": float(ridge_alpha),
                    "stack_blend": float(stack_blend),
                }
                best_oof_pred = oof_pred.copy()

    final_weights, final_stacker = fit_weighted_ensemble_components(
        selection_df,
        prediction_pool,
        model_names,
        horizon,
        ridge_alpha=float(best_config["ridge_alpha"]),
    )
    best_valid_mask = np.isfinite(best_oof_pred)
    if int(best_valid_mask.sum()) > 0:
        oof_meta_metrics = metric_summary_row(y_true[best_valid_mask], best_oof_pred[best_valid_mask], horizon)
    else:
        fallback_pred = weighted_ensemble_predict(
            selection_df,
            prediction_pool,
            final_weights,
            final_stacker,
            model_names,
            float(best_config["stack_blend"]),
        )
        best_oof_pred = fallback_pred
        oof_meta_metrics = metric_summary_row(y_true, fallback_pred, horizon)
    tuning_df = pd.DataFrame(tuning_rows).sort_values(
        ["row_scope", "objective", "mape", "ridge_alpha", "stack_blend"]
    ).reset_index(drop=True)
    return {
        "per_series_weights": final_weights,
        "stacker": final_stacker,
        "model_names": list(model_names),
        "stack_blend": float(best_config["stack_blend"]),
        "ridge_alpha": float(best_config["ridge_alpha"]),
        "oof_pred": best_oof_pred,
        "oof_meta_metrics": oof_meta_metrics,
        "tuning_df": tuning_df,
    }


def meta_candidate_pool_limit(horizon: int) -> int:
    if horizon <= 24:
        return 6
    if horizon <= 168:
        return 5
    return 4


def meta_candidate_pool_alpha_grid(horizon: int) -> np.ndarray:
    if horizon <= 24:
        return np.array([0.25, 1.0, 4.0], dtype=float)
    if horizon <= 168:
        return np.array([0.5, 2.0, 8.0], dtype=float)
    return np.array([1.0, 4.0, 8.0], dtype=float)


def meta_candidate_pool_blend_grid(horizon: int) -> np.ndarray:
    if horizon <= 24:
        return np.array([0.0, 0.05, 0.15, 0.30, 0.45], dtype=float)
    if horizon <= 168:
        return np.array([0.0, 0.05, 0.15, 0.30], dtype=float)
    return np.array([0.0, 0.05, 0.15, 0.25], dtype=float)


def meta_candidate_pool_improvement_floor(horizon: int) -> float:
    if horizon <= 24:
        return 2.5e-4
    if horizon <= 168:
        return 2.0e-4
    return 1.5e-4


def tune_meta_candidate_pool_with_oof(
    selection_df: pd.DataFrame,
    prediction_pool: Dict[str, np.ndarray],
    horizon: int,
) -> Dict[str, object]:
    prescreen_names = choose_meta_agent_candidates(selection_df, prediction_pool, horizon)
    all_candidate_metrics_df = build_meta_candidate_metrics(
        selection_df,
        prediction_pool,
        horizon,
        selected_names=[],
    )
    ranking_df = rank_meta_candidates_from_oof_metrics(all_candidate_metrics_df)
    ranking_df["prescreen_selected"] = ranking_df["model"].astype(str).isin(prescreen_names)
    ranked_pool = [name for name in ranking_df["model"].astype(str).tolist() if name in prescreen_names]
    if not ranked_pool:
        raise ValueError("Meta candidate pool tuning requires at least one prescreened candidate.")

    pool_limit = min(meta_candidate_pool_limit(horizon), len(ranked_pool))
    improvement_floor = meta_candidate_pool_improvement_floor(horizon)
    coarse_alpha_grid = meta_candidate_pool_alpha_grid(horizon)
    coarse_blend_grid = meta_candidate_pool_blend_grid(horizon)

    search_rows: List[Dict[str, object]] = []
    selected_names: List[str] = []
    best_bundle: Optional[Dict[str, object]] = None
    best_metrics: Optional[Dict[str, float]] = None
    remaining_names = list(ranked_pool)

    for search_step in range(pool_limit):
        step_best_name: Optional[str] = None
        step_best_bundle: Optional[Dict[str, object]] = None
        step_best_metrics: Optional[Dict[str, float]] = None
        step_best_key: Optional[Tuple[float, float, float]] = None

        for candidate_name in remaining_names:
            subset_names = list(selected_names) + [candidate_name]
            subset_prediction_pool = {
                name: np.asarray(prediction_pool[name], dtype=float)
                for name in subset_names
            }
            subset_bundle = tune_meta_stacker_with_oof(
                selection_df,
                subset_prediction_pool,
                subset_names,
                horizon,
                ridge_grid=coarse_alpha_grid,
                blend_grid=coarse_blend_grid,
            )
            subset_metrics = dict(subset_bundle["oof_meta_metrics"])
            subset_profile = meta_bundle_fold_profile(subset_bundle)
            search_rows.append(
                {
                    "search_step": int(search_step),
                    "selection_mode": "forward",
                    "candidate_pool": "|".join(subset_names),
                    "pool_size": int(len(subset_names)),
                    "added_model": str(candidate_name),
                    "ridge_alpha": float(subset_bundle["ridge_alpha"]),
                    "stack_blend": float(subset_bundle["stack_blend"]),
                    "objective": float(subset_metrics["objective"]),
                    "mape": float(subset_metrics["mape"]),
                    "mae": float(subset_metrics["mae"]),
                    "mean_fold_objective": float(subset_profile["mean_fold_objective"]),
                    "p75_fold_objective": float(subset_profile["p75_fold_objective"]),
                    "worst_fold_objective": float(subset_profile["worst_fold_objective"]),
                    "std_fold_objective": float(subset_profile["std_fold_objective"]),
                    "stability_score": float(meta_bundle_stability_score(subset_profile)),
                    "selected_at_step": False,
                }
            )
            candidate_key = (
                float(subset_metrics["objective"]),
                float(subset_metrics["mape"]),
                float(subset_metrics["mae"]),
            )
            if step_best_key is None or candidate_key < step_best_key:
                step_best_key = candidate_key
                step_best_name = candidate_name
                step_best_bundle = subset_bundle
                step_best_metrics = subset_metrics

        if step_best_name is None or step_best_bundle is None or step_best_metrics is None:
            break

        should_accept = False
        if best_metrics is None:
            should_accept = True
        else:
            objective_gain = float(best_metrics["objective"]) - float(step_best_metrics["objective"])
            better = objective_gain > improvement_floor
            tie = math.isclose(
                float(step_best_metrics["objective"]),
                float(best_metrics["objective"]),
                rel_tol=1e-6,
                abs_tol=1e-6,
            )
            should_accept = better or (
                tie
                and (
                    float(step_best_metrics["mape"]) < float(best_metrics["mape"]) - 1e-9
                    or (
                        math.isclose(
                            float(step_best_metrics["mape"]),
                            float(best_metrics["mape"]),
                            rel_tol=1e-6,
                            abs_tol=1e-6,
                        )
                        and float(step_best_metrics["mae"]) < float(best_metrics["mae"]) - 1e-9
                    )
                )
            )

        if not should_accept:
            break

        selected_names.append(str(step_best_name))
        remaining_names = [name for name in remaining_names if name != step_best_name]
        best_bundle = step_best_bundle
        best_metrics = step_best_metrics
        for row in reversed(search_rows):
            if row["search_step"] == int(search_step) and row["added_model"] == str(step_best_name):
                row["selected_at_step"] = True
                break

        if not remaining_names:
            break

    if not selected_names or best_bundle is None:
        fallback_name = ranked_pool[0]
        selected_names = [str(fallback_name)]
        best_bundle = tune_meta_stacker_with_oof(
            selection_df,
            {str(fallback_name): np.asarray(prediction_pool[str(fallback_name)], dtype=float)},
            selected_names,
            horizon,
        )

    baseline_selected_names = list(selected_names)
    final_bundle = tune_meta_stacker_with_oof(
        selection_df,
        {
            name: np.asarray(prediction_pool[name], dtype=float)
            for name in selected_names
        },
        selected_names,
        horizon,
    )
    static_anchor_name = choose_meta_static_anchor(ranking_df, prescreen_names)
    anchor_rescue_applied = False
    anchor_rescue_info: Dict[str, object] = {
        "anchor_name": static_anchor_name,
        "baseline_pool": list(baseline_selected_names),
        "baseline_metrics": dict(final_bundle["oof_meta_metrics"]),
        "baseline_profile": meta_bundle_fold_profile(final_bundle),
        "applied": False,
        "selected_pool": list(selected_names),
        "selected_metrics": dict(final_bundle["oof_meta_metrics"]),
        "selected_profile": meta_bundle_fold_profile(final_bundle),
    }
    if static_anchor_name and static_anchor_name not in selected_names:
        rescue_candidate_pools: List[List[str]] = []
        if len(selected_names) < pool_limit:
            rescue_candidate_pools.append(list(dict.fromkeys(list(selected_names) + [static_anchor_name])))
        removable_names = [name for name in selected_names if name != "rule_agent"]
        for removable_name in removable_names:
            rescue_names = [static_anchor_name if name == removable_name else name for name in selected_names]
            rescue_names = list(dict.fromkeys(rescue_names))
            if static_anchor_name in rescue_names and rescue_names not in rescue_candidate_pools:
                rescue_candidate_pools.append(rescue_names)

        best_rescue_names: Optional[List[str]] = None
        best_rescue_bundle: Optional[Dict[str, object]] = None
        best_rescue_key: Optional[Tuple[float, float, float, float, int]] = None
        for rescue_names in rescue_candidate_pools:
            rescue_prediction_pool = {
                name: np.asarray(prediction_pool[name], dtype=float)
                for name in rescue_names
            }
            rescue_bundle = tune_meta_stacker_with_oof(
                selection_df,
                rescue_prediction_pool,
                rescue_names,
                horizon,
            )
            rescue_metrics = dict(rescue_bundle["oof_meta_metrics"])
            rescue_profile = meta_bundle_fold_profile(rescue_bundle)
            rescue_stability = meta_bundle_stability_score(rescue_profile)
            search_rows.append(
                {
                    "search_step": int(len(selected_names)),
                    "selection_mode": "anchor_rescue",
                    "candidate_pool": "|".join(rescue_names),
                    "pool_size": int(len(rescue_names)),
                    "added_model": str(static_anchor_name),
                    "ridge_alpha": float(rescue_bundle["ridge_alpha"]),
                    "stack_blend": float(rescue_bundle["stack_blend"]),
                    "objective": float(rescue_metrics["objective"]),
                    "mape": float(rescue_metrics["mape"]),
                    "mae": float(rescue_metrics["mae"]),
                    "mean_fold_objective": float(rescue_profile["mean_fold_objective"]),
                    "p75_fold_objective": float(rescue_profile["p75_fold_objective"]),
                    "worst_fold_objective": float(rescue_profile["worst_fold_objective"]),
                    "std_fold_objective": float(rescue_profile["std_fold_objective"]),
                    "stability_score": float(rescue_stability),
                    "selected_at_step": False,
                }
            )
            if not should_prefer_meta_anchor_bundle(final_bundle, rescue_bundle, horizon):
                continue
            rescue_key = (
                float(rescue_metrics["objective"]),
                float(rescue_metrics["mape"]),
                float(rescue_stability),
                float(rescue_metrics["mae"]),
                int(len(rescue_names)),
            )
            if best_rescue_key is None or rescue_key < best_rescue_key:
                best_rescue_key = rescue_key
                best_rescue_names = list(rescue_names)
                best_rescue_bundle = rescue_bundle

        if best_rescue_names is not None and best_rescue_bundle is not None:
            selected_names = list(best_rescue_names)
            final_bundle = best_rescue_bundle
            anchor_rescue_applied = True
            for row in reversed(search_rows):
                if row["selection_mode"] == "anchor_rescue" and row["candidate_pool"] == "|".join(selected_names):
                    row["selected_at_step"] = True
                    break

        anchor_rescue_info["applied"] = anchor_rescue_applied
        anchor_rescue_info["selected_pool"] = list(selected_names)
        anchor_rescue_info["selected_metrics"] = dict(final_bundle["oof_meta_metrics"])
        anchor_rescue_info["selected_profile"] = meta_bundle_fold_profile(final_bundle)

    candidate_metrics_df = build_meta_candidate_metrics(
        selection_df,
        prediction_pool,
        horizon,
        selected_names=selected_names,
    )
    pool_tuning_df = pd.DataFrame(search_rows).sort_values(
        ["search_step", "selection_mode", "objective", "mape", "mae", "candidate_pool"]
    ).reset_index(drop=True)
    return {
        "prescreen_names": list(prescreen_names),
        "selected_names": list(selected_names),
        "candidate_metrics_df": candidate_metrics_df,
        "ranking_df": ranking_df,
        "pool_tuning_df": pool_tuning_df,
        "tuning_bundle": final_bundle,
        "static_anchor_name": static_anchor_name,
        "anchor_rescue_applied": anchor_rescue_applied,
        "anchor_rescue_info": anchor_rescue_info,
    }


def apply_meta_agent_plans(
    frame: pd.DataFrame,
    prediction_pool: Dict[str, np.ndarray],
    series_plans: Dict[int, Dict[str, object]],
    global_plan: Dict[str, object],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    preds = np.zeros(len(frame), dtype=float)
    primary_names = np.empty(len(frame), dtype=object)
    secondary_names = np.empty(len(frame), dtype=object)
    tertiary_names = np.empty(len(frame), dtype=object)
    alphas = np.zeros(len(frame), dtype=float)
    betas = np.zeros(len(frame), dtype=float)

    work = frame.reset_index(drop=True)
    for series_id, idxs in work.groupby("series_id").groups.items():
        idx_list = list(idxs)
        plan = series_plans.get(int(series_id), global_plan)
        local_predictions = {
            str(name): np.asarray(prediction_pool[str(name)], dtype=float)[idx_list]
            for name in {str(plan["primary"]), str(plan["secondary"]), str(plan.get("tertiary", plan["secondary"]))}
        }
        primary_pred = np.asarray(local_predictions[str(plan["primary"])], dtype=float)
        secondary_pred = np.asarray(local_predictions[str(plan["secondary"])], dtype=float)
        tertiary_name = str(plan.get("tertiary", plan["secondary"]))
        tertiary_pred = np.asarray(local_predictions[tertiary_name], dtype=float)
        beta = float(plan.get("beta", 1.0))
        support_pred = beta * secondary_pred + (1.0 - beta) * tertiary_pred
        local_preds = float(plan["alpha"]) * primary_pred + (1.0 - float(plan["alpha"])) * support_pred
        preds[idx_list] = local_preds
        primary_names[idx_list] = str(plan["primary"])
        secondary_names[idx_list] = str(plan["secondary"])
        tertiary_names[idx_list] = tertiary_name
        alphas[idx_list] = float(plan["alpha"])
        betas[idx_list] = beta

    return preds, primary_names, secondary_names, tertiary_names, alphas, betas


def apply_meta_agent_controller(
    base_results_df: pd.DataFrame,
    selection_df: pd.DataFrame,
    test_df: pd.DataFrame,
    candidate_selection_preds: Dict[str, np.ndarray],
    candidate_test_preds: Dict[str, np.ndarray],
    config: SimulationConfig,
    output_dir: Path,
    feedback: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    controller_train_start = time.perf_counter()
    candidate_pool_bundle = tune_meta_candidate_pool_with_oof(
        selection_df,
        {name: np.asarray(candidate_selection_preds[name], dtype=float) for name in candidate_selection_preds},
        config.horizon,
    )
    candidate_names = list(candidate_pool_bundle["selected_names"])
    if not candidate_names:
        raise ValueError("Meta agent requires at least one candidate prediction stream.")

    selection_prediction_pool = {
        name: np.asarray(candidate_selection_preds[name], dtype=float)
        for name in candidate_names
    }
    candidate_metrics_df = candidate_pool_bundle["candidate_metrics_df"]
    ranking_df = candidate_pool_bundle["ranking_df"]
    pool_tuning_df = candidate_pool_bundle["pool_tuning_df"]
    stacker_bundle = candidate_pool_bundle["tuning_bundle"]
    per_series_weights = stacker_bundle["per_series_weights"]
    stacker = stacker_bundle["stacker"]
    meta_model_names = list(stacker_bundle["model_names"])
    meta_stack_blend = float(stacker_bundle["stack_blend"])
    meta_ridge_alpha = float(stacker_bundle["ridge_alpha"])
    stacker_selection_pred = np.asarray(stacker_bundle["oof_pred"], dtype=float)
    if not np.isfinite(stacker_selection_pred).all():
        stacker_selection_pred = weighted_ensemble_predict(
            selection_df,
            selection_prediction_pool,
            per_series_weights,
            stacker,
            meta_model_names,
            meta_stack_blend,
        )
    static_anchor_name = candidate_pool_bundle.get("static_anchor_name")
    regime_bundle: Optional[Dict[str, object]] = None
    if (
        static_anchor_name
        and static_anchor_name in candidate_selection_preds
        and "rule_agent" in candidate_selection_preds
        and str(static_anchor_name) != "rule_agent"
    ):
        regime_bundle = tune_meta_regime_router_with_oof(
            selection_df=selection_df,
            prediction_pool={
                "rule_agent": np.asarray(candidate_selection_preds["rule_agent"], dtype=float),
                str(static_anchor_name): np.asarray(candidate_selection_preds[str(static_anchor_name)], dtype=float),
            },
            primary_name="rule_agent",
            anchor_name=str(static_anchor_name),
            horizon=config.horizon,
        )

    controller_type = "stacker"
    controller_names = list(meta_model_names)
    active_bundle: Dict[str, object] = stacker_bundle
    selection_pred = stacker_selection_pred
    if regime_bundle is not None and should_prefer_meta_anchor_bundle(stacker_bundle, regime_bundle, config.horizon):
        controller_type = "regime_router"
        controller_names = [str(regime_bundle["primary_name"]), str(regime_bundle["anchor_name"])]
        active_bundle = regime_bundle
        selection_pred = np.asarray(regime_bundle["oof_pred"], dtype=float)
        if not np.isfinite(selection_pred).all():
            fallback_payload = predict_meta_regime_router(
                regime_bundle,
                selection_df,
                np.asarray(candidate_selection_preds[str(regime_bundle["primary_name"])], dtype=float),
                np.asarray(candidate_selection_preds[str(regime_bundle["anchor_name"])], dtype=float),
            )
            selection_pred = np.asarray(fallback_payload["pred"], dtype=float)

    interval_bundle = fit_deep_agent_intervals(selection_df, selection_pred, base_half_width=None)
    training_seconds = float(time.perf_counter() - controller_train_start)

    regime_tuning_df: Optional[pd.DataFrame] = None
    regime_selection_pred = None
    if regime_bundle is not None:
        regime_tuning_df = regime_bundle["tuning_df"]
        regime_selection_pred = np.asarray(regime_bundle["oof_pred"], dtype=float)

    if controller_type == "stacker":
        meta_payload, controller_inference_seconds = timed_call(
            lambda: weighted_ensemble_predict(
                test_df,
                {name: np.asarray(candidate_test_preds[name], dtype=float) for name in meta_model_names},
                per_series_weights,
                stacker,
                meta_model_names,
                meta_stack_blend,
            ),
            repeats=1,
            warmup=False,
        )
        test_pred = np.asarray(meta_payload, dtype=float)
        series_ids = test_df["series_id"].astype(int).to_numpy()
        dominant_rankings: List[List[Tuple[str, float]]] = []
        for series_id in series_ids:
            weights = per_series_weights.get(int(series_id))
            if not weights:
                uniform = 1.0 / max(1, len(meta_model_names))
                weights = {name: uniform for name in meta_model_names}
            dominant_rankings.append(sorted(weights.items(), key=lambda item: item[1], reverse=True))

        primary_names = np.array([ranking[0][0] for ranking in dominant_rankings], dtype=object)
        secondary_names = np.array(
            [ranking[1][0] if len(ranking) > 1 else ranking[0][0] for ranking in dominant_rankings],
            dtype=object,
        )
        tertiary_names = np.full(len(test_df), "", dtype=object)
        alpha_values = np.full(len(test_df), float(meta_stack_blend), dtype=float)
        beta_values = np.array([ranking[0][1] for ranking in dominant_rankings], dtype=float)
        secondary_weight_values = np.array(
            [ranking[1][1] if len(ranking) > 1 else 0.0 for ranking in dominant_rankings],
            dtype=float,
        )
        base_alpha_values = np.full(len(test_df), np.nan, dtype=float)
        gap_floor_values = np.full(len(test_df), np.nan, dtype=float)
        regime_shrink_values = np.full(len(test_df), np.nan, dtype=float)
        chosen_actions = [
            f"meta_stacker:{primary_name}"
            for primary_name in primary_names
        ]
    else:
        regime_bundle = active_bundle
        assert regime_bundle is not None
        regime_payload, controller_inference_seconds = timed_call(
            lambda: predict_meta_regime_router(
                regime_bundle,
                test_df,
                np.asarray(candidate_test_preds[str(regime_bundle["primary_name"])], dtype=float),
                np.asarray(candidate_test_preds[str(regime_bundle["anchor_name"])], dtype=float),
            ),
            repeats=1,
            warmup=False,
        )
        test_pred = np.asarray(regime_payload["pred"], dtype=float)
        alpha_rule_agent = np.asarray(regime_payload["alpha_rule_agent"], dtype=float)
        primary_name = str(regime_bundle["primary_name"])
        anchor_name = str(regime_bundle["anchor_name"])
        primary_is_rule = alpha_rule_agent >= 0.5
        primary_names = np.where(primary_is_rule, primary_name, anchor_name).astype(object)
        secondary_names = np.where(primary_is_rule, anchor_name, primary_name).astype(object)
        tertiary_names = np.full(len(test_df), "", dtype=object)
        alpha_values = alpha_rule_agent
        beta_values = np.where(primary_is_rule, alpha_rule_agent, 1.0 - alpha_rule_agent).astype(float)
        secondary_weight_values = 1.0 - beta_values
        base_alpha_values = np.full(len(test_df), float(regime_bundle["base_alpha"]), dtype=float)
        gap_floor_values = np.full(len(test_df), float(regime_bundle["gap_floor"]), dtype=float)
        regime_shrink_values = np.full(len(test_df), float(regime_bundle["shrink"]), dtype=float)
        chosen_actions = [
            f"meta_regime:{name}"
            for name in primary_names
        ]

    raw_test_pred = np.asarray(test_pred, dtype=float)
    raw_selection_pred = np.asarray(selection_pred, dtype=float)
    anchor_selection_pred = None
    anchor_test_pred = None
    guard_payload: Optional[Dict[str, object]] = None
    if static_anchor_name and static_anchor_name in candidate_selection_preds and static_anchor_name in candidate_test_preds:
        anchor_selection_pred = np.asarray(candidate_selection_preds[static_anchor_name], dtype=float)
        anchor_test_pred = np.asarray(candidate_test_preds[static_anchor_name], dtype=float)
        guard_bundle = build_meta_anchor_guard(
            selection_df=selection_df,
            controller_selection_pred=raw_selection_pred,
            anchor_selection_pred=anchor_selection_pred,
            horizon=config.horizon,
        )
        guard_payload = apply_meta_online_anchor_guard(
            selection_df=selection_df,
            controller_selection_pred=raw_selection_pred,
            anchor_selection_pred=anchor_selection_pred,
            test_df=test_df,
            controller_test_pred=raw_test_pred,
            anchor_test_pred=anchor_test_pred,
            horizon=config.horizon,
            guard_bundle=guard_bundle,
            feedback=feedback,
        )
        test_pred = np.asarray(guard_payload["pred"], dtype=float)
        controller_weight_values = np.asarray(guard_payload["controller_weight"], dtype=float)
        anchor_guard_mode = np.asarray(guard_payload["guard_mode"], dtype=object)
        anchor_guard_ratio = np.asarray(guard_payload["recent_ratio"], dtype=float)
        anchor_guard_gap_norm = np.asarray(guard_payload["gap_norm"], dtype=float)
        chosen_actions = [
            (
                f"meta_guard:{mode}:{static_anchor_name}"
                if mode != "controller"
                else chosen_actions[row_idx]
            )
            for row_idx, mode in enumerate(anchor_guard_mode.tolist())
        ]
        beta_values = controller_weight_values * beta_values + (1.0 - controller_weight_values) * (
            np.asarray(primary_names == static_anchor_name, dtype=float) + np.asarray(primary_names != static_anchor_name, dtype=float) * 0.0
        )
    else:
        controller_weight_values = np.ones(len(test_df), dtype=float)
        anchor_guard_mode = np.full(len(test_df), "controller", dtype=object)
        anchor_guard_ratio = np.ones(len(test_df), dtype=float)
        anchor_guard_gap_norm = np.zeros(len(test_df), dtype=float)

    series_ids = test_df["series_id"].astype(int).to_numpy()
    half_width = np.array(
        [
            interval_bundle["series_widths"].get(int(series_id), float(interval_bundle["global_width"]))
            for series_id in series_ids
        ],
        dtype=float,
    )
    half_width = np.maximum(MIN_INTERVAL_FRACTION * test_df["series_scale"].to_numpy(), half_width * float(interval_bundle["global_scale"]))
    if len(base_results_df) == len(test_df):
        base_half_width = (
            base_results_df["upper_agent"].to_numpy(dtype=float)
            - base_results_df["lower_agent"].to_numpy(dtype=float)
        ) / 2.0
        half_width = np.maximum(half_width, 0.75 * base_half_width)

    meta_results_df = base_results_df.copy()
    meta_results_df["pred_agent"] = test_pred
    # Logged only: controller forecast before the anchor guard (no-guard ablation).
    meta_results_df["pred_agent_unguarded"] = raw_test_pred
    meta_results_df["lower_agent"] = test_pred - half_width
    meta_results_df["upper_agent"] = test_pred + half_width
    meta_results_df["agent_meta_primary"] = primary_names
    meta_results_df["agent_meta_secondary"] = secondary_names
    meta_results_df["agent_meta_tertiary"] = tertiary_names
    meta_results_df["agent_meta_alpha"] = alpha_values
    meta_results_df["agent_meta_beta"] = beta_values
    meta_results_df["agent_meta_ridge_alpha"] = meta_ridge_alpha if controller_type == "stacker" else np.nan
    meta_results_df["agent_meta_secondary_weight"] = secondary_weight_values
    meta_results_df["agent_meta_controller"] = controller_type
    meta_results_df["agent_meta_base_alpha"] = base_alpha_values
    meta_results_df["agent_meta_gap_floor"] = gap_floor_values
    meta_results_df["agent_meta_regime_shrink"] = regime_shrink_values
    meta_results_df["agent_meta_controller_weight"] = controller_weight_values
    meta_results_df["agent_meta_anchor_guard_mode"] = anchor_guard_mode
    meta_results_df["agent_meta_anchor_guard_ratio"] = anchor_guard_ratio
    meta_results_df["agent_meta_anchor_guard_gap_norm"] = anchor_guard_gap_norm
    meta_results_df["chosen_action"] = chosen_actions

    oof_predictions_df = selection_df[
        [column for column in ["meta_fold_id", "series_id", "timestamp", "target_timestamp", "target"] if column in selection_df.columns]
    ].copy()
    for model_name in candidate_selection_preds:
        oof_predictions_df[f"pred_{model_name}"] = np.asarray(candidate_selection_preds[model_name], dtype=float)
    oof_predictions_df["pred_meta_agent_oof"] = selection_pred
    oof_predictions_df["meta_controller_type"] = controller_type
    oof_predictions_df["pred_meta_agent_stacker_oof"] = stacker_selection_pred
    if regime_selection_pred is not None:
        oof_predictions_df["pred_meta_agent_regime_oof"] = regime_selection_pred
    oof_predictions_df.to_csv(output_dir / "meta_agent_oof_predictions.csv", index=False)
    candidate_metrics_df.to_csv(output_dir / "meta_agent_oof_candidate_metrics.csv", index=False)
    ranking_df.to_csv(output_dir / "meta_agent_candidate_ranking.csv", index=False)
    pool_tuning_df.to_csv(output_dir / "meta_agent_candidate_pool_tuning.csv", index=False)
    stacker_bundle["tuning_df"].to_csv(output_dir / "meta_agent_stack_tuning.csv", index=False)
    if regime_tuning_df is not None:
        regime_tuning_df.to_csv(output_dir / "meta_agent_regime_tuning.csv", index=False)

    oof_meta_metrics = metric_summary_row(
        selection_df["target"].to_numpy(dtype=float),
        selection_pred,
        config.horizon,
    )
    diagnostics_payload = {
        "candidate_names_available": list(candidate_selection_preds.keys()),
        "candidate_names_prescreened": list(candidate_pool_bundle["prescreen_names"]),
        "candidate_names_selected": list(controller_names),
        "static_anchor_name": candidate_pool_bundle.get("static_anchor_name"),
        "anchor_rescue_applied": bool(candidate_pool_bundle.get("anchor_rescue_applied", False)),
        "anchor_rescue": candidate_pool_bundle.get("anchor_rescue_info", {}),
        "fold_ids": sorted(selection_df["meta_fold_id"].astype(int).unique().tolist()) if "meta_fold_id" in selection_df.columns else [0],
        "selected_controller_type": controller_type,
        "stack_blend": meta_stack_blend,
        "ridge_alpha": meta_ridge_alpha,
        "oof_meta_metrics": oof_meta_metrics,
        "stacker_oof_metrics": dict(stacker_bundle["oof_meta_metrics"]),
        "regime_oof_metrics": (dict(regime_bundle["oof_meta_metrics"]) if regime_bundle is not None else None),
        "regime_primary_name": (str(regime_bundle["primary_name"]) if regime_bundle is not None else None),
        "regime_anchor_name": (str(regime_bundle["anchor_name"]) if regime_bundle is not None else None),
        "regime_base_alpha": (float(regime_bundle["base_alpha"]) if regime_bundle is not None else None),
        "regime_gap_floor": (float(regime_bundle["gap_floor"]) if regime_bundle is not None else None),
        "regime_shrink": (float(regime_bundle["shrink"]) if regime_bundle is not None else None),
        "anchor_guard": (
            {
                "anchor_name": static_anchor_name,
                "soft_ratio": float(guard_payload["soft_ratio"]),
                "hard_ratio": float(guard_payload["hard_ratio"]),
                "controller_floor": float(guard_payload["controller_floor"]),
                "gap_threshold": float(guard_payload["gap_threshold"]),
                "anchor_share_mean": float(guard_payload["anchor_share_mean"]),
                "anchor_mode_rate": float(guard_payload["anchor_mode_rate"]),
                "blend_mode_rate": float(guard_payload["blend_mode_rate"]),
            }
            if guard_payload is not None
            else None
        ),
        "candidate_pool_search_top": pool_tuning_df.head(12).to_dict(orient="records"),
        "candidate_ranking": ranking_df[
            [
                "model",
                "rank",
                "selection_score",
                "objective",
                "mape",
                "mae",
                "mean_fold_objective",
                "p75_fold_objective",
                "worst_fold_objective",
                "std_fold_objective",
                "fold_win_count",
                "prescreen_selected",
            ]
        ].to_dict(orient="records"),
        "candidate_leaderboard": candidate_metrics_df[candidate_metrics_df["row_scope"] == "overall"][
            ["model", "mape", "mae", "objective", "selected_for_meta"]
        ].to_dict(orient="records"),
    }
    save_json(output_dir / "meta_agent_diagnostics.json", diagnostics_payload)

    bundle = {
        "candidate_names": list(controller_names),
        "controller_type": controller_type,
        "per_series_weights": per_series_weights,
        "stacker": stacker,
        "stack_blend": meta_stack_blend,
        "ridge_alpha": meta_ridge_alpha,
        "stacker_bundle": stacker_bundle,
        "regime_bundle": regime_bundle,
        "interval_calibration": interval_bundle,
        "oof_meta_metrics": oof_meta_metrics,
        "diagnostics": diagnostics_payload,
        "controller_training_seconds": training_seconds,
        "controller_inference_seconds": float(controller_inference_seconds),
    }
    return meta_results_df, bundle


LOCAL_SEASONAL_FEATURES = [
    "future_hour",
    "future_dayofweek",
    "future_dayofyear",
    "future_month",
    "future_weekofyear",
    "future_hour_of_week",
    "future_is_weekend",
    "future_sin_dayofyear",
    "future_cos_dayofyear",
    "future_sin_month",
    "future_cos_month",
    "current_load_norm",
    "lag_1_norm",
    "lag_6_norm",
    "lag_12_norm",
    "lag_24_norm",
    "lag_48_norm",
    "lag_72_norm",
    "lag_168_norm",
    "lag_336_norm",
    "lag_720_norm",
    "aligned_day_norm",
    "aligned_2day_norm",
    "aligned_week_norm",
    "aligned_2week_norm",
    "aligned_4week_norm",
    "rolling_mean_24_norm",
    "rolling_mean_168_norm",
    "rolling_mean_336_norm",
    "rolling_mean_720_norm",
    "rolling_std_24_norm",
    "rolling_std_168_norm",
    "rolling_std_336_norm",
    "rolling_std_720_norm",
    "rolling_median_24_norm",
    "rolling_median_168_norm",
    "rolling_median_336_norm",
    "rolling_median_720_norm",
    "level_delta",
    "level_ratio",
    "daily_ratio",
    "weekly_ratio",
    "biweekly_ratio",
    "monthly_ratio",
    "volatility_ratio",
    "long_volatility_ratio",
    "diff_24_norm",
    "diff_168_norm",
    "diff_336_norm",
    "diff_720_norm",
    "daily_change_norm",
    "weekly_change_norm",
    "seasonal_alignment_norm",
    "monthly_alignment_norm",
    "day_week_gap_norm",
    "aligned_gap_norm",
    "aligned_level_norm",
    "aligned_long_level_norm",
    "long_trend_delta",
    "missing_recent",
    "sin_hour",
    "cos_hour",
    "sin_dayofyear",
    "cos_dayofyear",
    "sin_month",
    "cos_month",
]
LOCAL_SEASONAL_BASE_FEATURES = [
    "aligned_day_norm",
    "aligned_2day_norm",
    "aligned_week_norm",
    "aligned_2week_norm",
    "aligned_4week_norm",
]


def fit_local_seasonal_models(train_df: pd.DataFrame) -> Dict[int, Dict[str, object]]:
    models: Dict[int, Dict[str, object]] = {}
    for series_id, slice_df in train_df.groupby("series_id"):
        fill_values = build_fill_values(slice_df, LOCAL_SEASONAL_FEATURES)
        base_fill_values = build_fill_values(slice_df, LOCAL_SEASONAL_BASE_FEATURES)
        x_train = prepare_matrix(slice_df, LOCAL_SEASONAL_FEATURES, fill_values)
        base_x_train = prepare_matrix(slice_df, LOCAL_SEASONAL_BASE_FEATURES, base_fill_values)
        y_train = slice_df["target_norm"].to_numpy()
        base_model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("ridge", Ridge(alpha=1.0, positive=True)),
            ]
        )
        base_model.fit(base_x_train, y_train)
        base_pred = base_model.predict(base_x_train)
        residual_target = y_train - base_pred

        residual_model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=2.2)),
            ]
        )
        residual_model.fit(x_train, residual_target)
        models[int(series_id)] = {
            "base_model": base_model,
            "residual_model": residual_model,
            "fill_values": fill_values,
            "base_fill_values": base_fill_values,
        }
    return models


def local_seasonal_predict(frame: pd.DataFrame, models: Dict[int, Dict[str, object]]) -> np.ndarray:
    preds = np.zeros(len(frame), dtype=float)
    work = frame.reset_index(drop=True)
    for series_id, idxs in work.groupby("series_id").groups.items():
        idx_list = list(idxs)
        bundle = models[int(series_id)]
        x_frame = prepare_matrix(work.loc[idx_list], LOCAL_SEASONAL_FEATURES, bundle["fill_values"])
        base_frame = prepare_matrix(work.loc[idx_list], LOCAL_SEASONAL_BASE_FEATURES, bundle["base_fill_values"])
        base_pred = bundle["base_model"].predict(base_frame)
        residual_pred = bundle["residual_model"].predict(x_frame)
        scale = work.loc[idx_list, "series_scale"].to_numpy(dtype=float)
        preds[idx_list] = (base_pred + 0.55 * residual_pred) * scale
    return preds


def structural_seasonal_anchor(frame: pd.DataFrame, horizon: int) -> np.ndarray:
    if horizon <= 24:
        return (
            0.32 * frame["aligned_day"].to_numpy()
            + 0.08 * frame["aligned_2day"].to_numpy()
            + 0.45 * frame["aligned_week"].to_numpy()
            + 0.15 * frame["aligned_2week"].to_numpy()
        )
    if horizon <= 168:
        return (
            0.18 * frame["aligned_day"].to_numpy()
            + 0.12 * frame["aligned_2day"].to_numpy()
            + 0.40 * frame["aligned_week"].to_numpy()
            + 0.20 * frame["aligned_2week"].to_numpy()
            + 0.10 * frame["rolling_mean_336"].to_numpy()
        )
    if horizon <= 336:
        return (
            0.18 * frame["lag_168"].to_numpy()
            + 0.36 * frame["lag_336"].to_numpy()
            + 0.18 * frame["aligned_2week"].to_numpy()
            + 0.14 * frame["aligned_4week"].to_numpy()
            + 0.14 * frame["rolling_mean_336"].to_numpy()
        )
    return (
        0.12 * frame["lag_168"].to_numpy()
        + 0.20 * frame["lag_336"].to_numpy()
        + 0.18 * frame["lag_504"].to_numpy()
        + 0.28 * frame["lag_720"].to_numpy()
        + 0.10 * frame["rolling_mean_336"].to_numpy()
        + 0.12 * frame["rolling_mean_720"].to_numpy()
    )


def set_torch_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_deep_sequence_splits(
    raw_df: pd.DataFrame,
    scale_map: Dict[int, float],
    train_end: np.datetime64,
    calib_end: np.datetime64,
    context: int,
    horizon: int,
) -> Dict[str, pd.DataFrame]:
    raw_df = raw_df.sort_values(["series_id", "timestamp"]).copy()
    all_rows: List[Dict[str, object]] = []

    for series_id, slice_df in raw_df.groupby("series_id"):
        values = slice_df["load"].to_numpy(dtype=np.float32)
        timestamps = pd.to_datetime(slice_df["timestamp"]).to_numpy()
        scale = float(scale_map.get(int(series_id), np.median(list(scale_map.values()))))

        for idx in range(context - 1, len(values) - horizon):
            origin_ts = timestamps[idx]
            target_ts = timestamps[idx + horizon]
            if target_ts - origin_ts != np.timedelta64(horizon, "h"):
                continue
            split = "train"
            if origin_ts >= calib_end:
                split = "test"
            elif origin_ts >= train_end:
                if target_ts > calib_end:
                    continue
                split = "calib"
            elif target_ts > train_end:
                continue

            window = values[idx - context + 1 : idx + 1] / scale
            all_rows.append(
                {
                    "split": split,
                    "series_id": int(series_id),
                    "timestamp": pd.Timestamp(origin_ts),
                    "target_timestamp": pd.Timestamp(target_ts),
                    "x": window.astype(np.float32),
                    "y": float(values[idx + horizon] / scale),
                    "scale": scale,
                }
            )

    seq_df = pd.DataFrame(all_rows)
    return {
        split_name: seq_df[seq_df["split"] == split_name].reset_index(drop=True)
        for split_name in ["train", "calib", "test"]
    }


def frame_to_tensor_dataset(frame: pd.DataFrame) -> TensorDataset:
    x = np.stack(frame["x"].to_numpy()).astype(np.float32)
    y = frame["y"].to_numpy(dtype=np.float32)
    sid = frame["series_id"].to_numpy(dtype=np.int64)
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(sid))


class DLinearDirect(nn.Module):
    def __init__(self, seq_len: int, kernel_size: int = 25) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.kernel_size = kernel_size
        self.linear_seasonal = nn.Linear(seq_len, 1)
        self.linear_trend = nn.Linear(seq_len, 1)

    def moving_average(self, x: torch.Tensor) -> torch.Tensor:
        pad = (self.kernel_size - 1) // 2
        x = x.unsqueeze(1)
        x = torch.nn.functional.pad(x, (pad, pad), mode="replicate")
        trend = torch.nn.functional.avg_pool1d(x, kernel_size=self.kernel_size, stride=1)
        return trend.squeeze(1)

    def forward(self, x: torch.Tensor, series_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        trend = self.moving_average(x)
        seasonal = x - trend
        out = self.linear_seasonal(seasonal) + self.linear_trend(trend)
        return out.squeeze(-1)


class ANNDirect(nn.Module):
    def __init__(self, seq_len: int, n_series: int, hidden_size: int = 192) -> None:
        super().__init__()
        self.series_embed = nn.Embedding(max(1, n_series), 12)
        self.network = nn.Sequential(
            nn.Linear(seq_len + 12, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor, series_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        if series_id is None:
            embed = torch.zeros((x.shape[0], 12), dtype=x.dtype, device=x.device)
        else:
            embed = self.series_embed(series_id)
        features = torch.cat([x, embed], dim=1)
        return self.network(features).squeeze(-1)


class CNNDirect(nn.Module):
    def __init__(self, seq_len: int, n_series: int, channels: int = 48) -> None:
        super().__init__()
        self.series_embed = nn.Embedding(max(1, n_series), 12)
        self.conv = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=11, padding=5),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(12),
        )
        self.head = nn.Sequential(
            nn.Linear(channels * 12 + 12, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor, series_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        conv_features = self.conv(x.unsqueeze(1)).flatten(start_dim=1)
        if series_id is None:
            embed = torch.zeros((x.shape[0], 12), dtype=x.dtype, device=x.device)
        else:
            embed = self.series_embed(series_id)
        return self.head(torch.cat([conv_features, embed], dim=1)).squeeze(-1)


class RNNDirect(nn.Module):
    def __init__(self, seq_len: int, n_series: int, hidden_size: int = 96, older_stride: int = 1) -> None:
        super().__init__()
        self.older_stride = older_stride
        self.series_embed = nn.Embedding(max(1, n_series), 12)
        self.rnn = nn.RNN(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=2,
            nonlinearity="tanh",
            batch_first=True,
            dropout=0.1,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size + 12, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor, series_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.older_stride > 1:
            x = torch.cat((x[:, :-24].flip((1,))[:, ::self.older_stride].flip((1,)), x[:, -24:]), dim=1)
        outputs, _ = self.rnn(x.unsqueeze(-1))
        state = outputs[:, -1, :]
        if series_id is None:
            embed = torch.zeros((x.shape[0], 12), dtype=x.dtype, device=x.device)
        else:
            embed = self.series_embed(series_id)
        return self.head(torch.cat([state, embed], dim=1)).squeeze(-1)


class LSTMDirect(nn.Module):
    def __init__(self, seq_len: int, n_series: int, hidden_size: int = 96, older_stride: int = 1) -> None:
        super().__init__()
        self.older_stride = older_stride
        self.series_embed = nn.Embedding(max(1, n_series), 12)
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size + 12, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor, series_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.older_stride > 1:
            x = torch.cat((x[:, :-24].flip((1,))[:, ::self.older_stride].flip((1,)), x[:, -24:]), dim=1)
        outputs, _ = self.lstm(x.unsqueeze(-1))
        state = outputs[:, -1, :]
        if series_id is None:
            embed = torch.zeros((x.shape[0], 12), dtype=x.dtype, device=x.device)
        else:
            embed = self.series_embed(series_id)
        return self.head(torch.cat([state, embed], dim=1)).squeeze(-1)


class NBeatsBlock(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, n_layers: int) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        in_features = input_size
        for _ in range(n_layers):
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(nn.ReLU())
            in_features = hidden_size
        self.backbone = nn.Sequential(*layers)
        self.backcast = nn.Linear(hidden_size, input_size)
        self.forecast = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return self.backcast(h), self.forecast(h).squeeze(-1)


class NBeatsDirect(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 256, n_blocks: int = 4, n_layers: int = 4) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [NBeatsBlock(input_size, hidden_size, n_layers) for _ in range(n_blocks)]
        )

    def forward(self, x: torch.Tensor, series_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual = x
        forecast = torch.zeros(x.shape[0], device=x.device)
        for block in self.blocks:
            backcast, block_forecast = block(residual)
            residual = residual - backcast
            forecast = forecast + block_forecast
        return forecast


class PatchTSTLite(nn.Module):
    def __init__(self, seq_len: int, patch_len: int = 24, d_model: int = 64, n_heads: int = 4, n_layers: int = 2) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.stride = patch_len
        num_patches = (seq_len - patch_len) // self.stride + 1
        self.proj = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            batch_first=True,
            dropout=0.1,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor, series_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        tokens = self.proj(patches) + self.pos_embed[:, : patches.shape[1], :]
        encoded = self.encoder(tokens)
        pooled = encoded.mean(dim=1)
        return self.head(pooled).squeeze(-1)


def make_loader(frame: pd.DataFrame, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(frame_to_tensor_dataset(frame), batch_size=batch_size, shuffle=shuffle)


def predict_torch_model(model: nn.Module, frame: pd.DataFrame, batch_size: int, device: torch.device) -> np.ndarray:
    loader = make_loader(frame, batch_size=batch_size, shuffle=False)
    preds: List[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for batch_x, _, batch_sid in loader:
            batch_x = batch_x.to(device)
            batch_sid = batch_sid.to(device)
            last_value = batch_x[:, -1]
            centered_x = batch_x - last_value.unsqueeze(1)
            pred = (model(centered_x, batch_sid) + last_value).detach().cpu().numpy()
            preds.append(pred.astype(np.float32))
    return np.concatenate(preds, axis=0)


def train_torch_model(
    model: nn.Module,
    train_frame: pd.DataFrame,
    calib_frame: pd.DataFrame,
    config: SimulationConfig,
    device: torch.device,
) -> Tuple[nn.Module, float]:
    train_start = time.perf_counter()
    train_loader = make_loader(train_frame, batch_size=config.deep_batch_size, shuffle=True)
    val_loader = make_loader(calib_frame, batch_size=config.deep_batch_size, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.SmoothL1Loss()
    best_state = None
    best_val = float("inf")
    patience = 0

    model.to(device)
    for _epoch in range(config.deep_epochs):
        model.train()
        for batch_x, batch_y, batch_sid in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_sid = batch_sid.to(device)
            last_value = batch_x[:, -1]
            centered_x = batch_x - last_value.unsqueeze(1)
            centered_y = batch_y - last_value
            optimizer.zero_grad(set_to_none=True)
            pred = model(centered_x, batch_sid)
            loss = loss_fn(pred, centered_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        val_errors: List[float] = []
        with torch.no_grad():
            for batch_x, batch_y, batch_sid in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                batch_sid = batch_sid.to(device)
                last_value = batch_x[:, -1]
                centered_x = batch_x - last_value.unsqueeze(1)
                pred = model(centered_x, batch_sid) + last_value
                val_errors.append(torch.mean(torch.abs(pred - batch_y)).item())

        val_mae = float(np.mean(val_errors))
        if val_mae < best_val:
            best_val = val_mae
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 2:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model.cpu(), float(time.perf_counter() - train_start)


def run_deep_baseline_suite(
    raw_df: pd.DataFrame,
    scale_map: Dict[int, float],
    train_end: np.datetime64,
    calib_end: np.datetime64,
    config: SimulationConfig,
    output_dir: Path,
) -> Dict[str, object]:
    set_torch_seed(config.seed)
    device = torch.device(config.neural_device)
    effective_context = resolve_deep_context(config.horizon, config.deep_context)
    sequence_splits = build_deep_sequence_splits(
        raw_df=raw_df,
        scale_map=scale_map,
        train_end=train_end,
        calib_end=calib_end,
        context=effective_context,
        horizon=config.horizon,
    )
    train_frame = sequence_splits["train"]
    calib_frame = sequence_splits["calib"]
    test_frame = sequence_splits["test"]

    recurrent_options = {"hidden_size": 24, "older_stride": 8} if config.review else {}
    models: Dict[str, nn.Module] = {
        "ann": ANNDirect(seq_len=effective_context, n_series=config.n_series),
        "cnn": CNNDirect(seq_len=effective_context, n_series=config.n_series),
        "rnn": RNNDirect(seq_len=effective_context, n_series=config.n_series, **recurrent_options),
        "lstm": LSTMDirect(seq_len=effective_context, n_series=config.n_series, **recurrent_options),
        "dlinear": DLinearDirect(seq_len=effective_context),
        "nbeats": NBeatsDirect(input_size=effective_context),
        "patchtst": PatchTSTLite(seq_len=effective_context),
    }

    calib_prediction_frames: List[pd.DataFrame] = []
    test_prediction_frames: List[pd.DataFrame] = []
    metadata: Dict[str, Dict[str, float | int]] = {}
    for model_name, model in models.items():
        trained, train_seconds = train_torch_model(model, train_frame, calib_frame, config, device)
        trained = trained.to(device)
        if config.review:
            print(f"Fitted {model_name}: {train_seconds:.1f} s", flush=True)
        calib_pred_norm, calib_inference_seconds = timed_call(
            lambda: predict_torch_model(trained, calib_frame, config.deep_batch_size, device),
            repeats=1,
            warmup=False,
        )
        test_pred_norm, test_inference_seconds = timed_call(
            lambda: predict_torch_model(trained, test_frame, config.deep_batch_size, device),
            repeats=1,
            warmup=False,
        )
        calib_pred = calib_pred_norm * calib_frame["scale"].to_numpy(dtype=np.float32)
        test_pred = test_pred_norm * test_frame["scale"].to_numpy(dtype=np.float32)
        metadata[model_name] = {
            "train_seconds": float(train_seconds),
            "calibration_inference_seconds": float(calib_inference_seconds),
            "test_inference_seconds": float(test_inference_seconds),
            "artifact_bytes": int(serialized_size_bytes(trained)),
            "parameter_count": int(torch_parameter_count(trained)),
            "n_test_forecasts": int(len(test_frame)),
            "effective_context": int(effective_context),
        }

        calib_pred_frame = calib_frame[["series_id", "timestamp", "target_timestamp"]].copy()
        calib_pred_frame[f"pred_{model_name}"] = calib_pred
        calib_prediction_frames.append(calib_pred_frame)

        test_pred_frame = test_frame[["series_id", "timestamp", "target_timestamp"]].copy()
        test_pred_frame[f"pred_{model_name}"] = test_pred
        test_prediction_frames.append(test_pred_frame)

    calib_pred_df = calib_prediction_frames[0]
    for extra_frame in calib_prediction_frames[1:]:
        calib_pred_df = calib_pred_df.merge(extra_frame, on=["series_id", "timestamp", "target_timestamp"], how="inner")

    test_pred_df = test_prediction_frames[0]
    for extra_frame in test_prediction_frames[1:]:
        test_pred_df = test_pred_df.merge(extra_frame, on=["series_id", "timestamp", "target_timestamp"], how="inner")

    calib_pred_df.to_csv(output_dir / "deep_baseline_calibration_predictions.csv", index=False)
    test_pred_df.to_csv(output_dir / "deep_baseline_predictions.csv", index=False)
    return {"calib": calib_pred_df, "test": test_pred_df, "metadata": metadata}


def merge_prediction_frame(
    frame: pd.DataFrame,
    pred_df: pd.DataFrame,
) -> pd.DataFrame:
    merged = frame.merge(pred_df, on=["series_id", "timestamp", "target_timestamp"], how="left")
    return merged.reset_index(drop=True)


def horizon_weighted_model_score(y_true: np.ndarray, y_pred: np.ndarray, horizon: int) -> float:
    mae_scale = max(float(np.mean(np.abs(y_true))), 10.0)
    mae_term = mae(y_true, y_pred) / mae_scale
    mape_term = mape(y_true, y_pred) / 100.0
    smape_term = smape(y_true, y_pred) / 100.0
    if horizon <= 6:
        mae_weight, mape_weight, smape_weight = 0.46, 0.36, 0.18
    elif horizon <= 24:
        mae_weight, mape_weight, smape_weight = 0.30, 0.48, 0.22
    elif horizon <= 168:
        mae_weight, mape_weight, smape_weight = 0.16, 0.52, 0.32
    else:
        mae_weight, mape_weight, smape_weight = 0.10, 0.52, 0.38
    return mae_weight * mae_term + mape_weight * mape_term + smape_weight * smape_term


def calibration_model_score(y_true: np.ndarray, y_pred: np.ndarray, horizon: int) -> float:
    return horizon_weighted_model_score(y_true, y_pred, horizon)


def select_hybrid_ensemble_experts(
    calib_df: pd.DataFrame,
    classical_predictions: Dict[str, np.ndarray],
    deep_predictions: Dict[str, np.ndarray],
    horizon: int,
    max_extra_models: int = 2,
) -> List[str]:
    if not deep_predictions:
        return []
    y_true = calib_df["target"].to_numpy(dtype=float)
    scored: List[Tuple[float, str]] = []
    for model_name, preds in deep_predictions.items():
        scored.append((calibration_model_score(y_true, preds, horizon), model_name))
    scored.sort(key=lambda item: item[0])
    selected: List[str] = []
    classical_best = min(calibration_model_score(y_true, classical_predictions[name], horizon) for name in ["long", "short", "seasonal"])
    for score, model_name in scored:
        if score <= classical_best * 1.06 or len(selected) < max_extra_models:
            selected.append(model_name)
        if len(selected) >= max_extra_models:
            break
    return selected


def choose_gate_experts(
    horizon: int,
    selected_deep_experts: Sequence[str],
    calib_df: Optional[pd.DataFrame] = None,
    prediction_pool: Optional[Dict[str, np.ndarray]] = None,
) -> List[str]:
    if horizon <= 24:
        base_experts = ["long", "short", "seasonal", "ensemble"]
        keep_classical = 3
        max_total = 6
        threshold = 1.18
    elif horizon <= 168:
        base_experts = ["ensemble", "seasonal", "long", "short"]
        keep_classical = 2
        max_total = 5
        threshold = 1.12
    else:
        base_experts = ["ensemble", "seasonal", "long"]
        keep_classical = 1
        max_total = 5
        threshold = 1.10

    if calib_df is None or prediction_pool is None:
        return list(dict.fromkeys(base_experts + list(selected_deep_experts)))

    y_true = calib_df["target"].to_numpy(dtype=float)
    classical_available = [name for name in base_experts if name in prediction_pool]
    classical_scored = sorted(
        (calibration_model_score(y_true, prediction_pool[name], horizon), name)
        for name in classical_available
    )
    chosen_classical = [name for _, name in classical_scored[:keep_classical]]
    combined = list(dict.fromkeys(chosen_classical + [name for name in selected_deep_experts if name in prediction_pool]))
    if not combined:
        return list(dict.fromkeys(classical_available))

    combined_scored = sorted(
        (calibration_model_score(y_true, prediction_pool[name], horizon), name)
        for name in combined
    )
    classical_names = {"ensemble", "seasonal", "short", "long"}
    deep_scored = [(score, name) for score, name in combined_scored if name not in classical_names]
    classical_scored = [(score, name) for score, name in combined_scored if name in classical_names]
    if horizon >= 24 and deep_scored:
        best_deep = deep_scored[0][0]
        deep_threshold = 1.18 if horizon <= 24 else 1.12
        deep_selected = [name for score, name in deep_scored if score <= best_deep * deep_threshold]
        deep_limit = max_total
        classical_selected: List[str] = []
        if classical_scored and classical_scored[0][0] <= best_deep * 1.04:
            classical_selected.append(classical_scored[0][1])
            deep_limit -= 1
        if len(deep_selected) < min(deep_limit, len(deep_scored)):
            deep_selected = [name for _, name in deep_scored[: min(deep_limit, len(deep_scored))]]
        return list(dict.fromkeys(classical_selected + deep_selected))
    best_score = combined_scored[0][0]
    pruned = [name for score, name in combined_scored if score <= best_score * threshold]
    if len(pruned) < min(max_total, len(combined_scored)):
        pruned = [name for _, name in combined_scored[: min(max_total, len(combined_scored))]]
    return list(dict.fromkeys(pruned))


def recent_mean(values: Sequence[float], fallback: float, window: int = 96) -> float:
    if not values:
        return fallback
    recent = values[-window:]
    return float(np.mean(recent))


def recent_quantile(values: Sequence[float], fallback: float, q: float = DESIRED_COVERAGE, window: int = 200) -> float:
    if not values:
        return fallback
    recent = values[-window:]
    return float(np.quantile(recent, q))


def compute_drift_score(row: pd.Series) -> float:
    level_shift = abs(row["level_delta"])
    volatility_shift = abs(row["volatility_ratio"] - 1.0)
    scale_shift = abs(row["level_ratio"] - 1.0) * 3.2
    missing_penalty = 0.4 * row["missing_recent"]
    return float(level_shift + 0.8 * volatility_shift + scale_shift + missing_penalty)


def demand_shift_flags(row: pd.Series) -> Tuple[bool, bool]:
    level_delta = float(row["level_delta"])
    level_ratio = float(row["level_ratio"])
    weekly_ratio = float(row["weekly_ratio"])
    additive = (level_delta > 1.5 and 1.02 <= level_ratio <= 1.10) or (
        level_delta < -1.5 and 0.90 <= level_ratio <= 0.98
    )
    scale = (level_delta > 1.2 and level_ratio > 1.10 and weekly_ratio > 1.08) or (
        level_delta < -1.2 and level_ratio < 0.90 and weekly_ratio < 0.92
    )
    return additive, scale


def choose_action(
    row: pd.Series,
    drift_score: float,
    recent_errors: Dict[str, float],
    recent_cover: Dict[str, float],
) -> str:
    score = {
        name: recent_errors[name] + max(0.0, DESIRED_COVERAGE - recent_cover[name]) * 18.0
        for name in recent_errors
    }
    adjusted_score = dict(score)
    volatility_ratio = float(row["volatility_ratio"])

    additive_shift, scale_shift = demand_shift_flags(row)
    volatile_shift = volatility_ratio > 1.45 and drift_score > 2.25

    if additive_shift:
        adjusted_score["seasonal"] *= 0.80
        adjusted_score["ensemble"] *= 0.93
        adjusted_score["long"] *= 1.15
    if scale_shift:
        adjusted_score["ensemble"] *= 0.80
        adjusted_score["seasonal"] *= 0.92
        adjusted_score["long"] *= 1.12
    if volatile_shift:
        adjusted_score["short"] *= 0.83
        adjusted_score["seasonal"] *= 1.08

    if row["missing_recent"] >= 3:
        return "long"
    if additive_shift:
        return min(["seasonal", "ensemble", "short"], key=lambda name: adjusted_score[name])
    if scale_shift:
        return min(["ensemble", "short", "seasonal"], key=lambda name: adjusted_score[name])
    if volatile_shift:
        return min(["short", "ensemble", "seasonal"], key=lambda name: adjusted_score[name])
    if drift_score >= 3.0:
        return min(["short", "seasonal", "ensemble"], key=lambda name: adjusted_score[name])
    if drift_score >= 2.2:
        return min(["short", "seasonal", "ensemble"], key=lambda name: adjusted_score[name])
    if recent_cover["long"] < DESIRED_COVERAGE - 0.08 and recent_errors["ensemble"] <= recent_errors["long"] * 1.02:
        return "ensemble"
    if drift_score <= 1.35 and recent_errors["long"] <= recent_errors["short"] * 1.08:
        return "long"
    ranked = sorted(["long", "short", "seasonal", "ensemble"], key=lambda name: adjusted_score[name])
    return ranked[0]


def blended_recent_profiles(
    row: pd.Series,
    histories: Dict[str, List[float]],
    cover_histories: Dict[str, List[float]],
    series_histories: Dict[int, Dict[str, List[float]]],
    series_cover_histories: Dict[int, Dict[str, List[float]]],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    fallback_mae = 28.0
    series_id = int(row["series_id"])
    recent_errors: Dict[str, float] = {}
    recent_cover: Dict[str, float] = {}

    for name in histories:
        global_error = recent_mean(histories[name], fallback_mae, window=120)
        series_error = recent_mean(series_histories[series_id][name], global_error, window=48)
        global_cover = recent_mean(cover_histories[name], DESIRED_COVERAGE, window=120)
        series_cover = recent_mean(series_cover_histories[series_id][name], global_cover, window=48)

        local_weight = 0.15
        if len(series_histories[series_id][name]) >= 12:
            local_weight = 0.45
        if len(series_histories[series_id][name]) >= 36:
            local_weight = 0.60

        recent_errors[name] = (1.0 - local_weight) * global_error + local_weight * series_error
        recent_cover[name] = (1.0 - local_weight) * global_cover + local_weight * series_cover

    return recent_errors, recent_cover


def blended_recent_bias(
    row: pd.Series,
    signed_histories: Dict[str, List[float]],
    series_signed_histories: Dict[int, Dict[str, List[float]]],
    action: str,
) -> float:
    series_id = int(row["series_id"])
    global_bias = recent_mean(signed_histories[action], 0.0, window=96)
    series_bias = recent_mean(series_signed_histories[series_id][action], global_bias, window=36)
    local_weight = 0.20
    if len(series_signed_histories[series_id][action]) >= 12:
        local_weight = 0.50
    if len(series_signed_histories[series_id][action]) >= 36:
        local_weight = 0.65

    bias = (1.0 - local_weight) * global_bias + local_weight * series_bias
    if abs(bias) < 0.75:
        return 0.0

    multiplier = 0.35
    if abs(row["level_delta"]) > 0.55 or abs(row["level_ratio"] - 1.0) > 0.04:
        multiplier = 0.80
    elif row["volatility_ratio"] > 1.35 or compute_drift_score(row) > 2.0:
        multiplier = 0.60
    return float(multiplier * bias)


def agent_blend_weights(
    row: pd.Series,
    action: str,
    drift_score: float,
    recent_errors: Dict[str, float],
    recent_cover: Dict[str, float],
    global_prior: Dict[str, float],
    per_series_priors: Dict[int, Dict[str, float]],
    seasonal_floor: bool = True,
) -> Dict[str, float]:
    model_names = list(recent_errors.keys())
    series_id = int(row["series_id"])
    prior = per_series_priors.get(series_id, global_prior)
    weights = {name: 0.0 for name in model_names}

    template_map = {
        "long": {"long": 0.54, "seasonal": 0.34, "ensemble": 0.12},
        "short": {"short": 0.56, "seasonal": 0.28, "ensemble": 0.16},
        "seasonal": {"seasonal": 0.82, "ensemble": 0.18},
        "ensemble": {"ensemble": 0.62, "seasonal": 0.28, "short": 0.10},
    }
    template = dict(template_map[action])

    support_scores: Dict[str, float] = {}
    for name in template:
        cover_penalty = max(0.0, DESIRED_COVERAGE - recent_cover[name]) * 14.0
        dynamic_score = 1.0 / max(1.0, recent_errors[name] + cover_penalty)
        support_scores[name] = 0.58 * prior.get(name, 0.0) + 0.42 * dynamic_score

    support_total = sum(support_scores.values())
    support_weights = {
        name: value / support_total for name, value in support_scores.items()
    }
    for name in template:
        weights[name] = 0.72 * template[name] + 0.28 * support_weights[name]

    volatility_ratio = float(row["volatility_ratio"])

    additive_shift, scale_shift = demand_shift_flags(row)
    volatile_shift = volatility_ratio > 1.45 and drift_score > 2.25

    if additive_shift:
        weights["seasonal"] += 0.08
        weights["ensemble"] += 0.03
        if action != "seasonal":
            weights[action] -= 0.04
    if scale_shift:
        weights["ensemble"] += 0.07
        weights["seasonal"] += 0.04
    if volatile_shift:
        weights["short"] += 0.06
        weights["ensemble"] += 0.03
    if drift_score <= 1.35:
        weights["long"] += 0.03

    min_seasonal = 0.18
    if additive_shift:
        min_seasonal = 0.28
    elif drift_score <= 1.6:
        min_seasonal = 0.24

    if seasonal_floor and weights["seasonal"] < min_seasonal:
        deficit = min_seasonal - weights["seasonal"]
        weights["seasonal"] = min_seasonal
        for donor in ["long", "short", "ensemble", action]:
            if donor == "seasonal":
                continue
            transferable = min(deficit, max(0.0, weights[donor] - 0.05))
            weights[donor] -= transferable
            deficit -= transferable
            if deficit <= 1e-9:
                break

    total = sum(max(0.0, value) for value in weights.values())
    if total <= 0:
        return {name: 1.0 / len(model_names) for name in model_names}
    return {name: max(0.0, value) / total for name, value in weights.items()}


def evaluate_agent(
    calib_df: pd.DataFrame,
    test_df: pd.DataFrame,
    calib_predictions: Dict[str, np.ndarray],
    test_predictions: Dict[str, np.ndarray],
    global_prior: Dict[str, float],
    per_series_priors: Dict[int, Dict[str, float]],
    feedback: bool = True,
    seasonal_floor: bool = True,
) -> pd.DataFrame:
    ordered = issue_order(calib_df)
    calib_df = calib_df.iloc[ordered]
    calib_predictions = {name: np.asarray(pred)[ordered] for name, pred in calib_predictions.items()}
    calibration_errors = {
        name: np.abs(calib_df["target"].to_numpy() - pred)
        for name, pred in calib_predictions.items()
        if len(pred) == len(calib_df)
    }
    calibration_signed_errors = {
        name: (calib_df["target"].to_numpy() - pred)
        for name, pred in calib_predictions.items()
        if len(pred) == len(calib_df)
    }

    histories: Dict[str, List[float]] = {name: list(errors[:]) for name, errors in calibration_errors.items()}
    signed_histories: Dict[str, List[float]] = {
        name: list(errors[:]) for name, errors in calibration_signed_errors.items()
    }
    cover_histories: Dict[str, List[float]] = {}
    for name, errors in calibration_errors.items():
        width = float(np.quantile(errors, DESIRED_COVERAGE))
        coverage_hits = (errors <= width).astype(float)
        cover_histories[name] = list(coverage_hits)

    series_ids = sorted(pd.concat([calib_df["series_id"], test_df["series_id"]]).dropna().astype(int).unique())
    series_histories: Dict[int, Dict[str, List[float]]] = {series_id: {} for series_id in series_ids}
    series_signed_histories: Dict[int, Dict[str, List[float]]] = {series_id: {} for series_id in series_ids}
    series_cover_histories: Dict[int, Dict[str, List[float]]] = {series_id: {} for series_id in series_ids}
    calib_series = calib_df["series_id"].astype(int).to_numpy()
    for name, errors in calibration_errors.items():
        width = float(np.quantile(errors, DESIRED_COVERAGE)) if len(errors) else 20.0
        for series_id in series_ids:
            mask = calib_series == series_id
            series_errors = errors[mask]
            series_histories[series_id][name] = list(series_errors[:])
            series_signed_histories[series_id][name] = list(calibration_signed_errors[name][mask][:])
            series_cover_histories[series_id][name] = list((series_errors <= width).astype(float))

    calibration_widths = {
        name: float(np.quantile(errors, DESIRED_COVERAGE)) if len(errors) else 20.0
        for name, errors in calibration_errors.items()
    }

    records: Dict[int, Dict[str, float | str | int | pd.Timestamp]] = {}
    pending = []
    released = 0
    test_df = test_df.reset_index(drop=True)

    for idx in issue_order(test_df):
        row = test_df.iloc[idx]
        while pending and pending[0][0] <= row["timestamp"]:
            _, _, settled_series, target, raw_preds, corrected_preds, issued_widths = heappop(pending)
            for name, pred in corrected_preds.items():
                abs_err = abs(target - pred)
                signed_err = target - raw_preds[name]
                hit = float(abs_err <= issued_widths[name])
                histories[name].append(abs_err)
                signed_histories[name].append(signed_err)
                cover_histories[name].append(hit)
                series_histories[settled_series][name].append(abs_err)
                series_signed_histories[settled_series][name].append(signed_err)
                series_cover_histories[settled_series][name].append(hit)
            released += 1
        drift_score = compute_drift_score(row)
        recent_errors, recent_cover = blended_recent_profiles(row, histories, cover_histories, series_histories, series_cover_histories)
        action = choose_action(row, drift_score, recent_errors, recent_cover)
        series_id = int(row["series_id"])

        preds_now = {name: test_predictions[name][idx] for name in test_predictions}
        bias_corrected_preds = {
            name: preds_now[name] + blended_recent_bias(row, signed_histories, series_signed_histories, name)
            for name in preds_now
        }
        blend_weights = agent_blend_weights(
            row=row,
            action=action,
            drift_score=drift_score,
            recent_errors=recent_errors,
            recent_cover=recent_cover,
            global_prior=global_prior,
            per_series_priors=per_series_priors,
            seasonal_floor=seasonal_floor,
        )
        point_pred = sum(blend_weights[name] * bias_corrected_preds[name] for name in bias_corrected_preds)
        dominant_action = max(blend_weights, key=blend_weights.get)
        recent_cov = sum(blend_weights[name] * recent_cover[name] for name in blend_weights)
        issued_widths = {}
        for name in blend_weights:
            mixed_history = histories[name][-120:] + series_histories[series_id][name][-48:]
            issued_widths[name] = recent_quantile(mixed_history, calibration_widths[name], DESIRED_COVERAGE)
        base_width = sum(blend_weights[name] * issued_widths[name] for name in blend_weights)
        widen_factor = 1.0
        if drift_score >= 2.2:
            widen_factor *= 1.18
        if recent_cov < DESIRED_COVERAGE - 0.05:
            widen_factor *= 1.08
        half_width = max(MIN_INTERVAL_FRACTION * float(row.get("series_scale", 1.0)), base_width * widen_factor)
        lower = point_pred - half_width
        upper = point_pred + half_width
        target = float(row["target"])

        if feedback:
            heappush(pending, (row["target_timestamp"], idx, series_id, target, preds_now, bias_corrected_preds, issued_widths))

        records[idx] = (
            {
                "timestamp": row["timestamp"],
                "target_timestamp": row["target_timestamp"],
                "series_id": int(row["series_id"]),
                "shift_type": row["target_shift_type"],
                "drift_score": drift_score,
                "chosen_action": dominant_action,
                "rule_action": action,
                "drift_regime": "high" if drift_score >= 2.2 else ("low" if drift_score <= 1.35 else "moderate"),
                "feedback_released": released,
                **{f"rule_weight_{name}": value for name, value in blend_weights.items()},
                "target": target,
                "pred_agent": point_pred,
                "pred_agent_gate": np.nan,
                "agent_gate_alpha": np.nan,
                "agent_gate_fallback": "",
                "agent_gate_weight_long": np.nan,
                "agent_gate_weight_short": np.nan,
                "agent_gate_weight_seasonal": np.nan,
                "agent_gate_weight_ensemble": np.nan,
                "lower_agent": lower,
                "upper_agent": upper,
                "pred_long": preds_now["long"],
                "pred_short": preds_now["short"],
                "pred_seasonal": preds_now["seasonal"],
                "pred_ensemble": preds_now["ensemble"],
            }
        )

    return pd.DataFrame.from_dict(records, orient="index").sort_index().reset_index(drop=True)


def summarise_results(
    results_df: pd.DataFrame,
    extra_models: Optional[Dict[str, str]] = None,
    calibration: Optional[Dict[str, np.ndarray]] = None,
    calibration_series: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    model_columns = {
        "agent": ("pred_agent", "lower_agent", "upper_agent"),
        "long": ("pred_long", None, None),
        "short": ("pred_short", None, None),
        "seasonal": ("pred_seasonal", None, None),
        "ensemble": ("pred_ensemble", None, None),
    }
    if extra_models:
        for model_name, pred_col in extra_models.items():
            model_columns[model_name] = (pred_col, None, None)

    summary_rows = []
    y_true = results_df["target"].to_numpy()

    for model_name, (pred_col, lower_col, upper_col) in model_columns.items():
        y_pred = results_df[pred_col].to_numpy()
        if lower_col and upper_col:
            lower = results_df[lower_col].to_numpy()
            upper = results_df[upper_col].to_numpy()
        elif calibration is not None and model_name in calibration:
            errors = calibration[model_name]
            def finite_sample_width(values):
                rank = min(len(values), math.ceil((len(values) + 1) * DESIRED_COVERAGE))
                return np.partition(values, rank - 1)[rank - 1]

            if calibration_series is None:
                half_width = finite_sample_width(errors)
            else:
                widths = {sid: finite_sample_width(errors[calibration_series == sid]) for sid in np.unique(calibration_series)}
                fallback = finite_sample_width(errors)
                half_width = results_df["series_id"].map(widths).fillna(fallback).to_numpy()
            lower = y_pred - half_width
            upper = y_pred + half_width
        else:
            lower = upper = np.full(len(y_pred), np.nan)

        summary_rows.append(
            {
                "model": model_name,
                "mae": mae(y_true, y_pred),
                "rmse": rmse(y_true, y_pred),
                "smape": smape(y_true, y_pred),
                "mape": mape(y_true, y_pred),
                "coverage_90": coverage(y_true, lower, upper) if np.isfinite(lower).all() else np.nan,
                "mean_interval_width": interval_width(lower, upper),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("mae").reset_index(drop=True)

    shift_rows = []
    for shift_name, shift_slice in results_df.groupby("shift_type"):
        y_shift = shift_slice["target"].to_numpy()
        for model_name, (pred_col, lower_col, upper_col) in model_columns.items():
            y_pred = shift_slice[pred_col].to_numpy()
            shift_rows.append(
                {
                    "shift_type": shift_name,
                    "model": model_name,
                    "mae": mae(y_shift, y_pred),
                    "smape": smape(y_shift, y_pred),
                }
            )

    shift_df = pd.DataFrame(shift_rows).sort_values(["shift_type", "mae"]).reset_index(drop=True)
    return summary_df, shift_df


AGENT_METRIC_COLUMNS = [
    "mae",
    "rmse",
    "smape",
    "mape",
    "coverage_90",
    "mean_interval_width",
]


def extract_summary_metrics(summary_df: pd.DataFrame, model_name: str = "agent") -> Dict[str, float]:
    model_rows = summary_df[summary_df["model"] == model_name]
    if model_rows.empty:
        raise ValueError(f"Summary does not contain model '{model_name}'.")
    row = model_rows.iloc[0]
    return {metric: float(row[metric]) for metric in AGENT_METRIC_COLUMNS}


def build_optional_gate_ablation_summary(
    rule_summary_df: pd.DataFrame,
    deep_summary_df: pd.DataFrame,
    gate_expert_names: Sequence[str],
    selected_deep_experts: Sequence[str],
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    rule_metrics = extract_summary_metrics(rule_summary_df, model_name="agent")
    deep_metrics = extract_summary_metrics(deep_summary_df, model_name="agent")
    expert_pool = list(dict.fromkeys(gate_expert_names))
    payload = {
        "expert_pool": expert_pool,
        "selected_deep_ensemble_experts": list(selected_deep_experts),
        "rule_based_agent": rule_metrics,
        "deep_gate_agent": deep_metrics,
        "delta_deep_minus_rule": {
            metric: float(deep_metrics[metric] - rule_metrics[metric])
            for metric in AGENT_METRIC_COLUMNS
        },
    }
    rows = [
        {
            "controller": "rule_based_agent",
            "optional_deep_gate": "off",
            "n_gate_experts": len(expert_pool),
            "expert_pool": "|".join(expert_pool),
            **rule_metrics,
        },
        {
            "controller": "deep_gate_agent",
            "optional_deep_gate": "on",
            "n_gate_experts": len(expert_pool),
            "expert_pool": "|".join(expert_pool),
            **deep_metrics,
        },
    ]
    ablation_df = pd.DataFrame(rows)
    for metric in AGENT_METRIC_COLUMNS:
        ablation_df[f"delta_{metric}_vs_rule"] = ablation_df[metric] - rule_metrics[metric]
    return ablation_df, payload


def build_unified_ablation_summary(
    rule_summary_df: pd.DataFrame,
    deep_summary_df: pd.DataFrame,
    meta_summary_df: pd.DataFrame,
    gate_expert_names: Sequence[str],
    candidate_names: Sequence[str],
    selected_deep_experts: Sequence[str],
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Three-way ablation: rule-based → deep-gate → meta-agent.

    All three controllers evaluated on the same data split.
    Deltas are always expressed relative to the rule-based baseline.
    """
    rule_metrics = extract_summary_metrics(rule_summary_df, model_name="agent")
    deep_metrics = extract_summary_metrics(deep_summary_df, model_name="agent")
    meta_metrics = extract_summary_metrics(meta_summary_df, model_name="agent")

    expert_pool = list(dict.fromkeys(gate_expert_names))
    candidate_pool = list(dict.fromkeys(candidate_names))

    payload: Dict[str, object] = {
        "expert_pool": expert_pool,
        "candidate_pool": candidate_pool,
        "selected_deep_experts": list(selected_deep_experts),
        "rule_based_agent": rule_metrics,
        "deep_gate_agent": deep_metrics,
        "meta_agent": meta_metrics,
        "delta_deep_minus_rule": {
            metric: float(deep_metrics[metric] - rule_metrics[metric])
            for metric in AGENT_METRIC_COLUMNS
        },
        "delta_meta_minus_rule": {
            metric: float(meta_metrics[metric] - rule_metrics[metric])
            for metric in AGENT_METRIC_COLUMNS
        },
        "delta_meta_minus_deep": {
            metric: float(meta_metrics[metric] - deep_metrics[metric])
            for metric in AGENT_METRIC_COLUMNS
        },
    }

    rows = [
        {
            "controller": "rule_based_agent",
            "controller_label": "Rule-based",
            "n_gate_experts": len(expert_pool),
            "n_candidates": len(candidate_pool),
            **rule_metrics,
        },
        {
            "controller": "deep_gate_agent",
            "controller_label": "Deep-gate",
            "n_gate_experts": len(expert_pool),
            "n_candidates": len(candidate_pool),
            **deep_metrics,
        },
        {
            "controller": "meta_agent",
            "controller_label": "Meta-agent",
            "n_gate_experts": len(expert_pool),
            "n_candidates": len(candidate_pool),
            **meta_metrics,
        },
    ]
    ablation_df = pd.DataFrame(rows)
    # Deltas vs rule-based baseline
    for metric in AGENT_METRIC_COLUMNS:
        ablation_df[f"delta_{metric}_vs_rule"] = ablation_df[metric] - rule_metrics[metric]
    # Deltas vs deep-gate (incremental meta contribution)
    for metric in AGENT_METRIC_COLUMNS:
        ablation_df[f"delta_{metric}_vs_deep"] = ablation_df[metric] - deep_metrics[metric]
    return ablation_df, payload


def dependency_closure(node_name: str, dependencies: Dict[str, Sequence[str]]) -> set[str]:
    if node_name not in dependencies or not dependencies[node_name]:
        return {node_name}
    leaves: set[str] = set()
    for dep_name in dependencies[node_name]:
        leaves.update(dependency_closure(str(dep_name), dependencies))
    return leaves


def build_optional_meta_ablation_summary(
    deep_summary_df: pd.DataFrame,
    meta_summary_df: pd.DataFrame,
    candidate_names: Sequence[str],
    selected_deep_experts: Sequence[str],
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Compare deep-gate agent (no meta) vs full agent (with meta-agent).

    This is the meta-agent counterpart to build_optional_gate_ablation_summary.
    It isolates the contribution of the meta-agent's candidate selection,
    anchor guard, and regime router on top of the deep gate controller.
    """
    deep_metrics = extract_summary_metrics(deep_summary_df, model_name="agent")
    meta_metrics = extract_summary_metrics(meta_summary_df, model_name="agent")
    candidate_pool = list(dict.fromkeys(candidate_names))
    payload: Dict[str, object] = {
        "candidate_pool": candidate_pool,
        "selected_deep_experts": list(selected_deep_experts),
        "deep_gate_agent": deep_metrics,
        "meta_agent": meta_metrics,
        "delta_meta_minus_deep": {
            metric: float(meta_metrics[metric] - deep_metrics[metric])
            for metric in AGENT_METRIC_COLUMNS
        },
    }
    rows = [
        {
            "controller": "deep_gate_agent",
            "optional_meta_agent": "off",
            "n_candidates": len(candidate_pool),
            "candidate_pool": "|".join(candidate_pool),
            **deep_metrics,
        },
        {
            "controller": "meta_agent",
            "optional_meta_agent": "on",
            "n_candidates": len(candidate_pool),
            "candidate_pool": "|".join(candidate_pool),
            **meta_metrics,
        },
    ]
    ablation_df = pd.DataFrame(rows)
    for metric in AGENT_METRIC_COLUMNS:
        ablation_df[f"delta_{metric}_vs_deep"] = ablation_df[metric] - deep_metrics[metric]
    return ablation_df, payload
    if node_name not in dependencies or not dependencies[node_name]:
        return {node_name}
    leaves: set[str] = set()
    for dep_name in dependencies[node_name]:
        leaves.update(dependency_closure(str(dep_name), dependencies))
    return leaves


def build_efficiency_report(
    summary_df: pd.DataFrame,
    model_names: Sequence[str],
    dependencies: Dict[str, Sequence[str]],
    node_train_seconds: Dict[str, float],
    node_inference_seconds: Dict[str, float],
    node_artifact_bytes: Dict[str, int],
    node_parameter_counts: Dict[str, int],
    n_forecasts: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    summary_lookup = {
        str(row["model"]): row
        for _, row in summary_df.iterrows()
    }
    rows: List[Dict[str, object]] = []
    for model_name in model_names:
        leaves = dependency_closure(str(model_name), dependencies)
        train_seconds = float(sum(node_train_seconds.get(name, 0.0) for name in leaves))
        inference_seconds = float(sum(node_inference_seconds.get(name, 0.0) for name in leaves))
        artifact_bytes = int(sum(node_artifact_bytes.get(name, 0) for name in leaves))
        parameter_count = int(sum(node_parameter_counts.get(name, 0) for name in leaves))
        throughput = float(n_forecasts / inference_seconds) if inference_seconds > 0 else float("inf")
        summary_row = summary_lookup.get(str(model_name))
        row: Dict[str, object] = {
            "model": str(model_name),
            "train_seconds": train_seconds,
            "inference_seconds": inference_seconds,
            "inference_ms_per_forecast": float(1000.0 * inference_seconds / max(1, n_forecasts)),
            "forecasts_per_second": throughput,
            "artifact_megabytes": bytes_to_megabytes(artifact_bytes),
            "parameter_count": float(parameter_count) if parameter_count > 0 else float("nan"),
            "n_forecasts_profiled": int(n_forecasts),
        }
        if summary_row is not None:
            row["mae"] = float(summary_row["mae"])
            row["mape"] = float(summary_row["mape"])
            row["smape"] = float(summary_row["smape"])
            row["coverage_90"] = float(summary_row["coverage_90"])
        rows.append(row)

    efficiency_df = pd.DataFrame(rows).sort_values(["train_seconds", "inference_seconds", "model"]).reset_index(drop=True)
    accuracy_efficiency_df = efficiency_df[efficiency_df["model"].isin(summary_lookup.keys())].copy()
    if not accuracy_efficiency_df.empty:
        accuracy_efficiency_df["mape_per_train_second"] = accuracy_efficiency_df["mape"] / np.maximum(
            accuracy_efficiency_df["train_seconds"], 1e-9
        )
    return efficiency_df, accuracy_efficiency_df


def save_json(path: Path, payload: Dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)


def nice_range(values: Iterable[float], pad_ratio: float = 0.08) -> Tuple[float, float]:
    values = list(values)
    minimum = float(min(values))
    maximum = float(max(values))
    if math.isclose(minimum, maximum):
        return minimum - 1.0, maximum + 1.0
    span = maximum - minimum
    pad = span * pad_ratio
    return minimum - pad, maximum + pad


def font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


MODEL_COLORS = {
    "actual": (20, 20, 20),
    "agent": (38, 121, 255),
    "ensemble": (110, 40, 150),
    "long": (30, 160, 110),
    "short": (220, 80, 52),
    "seasonal": (160, 110, 30),
    "ann": (0, 114, 178),
    "cnn": (0, 158, 115),
    "rnn": (204, 121, 167),
    "lstm": (213, 94, 0),
    "dlinear": (0, 153, 136),
    "nbeats": (255, 140, 0),
    "patchtst": (120, 90, 220),
}

MODEL_PREDICTION_COLUMNS = [
    ("agent", "pred_agent"),
    ("ensemble", "pred_ensemble"),
    ("seasonal", "pred_seasonal"),
    ("long", "pred_long"),
    ("short", "pred_short"),
    ("ann", "pred_ann"),
    ("cnn", "pred_cnn"),
    ("rnn", "pred_rnn"),
    ("lstm", "pred_lstm"),
    ("dlinear", "pred_dlinear"),
    ("nbeats", "pred_nbeats"),
    ("patchtst", "pred_patchtst"),
]


def base_canvas(
    title: str,
    subtitle: str,
    size: Tuple[int, int] = (1260, 760),
    right_margin: int = 70,
) -> Tuple[Image.Image, ImageDraw.ImageDraw, Tuple[int, int, int, int]]:
    img = Image.new("RGB", size, color="white")
    draw = ImageDraw.Draw(img)
    draw.text((48, 24), title, fill="black", font=font(28))
    draw.text((48, 64), subtitle, fill=(90, 90, 90), font=font(16))
    plot_box = (90, 120, size[0] - right_margin, size[1] - 90)
    draw.rectangle(plot_box, outline=(180, 180, 180), width=1)
    return img, draw, plot_box


def draw_legend(
    draw: ImageDraw.ImageDraw,
    items: List[Tuple[str, Tuple[int, int, int]]],
    x: int,
    y: int,
    n_cols: int = 1,
) -> None:
    if n_cols <= 1:
        col_width = 0
    else:
        longest = max((len(label) for label, _ in items), default=8)
        col_width = max(132, 16 + longest * 9)
    for idx, (label, color) in enumerate(items):
        col_idx = idx // max(1, math.ceil(len(items) / max(1, n_cols)))
        row_idx = idx % max(1, math.ceil(len(items) / max(1, n_cols)))
        offset_x = x + col_idx * col_width
        offset_y = y + row_idx * 24
        draw.line((offset_x, offset_y + 8, offset_x + 24, offset_y + 8), fill=color, width=4)
        draw.text((offset_x + 34, offset_y), label, fill="black", font=font(14))


def line_chart(
    x_labels: Sequence[str],
    series_map: Dict[str, Sequence[float]],
    colors: Dict[str, Tuple[int, int, int]],
    path: Path,
    title: str,
    subtitle: str,
    y_label: str,
    vertical_markers: Sequence[int] | None = None,
    size: Tuple[int, int] = (1260, 760),
    legend_cols: int = 1,
) -> None:
    right_margin = 70 if len(series_map) <= 5 else 70 + 180 * legend_cols
    img, draw, box = base_canvas(title, subtitle, size=size, right_margin=right_margin)
    left, top, right, bottom = box
    all_values = [float(value) for series in series_map.values() for value in series if np.isfinite(value)]
    if not all_values:
        all_values = [0.0, 1.0]
    y_min, y_max = nice_range(all_values)
    count = len(x_labels)

    for tick in range(6):
        frac = tick / 5.0
        y = bottom - int((bottom - top) * frac)
        val = y_min + (y_max - y_min) * frac
        draw.line((left, y, right, y), fill=(235, 235, 235), width=1)
        draw.text((20, y - 8), f"{val:,.0f}", fill=(60, 60, 60), font=font(13))

    if vertical_markers:
        for marker in vertical_markers:
            x = left + int((right - left) * marker / max(1, count - 1))
            draw.line((x, top, x, bottom), fill=(215, 225, 255), width=2)

    for name, values in series_map.items():
        points: List[Tuple[int, int]] = []
        segments: List[List[Tuple[int, int]]] = []
        for idx, value in enumerate(values):
            if not np.isfinite(value):
                if len(points) >= 2:
                    segments.append(points)
                points = []
                continue
            x = left + int((right - left) * idx / max(1, count - 1))
            y = bottom - int((value - y_min) / (y_max - y_min) * (bottom - top))
            points.append((x, y))
        if len(points) >= 2:
            segments.append(points)
        for segment in segments:
            draw.line(segment, fill=colors[name], width=3)

    draw.text((left, bottom + 18), "Time", fill="black", font=font(15))
    draw.text((left - 60, top - 28), y_label, fill="black", font=font(15))
    legend_x = right + 22 if len(series_map) > 5 else right - 180
    draw_legend(draw, [(name, colors[name]) for name in series_map], legend_x, top + 12, n_cols=legend_cols)
    img.save(path)


def bar_chart(
    categories: Sequence[str],
    values: Sequence[float],
    path: Path,
    title: str,
    subtitle: str,
    bar_color: Tuple[int, int, int] = (50, 105, 180),
) -> None:
    img, draw, box = base_canvas(title, subtitle)
    left, top, right, bottom = box
    clean_values = [float(value) for value in values if np.isfinite(value)]
    max_value = max(clean_values) if clean_values else 1.0
    if max_value <= 0:
        max_value = 1.0
    width = right - left
    bar_width = width / max(1, len(categories))

    for tick in range(6):
        frac = tick / 5.0
        y = bottom - int((bottom - top) * frac)
        val = max_value * frac
        draw.line((left, y, right, y), fill=(235, 235, 235), width=1)
        draw.text((28, y - 8), f"{val:,.0f}", fill=(60, 60, 60), font=font(13))

    for idx, (category, value) in enumerate(zip(categories, values)):
        x1 = left + int(idx * bar_width + 16)
        x2 = left + int((idx + 1) * bar_width - 16)
        y1 = bottom - int((value / max_value) * (bottom - top))
        draw.rectangle((x1, y1, x2, bottom), fill=bar_color, outline=(25, 25, 25))
        draw.text((x1, bottom + 10), category, fill="black", font=font(13))
        draw.text((x1, y1 - 20), f"{value:.0f}", fill="black", font=font(13))

    img.save(path)


def scatter_chart(
    points: Sequence[Tuple[float, float, str]],
    path: Path,
    title: str,
    subtitle: str,
) -> None:
    img, draw, box = base_canvas(title, subtitle)
    left, top, right, bottom = box
    x_min, x_max = nice_range([p[0] for p in points], pad_ratio=0.12)
    y_min, y_max = 0.70, 1.0

    for tick in range(6):
        frac = tick / 5.0
        x = left + int((right - left) * frac)
        x_val = x_min + (x_max - x_min) * frac
        draw.line((x, top, x, bottom), fill=(245, 245, 245), width=1)
        draw.text((x - 18, bottom + 10), f"{x_val:.0f}", fill=(60, 60, 60), font=font(13))

        y = bottom - int((bottom - top) * frac)
        y_val = y_min + (y_max - y_min) * frac
        draw.line((left, y, right, y), fill=(235, 235, 235), width=1)
        draw.text((18, y - 8), f"{y_val:.2f}", fill=(60, 60, 60), font=font(13))

    palette = {
        "agent": (38, 121, 255),
        "long": (30, 160, 110),
        "short": (220, 80, 52),
        "seasonal": (160, 110, 30),
        "ensemble": (110, 40, 150),
        "ann": (0, 114, 178),
        "cnn": (0, 158, 115),
        "rnn": (204, 121, 167),
        "lstm": (213, 94, 0),
        "dlinear": (0, 153, 136),
        "nbeats": (255, 140, 0),
        "patchtst": (120, 90, 220),
    }

    for x_value, y_value, label in points:
        x = left + int((x_value - x_min) / (x_max - x_min) * (right - left))
        y = bottom - int((y_value - y_min) / (y_max - y_min) * (bottom - top))
        color = palette.get(label, (80, 80, 80))
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=color, outline="black")
        draw.text((x + 12, y - 10), label, fill="black", font=font(14))

    img.save(path)


def grouped_bar_chart(
    shift_df: pd.DataFrame,
    path: Path,
    title: str,
    subtitle: str,
) -> None:
    img, draw, box = base_canvas(title, subtitle, size=(1380, 820))
    left, top, right, bottom = box
    pivot = shift_df.pivot(index="shift_type", columns="model", values="smape").fillna(0.0)
    categories = list(pivot.index)
    preferred_order = ["agent", "ensemble", "seasonal", "long", "short", "ann", "cnn", "rnn", "lstm", "dlinear", "nbeats", "patchtst"]
    models = [name for name in preferred_order if name in pivot.columns]
    palette = {
        "agent": (38, 121, 255),
        "ensemble": (110, 40, 150),
        "long": (30, 160, 110),
        "short": (220, 80, 52),
        "seasonal": (160, 110, 30),
        "ann": (0, 114, 178),
        "cnn": (0, 158, 115),
        "rnn": (204, 121, 167),
        "lstm": (213, 94, 0),
        "dlinear": (0, 153, 136),
        "nbeats": (255, 140, 0),
        "patchtst": (120, 90, 220),
    }
    max_value = float(pivot[models].max().max())
    group_width = (right - left) / max(1, len(categories))
    bar_width = group_width / (len(models) + 1)

    for tick in range(6):
        frac = tick / 5.0
        y = bottom - int((bottom - top) * frac)
        val = max_value * frac
        draw.line((left, y, right, y), fill=(235, 235, 235), width=1)
        draw.text((24, y - 8), f"{val:.1f}", fill=(60, 60, 60), font=font(13))

    for cat_idx, category in enumerate(categories):
        x_base = left + cat_idx * group_width
        draw.text((x_base + 10, bottom + 16), category, fill="black", font=font(13))
        for model_idx, model_name in enumerate(models):
            value = float(pivot.loc[category, model_name])
            x1 = x_base + 10 + model_idx * bar_width
            x2 = x1 + bar_width - 8
            y1 = bottom - int((value / max_value) * (bottom - top))
            draw.rectangle((x1, y1, x2, bottom), fill=palette[model_name], outline=(30, 30, 30))

    draw_legend(draw, [(name, palette[name]) for name in models], right - 210, top + 16)
    img.save(path)


def optional_gate_ablation_chart(
    ablation_df: pd.DataFrame,
    path: Path,
    title: str,
    subtitle: str,
) -> None:
    indexed = ablation_df.set_index("controller")
    if "rule_based_agent" not in indexed.index or "deep_gate_agent" not in indexed.index:
        raise ValueError("Optional deep gate ablation requires both rule_based_agent and deep_gate_agent rows.")

    rule_row = indexed.loc["rule_based_agent"]
    deep_row = indexed.loc["deep_gate_agent"]
    metric_specs = [
        ("mae", "MAE", "lower"),
        ("rmse", "RMSE", "lower"),
        ("smape", "sMAPE", "lower"),
        ("mape", "MAPE", "lower"),
        ("coverage_90", "Coverage@90", "higher"),
        ("mean_interval_width", "Interval Width", "lower"),
    ]

    records: List[Dict[str, object]] = []
    for metric_key, label, direction in metric_specs:
        rule_value = float(rule_row[metric_key])
        deep_value = float(deep_row[metric_key])
        if direction == "higher":
            delta = (deep_value - rule_value) * 100.0
            delta_label = f"{delta:+.1f} pp"
            hint = "higher better"
        else:
            baseline = max(abs(rule_value), 1e-8)
            delta = (rule_value - deep_value) / baseline * 100.0
            delta_label = f"{delta:+.1f}%"
            hint = "lower better"
        records.append(
            {
                "metric_key": metric_key,
                "label": label,
                "direction": direction,
                "rule": rule_value,
                "deep": deep_value,
                "delta": float(delta),
                "delta_label": delta_label,
                "hint": hint,
            }
        )

    img, draw, box = base_canvas(title, subtitle, size=(1560, 900), right_margin=430)
    left, top, right, bottom = box
    lane_left = left + 210
    lane_right = right - 26
    zero_x = (lane_left + lane_right) // 2
    lane_half_width = max(1, (lane_right - lane_left) // 2)
    annotation_x = right + 26
    positive_color = (38, 121, 255)
    negative_color = (210, 76, 60)
    neutral_color = (190, 190, 190)
    text_muted = (90, 90, 90)

    max_abs_delta = max(abs(float(record["delta"])) for record in records)
    max_abs_delta = max(5.0, max_abs_delta * 1.15)

    for frac in np.linspace(-1.0, 1.0, 5):
        x = int(round(zero_x + frac * lane_half_width))
        value = frac * max_abs_delta
        draw.line((x, top + 20, x, bottom - 28), fill=(238, 238, 238), width=1)
        draw.text((x - 18, bottom + 12), f"{value:.0f}", fill=text_muted, font=font(12))
    draw.line((zero_x, top + 10, zero_x, bottom - 24), fill=(120, 120, 120), width=2)
    draw.text((lane_left, bottom + 34), "Negative favors rule-based agent", fill=text_muted, font=font(12))
    draw.text((zero_x + 24, bottom + 34), "Positive favors optional deep gate", fill=text_muted, font=font(12))

    row_gap = (bottom - top - 70) / max(1, len(records))
    for idx, record in enumerate(records):
        y = int(round(top + 48 + idx * row_gap))
        bar_top = y - 11
        bar_bottom = y + 11
        delta = float(record["delta"])
        bar_end = int(round(zero_x + (delta / max_abs_delta) * lane_half_width))

        draw.text((left - 2, y - 18), str(record["label"]), fill="black", font=font(15))
        draw.text((left - 2, y + 2), str(record["hint"]), fill=text_muted, font=font(12))
        draw.rectangle((lane_left, bar_top, lane_right, bar_bottom), fill=(247, 247, 247), outline=(228, 228, 228))

        if bar_end >= zero_x:
            draw.rectangle((zero_x, bar_top, bar_end, bar_bottom), fill=positive_color, outline=positive_color)
        else:
            draw.rectangle((bar_end, bar_top, zero_x, bar_bottom), fill=negative_color, outline=negative_color)

        marker_x = bar_end
        draw.line((marker_x, bar_top - 3, marker_x, bar_bottom + 3), fill=(30, 30, 30), width=2)
        delta_label_x = marker_x + 10 if delta >= 0 else marker_x - 78
        draw.text((delta_label_x, y - 10), str(record["delta_label"]), fill="black", font=font(13))

        raw_text = f"rule {float(record['rule']):.3f} -> deep {float(record['deep']):.3f}"
        draw.text((annotation_x, y - 10), raw_text, fill="black", font=font(13))

    draw_legend(
        draw,
        [
            ("deep gate better", positive_color),
            ("rule-based better", negative_color),
            ("zero reference", neutral_color),
        ],
        annotation_x,
        top + 18,
    )
    draw.text(
        (annotation_x, bottom - 26),
        "Error/width rows show relative improvement (%). Coverage shows absolute percentage-point change.",
        fill=text_muted,
        font=font(12),
    )
    img.save(path)


def optional_meta_ablation_chart(
    ablation_df: pd.DataFrame,
    path: Path,
    title: str,
    subtitle: str,
) -> None:
    """Chart comparing deep-gate agent vs full meta-agent.

    Mirrors optional_gate_ablation_chart in style and layout.
    Positive bars = meta-agent is better; negative = deep-gate alone is better.
    """
    indexed = ablation_df.set_index("controller")
    if "deep_gate_agent" not in indexed.index or "meta_agent" not in indexed.index:
        raise ValueError("Meta-agent ablation requires both deep_gate_agent and meta_agent rows.")

    deep_row = indexed.loc["deep_gate_agent"]
    meta_row = indexed.loc["meta_agent"]

    metric_specs = [
        ("mae", "MAE", "lower"),
        ("rmse", "RMSE", "lower"),
        ("smape", "sMAPE", "lower"),
        ("mape", "MAPE", "lower"),
        ("coverage_90", "Coverage@90", "higher"),
        ("mean_interval_width", "Interval Width", "lower"),
    ]

    records: List[Dict[str, object]] = []
    for metric_key, label, direction in metric_specs:
        deep_value = float(deep_row[metric_key])
        meta_value = float(meta_row[metric_key])
        if direction == "higher":
            delta = (meta_value - deep_value) * 100.0
            delta_label = f"{delta:+.1f} pp"
            hint = "higher better"
        else:
            baseline = max(abs(deep_value), 1e-8)
            delta = (deep_value - meta_value) / baseline * 100.0
            delta_label = f"{delta:+.1f}%"
            hint = "lower better"
        records.append(
            {
                "metric_key": metric_key,
                "label": label,
                "direction": direction,
                "deep": deep_value,
                "meta": meta_value,
                "delta": float(delta),
                "delta_label": delta_label,
                "hint": hint,
            }
        )

    img, draw, box = base_canvas(title, subtitle, size=(1560, 900), right_margin=430)
    left, top, right, bottom = box
    lane_left = left + 210
    lane_right = right - 26
    zero_x = (lane_left + lane_right) // 2
    lane_half_width = max(1, (lane_right - lane_left) // 2)
    annotation_x = right + 26
    positive_color = (38, 121, 255)
    negative_color = (210, 76, 60)
    neutral_color = (190, 190, 190)
    text_muted = (90, 90, 90)

    max_abs_delta = max(abs(float(record["delta"])) for record in records)
    max_abs_delta = max(5.0, max_abs_delta * 1.15)

    for frac in np.linspace(-1.0, 1.0, 5):
        x = int(round(zero_x + frac * lane_half_width))
        value = frac * max_abs_delta
        draw.line((x, top + 20, x, bottom - 28), fill=(238, 238, 238), width=1)
        draw.text((x - 18, bottom + 12), f"{value:.0f}", fill=text_muted, font=font(12))
    draw.line((zero_x, top + 10, zero_x, bottom - 24), fill=(120, 120, 120), width=2)
    draw.text((lane_left, bottom + 34), "Negative favors deep-gate agent", fill=text_muted, font=font(12))
    draw.text((zero_x + 24, bottom + 34), "Positive favors meta-agent", fill=text_muted, font=font(12))

    row_gap = (bottom - top - 70) / max(1, len(records))
    for idx, record in enumerate(records):
        y = int(round(top + 48 + idx * row_gap))
        bar_top = y - 11
        bar_bottom = y + 11
        delta = float(record["delta"])
        bar_end = int(round(zero_x + (delta / max_abs_delta) * lane_half_width))

        draw.text((left - 2, y - 18), str(record["label"]), fill="black", font=font(15))
        draw.text((left - 2, y + 2), str(record["hint"]), fill=text_muted, font=font(12))
        draw.rectangle((lane_left, bar_top, lane_right, bar_bottom), fill=(247, 247, 247), outline=(228, 228, 228))

        if bar_end >= zero_x:
            draw.rectangle((zero_x, bar_top, bar_end, bar_bottom), fill=positive_color, outline=positive_color)
        else:
            draw.rectangle((bar_end, bar_top, zero_x, bar_bottom), fill=negative_color, outline=negative_color)

        marker_x = bar_end
        draw.line((marker_x, bar_top - 3, marker_x, bar_bottom + 3), fill=(30, 30, 30), width=2)
        delta_label_x = marker_x + 10 if delta >= 0 else marker_x - 78
        draw.text((delta_label_x, y - 10), str(record["delta_label"]), fill="black", font=font(13))

        raw_text = f"deep {float(record['deep']):.3f} -> meta {float(record['meta']):.3f}"
        draw.text((annotation_x, y - 10), raw_text, fill="black", font=font(13))

    draw_legend(
        draw,
        [
            ("meta-agent better", positive_color),
            ("deep-gate better", negative_color),
            ("zero reference", neutral_color),
        ],
        annotation_x,
        top + 18,
    )
    draw.text(
        (annotation_x, bottom - 26),
        "Error/width rows show relative improvement (%). Coverage shows absolute percentage-point change.",
        fill=text_muted,
        font=font(12),
    )
    img.save(path)


def unified_ablation_chart(
    ablation_df: pd.DataFrame,
    path: Path,
    title: str,
    subtitle: str,
) -> None:
    """Three-way ablation chart: rule-based vs deep-gate vs meta-agent.

    Left panel: signed improvement bars for each metric, two bars per row
    (deep-gate vs rule, meta-agent vs rule).
    Right panel: raw value table for all three controllers.
    All deltas are relative to the rule-based baseline.
    """
    indexed = ablation_df.set_index("controller")
    required = {"rule_based_agent", "deep_gate_agent", "meta_agent"}
    if not required.issubset(set(indexed.index)):
        raise ValueError("Unified ablation chart requires rule_based_agent, deep_gate_agent, and meta_agent rows.")

    rule_row = indexed.loc["rule_based_agent"]
    deep_row = indexed.loc["deep_gate_agent"]
    meta_row = indexed.loc["meta_agent"]

    metric_specs = [
        ("mae",                "MAE",           "lower"),
        ("rmse",               "RMSE",          "lower"),
        ("smape",              "sMAPE",         "lower"),
        ("mape",               "MAPE",          "lower"),
        ("coverage_90",        "Coverage@90",   "higher"),
        ("mean_interval_width","Interval Width","lower"),
    ]

    records: List[Dict[str, object]] = []
    for metric_key, label, direction in metric_specs:
        rule_val = float(rule_row[metric_key])
        deep_val = float(deep_row[metric_key])
        meta_val = float(meta_row[metric_key])
        if direction == "higher":
            deep_delta = (deep_val - rule_val) * 100.0
            meta_delta = (meta_val - rule_val) * 100.0
            fmt = lambda v: f"{v:+.1f} pp"
        else:
            baseline = max(abs(rule_val), 1e-8)
            deep_delta = (rule_val - deep_val) / baseline * 100.0
            meta_delta = (rule_val - meta_val) / baseline * 100.0
            fmt = lambda v: f"{v:+.1f}%"
        records.append({
            "metric_key": metric_key,
            "label": label,
            "direction": direction,
            "rule": rule_val,
            "deep": deep_val,
            "meta": meta_val,
            "deep_delta": float(deep_delta),
            "meta_delta": float(meta_delta),
            "deep_delta_label": fmt(deep_delta),
            "meta_delta_label": fmt(meta_delta),
        })

    # Canvas: wider to fit two bar tracks + annotation table
    img, draw, box = base_canvas(title, subtitle, size=(1760, 960), right_margin=480)
    left, top, right, bottom = box
    lane_left  = left + 220
    lane_right = right - 26
    zero_x     = (lane_left + lane_right) // 2
    lane_half  = max(1, (lane_right - lane_left) // 2)
    annotation_x = right + 26

    deep_color    = (44, 160, 44)    # green
    meta_color    = (31, 119, 180)   # blue
    negative_color = (210, 76, 60)   # red
    neutral_color  = (190, 190, 190)
    text_muted     = (90, 90, 90)

    all_deltas = [float(r["deep_delta"]) for r in records] + [float(r["meta_delta"]) for r in records]
    max_abs = max(5.0, max(abs(d) for d in all_deltas) * 1.15)

    # Grid lines
    for frac in np.linspace(-1.0, 1.0, 5):
        x = int(round(zero_x + frac * lane_half))
        val = frac * max_abs
        draw.line((x, top + 20, x, bottom - 28), fill=(238, 238, 238), width=1)
        draw.text((x - 18, bottom + 12), f"{val:.0f}", fill=text_muted, font=font(12))
    draw.line((zero_x, top + 10, zero_x, bottom - 24), fill=(120, 120, 120), width=2)
    draw.text((lane_left,      bottom + 34), "Negative = rule-based better", fill=text_muted, font=font(12))
    draw.text((zero_x + 24,   bottom + 34), "Positive = controller better", fill=text_muted, font=font(12))

    row_gap = (bottom - top - 70) / max(1, len(records))
    bar_half_h = 9   # half-height of each bar track

    for idx, rec in enumerate(records):
        y_center = int(round(top + 48 + idx * row_gap))
        y_deep = y_center - bar_half_h - 1   # upper track = deep gate
        y_meta = y_center + 1                # lower track = meta agent

        # Row label
        draw.text((left - 2, y_center - 20), str(rec["label"]), fill="black", font=font(15))
        draw.text((left - 2, y_center),      "vs rule-based",   fill=text_muted, font=font(11))

        # Background lane
        draw.rectangle((lane_left, y_deep - bar_half_h, lane_right, y_meta + bar_half_h),
                        fill=(247, 247, 247), outline=(228, 228, 228))

        # Deep-gate bar (upper track)
        dd = float(rec["deep_delta"])
        bar_end_d = int(round(zero_x + (dd / max_abs) * lane_half))
        color_d = deep_color if dd >= 0 else negative_color
        if bar_end_d >= zero_x:
            draw.rectangle((zero_x, y_deep - bar_half_h, bar_end_d, y_deep + bar_half_h),
                            fill=color_d, outline=color_d)
        else:
            draw.rectangle((bar_end_d, y_deep - bar_half_h, zero_x, y_deep + bar_half_h),
                            fill=color_d, outline=color_d)
        draw.line((bar_end_d, y_deep - bar_half_h - 2, bar_end_d, y_deep + bar_half_h + 2),
                  fill=(30, 30, 30), width=2)
        lx_d = bar_end_d + 6 if dd >= 0 else bar_end_d - 72
        draw.text((lx_d, y_deep - 9), str(rec["deep_delta_label"]), fill="black", font=font(12))

        # Meta-agent bar (lower track)
        md = float(rec["meta_delta"])
        bar_end_m = int(round(zero_x + (md / max_abs) * lane_half))
        color_m = meta_color if md >= 0 else negative_color
        if bar_end_m >= zero_x:
            draw.rectangle((zero_x, y_meta - bar_half_h, bar_end_m, y_meta + bar_half_h),
                            fill=color_m, outline=color_m)
        else:
            draw.rectangle((bar_end_m, y_meta - bar_half_h, zero_x, y_meta + bar_half_h),
                            fill=color_m, outline=color_m)
        draw.line((bar_end_m, y_meta - bar_half_h - 2, bar_end_m, y_meta + bar_half_h + 2),
                  fill=(30, 30, 30), width=2)
        lx_m = bar_end_m + 6 if md >= 0 else bar_end_m - 72
        draw.text((lx_m, y_meta - 9), str(rec["meta_delta_label"]), fill="black", font=font(12))

    # Annotation table (raw values for all three)
    x_rule  = annotation_x
    x_deep  = annotation_x + 130
    x_meta  = annotation_x + 260
    header_y = top + 18
    draw.text((x_rule,  header_y), "Rule",      fill="black",      font=font(14), )
    draw.text((x_deep,  header_y), "Deep-gate", fill=deep_color,   font=font(14))
    draw.text((x_meta,  header_y), "Meta",      fill=meta_color,   font=font(14))

    for idx, rec in enumerate(records):
        y_center = int(round(top + 48 + idx * row_gap))
        draw.text((x_rule,  y_center - 8), f"{float(rec['rule']):.3f}",  fill="black",    font=font(13))
        draw.text((x_deep,  y_center - 8), f"{float(rec['deep']):.3f}",  fill=deep_color, font=font(13))
        draw.text((x_meta,  y_center - 8), f"{float(rec['meta']):.3f}",  fill=meta_color, font=font(13))

    # Legend
    draw_legend(
        draw,
        [
            ("deep-gate vs rule", deep_color),
            ("meta-agent vs rule", meta_color),
            ("regression vs rule", negative_color),
        ],
        annotation_x,
        bottom - 80,
    )
    draw.text(
        (annotation_x, bottom - 26),
        "Error/width: relative improvement (%). Coverage: absolute pp change. Both vs rule-based baseline.",
        fill=text_muted,
        font=font(12),
    )
    img.save(path)


def available_prediction_models(results_df: pd.DataFrame) -> List[str]:
    models: List[str] = []
    for model_name, pred_col in MODEL_PREDICTION_COLUMNS:
        if pred_col in results_df.columns and results_df[pred_col].notna().any():
            models.append(model_name)
    return models


def choose_case_series(results_df: pd.DataFrame) -> int:
    grouped = results_df.groupby("series_id").agg(mean_target=("target", "mean")).reset_index()
    error_rows: List[Dict[str, float | int]] = []
    for series_id, frame in results_df.groupby("series_id"):
        error_rows.append(
            {
                "series_id": int(series_id),
                "agent_mae": mae(frame["target"].to_numpy(), frame["pred_agent"].to_numpy()),
            }
        )
    error_df = pd.DataFrame(error_rows)
    grouped = grouped.merge(error_df, on="series_id", how="left")
    grouped = grouped.sort_values("mean_target", ascending=False).reset_index(drop=True)
    candidates = grouped.iloc[: max(1, len(grouped) // 2)].copy()
    candidates = candidates.sort_values(["agent_mae", "mean_target"], ascending=[True, False]).reset_index(drop=True)
    return int(candidates.iloc[0]["series_id"])


def make_figures(summary_df: pd.DataFrame, shift_df: pd.DataFrame, results_df: pd.DataFrame, output_dir: Path, dataset_label: str) -> None:
    case_series = choose_case_series(results_df)
    case_df = results_df[results_df["series_id"] == case_series].sort_values("target_timestamp").reset_index(drop=True)
    case_window = case_df.iloc[60:220]
    marker_positions = [24, 72, 120]
    horizon_hours = max(
        1,
        int(
            round(
                (
                    pd.to_datetime(case_df["target_timestamp"].iloc[0])
                    - pd.to_datetime(case_df["timestamp"].iloc[0])
                ).total_seconds()
                / 3600.0
            )
        ),
    )
    case_subtitle = (
        f"Series {case_series}, {horizon_hours}-hour-ahead predictions around multiple synthetic shifts"
        if dataset_label == "synthetic"
        else f"Series {case_series}, {horizon_hours}-hour-ahead predictions on {dataset_label} data"
    )
    case_models = ["actual"] + available_prediction_models(results_df)
    case_series_map = {"actual": case_window["target"].to_numpy()}
    for model_name, pred_col in MODEL_PREDICTION_COLUMNS:
        if model_name in case_models:
            case_series_map[model_name] = case_window[pred_col].to_numpy()
    line_chart(
        x_labels=[str(idx) for idx in range(len(case_window))],
        series_map=case_series_map,
        colors={name: MODEL_COLORS[name] for name in case_series_map},
        path=output_dir / "figure_1_case_study.png",
        title="Figure 1. Case Study Forecast Window",
        subtitle=case_subtitle,
        y_label="Load",
        vertical_markers=marker_positions,
        size=(1740, 900) if len(case_series_map) > 5 else (1260, 760),
        legend_cols=2 if len(case_series_map) > 7 else 1,
    )

    error_df = results_df.copy()
    error_df["agent_abs"] = np.abs(error_df["target"] - error_df["pred_agent"])
    error_df["ensemble_abs"] = np.abs(error_df["target"] - error_df["pred_ensemble"])
    error_df["long_abs"] = np.abs(error_df["target"] - error_df["pred_long"])
    error_df["short_abs"] = np.abs(error_df["target"] - error_df["pred_short"])
    rolling = (
        error_df.groupby("target_timestamp")[["agent_abs", "ensemble_abs", "long_abs", "short_abs"]]
        .mean()
        .rolling(24, min_periods=6)
        .mean()
        .reset_index()
    )
    line_chart(
        x_labels=[str(idx) for idx in range(len(rolling))],
        series_map={
            "agent": rolling["agent_abs"].to_numpy(),
            "ensemble": rolling["ensemble_abs"].to_numpy(),
            "long": rolling["long_abs"].to_numpy(),
            "short": rolling["short_abs"].to_numpy(),
        },
        colors={
            "agent": (38, 121, 255),
            "ensemble": (110, 40, 150),
            "long": (30, 160, 110),
            "short": (220, 80, 52),
        },
        path=output_dir / "figure_2_rolling_error.png",
        title="Figure 2. Rolling Mean Absolute Error",
        subtitle=f"24-step rolling average of absolute error across all series on {dataset_label} data",
        y_label="MAE",
        vertical_markers=[120, 260, 440, 580, 760],
    )

    deep_gate_count = int(results_df["chosen_action"].astype(str).str.startswith("deep_gate:").sum())
    action_counts = pd.Series(
        {
            "deep_gate": deep_gate_count,
            "long": int((results_df["chosen_action"] == "long").sum()),
            "short": int((results_df["chosen_action"] == "short").sum()),
            "ensemble": int((results_df["chosen_action"] == "ensemble").sum()),
            "seasonal": int((results_df["chosen_action"] == "seasonal").sum()),
        }
    )
    bar_chart(
        categories=list(action_counts.index),
        values=list(action_counts.values),
        path=output_dir / "figure_3_action_histogram.png",
        title="Figure 3. Agent Action Counts",
        subtitle="How often the controller selected each forecasting action",
    )

    scatter_points = [
        (float(row["mean_interval_width"]), float(row["coverage_90"]), str(row["model"]))
        for _, row in summary_df.iterrows()
    ]
    scatter_chart(
        scatter_points,
        path=output_dir / "figure_4_coverage_width.png",
        title="Figure 4. Coverage vs Interval Width",
        subtitle="Higher is better on coverage, lower is better on width",
    )

    grouped_bar_chart(
        shift_df,
        path=output_dir / "figure_5_shift_breakdown.png",
        title="Figure 5. sMAPE by Shift Type",
        subtitle="Shift-type breakdown from synthetic interventions or real-data heuristics",
    )


def write_expert_records(output_dir: Path, config: SimulationConfig, calib_df: pd.DataFrame,
                         test_df: pd.DataFrame, all_calib_preds: Dict[str, np.ndarray],
                         all_test_preds: Dict[str, np.ndarray], rule_results_df: pd.DataFrame,
                         selection_df: pd.DataFrame, selection_preds: Dict[str, np.ndarray],
                         summary: Dict[str, object]) -> None:
    """Same record layout as the full review run, restricted to the expert layer."""
    columns = ["timestamp", "target_timestamp", "series_id", "target", "series_scale"]
    calibration = calib_df[columns].copy()
    for name, pred in all_calib_preds.items():
        calibration[f"pred_{name}"] = pred
    calibration.to_csv(output_dir / "calibration_records.csv", index=False)
    forecasts = test_df[[*columns, "series_name"]].reset_index(drop=True).copy()
    for name, pred in all_test_preds.items():
        forecasts[f"matched_pred_{name}"] = np.asarray(pred, dtype=float)
    assert (rule_results_df["timestamp"].to_numpy() == forecasts["timestamp"].to_numpy()).all()
    forecasts["pred_agent_rule"] = rule_results_df["pred_agent"].to_numpy(dtype=float)
    forecasts.to_csv(output_dir / "forecast_records.csv", index=False)
    selection = selection_df[[c for c in ["meta_fold_id", *columns[:4]] if c in selection_df.columns]].copy()
    for name, pred in selection_preds.items():
        selection[f"pred_{name}"] = np.asarray(pred, dtype=float)
    selection.to_csv(output_dir / "meta_agent_oof_predictions.csv", index=False)
    payload = {"config": asdict(config), **summary}
    (output_dir / "run_summary.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-file agentic load forecasting simulation.")
    parser.add_argument("--dataset", type=str, default="synthetic", choices=["synthetic", "real"])
    parser.add_argument("--data-path", type=str, default=None)
    parser.set_defaults(compare_deep=False, use_deep_agent=False, optional_gate_ablation=False, optional_meta_ablation=False)
    parser.add_argument("--compare-deep", dest="compare_deep", action="store_true")
    parser.add_argument("--no-compare-deep", dest="compare_deep", action="store_false")
    parser.add_argument("--deep-context", type=int, default=168)
    parser.add_argument("--deep-epochs", type=int, default=8)
    parser.add_argument("--deep-batch-size", type=int, default=256)
    parser.add_argument("--use-deep-agent", dest="use_deep_agent", action="store_true")
    parser.add_argument("--no-deep-agent", dest="use_deep_agent", action="store_false")
    parser.add_argument("--optional-gate-ablation", dest="optional_gate_ablation", action="store_true")
    parser.add_argument("--no-optional-gate-ablation", dest="optional_gate_ablation", action="store_false")
    parser.add_argument("--optional-meta-ablation", dest="optional_meta_ablation", action="store_true")
    parser.add_argument("--no-optional-meta-ablation", dest="optional_meta_ablation", action="store_false")
    parser.add_argument("--gate-epochs", type=int, default=18)
    parser.add_argument("--gate-batch-size", type=int, default=256)
    parser.add_argument("--gate-hidden-size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--n-series", type=int, default=12)
    parser.add_argument("--n-hours", type=int, default=24 * 160)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--output-dir", type=str, default="results/latest_run")
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--window-end")
    parser.add_argument("--calib-start", help="fixed first calibration issue time (same for every lead)")
    parser.add_argument("--test-start", help="fixed first test issue time (same for every lead)")
    parser.add_argument("--neural-device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--experts-only", action="store_true",
                        help="fit experts, static ensemble and rule stream, write their forecasts, and stop")
    parser.add_argument("--classical-cache", help="file that stores the seed-independent classical models")
    args = parser.parse_args()

    config = SimulationConfig(
        seed=args.seed,
        n_series=args.n_series,
        n_hours=args.n_hours,
        horizon=args.horizon,
        output_dir=args.output_dir,
        dataset=args.dataset,
        data_path=args.data_path,
        compare_deep=args.compare_deep,
        deep_context=args.deep_context,
        deep_epochs=args.deep_epochs,
        deep_batch_size=args.deep_batch_size,
        use_deep_agent=args.use_deep_agent,
        optional_gate_ablation=args.optional_gate_ablation,
        optional_meta_ablation=args.optional_meta_ablation,
        gate_epochs=args.gate_epochs,
        gate_batch_size=args.gate_batch_size,
        gate_hidden_size=args.gate_hidden_size,
        review=args.review,
        window_end=args.window_end,
        calib_start=args.calib_start,
        test_start=args.test_start,
        neural_device=args.neural_device,
        experts_only=args.experts_only,
        classical_cache=args.classical_cache,
    )

    set_seed(config.seed)
    output_dir = make_output_dir(config.output_dir)

    if config.dataset == "synthetic":
        raw_df = generate_synthetic_load(config)
    else:
        raw_df = load_real_electricity_dataset(config)
    if config.window_end:
        end = pd.Timestamp(config.window_end)
        start = end - pd.Timedelta(hours=config.n_hours)
        raw_df = raw_df.loc[(raw_df["timestamp"] > start) & (raw_df["timestamp"] <= end)].reset_index(drop=True)

    feature_df = add_group_features(raw_df, config)
    unique_times = np.array(sorted(feature_df["timestamp"].unique()))
    train_end = unique_times[int(len(unique_times) * 0.55)]
    calib_end = unique_times[int(len(unique_times) * 0.75)]
    if config.calib_start or config.test_start:
        assert config.calib_start and config.test_start, "set both fixed boundaries"
        train_end = np.datetime64(pd.Timestamp(config.calib_start), "ns")
        calib_end = np.datetime64(pd.Timestamp(config.test_start), "ns")

    train_df = feature_df[(feature_df["timestamp"] < train_end) & (feature_df["target_timestamp"] <= train_end)].reset_index(drop=True)
    calib_df = feature_df[(feature_df["timestamp"] >= train_end) & (feature_df["timestamp"] < calib_end) & (feature_df["target_timestamp"] <= calib_end)].reset_index(drop=True)
    test_df = feature_df[feature_df["timestamp"] >= calib_end].reset_index(drop=True)

    scale_map = fit_series_scales(train_df)
    train_df = add_scaled_columns(train_df, scale_map)
    calib_df = add_scaled_columns(calib_df, scale_map)
    test_df = add_scaled_columns(test_df, scale_map)
    cache = Path(config.classical_cache) if config.classical_cache else None
    if cache is not None and cache.exists():
        model_bundle = joblib.load(cache)
    else:
        model_bundle = train_models(train_df, config)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            partial = cache.with_suffix(".partial")
            joblib.dump(model_bundle, partial, compress=3)
            partial.replace(cache)
    seasonal_train_start = time.perf_counter()
    local_seasonal_models = fit_local_seasonal_models(train_df)
    seasonal_train_seconds = float(time.perf_counter() - seasonal_train_start)

    def seasonal_weight() -> float:
        if config.horizon <= 6:
            return 0.92
        if config.horizon <= 24:
            return 0.88
        if config.horizon <= 168:
            return 0.78
        if config.horizon <= 336:
            return 0.64
        return 0.52

    def predict_seasonal_only(frame: pd.DataFrame) -> np.ndarray:
        aligned_formula = structural_seasonal_anchor(frame, config.horizon)
        seasonal_local = local_seasonal_predict(frame, local_seasonal_models)
        local_weight = seasonal_weight()
        return local_weight * seasonal_local + (1.0 - local_weight) * aligned_formula

    def predict_long_with_seasonal(frame: pd.DataFrame, seasonal: np.ndarray) -> np.ndarray:
        X_long = prepare_matrix(frame, model_bundle["long_features"], model_bundle["long_fill_values"])
        scale = frame["series_scale"].to_numpy()
        ridge_long = model_bundle["long_model"].predict(X_long) * scale
        boost_long = model_bundle["boost_model"].predict(X_long) * scale
        long_residual = 0.52 * ridge_long + 0.28 * boost_long + 0.20 * seasonal
        return 0.65 * long_residual + 0.35 * boost_long

    def predict_short_with_seasonal(frame: pd.DataFrame, seasonal: np.ndarray) -> np.ndarray:
        X_short = prepare_matrix(frame, model_bundle["short_features"], model_bundle["short_fill_values"])
        scale = frame["series_scale"].to_numpy()
        tree_short = model_bundle["short_model"].predict(X_short) * scale
        ridge_short = model_bundle["aux_linear"].predict(X_short) * scale
        short_residual = 0.58 * tree_short + 0.22 * ridge_short + 0.20 * seasonal
        return 0.70 * short_residual + 0.30 * ridge_short

    def predict_components(frame: pd.DataFrame) -> Dict[str, np.ndarray]:
        X_long = prepare_matrix(frame, model_bundle["long_features"], model_bundle["long_fill_values"])
        X_short = prepare_matrix(frame, model_bundle["short_features"], model_bundle["short_fill_values"])
        scale = frame["series_scale"].to_numpy()

        ridge_long = model_bundle["long_model"].predict(X_long) * scale
        boost_long = model_bundle["boost_model"].predict(X_long) * scale
        tree_short = model_bundle["short_model"].predict(X_short) * scale
        ridge_short = model_bundle["aux_linear"].predict(X_short) * scale

        seasonal = predict_seasonal_only(frame)
        short_residual = 0.58 * tree_short + 0.22 * ridge_short + 0.20 * seasonal
        long_residual = 0.52 * ridge_long + 0.28 * boost_long + 0.20 * seasonal

        return {
            "ridge_long": long_residual,
            "boost_long": boost_long,
            "tree_short": short_residual,
            "ridge_short": ridge_short,
            "seasonal": seasonal,
        }

    def expose_predictions(frame: pd.DataFrame, components: Dict[str, np.ndarray], ensemble_pred: np.ndarray) -> Dict[str, np.ndarray]:
        pred_long = 0.65 * components["ridge_long"] + 0.35 * components["boost_long"]
        pred_short = 0.70 * components["tree_short"] + 0.30 * components["ridge_short"]
        return {
            "long": pred_long,
            "short": pred_short,
            "seasonal": components["seasonal"],
            "ensemble": ensemble_pred,
        }

    calib_components = predict_components(calib_df)
    calib_experts = expose_predictions(calib_df, calib_components, np.zeros(len(calib_df), dtype=float))
    test_components = predict_components(test_df)
    test_experts = expose_predictions(test_df, test_components, np.zeros(len(test_df), dtype=float))

    deep_calib_predictions: Dict[str, np.ndarray] = {}
    deep_test_predictions: Dict[str, np.ndarray] = {}
    deep_outputs_metadata: Dict[str, Dict[str, float | int]] = {}
    selected_deep_experts: List[str] = []
    if config.compare_deep or config.use_deep_agent or config.optional_gate_ablation:
        deep_outputs = run_deep_baseline_suite(raw_df, scale_map, train_end, calib_end, config, output_dir)
        deep_outputs_metadata = dict(deep_outputs.get("metadata", {}))
        deep_calib_df = merge_prediction_frame(calib_df[["series_id", "timestamp", "target_timestamp"]], deep_outputs["calib"])
        deep_test_df = merge_prediction_frame(test_df[["series_id", "timestamp", "target_timestamp"]], deep_outputs["test"])
        for model_name in ["ann", "cnn", "rnn", "lstm", "dlinear", "nbeats", "patchtst"]:
            pred_col = f"pred_{model_name}"
            if pred_col in deep_calib_df.columns and deep_calib_df[pred_col].notna().all():
                deep_calib_predictions[model_name] = deep_calib_df[pred_col].to_numpy(dtype=float)
                deep_test_predictions[model_name] = deep_test_df[pred_col].to_numpy(dtype=float)
        max_deep_experts = 3 if config.horizon <= 24 else (4 if config.horizon <= 168 else 5)
        selected_deep_experts = select_hybrid_ensemble_experts(
            calib_df,
            calib_experts,
            deep_calib_predictions,
            config.horizon,
            max_extra_models=max_deep_experts,
        )

    calib_expert_inputs = {
        "long": calib_experts["long"],
        "short": calib_experts["short"],
        "seasonal": calib_experts["seasonal"],
    }
    test_expert_inputs = {
        "long": test_experts["long"],
        "short": test_experts["short"],
        "seasonal": test_experts["seasonal"],
    }
    for model_name in selected_deep_experts:
        calib_expert_inputs[model_name] = deep_calib_predictions[model_name]
        test_expert_inputs[model_name] = deep_test_predictions[model_name]

    ensemble_train_start = time.perf_counter()
    per_series_weights, stacker, ensemble_model_names, ensemble_stack_blend = fit_weighted_ensemble(
        calib_df,
        calib_expert_inputs,
        config.horizon,
    )
    ensemble_train_seconds = float(time.perf_counter() - ensemble_train_start)
    calib_ensemble = weighted_ensemble_predict(
        calib_df,
        calib_expert_inputs,
        per_series_weights,
        stacker,
        ensemble_model_names,
        ensemble_stack_blend,
    )
    test_ensemble = weighted_ensemble_predict(
        test_df,
        test_expert_inputs,
        per_series_weights,
        stacker,
        ensemble_model_names,
        ensemble_stack_blend,
    )
    calib_preds = expose_predictions(calib_df, calib_components, calib_ensemble)
    test_preds = expose_predictions(test_df, test_components, test_ensemble)

    all_calib_preds = dict(calib_preds)
    all_test_preds = dict(test_preds)
    all_calib_preds.update(deep_calib_predictions)
    all_test_preds.update(deep_test_predictions)
    rule_names = ["long", "short", "seasonal", "ensemble"]
    raw_calib_preds = {name: all_calib_preds[name] for name in rule_names}
    raw_test_preds = {name: all_test_preds[name] for name in rule_names}

    bias_train_start = time.perf_counter()
    bias_map = fit_series_biases(calib_df, all_calib_preds)
    bias_train_seconds = float(time.perf_counter() - bias_train_start)
    all_calib_preds = apply_series_biases(calib_df, all_calib_preds, bias_map)
    all_test_preds = apply_series_biases(test_df, all_test_preds, bias_map)
    calib_preds = raw_calib_preds
    test_preds = raw_test_preds
    prior_train_start = time.perf_counter()
    global_prior, per_series_priors = fit_agent_priors(calib_df, calib_preds)
    prior_train_seconds = float(time.perf_counter() - prior_train_start)

    rule_results_df, rule_controller_inference_seconds = timed_call(
        lambda: evaluate_agent(
            calib_df,
            test_df,
            calib_preds,
            test_preds,
            global_prior=global_prior,
            per_series_priors=per_series_priors,
        ),
        repeats=1,
        warmup=False,
    )
    gate_expert_names = choose_gate_experts(
        config.horizon,
        selected_deep_experts,
        calib_df=calib_df,
        prediction_pool=all_calib_preds,
    )
    results_df = rule_results_df.copy()
    deep_results_df: Optional[pd.DataFrame] = None
    deep_agent_bundle: Optional[Dict[str, object]] = None
    meta_results_df: Optional[pd.DataFrame] = None
    meta_agent_bundle: Optional[Dict[str, object]] = None
    if config.use_deep_agent or config.optional_gate_ablation:
        deep_results_df, deep_agent_bundle = apply_deep_gate_controller(
            base_results_df=rule_results_df,
            calib_df=calib_df,
            test_df=test_df,
            all_calib_preds=all_calib_preds,
            all_test_preds=all_test_preds,
            gate_expert_names=gate_expert_names,
            config=config,
            calib_rule_preds=calib_preds,
        )
        gate_expert_names = list(deep_agent_bundle["expert_names"])
        if config.use_deep_agent:
            results_df = deep_results_df
    if config.use_deep_agent or config.compare_deep:
        meta_rule_selection_frames: List[pd.DataFrame] = []
        for fold_id, (meta_history_mask, meta_selection_mask) in enumerate(build_meta_agent_validation_folds(calib_df)):
            meta_history_idx = np.where(meta_history_mask)[0]
            meta_selection_idx = np.where(meta_selection_mask)[0]
            meta_history_df = calib_df.iloc[meta_history_idx].reset_index(drop=True)
            meta_selection_df = calib_df.iloc[meta_selection_idx].reset_index(drop=True)
            meta_history_preds = {
                name: np.asarray(calib_preds[name], dtype=float)[meta_history_idx]
                for name in ["long", "short", "seasonal", "ensemble"]
            }
            meta_selection_rule_inputs = {
                name: np.asarray(calib_preds[name], dtype=float)[meta_selection_idx]
                for name in ["long", "short", "seasonal", "ensemble"]
            }
            meta_prior_global, meta_per_series_priors = fit_agent_priors(meta_history_df, meta_history_preds)
            meta_rule_fold_df = evaluate_agent(
                meta_history_df,
                meta_selection_df,
                meta_history_preds,
                meta_selection_rule_inputs,
                global_prior=meta_prior_global,
                per_series_priors=meta_per_series_priors,
            )
            meta_rule_fold_df["calib_index"] = meta_selection_idx
            meta_rule_fold_df["meta_fold_id"] = int(fold_id)
            meta_rule_selection_frames.append(meta_rule_fold_df[["calib_index", "meta_fold_id", "pred_agent"]])

        meta_rule_calib_df = (
            pd.concat(meta_rule_selection_frames, ignore_index=True)
            .sort_values(["calib_index", "meta_fold_id"])
            .drop_duplicates(subset=["calib_index"], keep="last")
            .reset_index(drop=True)
        )
        meta_selection_idx = meta_rule_calib_df["calib_index"].to_numpy(dtype=int)
        meta_selection_df = calib_df.iloc[meta_selection_idx].reset_index(drop=True)
        meta_selection_df["meta_fold_id"] = meta_rule_calib_df["meta_fold_id"].to_numpy(dtype=int)
        meta_selection_preds = {
            name: np.asarray(all_calib_preds[name], dtype=float)[meta_selection_idx]
            for name in all_calib_preds
        }
        meta_test_preds = dict(all_test_preds)
        meta_selection_preds["rule_agent"] = meta_rule_calib_df["pred_agent"].to_numpy(dtype=float)
        meta_test_preds["rule_agent"] = rule_results_df["pred_agent"].to_numpy(dtype=float)
        if config.experts_only:
            write_expert_records(output_dir, config, calib_df, test_df, all_calib_preds, all_test_preds,
                                 rule_results_df, meta_selection_df, meta_selection_preds,
                                 {"selected_deep_ensemble_experts": list(selected_deep_experts),
                                  "ensemble_model_names": list(ensemble_model_names),
                                  "train_rows": len(train_df), "calibration_rows": len(calib_df),
                                  "test_rows": len(test_df), "train_first": str(train_df["timestamp"].min()),
                                  "calib_start": str(train_end), "test_start": str(calib_end)})
            return
        meta_base_results_df = deep_results_df if deep_results_df is not None else rule_results_df
        meta_results_df, meta_agent_bundle = apply_meta_agent_controller(
            base_results_df=meta_base_results_df,
            selection_df=meta_selection_df,
            test_df=test_df,
            candidate_selection_preds=meta_selection_preds,
            candidate_test_preds=meta_test_preds,
            config=config,
            output_dir=output_dir,
        )
        if config.use_deep_agent:
            results_df = meta_results_df
    extra_model_map: Dict[str, str] = {}
    if deep_test_predictions:
        for model_name, preds in deep_test_predictions.items():
            results_df[f"pred_{model_name}"] = all_test_preds[model_name]
            rule_results_df[f"pred_{model_name}"] = all_test_preds[model_name]
            if deep_results_df is not None:
                deep_results_df[f"pred_{model_name}"] = all_test_preds[model_name]
            if meta_results_df is not None:
                meta_results_df[f"pred_{model_name}"] = all_test_preds[model_name]
        extra_model_map = {
            "ann": "pred_ann",
            "cnn": "pred_cnn",
            "rnn": "pred_rnn",
            "lstm": "pred_lstm",
            "dlinear": "pred_dlinear",
            "nbeats": "pred_nbeats",
            "patchtst": "pred_patchtst",
        }

    if config.review:
        calibration_log = calib_df[["timestamp", "target_timestamp", "series_id", "target", "series_scale"]].copy()
        for name, pred in all_calib_preds.items():
            calibration_log[f"pred_{name}"] = pred
        calibration_log.to_csv(output_dir / "calibration_records.csv", index=False)
        for name, pred in all_test_preds.items():
            results_df[f"matched_pred_{name}"] = pred
        frozen_rule = evaluate_agent(calib_df, test_df, calib_preds, test_preds, global_prior, per_series_priors, feedback=False)
        no_floor_rule = evaluate_agent(calib_df, test_df, calib_preds, test_preds, global_prior, per_series_priors, seasonal_floor=False)
        for label, frame in (("rule", rule_results_df), ("frozen_rule", frozen_rule), ("no_floor_rule", no_floor_rule), ("gate", deep_results_df)):
            if frame is not None:
                for column in ("pred_agent", "lower_agent", "upper_agent"):
                    results_df[f"{column}_{label}"] = frame[column]
        if meta_results_df is not None:
            frozen_output = make_output_dir(str(output_dir / "frozen"))
            frozen_candidates = dict(meta_test_preds, rule_agent=frozen_rule["pred_agent"].to_numpy())
            frozen_base = frozen_rule
            if deep_results_df is not None:
                frozen_base, _ = apply_deep_gate_controller(
                    frozen_rule, calib_df, test_df, all_calib_preds, all_test_preds, gate_expert_names, config,
                    calib_rule_preds=calib_preds,
                )
            frozen_meta, _ = apply_meta_agent_controller(
                frozen_base, meta_selection_df, test_df, meta_selection_preds,
                frozen_candidates, config, frozen_output, feedback=False,
            )
            for column in ("pred_agent", "lower_agent", "upper_agent"):
                results_df[f"{column}_frozen_meta"] = frozen_meta[column]
        results_df["series_scale"] = test_df["series_scale"].to_numpy()
        results_df["series_name"] = test_df["series_name"].to_numpy()

    for name in rule_names:
        for frame in (results_df, rule_results_df, deep_results_df, meta_results_df):
            if frame is not None:
                frame[f"pred_{name}"] = all_test_preds[name]
    calibration_errors = {
        name: np.abs(calib_df["target"].to_numpy() - pred) for name, pred in all_calib_preds.items()
    }
    calibration_series = calib_df["series_id"].to_numpy()
    summary_df, shift_df = summarise_results(results_df, extra_model_map, calibration=calibration_errors, calibration_series=calibration_series)
    optional_gate_ablation_df: Optional[pd.DataFrame] = None
    optional_gate_ablation_payload: Optional[Dict[str, object]] = None
    rule_summary_df: Optional[pd.DataFrame] = None
    deep_summary_df: Optional[pd.DataFrame] = None
    if config.optional_gate_ablation and deep_results_df is not None:
        rule_summary_df, _ = summarise_results(rule_results_df, extra_models=extra_model_map, calibration=calibration_errors, calibration_series=calibration_series)
        deep_summary_df, _ = summarise_results(deep_results_df, extra_models=extra_model_map, calibration=calibration_errors, calibration_series=calibration_series)
        optional_gate_ablation_df, optional_gate_ablation_payload = build_optional_gate_ablation_summary(
            rule_summary_df=rule_summary_df,
            deep_summary_df=deep_summary_df,
            gate_expert_names=gate_expert_names,
            selected_deep_experts=selected_deep_experts,
        )

    optional_meta_ablation_df: Optional[pd.DataFrame] = None
    optional_meta_ablation_payload: Optional[Dict[str, object]] = None
    meta_summary_df: Optional[pd.DataFrame] = None
    if config.optional_meta_ablation and deep_results_df is not None and meta_results_df is not None:
        if deep_summary_df is None:
            deep_summary_df, _ = summarise_results(deep_results_df, extra_models=extra_model_map, calibration=calibration_errors, calibration_series=calibration_series)
        meta_summary_df, _ = summarise_results(meta_results_df, extra_models=extra_model_map, calibration=calibration_errors, calibration_series=calibration_series)
        meta_candidate_names = list(meta_agent_bundle.get("candidate_names", [])) if meta_agent_bundle else []
        optional_meta_ablation_df, optional_meta_ablation_payload = build_optional_meta_ablation_summary(
            deep_summary_df=deep_summary_df,
            meta_summary_df=meta_summary_df,
            candidate_names=meta_candidate_names,
            selected_deep_experts=selected_deep_experts,
        )

    # Unified three-way ablation (produced when BOTH flags are set)
    unified_ablation_df: Optional[pd.DataFrame] = None
    unified_ablation_payload: Optional[Dict[str, object]] = None
    if (
        config.optional_gate_ablation
        and config.optional_meta_ablation
        and rule_summary_df is not None
        and deep_summary_df is not None
        and meta_summary_df is not None
    ):
        meta_candidate_names_unified = list(meta_agent_bundle.get("candidate_names", [])) if meta_agent_bundle else []
        unified_ablation_df, unified_ablation_payload = build_unified_ablation_summary(
            rule_summary_df=rule_summary_df,
            deep_summary_df=deep_summary_df,
            meta_summary_df=meta_summary_df,
            gate_expert_names=gate_expert_names,
            candidate_names=meta_candidate_names_unified,
            selected_deep_experts=selected_deep_experts,
        )

    seasonal_profile, seasonal_component_inference_seconds = timed_call(
        lambda: predict_seasonal_only(test_df),
        repeats=1,
        warmup=False,
    )
    _, long_head_inference_seconds = timed_call(
        lambda: predict_long_with_seasonal(test_df, seasonal_profile),
        repeats=1,
        warmup=False,
    )
    _, short_head_inference_seconds = timed_call(
        lambda: predict_short_with_seasonal(test_df, seasonal_profile),
        repeats=1,
        warmup=False,
    )
    _, ensemble_blend_inference_seconds = timed_call(
        lambda: weighted_ensemble_predict(
            test_df,
            test_expert_inputs,
            per_series_weights,
            stacker,
            ensemble_model_names,
            ensemble_stack_blend,
        ),
        repeats=1,
        warmup=False,
    )

    if deep_results_df is not None and rule_summary_df is None:
        rule_summary_df, _ = summarise_results(rule_results_df, extra_models=extra_model_map)
    if deep_results_df is not None and deep_summary_df is None:
        deep_summary_df, _ = summarise_results(deep_results_df, extra_models=extra_model_map)

    efficiency_summary_source = summary_df.copy()
    if rule_summary_df is not None:
        extra_rule = rule_summary_df[rule_summary_df["model"] == "agent"].copy()
        extra_rule["model"] = "agent_rule"
        efficiency_summary_source = pd.concat([efficiency_summary_source, extra_rule], ignore_index=True)
    if deep_summary_df is not None:
        extra_deep = deep_summary_df[deep_summary_df["model"] == "agent"].copy()
        extra_deep["model"] = "agent_deep_gate"
        efficiency_summary_source = pd.concat([efficiency_summary_source, extra_deep], ignore_index=True)

    node_train_seconds: Dict[str, float] = {
        "seasonal_component": seasonal_train_seconds,
        "long_head": float(model_bundle["fit_times"]["long_model_seconds"] + model_bundle["fit_times"]["boost_model_seconds"]),
        "short_head": float(model_bundle["fit_times"]["short_model_seconds"] + model_bundle["fit_times"]["aux_linear_seconds"]),
        "ensemble_blend": ensemble_train_seconds,
        "rule_controller": bias_train_seconds + prior_train_seconds,
    }
    node_inference_seconds: Dict[str, float] = {
        "seasonal_component": seasonal_component_inference_seconds,
        "long_head": long_head_inference_seconds,
        "short_head": short_head_inference_seconds,
        "ensemble_blend": ensemble_blend_inference_seconds,
        "rule_controller": float(rule_controller_inference_seconds),
    }
    node_artifact_bytes: Dict[str, int] = {
        "seasonal_component": serialized_size_bytes({"local_seasonal_models": local_seasonal_models, "horizon": config.horizon}),
        "long_head": serialized_size_bytes(
            {
                "long_model": model_bundle["long_model"],
                "boost_model": model_bundle["boost_model"],
                "long_features": model_bundle["long_features"],
                "long_fill_values": model_bundle["long_fill_values"],
            }
        ),
        "short_head": serialized_size_bytes(
            {
                "short_model": model_bundle["short_model"],
                "aux_linear": model_bundle["aux_linear"],
                "short_features": model_bundle["short_features"],
                "short_fill_values": model_bundle["short_fill_values"],
            }
        ),
        "ensemble_blend": serialized_size_bytes(
            {
                "per_series_weights": per_series_weights,
                "stacker": stacker,
                "model_names": ensemble_model_names,
                "stack_blend": ensemble_stack_blend,
            }
        ),
        "rule_controller": serialized_size_bytes(
            {
                "bias_map": bias_map,
                "global_prior": global_prior,
                "per_series_priors": per_series_priors,
            }
        ),
    }
    node_parameter_counts: Dict[str, int] = {}

    for model_name, meta in deep_outputs_metadata.items():
        node_train_seconds[model_name] = float(meta.get("train_seconds", 0.0))
        node_inference_seconds[model_name] = float(meta.get("test_inference_seconds", 0.0))
        node_artifact_bytes[model_name] = int(meta.get("artifact_bytes", 0))
        node_parameter_counts[model_name] = int(meta.get("parameter_count", 0))

    if deep_agent_bundle is not None:
        node_train_seconds["deep_gate_controller"] = float(deep_agent_bundle.get("controller_training_seconds", 0.0))
        node_inference_seconds["deep_gate_controller"] = float(deep_agent_bundle.get("controller_inference_seconds", 0.0))
        node_artifact_bytes["deep_gate_controller"] = serialized_size_bytes(
            {
                "model_state_dict": deep_agent_bundle["model"].state_dict(),
                "scaler": deep_agent_bundle["scaler"],
                "fill_values": deep_agent_bundle.get("fill_values"),
                "expert_names": deep_agent_bundle.get("expert_names"),
                "alpha": deep_agent_bundle.get("alpha"),
                "fallback_name": deep_agent_bundle.get("fallback_name"),
                "per_series_alpha": deep_agent_bundle.get("per_series_alpha"),
                "per_series_fallback": deep_agent_bundle.get("per_series_fallback"),
                "scale_factor": deep_agent_bundle.get("scale_factor"),
                "per_series_scale_factor": deep_agent_bundle.get("per_series_scale_factor"),
                "interval_calibration": deep_agent_bundle.get("interval_calibration"),
            }
        )
        node_parameter_counts["deep_gate_controller"] = torch_parameter_count(deep_agent_bundle["model"])
    if meta_agent_bundle is not None:
        node_train_seconds["meta_agent_controller"] = float(meta_agent_bundle.get("controller_training_seconds", 0.0))
        node_inference_seconds["meta_agent_controller"] = float(meta_agent_bundle.get("controller_inference_seconds", 0.0))
        node_artifact_bytes["meta_agent_controller"] = serialized_size_bytes(
            {
                "candidate_names": meta_agent_bundle.get("candidate_names"),
                "controller_type": meta_agent_bundle.get("controller_type"),
                "per_series_weights": meta_agent_bundle.get("per_series_weights"),
                "stacker": meta_agent_bundle.get("stacker"),
                "stack_blend": meta_agent_bundle.get("stack_blend"),
                "ridge_alpha": meta_agent_bundle.get("ridge_alpha"),
                "regime_model": (
                    meta_agent_bundle.get("regime_bundle", {}).get("model")
                    if isinstance(meta_agent_bundle.get("regime_bundle"), dict)
                    else None
                ),
                "regime_feature_columns": (
                    meta_agent_bundle.get("regime_bundle", {}).get("feature_columns")
                    if isinstance(meta_agent_bundle.get("regime_bundle"), dict)
                    else None
                ),
                "regime_fill_values": (
                    meta_agent_bundle.get("regime_bundle", {}).get("fill_values")
                    if isinstance(meta_agent_bundle.get("regime_bundle"), dict)
                    else None
                ),
                "regime_base_alpha": (
                    meta_agent_bundle.get("regime_bundle", {}).get("base_alpha")
                    if isinstance(meta_agent_bundle.get("regime_bundle"), dict)
                    else None
                ),
                "regime_gap_floor": (
                    meta_agent_bundle.get("regime_bundle", {}).get("gap_floor")
                    if isinstance(meta_agent_bundle.get("regime_bundle"), dict)
                    else None
                ),
                "regime_shrink": (
                    meta_agent_bundle.get("regime_bundle", {}).get("shrink")
                    if isinstance(meta_agent_bundle.get("regime_bundle"), dict)
                    else None
                ),
                "interval_calibration": meta_agent_bundle.get("interval_calibration"),
            }
        )

    dependencies: Dict[str, Sequence[str]] = {
        "seasonal": ["seasonal_component"],
        "long": ["seasonal_component", "long_head"],
        "short": ["seasonal_component", "short_head"],
        "ensemble": list(dict.fromkeys(list(ensemble_model_names) + ["ensemble_blend"])),
        "agent_rule": ["long", "short", "seasonal", "ensemble", "rule_controller"],
        "rule_agent": ["agent_rule"],
    }
    if deep_agent_bundle is not None:
        dependencies["agent_deep_gate"] = list(dict.fromkeys(list(gate_expert_names) + ["agent_rule", "deep_gate_controller"]))
        dependencies["deep_gate"] = ["agent_deep_gate"]
    if meta_agent_bundle is not None:
        active_candidates = list(meta_agent_bundle.get("candidate_names", []))
        anchor = meta_agent_bundle.get("diagnostics", {}).get("static_anchor_name")
        if anchor:
            active_candidates.append(str(anchor))
        dependencies["agent_meta"] = list(
            dict.fromkeys(active_candidates + ["agent_deep_gate" if deep_agent_bundle else "agent_rule", "meta_agent_controller"])
        )
    if config.use_deep_agent and meta_agent_bundle is not None:
        dependencies["agent"] = ["agent_meta"]
    elif config.use_deep_agent and deep_agent_bundle is not None:
        dependencies["agent"] = ["agent_deep_gate"]
    else:
        dependencies["agent"] = ["agent_rule"]

    efficiency_models = list(dict.fromkeys(efficiency_summary_source["model"].astype(str).tolist()))
    efficiency_df, accuracy_efficiency_df = build_efficiency_report(
        summary_df=efficiency_summary_source,
        model_names=efficiency_models,
        dependencies=dependencies,
        node_train_seconds=node_train_seconds,
        node_inference_seconds=node_inference_seconds,
        node_artifact_bytes=node_artifact_bytes,
        node_parameter_counts=node_parameter_counts,
        n_forecasts=len(test_df),
    )

    summary_df.to_csv(output_dir / "summary_metrics.csv", index=False)
    shift_df.to_csv(output_dir / "shift_breakdown.csv", index=False)
    results_df.to_csv(output_dir / "forecast_records.csv", index=False)
    efficiency_df.to_csv(output_dir / "efficiency_metrics.csv", index=False)
    accuracy_efficiency_df.to_csv(output_dir / "accuracy_efficiency_summary.csv", index=False)
    if optional_gate_ablation_df is not None and optional_gate_ablation_payload is not None:
        optional_gate_ablation_df.to_csv(output_dir / "optional_deep_gate_ablation.csv", index=False)
        save_json(output_dir / "optional_deep_gate_ablation.json", optional_gate_ablation_payload)
    if optional_meta_ablation_df is not None and optional_meta_ablation_payload is not None:
        optional_meta_ablation_df.to_csv(output_dir / "optional_meta_agent_ablation.csv", index=False)
        save_json(output_dir / "optional_meta_agent_ablation.json", optional_meta_ablation_payload)
    if unified_ablation_df is not None and unified_ablation_payload is not None:
        unified_ablation_df.to_csv(output_dir / "unified_ablation.csv", index=False)
        save_json(output_dir / "unified_ablation.json", unified_ablation_payload)
    make_figures(summary_df, shift_df, results_df, output_dir, display_dataset_label(config))
    if optional_gate_ablation_df is not None:
        optional_gate_ablation_chart(
            optional_gate_ablation_df,
            path=output_dir / "figure_6_optional_gate_ablation.png",
            title="Figure 6. Optional Deep-Gate Ablation",
            subtitle=(
                f"Deep gate vs rule-based controller with identical splits and {len(gate_expert_names)} gate experts"
            ),
        )
    if optional_meta_ablation_df is not None:
        n_candidates = len(list(meta_agent_bundle.get("candidate_names", []))) if meta_agent_bundle else 0
        optional_meta_ablation_chart(
            optional_meta_ablation_df,
            path=output_dir / "figure_7_optional_meta_ablation.png",
            title="Optional Meta-Agent Ablation",
            subtitle=(
                f"Meta-agent vs deep-gate controller with identical splits and {n_candidates} candidates"
            ),
        )
    if unified_ablation_df is not None:
        n_candidates = len(list(meta_agent_bundle.get("candidate_names", []))) if meta_agent_bundle else 0
        unified_ablation_chart(
            unified_ablation_df,
            path=output_dir / "figure_8_unified_ablation.png",
            title="Unified Controller Ablation: Rule-based vs Deep-gate vs Meta-agent",
            subtitle=(
                f"All three controllers on identical data split — {len(gate_expert_names)} gate experts, "
                f"{n_candidates} meta candidates"
            ),
        )

    best_model = summary_df.iloc[0]["model"]
    payload = {
        "config": vars(config),
        "resolved_deep_context": resolve_deep_context(config.horizon, config.deep_context),
        "train_rows": len(train_df),
        "calibration_rows": len(calib_df),
        "test_rows": len(test_df),
        "selected_deep_ensemble_experts": selected_deep_experts,
        "ensemble_model_names": ensemble_model_names,
        "ensemble_stack_blend": ensemble_stack_blend,
        "deep_gate_experts": gate_expert_names,
        "best_model_by_mae": best_model,
        "summary_metrics": summary_df.to_dict(orient="records"),
        "efficiency_metrics": efficiency_df.to_dict(orient="records"),
    }
    if meta_agent_bundle is not None:
        payload["meta_agent_diagnostics"] = meta_agent_bundle.get("diagnostics", {})
    if optional_gate_ablation_payload is not None:
        payload["optional_deep_gate_ablation"] = optional_gate_ablation_payload
    if optional_meta_ablation_payload is not None:
        payload["optional_meta_agent_ablation"] = optional_meta_ablation_payload
    if unified_ablation_payload is not None:
        payload["unified_ablation"] = unified_ablation_payload
    save_json(output_dir / "run_summary.json", payload)

    print("Simulation complete.")
    print(f"Output directory: {output_dir.resolve()}")
    print("")
    print("Summary metrics:")
    print(summary_df.to_string(index=False, justify='left', float_format=lambda x: f'{x:0.3f}'))
    if optional_gate_ablation_df is not None:
        print("")
        print("Optional deep gate ablation:")
        print(optional_gate_ablation_df.to_string(index=False, justify='left', float_format=lambda x: f'{x:0.3f}'))
    if optional_meta_ablation_df is not None:
        print("")
        print("Optional meta-agent ablation:")
        print(optional_meta_ablation_df.to_string(index=False, justify='left', float_format=lambda x: f'{x:0.3f}'))
    if unified_ablation_df is not None:
        print("")
        print("Unified three-way ablation (rule / deep-gate / meta-agent):")
        print(unified_ablation_df[["controller","mae","rmse","smape","mape","coverage_90","mean_interval_width"]].to_string(index=False, justify='left', float_format=lambda x: f'{x:0.3f}'))
    print("")
    print("Shift breakdown (top rows):")
    print(shift_df.head(15).to_string(index=False, justify='left', float_format=lambda x: f'{x:0.3f}'))


if __name__ == "__main__":
    main()
