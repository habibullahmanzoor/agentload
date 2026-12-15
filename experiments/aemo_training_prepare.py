"""Acquire and validate 2022–2024 training history for the proposed AEMO test.

Hourly labels are completion times in fixed NEM time (AEST). The 2025 test
periods are outside this acquisition. No model is fitted or scored here.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import opsd_convert

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "aemo_candidate_2025"
RAW = BASE / "training_raw"
URL = "https://www.nemweb.com.au/Reports/CURRENT/WebData/NEM/PRICEANDDEMAND/"
REGIONS = {"NSW1": "T1_NSW", "VIC1": "T2_VIC", "QLD1": "T3_QUN", "SA1": "T4_SA", "TAS1": "T5_TAS"}
MONTHS = pd.period_range("2022-01", "2024-12", freq="M")


def inspect(payload, region):
    frame = pd.read_csv(io.BytesIO(payload))
    expected = {"REGION", "SETTLEMENTDATE", "TOTALDEMAND", "RRP", "PERIODTYPE"}
    if not expected.issubset(frame.columns):
        raise ValueError("Unexpected AEMO CSV schema")
    if set(frame.REGION.unique()) != {region} or set(frame.PERIODTYPE.unique()) != {"TRADE"}:
        raise ValueError("Unexpected region or observation type")
    stamps = pd.to_datetime(frame.SETTLEMENTDATE)
    if stamps.duplicated().any() or not stamps.is_monotonic_increasing:
        raise ValueError("Source intervals are duplicated or unsorted")
    if not ((stamps.dt.minute % 5 == 0) & (stamps.dt.second == 0)).all():
        raise ValueError("Source timestamps are off the five-minute grid")
    return dict(rows=len(frame), first_interval_end=str(stamps.iloc[0]),
                last_interval_end=str(stamps.iloc[-1]), missing_load_rows=int(frame.TOTALDEMAND.isna().sum()))


def acquire(month, region):
    name = f"PRICE_AND_DEMAND_{month.strftime('%Y%m')}_{region}.CSV"
    path = RAW / name
    if path.exists():
        payload = path.read_bytes()
    else:
        last_error = None
        for attempt in range(3):
            try:
                request = Request(URL + name, headers={"User-Agent": "AgentLoad-research/1.0"})
                with urlopen(request, timeout=30) as response:
                    payload = response.read()
                inspect(payload, region)
                temporary = path.with_suffix(".part")
                temporary.write_bytes(payload)
                temporary.replace(path)
                break
            except Exception as error:
                last_error = error
                time.sleep(attempt + 1)
        else:
            raise RuntimeError(f"{name}: {last_error}")
    return dict(file=name, url=URL + name, bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest(), **inspect(payload, region))


def completed_hour_means(frame):
    """Require twelve distinct closed dispatch intervals for each hourly label."""
    stamps = pd.to_datetime(frame.SETTLEMENTDATE)
    if stamps.duplicated().any():
        raise ValueError("Overlapping source intervals")
    end = stamps.dt.ceil("h")
    groups = frame.TOTALDEMAND.groupby(end)
    means, counts = groups.mean(), groups.count()
    hours = pd.date_range(means.index.min(), means.index.max(), freq="h")
    # An hour needs all twelve closed dispatch intervals. Its value is then
    # available at this label, so current_load never uses an unfinished hour.
    observed = means.where(counts == 12).reindex(hours)
    return observed


def hourly_region(region):
    pieces = [pd.read_csv(RAW / f"PRICE_AND_DEMAND_{month.strftime('%Y%m')}_{region}.CSV",
                          usecols=["SETTLEMENTDATE", "TOTALDEMAND"])
              for month in MONTHS]
    observed = completed_hour_means(pd.concat(pieces, ignore_index=True))
    observed.name = REGIONS[region]
    return observed


def convert(manifest):
    observed = pd.concat([hourly_region(region) for region in REGIONS], axis=1)
    filled = observed.copy()
    for name in filled:
        filled[name] = opsd_convert.fill_from_past(filled[name])
    if not np.isfinite(filled.to_numpy()).all():
        raise ValueError("Non-finite training load after causal input filling")
    observed.to_csv(BASE / "training_hourly_observed.csv", index_label="timestamp")
    start = filled.index[0].strftime("%Y-%m-%d %H-%M-%S")
    lines = ["# AEMO hourly mean demand, hour-ending NEM time (AEST, UTC+10)",
             "@relation aemo_training", "@attribute series_name string", "@attribute start_timestamp date",
             "@frequency hourly", "@data"]
    lines += [f"{name}:{start}:" + ",".join(f"{value:.8f}" for value in filled[name]) for name in filled]
    temporary = BASE / "training_hourly.tsf.part"
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(BASE / "training_hourly.tsf")
    return dict(source_files=len(manifest), hourly_rows=len(filled), series=list(filled.columns),
                first_completed_hour=str(filled.index.min()), last_completed_hour=str(filled.index.max()),
                hours_filled_from_past={name: int(observed[name].isna().sum()) for name in observed},
                timezone="NEM time, fixed AEST UTC+10", label="end of completed hour",
                aggregation="mean of twelve five-minute TOTALDEMAND values; incomplete hours retained as missing before causal training-input filling",
                holdout_forecasts_scored=False, training_only=True)


def main(workers):
    RAW.mkdir(parents=True, exist_ok=True)
    lock = BASE / "training_prepare.lock"
    descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        jobs = [(month, region) for month in MONTHS for region in REGIONS]
        manifest, failed = [], []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            tasks = {executor.submit(acquire, *job): job for job in jobs}
            for future in as_completed(tasks):
                try:
                    manifest.append(future.result())
                except Exception as error:
                    failed.append(str(error))
                if (len(manifest) + len(failed)) % 20 == 0:
                    print(f"Training files checked {len(manifest) + len(failed)}/{len(jobs)}, failures {len(failed)}", flush=True)
        manifest.sort(key=lambda row: row["file"])
        (BASE / "training_download_manifest.json").write_text(json.dumps(dict(files=manifest, failures=failed), indent=2))
        if failed:
            raise RuntimeError(f"Training downloads failed: {failed}")
        report = convert(manifest)
        (BASE / "training_preparation.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
    finally:
        lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    main(parser.parse_args().workers)
