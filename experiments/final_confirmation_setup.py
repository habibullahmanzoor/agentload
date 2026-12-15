"""Prepare the fixed final cohort once its outside-workspace history is known.

No selection, downloads or target reading occur on import. The executable path
requires a factual provenance record, draws UCI then Europe with seed 3141592,
and commits that draw before converting values. A failed conversion resumes the
same selection. There is no redraw based on forecast performance.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

import aemo_training_prepare as aemo
import confirmation_compute_plan as plan
import confirmation_replay as replay
from final_data_clocks import opsd_completed_hours, uci_completed_hours
import opsd_convert

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "results/v19_horizon_specialists"
DATA = ROOT / "data/final_confirmation"
FINAL = ROOT / "results/v20_confirmation"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def choose_cohort(availability, provenance, seed):
    required = ("statement", "additional_uci_clients_evaluated", "additional_european_countries_evaluated",
                "aemo_2025_previously_evaluated")
    if provenance.get("status") != "resolved" or any(k not in provenance for k in required):
        raise ValueError("Outside-workspace evaluation history is not resolved")
    if not isinstance(provenance["statement"], str) or not provenance["statement"].strip():
        raise ValueError("Record the factual provenance statement")
    if provenance["aemo_2025_previously_evaluated"] is not False:
        raise ValueError("The fixed Australian 2025 cohort cannot be certified unseen")
    excluded = {}
    for field in ("additional_uci_clients_evaluated", "additional_european_countries_evaluated"):
        if not isinstance(provenance[field], list) or not all(isinstance(v, str) for v in provenance[field]):
            raise ValueError(f"Expected an explicit list for {field}")
        excluded[field] = set(provenance[field])
    clients = sorted(set(availability["uci_eligible"]) - excluded["additional_uci_clients_evaluated"])
    countries = sorted(set(availability["europe_eligible"]) - excluded["additional_european_countries_evaluated"])
    if min(len(clients), len(countries)) < 6:
        raise ValueError("Fewer than six eligible unseen series remain in a fixed source")
    rng = np.random.default_rng(seed)
    return dict(seed=seed, order=["UCI", "EUR"],
                uci_clients=sorted(rng.choice(clients, 6, replace=False).tolist()),
                european_countries=sorted(rng.choice(countries, 6, replace=False).tolist()),
                eligible_uci_clients=clients, eligible_european_countries=countries,
                provenance=provenance)


def bounds(proposal, dataset):
    ends = [pd.Timestamp(t) for t in proposal["sources"][dataset]["test_ends"]]
    return min(ends) - pd.Timedelta(days=955), min(ends) - pd.Timedelta(days=90), max(ends)


def write_completed_source(frame, path, proposal, dataset):
    """Reject missing targets, then fill input gaps only from earlier values."""
    first, first_test, end = bounds(proposal, dataset)
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError(f"Invalid completed-hour index for {dataset}")
    expected = pd.date_range(first, end, freq="h")
    observed = frame.reindex(expected).astype(float)
    targets = observed.loc[first_test + pd.Timedelta(hours=1):end]
    if not np.isfinite(targets.to_numpy()).all():
        raise ValueError(f"Missing or non-finite observed targets for {dataset}")
    filled = observed.copy()
    train_end = first_test - pd.Timedelta(days=90)
    training_medians = observed.loc[train_end - pd.Timedelta(days=730):train_end].median()
    if not (training_medians > 0).all():
        raise ValueError(f"Non-positive training median for {dataset}")
    for name in filled:
        filled[name] = opsd_convert.fill_from_past(filled[name])
    if not np.isfinite(filled.to_numpy()).all():
        raise ValueError(f"Unfillable training inputs for {dataset}")
    start = expected[0].strftime("%Y-%m-%d %H-%M-%S")
    lines = [f"# {dataset} final cohort, completed-hour labels", "@relation final_load",
             "@attribute series_name string", "@attribute start_timestamp date", "@frequency hourly", "@data"]
    lines += [f"{name}:{start}:" + ",".join(f"{value:.8f}" for value in filled[name]) for name in filled]
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)
    observed.to_csv(path.with_suffix(".observed.csv"), index_label="timestamp")
    # Use the actual unchanged simulation loader, including its series naming.
    loaded = wm_sim().load_real_electricity_dataset(wm_sim().SimulationConfig(
        dataset="real", data_path=str(path), n_series=len(filled.columns), window_end="2100-01-01"))
    errors = {}
    for name, group in loaded.groupby("series_name"):
        actual = group.set_index("timestamp").load.sort_index()
        if name not in filled or not actual.index.equals(filled.index):
            raise ValueError(f"Loader clock or series-name mismatch for {dataset}/{name}")
        error = float(np.max(np.abs(actual.to_numpy() - filled[name].to_numpy())))
        if error >= 1e-7:
            raise ValueError(f"Loader round-trip mismatch for {dataset}/{name}: {error}")
        errors[name] = error
    if len(errors) != len(filled.columns):
        raise ValueError(f"Loader dropped a series for {dataset}")
    return dict(file=str(path.relative_to(ROOT / "data")), sha256=digest(path), rows=len(filled),
                first_completed_hour=str(first), last_completed_hour=str(end),
                series=list(filled.columns), missing_target_hours=0,
                input_hours_filled={n: int(observed[n].isna().sum()) for n in observed},
                loader_roundtrip_max_difference=errors)


def wm_sim():
    # Import lazily so synthetic conversion checks need not initialize fitters.
    import agentic_load_forecasting_simulation as sim
    return sim


def europe_source(cohort):
    countries = cohort["european_countries"]
    names = [f"{c}_load_actual_entsoe_transparency" for c in countries]
    frame = pd.read_csv(ROOT / "data/opsd_2020-10-06/time_series_60min_singleindex.csv",
                        usecols=["utc_timestamp", *names])
    values = frame[names].copy()
    values.columns = countries
    values.index = opsd_completed_hours(frame.utc_timestamp)
    return values


def uci_source(cohort):
    with zipfile.ZipFile(ROOT / "data/electricityloaddiagrams20112014.zip") as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith("ld2011_2014.txt"))
        with archive.open(name) as stream:
            header = pd.read_csv(stream, sep=";", decimal=",", nrows=0)
        stamp = header.columns[0]
        with archive.open(name) as stream:
            frame = pd.read_csv(stream, sep=";", decimal=",", usecols=[stamp, *cohort["uci_clients"]])
    return uci_completed_hours(frame.pop(stamp), frame)


def australian_source():
    raw = aemo.BASE / "holdout_raw"
    raw.mkdir(exist_ok=True)
    previous = aemo.RAW
    aemo.RAW = raw
    try:
        work = [(month, region) for month in pd.period_range("2025-01", "2025-12", freq="M") for region in aemo.REGIONS]
        with ThreadPoolExecutor(max_workers=2) as executor:
            manifest = list(executor.map(lambda job: aemo.acquire(*job), work))
        atomic_json(aemo.BASE / "holdout_download_manifest.json", dict(files=manifest))
    finally:
        aemo.RAW = previous
    values = []
    for region, name in aemo.REGIONS.items():
        paths = sorted(aemo.RAW.glob(f"PRICE_AND_DEMAND_*_{region}.CSV")) + sorted(raw.glob(f"PRICE_AND_DEMAND_*_{region}.CSV"))
        if len(paths) != 48:
            raise ValueError(f"Expected 48 monthly files for {region}")
        frame = pd.concat([pd.read_csv(p, usecols=["SETTLEMENTDATE", "TOTALDEMAND"]) for p in paths], ignore_index=True)
        values.append(aemo.completed_hour_means(frame).rename(name))
    return pd.concat(values, axis=1)


def prepare(provenance_path):
    # Hold one lock across selection and conversion so concurrent invocations
    # cannot select or overwrite different source artifacts.
    FINAL.mkdir(parents=True, exist_ok=True)
    lock = FINAL / "setup.lock"
    descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        return prepare_locked(provenance_path)
    finally:
        lock.unlink()


def prepare_locked(provenance_path):
    replay.verify_frozen_sources()
    proposal = json.loads((RESEARCH / "FINAL_TEST_PROPOSAL.json").read_text())
    availability_path = RESEARCH / "completed_hour_availability.json"
    provenance = json.loads(provenance_path.read_text())
    availability = json.loads(availability_path.read_text())
    if not availability.get("source_sha256"):
        raise ValueError("Repeat the completed-hour audit to record its source hashes")
    for name, expected in availability["source_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Availability-audit source changed: {name}")
    cohort = choose_cohort(availability, provenance, proposal["selection_seed"])
    cohort["availability_sha256"] = digest(availability_path)
    cohort["provenance_sha256"] = digest(provenance_path)
    cohort["proposal_sha256"] = digest(RESEARCH / "FINAL_TEST_PROPOSAL.json")
    FINAL.mkdir(parents=True, exist_ok=True)
    selection_path = FINAL / "selection.json"
    if selection_path.exists():
        if json.loads(selection_path.read_text()) != cohort:
            raise ValueError("Committed final selection differs; no redraw is allowed")
    else:
        # Exclusive creation commits selection before any final source is read.
        atomic_json(selection_path, cohort)
    ready = FINAL / "manifest.json"
    if ready.exists():
        manifest = json.loads(ready.read_text())
        if manifest["selection_sha256"] != digest(selection_path):
            raise ValueError("Prepared manifest has a different cohort selection")
        for audit in manifest["source_audit"].values():
            if digest(ROOT / "data" / audit["file"]) != audit["sha256"]:
                raise ValueError("Prepared final source changed")
        print("Reusing the verified prepared sources; no source rewritten or model launched", flush=True)
        return manifest
    DATA.mkdir(parents=True, exist_ok=True)
    reports = {}
    for dataset, function in (("EUR", lambda: europe_source(cohort)), ("UCI", lambda: uci_source(cohort)),
                              ("AUS", australian_source)):
        filename, count = plan.FILES[dataset]
        frame = function()
        if len(frame.columns) != count:
            raise ValueError(f"Unexpected source series count for {dataset}")
        reports[dataset] = write_completed_source(frame, ROOT / "data" / filename, proposal, dataset)
        print(f"{dataset} completed-hour source prepared and loader checked", flush=True)
    manifest = plan.draft_manifest(proposal)
    manifest.update(status="Sources prepared and verified; no forecasts scored",
                    external_use_provenance_resolved=True, selection_sha256=digest(selection_path),
                    source_audit=reports, point_source_hashes=json.loads((RESEARCH / "point_source_hashes.json").read_text()))
    replay.verify_frozen_sources()
    atomic_json(FINAL / "manifest.json", manifest)
    print("Final source conversion complete; no model launched or scored", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--provenance", type=Path, required=True,
                        help="Factual record of outside-workspace evaluations, including explicit exclusions")
    prepare(parser.parse_args().provenance)
