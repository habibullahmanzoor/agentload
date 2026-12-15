"""Exercise conversion and restart risks without reading or scoring a final cohort."""
import json
from pathlib import Path
import sys
import tempfile
import threading
from unittest.mock import patch

import numpy as np
import pandas as pd

import confirmation_run as runner
import confirmation_compute_plan as plan
import final_confirmation_setup as setup


def expect_error(function, kind=ValueError):
    try:
        function()
    except kind:
        return
    raise AssertionError(f"Expected {kind.__name__}")


def verify_conversion(directory):
    proposal = dict(sources={"SYN": dict(test_ends=["2025-04-05", "2025-07-04", "2025-10-02", "2025-12-31"])})
    first, first_test, end = setup.bounds(proposal, "SYN")
    stamps = pd.date_range(first, end, freq="h")
    values = pd.DataFrame(dict(SYNTHETIC=np.arange(len(stamps), dtype=float) + 1000), index=stamps)
    missing_time = first + pd.Timedelta(hours=720)
    old_value = values.loc[missing_time - pd.Timedelta(hours=168), "SYNTHETIC"]
    values.loc[missing_time, "SYNTHETIC"] = np.nan
    path = directory / "synthetic_completed.tsf"
    # The shared writer expects a path under the data root for its audit label.
    with patch.object(setup, "ROOT", directory.parent):
        report = setup.write_completed_source(values, path, proposal, "SYN")
    actual = setup.wm_sim().load_real_electricity_dataset(setup.wm_sim().SimulationConfig(
        dataset="real", data_path=str(path), n_series=1, window_end="2100-01-01"))
    assert actual.set_index("timestamp").loc[missing_time, "load"] == old_value
    assert actual.timestamp.min() == first and actual.timestamp.max() == end
    assert report["missing_target_hours"] == 0
    assert report["input_hours_filled"] == {"SYNTHETIC": 1}
    changed = values.copy()
    changed.loc[first_test + pd.Timedelta(hours=10), "SYNTHETIC"] = np.nan
    with patch.object(setup, "ROOT", directory.parent):
        expect_error(lambda: setup.write_completed_source(changed, path, proposal, "SYN"))
    assert path.exists()
    return dict(roundtrip_passed=True, training_gap_filled_from_past=True, missing_target_rejected=True)


def verify_selection():
    # These names are synthetic. Actual eligible pools are never supplied.
    availability = dict(uci_eligible=[f"CLIENT_{n:03d}" for n in range(20)],
                        europe_eligible=[f"COUNTRY_{n:03d}" for n in range(12)])
    provenance = dict(status="resolved", statement="Synthetic verification fixture only",
                      additional_uci_clients_evaluated=["CLIENT_001"],
                      additional_european_countries_evaluated=["COUNTRY_002"],
                      aemo_2025_previously_evaluated=False)
    first = setup.choose_cohort(availability, provenance, 3141592)
    assert first == setup.choose_cohort(availability, provenance, 3141592)
    assert "CLIENT_001" not in first["uci_clients"]
    assert "COUNTRY_002" not in first["european_countries"]
    expect_error(lambda: setup.choose_cohort(availability, dict(provenance, status="unresolved"), 3141592))
    expect_error(lambda: setup.choose_cohort(availability, dict(provenance, aemo_2025_previously_evaluated=True), 3141592))
    return dict(deterministic_synthetic_draw=True, exclusions_respected=True, unresolved_history_rejected=True,
                actual_cohort_drawn=False)


def verify_seed_order(directory):
    jobs = [dict(seed=s, output=str(directory / f"source{n}_seed{s}"), period="fixture")
            for s in (7, 11) for n in range(2)]
    barrier = threading.Barrier(2)
    guard = threading.Lock()
    finished_seven, launched_later = [], []

    def fake(job):
        if job["seed"] == 7:
            barrier.wait(timeout=5)
            with guard:
                finished_seven.append(job["output"])
        else:
            assert len(finished_seven) == 2
            launched_later.append(job["output"])
        return dict(output=job["output"], status="synthetic")

    with patch.object(runner, "execute_job", fake):
        runner.run_experts(jobs, 2, directory / "jobs.json")
    assert len(launched_later) == 2
    started = []

    def failing(job):
        started.append(job["seed"])
        raise RuntimeError("Synthetic cache creation failure")

    with patch.object(runner, "execute_job", failing):
        expect_error(lambda: runner.run_experts(jobs, 2, directory / "failed_jobs.json"), RuntimeError)
    assert started == [7, 7]
    history = [json.loads(line) for line in (directory / "expert_attempts.jsonl").read_text().splitlines()]
    assert len(history) == 6
    return dict(seed_seven_barrier_passed=True, cache_failure_prevents_later_seeds=True, failures_retained=True)


def verify_stage_resume(directory):
    artifact = directory / "artifact.txt"
    counter = directory / "calls.txt"
    marker = directory / "stage.done.json"
    log = directory / "stage.log"
    program = "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('fixture'); p=Path(sys.argv[2]); p.write_text(p.read_text()+'1' if p.exists() else '1')"
    command = [sys.executable, "-c", program, str(artifact), str(counter)]
    runner.stage(command, log, marker, [artifact], "synthetic_manifest")
    runner.stage(command, log, marker, [artifact], "synthetic_manifest")
    assert counter.read_text() == "1"
    artifact.write_text("changed")
    expect_error(lambda: runner.stage(command, log, marker, [artifact], "synthetic_manifest"))
    assert counter.read_text() == "1"
    failed_marker = directory / "failed_stage.done.json"
    bad = [sys.executable, "-c", "raise SystemExit(9)"]
    expect_error(lambda: runner.stage(bad, log, failed_marker, [artifact], "synthetic_manifest"), RuntimeError)
    assert not failed_marker.exists()
    assert len(list(directory.glob("stage.*.log"))) == 2
    return dict(completed_stage_reused=True, changed_artifact_rejected=True,
                failed_stage_uncommitted=True, attempt_logs_preserved=True)


def verify_existing_job(directory):
    output = directory / "completed_job"
    output.mkdir()
    window = dict(end="2025-12-31 00:00:00", calib_start="2025-07-04 00:00:00",
                  test_start="2025-10-02 00:00:00", n_hours=22920)
    job = dict(output=str(output), horizon=168, seed=7, n_series=1, source_file="synthetic.tsf", window=window)
    config = dict(horizon=168, seed=7, n_series=1, n_hours=22920,
                  data_path=str(runner.ROOT / "data/synthetic.tsf"),
                  window_end=window["end"], calib_start=window["calib_start"], test_start=window["test_start"])
    (output / "run_summary.json").write_text(json.dumps(dict(config=config)))
    for name in ("forecast_records.csv", "calibration_records.csv"):
        (output / name).write_text("synthetic fixture only\n")
    assert runner.check_existing(job)
    expect_error(lambda: runner.check_existing(dict(job, source_file="different.tsf")))
    expect_error(lambda: runner.check_existing(dict(job, horizon=24)))
    (output / "forecast_records.csv").unlink()
    expect_error(lambda: runner.check_existing(job))
    return dict(matching_job_reused=True, changed_source_rejected=True,
                changed_horizon_rejected=True, incomplete_job_rejected=True)


def verify_grid():
    proposal = json.loads((plan.OUT / "FINAL_TEST_PROPOSAL.json").read_text())
    periods = []
    for n in range(4):
        windows = {}
        for dataset in plan.FILES:
            end = pd.Timestamp(proposal["sources"][dataset]["test_ends"][n])
            windows[dataset] = dict(end=str(end), test_start=str(end - pd.Timedelta(days=90)),
                                    calib_start=str(end - pd.Timedelta(days=180)), n_hours=24 * 955)
        periods.append(dict(name=f"p{n+1}", origin="", records=f"results/v20_confirmation/p{n+1}", windows=windows))
    manifest = dict(files=plan.FILES, periods=periods, seeds=[7, 11, 23, 42, 101])
    jobs = runner.build_jobs(manifest)
    existing_plan = plan.build(proposal)["base_jobs"]
    assert len(jobs) == 180
    assert [j["command"] for j in jobs] == [j["command"] for j in existing_plan]
    assert len({j["output"] for j in jobs}) == 180
    return dict(expert_jobs=180, unique_outputs=True, commands_match_predeclared_grid=True, jobs_launched=0)


def main():
    with tempfile.TemporaryDirectory(prefix="agentload_confirmation_") as temporary:
        root = Path(temporary)
        data = root / "data"
        data.mkdir()
        checks = dict(selection=verify_selection(), conversion=verify_conversion(data),
                      seed_order=verify_seed_order(root), stage_resume=verify_stage_resume(root),
                      existing_job=verify_existing_job(root), grid=verify_grid())
    checks.update(passed=True, final_outcomes_read=False, actual_cohort_drawn=False, final_models_launched=False)
    setup.atomic_json(plan.OUT / "pipeline_verification.json", checks)
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    main()
