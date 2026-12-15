"""Test whether the frozen confirmation intake accepts the required missing tail."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import final_confirmation_setup as setup

OUT = setup.ROOT / "results/v21_leak_audit"
CUTS = {
    ("AUS", "p2"): ["2025-04-20 00:00", "2025-05-04 23:00"],
    ("UCI", "p2"): ["2014-04-20 00:00", "2014-05-04 23:00"],
    ("EUR", "p2"): ["2019-04-20 00:00", "2019-05-04 23:00"],
    ("EUR", "p1"): ["2019-01-20 00:00"],
}


def main():
    manifest = json.loads((setup.FINAL / "manifest.json").read_text())
    proposal = json.loads((setup.RESEARCH / "FINAL_TEST_PROPOSAL.json").read_text())
    cases = []
    for (source, period), cuts in CUTS.items():
        file, _ = manifest["files"][source]
        observed = pd.read_csv(
            (setup.ROOT / "data" / file).with_suffix(".observed.csv"),
            index_col="timestamp", parse_dates=True,
        )
        _, _, end = setup.bounds(proposal, source)
        for cut in map(pd.Timestamp, cuts):
            perturbed = observed.copy()
            perturbed.loc[perturbed.index > cut] = np.nan
            assert observed.loc[:cut].equals(perturbed.loc[:cut])
            path = OUT / f"{source}_{period}_{cut:%Y%m%d_%H}.tsf"
            try:
                setup.write_completed_source(perturbed, path, proposal, source)
            except ValueError as error:
                assert str(error) == f"Missing or non-finite observed targets for {source}"
                cases.append(dict(source=source, period=period, cut=str(cut),
                                  perturbation="c", missing_hours=int(
                                      ((perturbed.index > cut) & (perturbed.index <= end)).sum()),
                                  forecasts_compared=0, max_difference=None,
                                  first_differing_issue=None, error=str(error)))
    calibration = []
    for period in manifest["periods"]:
        for path in (setup.ROOT / period["records"]).glob("*/calibration_records.csv"):
            dates = pd.read_csv(path, usecols=["target_timestamp"])
            first = pd.read_csv(path.with_name("forecast_records.csv"),
                                usecols=["timestamp"], nrows=1)
            last_target = pd.to_datetime(dates.target_timestamp).max()
            first_issue = pd.Timestamp(first.timestamp.iloc[0])
            calibration.append(dict(case=str(path.parent.relative_to(setup.FINAL)),
                                    last_target=str(last_target), first_issue=str(first_issue),
                                    passes=bool(last_target <= first_issue),
                                    equal=bool(last_target == first_issue)))
    for kind, directory, suffix in [
        ("global", "v14_week_models", "later_direct"),
        ("local", "v15_local_week", "later_local"),
    ]:
        fits = []
        for period in manifest["periods"]:
            for source in manifest["files"]:
                path = setup.ROOT / "results" / directory / period["refit_set"] / f"{source}_168_{suffix}.json"
                for row in json.loads(path.read_text())["audit"]:
                    fit = pd.Timestamp(row["refit_time"])
                    assert pd.Timestamp(row["known_last_target"]) <= fit <= pd.Timestamp(row["first_issue"])
                    assert pd.Timestamp(row["validation_last_target"]) <= fit
                    assert pd.Timestamp(row["train_last_target"]) <= fit - pd.Timedelta(days=90)
                    fits.append(dict(source=source, period=period["name"], **row))
        (OUT / f"{kind}_saved_refit_windows.json").write_text(json.dumps(fits, indent=2))
    (OUT / "intake_and_calibration.json").write_text(json.dumps(
        dict(intake=cases, calibration=calibration), indent=2))
    print(f"Missing-tail rejections: {len(cases)}. Calibration cases: {len(calibration)}. "
          f"Late: {sum(not row['passes'] for row in calibration)}. "
          f"Equal: {sum(row['equal'] for row in calibration)}.")


if __name__ == "__main__":
    main()
