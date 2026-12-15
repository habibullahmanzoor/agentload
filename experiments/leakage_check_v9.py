"""End-to-end leakage test for the fifth test, with AgentLoad and all 14 comparisons. Run ALONE.

Uses two European countries that were NOT drawn for test 4 or test 5, on a window outside the test periods.
After time T the SOURCE loads are multiplied by 1.5. Both arms are rebuilt from the source: conversion and
gap filling, experts (all three leads, CPU for exact repeatability), Chronos, LightGBM, AgentLoad, the 14
comparisons and their ranges. Everything issued up to T must match the control run; later outputs must
change. No accuracy is reported.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import site
import subprocess
import sys

site.addsitedir(site.getusersitepackages())  # run with -I (it reads the downloaded file)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import agentload_compact as six  # noqa: E402
import agentload_v4 as v4  # noqa: E402
import comparators  # noqa: E402
import run_confirm as rc  # noqa: E402
from confirm4_setup import DATA as DATA4, OPSD  # noqa: E402
from confirm5_setup import DATA as DATA5  # noqa: E402

WORK = ROOT / "results" / "v9_leakcheck"
DRAWN = {c for path in (DATA4 / "confirm4_data.json", DATA5 / "confirm5_data.json")
         for c in json.loads(path.read_text())["eur_countries"]}
# first two (alphabetical) of the test-5 eligible countries that neither test drew
COUNTRIES = [c for c in json.loads((DATA5 / "confirm5_data.json").read_text())["eur_eligible"]
             if c not in DRAWN][:2]
CUT = pd.Timestamp("2017-12-01 00:00")
SPEC = dict(end="2017-12-31 00:00", calib_start="2017-07-04 00:00", test_start="2017-10-02 00:00", n_hours=17520)
TOLERANCE = 1e-3  # MW; typical load is several thousand
FILE = "opsd_leak.tsf"
rc.FILES = {"EUR": (FILE, 2)}


def experts(arm, horizon):
    output = WORK / arm / f"EUR_{horizon:03d}_7"
    output.mkdir(parents=True, exist_ok=True)
    command = rc.command("EUR", horizon, 7, "", output, SPEC, "cpu")
    command = [str(WORK / arm / FILE) if str(c).endswith(FILE) else c for c in command]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONWARNINGS="ignore")
    with (output / "console.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    assert len(COUNTRIES) == 2 and not set(COUNTRIES) & DRAWN
    print("countries", COUNTRIES, flush=True)
    convert = str(ROOT / "experiments" / "opsd_convert.py")
    header = pd.read_csv(OPSD, nrows=0).columns
    keep = ["utc_timestamp", *[f"{c}_load_actual_entsoe_transparency" for c in COUNTRIES]]
    assert set(keep) <= set(header)
    source = pd.read_csv(OPSD, usecols=keep)
    stamps = pd.to_datetime(source["utc_timestamp"]).dt.tz_localize(None) + pd.Timedelta(hours=1)  # file clock
    changed_source = source.copy()
    changed_source.loc[stamps > CUT, keep[1:]] *= 1.5
    for arm, frame in [("control", source), ("perturbed", changed_source)]:
        (WORK / arm).mkdir(parents=True, exist_ok=True)
        frame.to_csv(WORK / arm / "source.csv", index=False)
        subprocess.run([sys.executable, "-I", convert, str(WORK / arm / "source.csv"), str(WORK / arm / FILE),
                        ",".join(COUNTRIES)], check=True, stdout=subprocess.DEVNULL)
        for stale in (WORK / arm).glob("**/*.joblib"):
            stale.unlink()  # never reuse cached models across arms
    jobs = [(arm, h) for arm in ("control", "perturbed") for h in (1, 24, 168)]
    with ThreadPoolExecutor(max_workers=2) as pool:  # more concurrency adds CPU-CNN float noise
        list(pool.map(lambda job: experts(*job), jobs))
    print("experts rebuilt", flush=True)
    for arm in ("control", "perturbed"):
        data = WORK / arm / FILE
        subprocess.run([str(ROOT / ".venv_chronos" / "Scripts" / "python.exe"), "-u",
                        str(ROOT / "experiments" / "chronos_generic_v8.py"), str(WORK / arm),
                        str(WORK / arm / "chronos"), f"EUR={data}"], check=True, stdout=subprocess.DEVNULL,
                       env=dict(os.environ, N_EUR_SERIES="2"))
        subprocess.run([sys.executable, "-u", str(ROOT / "experiments" / "extra_experts_v8.py"), str(WORK / arm),
                        str(WORK / arm / "extra"), f"EUR={data}:2"], check=True, stdout=subprocess.DEVNULL,
                       env=dict(os.environ, PYTHONWARNINGS="ignore"))
    print("Chronos and LightGBM rebuilt", flush=True)

    results = {}
    for arm in ("control", "perturbed"):
        cases = v4.load(WORK / arm, {"EUR": (str(WORK / arm / FILE), 2)}, WORK / arm / "chronos",
                        WORK / arm / "extra", seeds=[7], origins=[""])
        systems = {"AgentLoad": six.forecast(cases)[1], **comparators.build(cases, list(six.CORE["pool"]))}
        for system, points in systems.items():
            for key, case in cases.items():
                lo, hi = v4.intervals(case, points[key])
                results[(arm, system, key[1])] = pd.DataFrame(dict(
                    issue=case["issue"], test=case["test"], point=points[key] * case["scale"],
                    lower=lo * case["scale"], upper=hi * case["scale"]))

    cut_hour = int(CUT.value // 3_600_000_000_000)
    report, passed = [], True
    for system in ("AgentLoad", *comparators.FIVE, *comparators.NINE):
        for h in (1, 24, 168):
            a, b = results[("control", system, h)], results[("perturbed", system, h)]
            assert (a["issue"].to_numpy() == b["issue"].to_numpy()).all()
            before = (a["test"] & (a["issue"] <= cut_hour)).to_numpy()
            after = (a["test"] & (a["issue"] > cut_hour)).to_numpy()
            gap = float(max(np.max(np.abs(a.loc[before, c] - b.loc[before, c])) for c in ("point", "lower", "upper")))
            share = float(np.mean(np.abs(a.loc[after, "point"] - b.loc[after, "point"]) > TOLERANCE))
            ok = bool(before.sum() > 0 and gap <= TOLERANCE and share > 0)
            passed &= ok
            report.append(dict(system=system, lead=h, issued_up_to_cut=int(before.sum()),
                               max_gap_up_to_cut=gap, share_later_changed=share, passed=ok))
    print(pd.DataFrame(report).to_string(index=False))
    (WORK / "result.json").write_text(json.dumps(dict(cut=str(CUT), countries=COUNTRIES, tolerance=TOLERANCE,
                                                      passed=passed, rows=report), indent=2), encoding="utf-8")
    print("LEAKAGE TEST", "PASSED" if passed else "FAILED")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
