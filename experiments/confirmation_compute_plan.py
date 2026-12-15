"""Write the proposed expert-computation grid. Does not launch any model.

Every period uses its own record root and the existing empty origin suffix so
the unchanged extra-expert and Chronos readers can consume its outputs.
Final subset files and provenance remain unresolved until explicitly recorded.
"""
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import run_confirm as rc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/v19_horizon_specialists"
FINAL = ROOT / "results/v20_confirmation"
FILES = {"AUS": ("final_confirmation/aemo_completed_hours.tsf", 5),
         "UCI": ("final_confirmation/uci_completed_hours.tsf", 6),
         "EUR": ("final_confirmation/europe_completed_hours.tsf", 6)}


def draft_manifest(proposal):
    periods = []
    for number in range(4):
        windows = {}
        for dataset in FILES:
            end = pd.Timestamp(proposal["sources"][dataset]["test_ends"][number])
            windows[dataset] = dict(end=str(end), test_start=str(end - pd.Timedelta(days=90)),
                                    calib_start=str(end - pd.Timedelta(days=180)), n_hours=24 * 955)
        name = f"p{number+1}"
        periods.append(dict(name=name, origin="", records=f"results/v20_confirmation/{name}",
                            refit_set=f"confirmation_{name}", windows=windows))
    return dict(status="DRAFT; no cohort drawn or source prepared", development_only=False,
                external_use_provenance_resolved=False, selection_sha256=None,
                seeds=list(rc.SEEDS), files=FILES, periods=periods,
                refit_root="results/v10_refit_lgbm", treecap_root="results/v11_treecap",
                global_root="results/v14_week_models", local_root="results/v15_local_week",
                source_audit={}, forecasts_scored=False)


def build(proposal):
    previous = rc.FILES
    rc.FILES = FILES
    jobs, extras = [], []
    try:
        for number in range(4):
            period = f"p{number + 1}"
            records = FINAL / period
            for seed in rc.SEEDS:
                for horizon in rc.HORIZONS:
                    for dataset, (data_file, n_series) in FILES.items():
                        end = pd.Timestamp(proposal["sources"][dataset]["test_ends"][number])
                        spec = dict(end=str(end), test_start=str(end - pd.Timedelta(days=90)),
                                    calib_start=str(end - pd.Timedelta(days=180)), n_hours=24 * 955)
                        output = records / f"{dataset}_{horizon:03d}_{seed}"
                        jobs.append(dict(period=period, dataset=dataset, horizon=horizon, seed=seed,
                                         source_file=data_file, series=n_series, output=str(output), window=spec,
                                         creates_classical_cache=seed == 7,
                                         command=rc.command(dataset, horizon, seed, "", output, spec, "cuda")))
            extras.append(dict(period=period, commands=[
                [sys.executable, "-u", str(ROOT / "experiments/extra_experts_v8.py"),
                 str(records), str(records / "extra"),
                 *[f"{d}={f}:{n}" for d, (f, n) in FILES.items()]],
                [str(ROOT / ".venv_chronos/Scripts/python.exe"), "-u",
                 str(ROOT / "experiments/chronos_generic_v8.py"), str(records), str(records / "chronos"),
                 *[f"{d}={ROOT / 'data' / f}" for d, (f, _) in FILES.items()]]]))
    finally:
        rc.FILES = previous
    identities = {(j["period"], j["dataset"], j["horizon"], j["seed"]) for j in jobs}
    assert len(identities) == len(jobs) == 180
    assert len({j["output"] for j in jobs}) == 180
    return dict(status="DRAFT computation plan only; no models launched", base_jobs=jobs,
                extra_expert_stages=extras,
                execution_order="All seed-7 jobs complete before remaining seeds reuse their classical caches",
                source_files_ready={d: (ROOT / "data" / f).exists() for d, (f, _) in FILES.items()},
                unresolved=["External-use provenance", "Final subset draw and completed-hour source files"],
                execution_runner="experiments/confirmation_run.py",
                source_setup="experiments/final_confirmation_setup.py",
                verified_adapters=["experiments/confirmation_specialists.py", "experiments/confirmation_replay.py"],
                downstream_specialists=dict(day="Raw 30-day LightGBM refit anchor and fixed residual learner",
                                             week="Fixed direct global and per-series models, 30-day refit"),
                source_hashes={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                               for name in ("experiments/run_confirm.py", "experiments/extra_experts_v8.py",
                                            "experiments/chronos_generic_v8.py")},
                forecasts_scored=False)


if __name__ == "__main__":
    proposal = json.loads((OUT / "FINAL_TEST_PROPOSAL.json").read_text())
    result = build(proposal)
    (OUT / "confirmation_compute_plan.json").write_text(json.dumps(result, indent=2))
    (OUT / "confirmation_manifest.DRAFT.json").write_text(json.dumps(draft_manifest(proposal), indent=2))
    print(json.dumps(dict(status=result["status"], expert_jobs=len(result["base_jobs"]),
                          extra_expert_stages=len(result["extra_expert_stages"]),
                          source_files_ready=result["source_files_ready"])), flush=True)
