# Full re-run (level 3)

**Status: partly tested.** In a clean copy of this package, `verify_frozen_sources` (`experiments/confirmation_replay.py`) verifies all 48 frozen files, and `confirmation_run.py --plan` writes the plan of 180 jobs. The training stages themselves (about 18 hours) have not been re-run from this package, so the rest of the procedure below is the intended order, not a tested one. Levels 1 and 2 are unaffected.

Notes on the frozen files: `experiments/metrics.py` is the version whose checksum was recorded before the confirmation. Its docstring says MAPE excludes "hours with actual <= 1e-9"; the code excludes observations whose absolute load is at most 1e-9 and keeps negative loads. The frozen rule and source files in `results/` and `data/` are present so that their recorded checksums can be checked, and some of them use the wording of the time. Install `holidays==0.107` (it is in `requirements.txt`).

This reruns the confirmation from the source data. It is documented from the project's own pipeline; an outside machine has not yet repeated it end to end. Expect about 18 hours on a laptop with a GPU and a large amount of disk space (the per-run records are about 12 GB).

Run all commands from the repository root with `experiments/` on the Python path (for example `cd experiments`, adjusting the relative paths, or `set PYTHONPATH=experiments`).

1. **Install** everything in `requirements.txt`.
2. **Download** the source data (`data/README.md`) and prepare the cohort:
   `python experiments/final_confirmation_setup.py --provenance results/v19_horizon_specialists/provenance.json` draws the UCI clients and European countries with seed 3141592 and requires the provenance record in `results/v19_horizon_specialists/provenance.json`. The stored draw is in `results/v20_confirmation/selection.json`; use it to confirm you obtain the same cohort.
3. **Plan and prefetch**: `confirmation_compute_plan.py` writes the plan; `confirmation_prefetch.py` is optional and computes CPU forecasts early while base jobs are still fitting. The foundation-model weights used are recorded in `results/v20_confirmation/foundation_weight_identity.json`; obtain exactly those weights.
4. **Run**: `python experiments/confirmation_run.py --manifest results/v20_confirmation/manifest.json --stage all --workers 2`. Stages (`experts`, `extra`, `specialists`, `point`) can be run separately; `--plan` shows what would run. Seeds 7, 11, 23, 42, 101; 4 periods of 90 days.
5. **Report**: `confirmation_report.py` writes `point_summary/`. Then regenerate tables and figures as in the README.
6. **Additional benchmarks**: `extra_benchmarks_final.py`, `new_benchmarks_foundation.py`, `new_benchmarks_trees.py xgboost catboost`, `new_benchmarks_score.py`.
7. **Leak audit**: `leak_audit_*.py`, then `leak_audit_report.py`.

Notes

- `turbo.py`, `thermal.py` and `confirmation_power_guard.py` were used on the authors' laptop to manage power and temperature. `turbo.py` changes Windows power settings: read it before running it, and skip it on other machines.
- The original run used two workers. Results can differ slightly with other hardware, drivers and worker counts.
