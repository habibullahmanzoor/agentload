# AgentLoad: reproduction package

Code and stored results for AgentLoad, an online forecast-combination method for electricity load forecasting one hour, one day and one week ahead.

AgentLoad is a numerical learning agent (seven modules, no language model). Every hour it issues forecasts for 1 hour, 1 day and 1 week ahead, and learns from an outcome only once its target hour has been observed.

## Quick start (about 5 minutes, no GPU, no training)

```bash
pip install numpy==1.26.4 pandas==2.3.3 scipy==1.15.3 matplotlib==3.10.8 pypdf
python scripts/verify_reproduction.py
```

The script checks that

1. the SHA-256 of all stored input files matches `CHECKSUMS.sha256`;
2. AgentLoad's nMAE per dataset, horizon and period, recomputed from the stored forecasts (`results/v20_confirmation/point_summary/prototype_forecasts.csv.gz`), equals the stored values (1.840 / 4.551 / 6.055 for 1 h / 1 day / 1 week);
3. the smallest error reduction against the 22 prespecified comparison methods, recomputed from the stored block results, is 1.64 / 1.15 / 2.22 %;
4. all 23 result tables regenerate identically from the stored results (compared by SHA-256 with `expected_tables.sha256`).

The last line printed is `ALL CHECKS PASSED` when everything matches. Use `--quick` to skip the table regeneration.

To rebuild the figures that are drawn with matplotlib:

```bash
python -X utf8 experiments/figures_readable.py data all main evals examples measures ranges specialists s1 learning calibration audit history
```

They are written to `outputs/figures/`. The two diagrams drawn in TikZ (framework and timeline) are not included here.

## Three levels of reproduction

| Level | What | Needs | Status |
|---|---|---|---|
| 1 | Rebuild every table, number and figure from the stored summary results | this repository, CPU | tested; `scripts/verify_reproduction.py` |
| 2 | Re-score from the per-run forecast records | the large records deposit (about 12 GB, see below) | scripts included; not in this repository because of size |
| 3 | Retrain everything and re-run the confirmation | GPU, about 18 hours on a laptop, source data, `holidays==0.107` and the other pinned packages | the integrity check (48 of 48 frozen files) and the job plan (180 jobs) work from a clean copy; the training itself has **not** been re-run from this package (`docs/FULL_RERUN.md`) |

## Will others get the same results?

- **Level 1 (stored results): yes, exactly.** `scripts/verify_reproduction.py` recomputes the reported numbers and tables from the stored forecasts and checks them byte for byte. It was tested from a fresh clone of this repository. It shows that the reported numbers follow from the stored forecasts; it does not retrain any model.
- **Level 3 (retraining): close, not identical.** Training used GPU kernels and multi-threaded code that are not exactly repeatable, and the supervisor module can change a decision on a tiny rounding difference. Hardware, drivers, library versions and worker counts can also change results. We have not retrained on a second machine, so we cannot say how large the differences are; we expect small changes in the third decimal of nMAE, but that is an expectation, not a tested result. The stored results are the reference.
- **Same machine, same code:** the causality audit replayed the pipeline and reproduced the forecasts within 2.4e-11 on the machine that produced them, so the replay is deterministic there.

## Layout

| Path | Content |
|---|---|
| `agentic_load_forecasting_simulation.py`, `experiments/` | AgentLoad, comparison methods, pipeline, tables, figures, leak audit |
| `results/v20_confirmation/` | confirmation run: manifest, selection, environment, `point_summary/` (all summary CSVs and the stored forecasts of AgentLoad) |
| `results/v19_horizon_specialists/` | development tests 1 to 5 and the rules fixed before the confirmation |
| `results/v7_posthoc` ... `v24_interval_dev` | additional analyses (ablations, extra benchmarks, new benchmarks, leak audit, calibration) |
| `data/final_confirmation/` | the prepared hourly series of the confirmation run (see `data/README.md`) |
| `data/confirm*/` | prepared series of the development tests |
| `expected_tables.sha256` | checksums of the 23 tables the scripts generate |
| `outputs/` | created when you regenerate tables and figures |
| `docs/` | `RESULTS_MAP.md` (which file gives which number) and `FULL_RERUN.md` |

## Data

The series come from public sources: AEMO (Australia), the UCI ElectricityLoadDiagrams20112014 data set, and Open Power System Data (Europe). See `data/README.md` for links and the terms you should check before redistributing them.

## Licence and citation

The code is released under the MIT licence (`LICENSE`). The licence covers the code and the stored results of this repository. It does not cover the source data: see `data/README.md` for the terms of AEMO, UCI and Open Power System Data.

A citation entry will be added by the authors before release.
