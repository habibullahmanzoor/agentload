# Which file gives which number

All paths are under `results/v20_confirmation/point_summary/` unless stated otherwise.

| Quantity | File |
|---|---|
| nMAE of AgentLoad and each comparison method, per horizon | `metric_levels.csv` |
| Error reduction against each comparison method, per horizon and source | `comparisons.csv` |
| The same per dataset, horizon and 90-day period (36 blocks per method) | `blocks.csv` |
| Periods where AgentLoad lost (10 of 792) | `period_losses.csv` |
| Diebold-Mariano tests, Holm-adjusted | `dm.csv` |
| All nine accuracy measures | `metric_levels.csv`, `metric_changes.csv`, `metric_blocks.csv` |
| Reserve cost | `cost_blocks.csv`, `cost_changes.csv` |
| Stored forecasts of AgentLoad (normalised) | `prototype_forecasts.csv.gz` |
| Decision rule applied to the confirmation | `decision.json` |
| Run setup, seeds, software versions | `../manifest.json`, `../selection.json`, `../environment.json` |
| Additional benchmarks (54 stored forms) | `results/v22_extra_benchmarks/` |
| New benchmarks (28 forms: CatBoost, XGBoost, Chronos-2) | `results/v23_new_benchmarks/` |
| Leak audit (294 checks) | `results/v21_leak_audit/` |
| Development tests 1 to 5 | `results/v19_horizon_specialists/replay_test*/` |
| Interval calibration | `results/v12_calibration/`, `results/v24_interval_dev/` |

The result tables are produced by `experiments/paper_tables.py`, `make_margin_table.py` and `make_component_table.py`.
