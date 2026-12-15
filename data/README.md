# Data

`final_confirmation/` holds the six prepared files used by the confirmation run: for each of AEMO, UCI and Europe, a completed-hours file (`*.observed.csv`) and its `*.tsf` version. `confirm/` to `confirm5/` hold the prepared series of the five development tests. These are hourly load series derived from the public sources below; the preparation scripts are `experiments/aemo_training_prepare.py`, `opsd_convert.py`, `final_data_clocks.py` and `final_confirmation_setup.py`.

| Source | Where | Citation key |
|---|---|---|
| AEMO aggregated price and demand, monthly files, 2025 | https://www.nemweb.com.au/Reports/CURRENT/WebData/NEM/PRICEANDDEMAND/ | `aemo2025` |
| UCI ElectricityLoadDiagrams20112014 | https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014 (doi 10.24432/C58C86) | `trindade2015uci` |
| Open Power System Data, time series, version 2020-10-06 | https://data.open-power-system-data.org/time_series/2020-10-06 | `opsd2020data`, `wiese2019opsd` |
| Australian electricity demand (Monash archive, used in the development tests) | doi 10.5281/zenodo.4659727 | `godahewa2021ausdemand` |

**Before publishing this repository, check the terms of use of each source** and decide whether to ship the prepared files or only the download and preparation scripts. The licence of this repository's code does not cover the data.
