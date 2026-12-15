# AgentLoad: FIFTH test (frozen before any forecaster was run on these windows)

Written 29 November 2026. A local, hashed protocol; it is not publicly registered.

## Why testing was reopened
Test 4 was declared the last test. This test breaks that statement for stated reasons: a review before
submission found the test periods short (two of 90 days per source) and the statistical evidence at 168 h weak.
All five tests must be reported.

## History
Tests 1-4 are described in `results/v8_confirm/PREREGISTRATION_4.md`. After test 4, post-hoc checks were run
(`results/v8_posthoc/`): part-by-part and group checks, a stop-learning check, nine added combination rules,
reserve cost, sensitivity of fixed settings (tests 1-3 only) and running time. No setting was changed.

## Frozen system
AgentLoad exactly as in test 4: `experiments/agentload_compact.py` (six forecasters: LightGBM, Chronos-Bolt,
long-term, short-term, seasonal, N-BEATS). Forecaster training code unchanged. No change follows this test,
whatever the result. No further test follows.

## Data (`data/confirm5/confirm5_data.json`)
Seed 20261201, stated to the user before the draw; drawn once.
Four back-to-back 90-day test periods per source (p1 earliest), 90 calibration days and about 2 years of
training before each.
- Australia, the same five states: 4 consecutive periods drawn from the run of 10 periods that no earlier run
  had used for testing or calibration. Tests end 2005-02-10, 2005-05-11, 2005-08-09, 2005-11-07.
- UCI: MT_166, MT_202, MT_220, MT_230, MT_252, MT_271 (135 eligible, never drawn before). Tests end
  2014-04-05, 2014-07-04, 2014-10-02, 2014-12-31.
- European national loads (Open Power System Data 2020-10-06): Austria, Belgium, Switzerland, Germany, Greece,
  Hungary. Drawn from 10 eligible of the 13 whole countries not used in test 4 (Spain and Portugal excluded as
  before); same completeness rule as test 4. Tests end 2019-01-03, 2019-04-03, 2019-07-02, 2019-09-30.
  Clock UTC+1; missing hours outside test periods filled with past values (Greece 35 hours in 2015-2019; others none).

Known overlaps: some UCI and European calendar dates were tested before with other series; within this test,
each period is the calibration period of the next and later windows train on earlier test periods; each window
is trained and run separately, so no window sees its own future. Australia is the same five states in new
years. Austria was one of the two countries of the test-4 leakage test (no accuracy was computed there).

## Data fault found before any forecast was run
Tasmania has loads near zero or negative on 1 March 2005 (about 11 hours) and on 17 March 2005 (period p2).
The data are not edited and the primary results use all hours. Pre-set sensitivity, scoring only: the same
forecasts scored without any hour whose actual load is below 25 % of the series' training median (rule applied
to all data sets); nMAE comparisons and all point measures. MAPE of the affected block can be strongly inflated
in the primary table.

## Runs
Leads 1, 24, 168 h; seeds 7, 11, 23, 42, 101 (as in test 4); 180 training runs.
For training, the four periods are stored as two blocks of two (`early` = p1, p2; `late` = p3, p4), so the
training scripts of test 4 run unchanged.

## Pre-set criteria (`experiments/analyse_confirm5.py`, run once)
nMAE averaged over seeds per block (source x lead x period); geometric-mean ratios over blocks.
- **P1 (15 targets):** AgentLoad lower at 1, 24 and 168 h than ML-Poly, ML-Poly + residual, per-hour ML-Poly
  (all on exactly its six forecasters), the static ensemble and LightGBM alone.
- **P2 (27 targets):** lower at all three leads than each of the nine rules of `EXTRA_COMPARATORS_RULE.md`
  (BOA, fixed-share, DORM+; plain, + residual, per hour).
- **P3:** lower overall Winkler score than ML-Poly, ML-Poly + residual and the static ensemble, with the same
  per-hour adaptive conformal method.
- **P4:** lower overall reserve cost at r = 10 (`COST_RULE.md`) than each of the 14; r = 5 and 20, reserve and
  shortfall reported.
- "AgentLoad beats method M" is said only if it is lower at all three leads. Every failure is reported, and
  claims are reduced to match.
- DM tests (HLN correction, HAC within each period, Holm over the 9 source-by-lead cells of each comparison).
  Significance is reported; it is not part of P1 or P2.

## Secondary, pre-set
- All point measures (nMAE, nRMSE, MAPE, sMAPE, WAPE, MASE, daily-peak error, 95th-percentile error), bias,
  R2, coverage, width, Winkler, pinball.
- Results per period and for subsets: without UCI; Australia only; European loads only; UCI only.
- Chronos-Bolt alone and weekly naive.
- **Single parts** (the replacements of `JUSTIFICATION_RULE.md`) and **two building-block groups**
  (long-lead refinement = two ridge combiners + messages; classical family = long, short, seasonal), fixed now.
  The groups were first defined after seeing earlier single-part results; on this test they are pre-set.
  Reading rule: a part or group "helps" on this test (overall or at a lead) if removing or replacing it raises
  error by at least 0.10 % (geometric mean). DM counts reported. This is one test, so the earlier
  "3 of 4 data sets" rule does not apply.
- **Stop learning after calibration** (`FROZEN_LEARNING_RULE.md`): error and range score; positive change
  means learning helps; DM counts.

## Disclosures
- Chronos-Bolt: UCI was in the original Chronos training corpus (possible contamination); Spain is excluded
  for the same reason. What Chronos-Bolt itself saw of the other series is not verified.
- BOA had lower accuracy than ML-Poly in development and was not adopted then.
- The analysis code was run on test-4 data before freezing (`results/v9_dryrun`, not a result). It reproduced
  the stored test-4 values (block nMAE, nine rules, reserve cost, parts, groups, stop-learning) with
  difference 0.
- Leakage test of the new data path with AgentLoad and all 14 comparisons (`results/v9_leakcheck/`), run alone
  **before** this protocol was frozen and before any training. Nothing is run unless it passed.
  **Result (first and only attempt): passed** (countries Denmark and Italy; difference 0 for everything issued up
  to the cut, all 15 methods, all leads; all later forecasts changed).
- CPU turbo is off during the run (the user agreed) and restored afterwards; jobs may wait while the machine
  is hot; temperatures are logged. Neither changes what is computed.
- As found in test 4, the online weighting can amplify rounding differences, so results may differ slightly
  between machines or runs.
