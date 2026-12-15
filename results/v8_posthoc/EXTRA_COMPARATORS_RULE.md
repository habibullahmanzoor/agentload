# Extra comparison methods (post-hoc): rules written before any result

Written 28 November 2026, after the fourth (final) test had been analysed and after a literature survey.
The user approved this run. It is **post-hoc**: it was not part of the pre-written protocol of the final test.

## Fixed
- AgentLoad (`experiments/agentload_compact.py`) is unchanged. No setting of it may change after this run.
- Data: the final-test runs only (`results/v8_confirm`), all 5 seeds. No forecaster is retrained.
- Every new method uses the same six forecasts, per series, the same calibration rows to start learning,
  the same delayed-feedback rule (an outcome is used once its target time <= issue time) and the same
  absolute-loss gradient trick as the ML-Poly comparisons.
- Ranges for every method come from the same interval function as in the final analysis.

## Methods: 3 rules x 3 forms = 9 (the forms mirror the three ML-Poly comparisons)
Rules:
1. **BOA** (Wintenberger 2017, fully adaptive). The code already in `screen_v5.py` (kind BOA). No settings.
2. **Fixed-share** (Herbster & Warmuth 1998; form in Devaine et al. 2013, Figure 2) with the gradient trick.
   Settings are chosen online as in Devaine et al., section 2.4: all grid members run side by side and, for each
   series, the forecast issued is that of the member with the smallest total absolute error on outcomes that
   have arrived. Grid: eta = 2^k, k = -2..14; alpha in {0.0001, 0.001, 0.01, 0.05, 0.1, 0.2}.
3. **DORM+** (Flaspohler et al. 2021), q = 2, no settings, with the "recent_g" hint: the latest observed
   gradient times the number of outcomes still pending, counting the current one. Our own implementation,
   checked by reading the authors' source (poold 0.0.5; not installed or run).

Forms: plain; plain + AgentLoad's residual correction function; one separate state per hour of day.

## History to disclose
BOA was tried once during development (older data and forecaster pool, `results/v5_dev/screen.log`) as a
replacement combiner. It had higher error than ML-Poly (+1.37 % without Chronos, +0.49 % with it) and was
not adopted. Fixed-share and DORM+ were never run before.

## Reading rule
- Report all 9, whatever the result. Run once. A re-run is allowed only to fix a code error found by the checks
  below; any such error and both results must be recorded.
- Primary measure: nMAE, geometric-mean change over blocks (data set x lead x window, seeds averaged).
- "AgentLoad beats method M" is said only if AgentLoad's nMAE is lower at all of 1 h, 24 h and 168 h.
- Also report: DM tests (HLN correction, Holm over the 9 data-set-by-lead cells of each method), all other
  point measures, Winkler score and coverage.
- The final test's pre-set result (15 of 15 targets) refers only to the five original comparisons and does not
  change. Any method that AgentLoad does not beat must be stated in the paper, and claims reduced to match.

## Checks (on artificial data, before the real run)
- Each fast implementation must match a separate plain-Python version.
- No-look-ahead: changing outcomes that have not arrived must not change earlier forecasts.
- Real run: AgentLoad and ML-Poly scores must reproduce the stored final-test values.
