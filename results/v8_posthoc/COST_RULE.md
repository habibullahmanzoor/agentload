# Practical-value measure: fixed before any cost value was computed

Written 28 November 2026. Post-hoc for the final test (test 4); to be pre-set for any later test.

Use case: an operator schedules the point forecast and holds upward reserve up to the upper range limit.

Per test hour:
- **reserve held** = upper limit - point forecast (not below 0);
- **shortfall** = max(actual - upper limit, 0).

Measures per block (data set x horizon x window, seeds averaged), relative to the series' training median:
1. mean reserve held;
2. mean shortfall, and the share of hours with a shortfall;
3. **reserve cost** = reserve + r x shortfall, for r = 5, 10 and 20 (a unit of unserved shortfall costs r times
   a unit of reserve). No money prices are assumed. All three values of r are reported.

Also, in physical units per data source (MW or kW): the mean absolute error of each method per series, and the
reduction by AgentLoad.

All methods use the same range method. Comparisons: geometric-mean ratios over blocks, per horizon and overall.
Report every method and every r, whatever the result.

Limits to state: only upward reserve; a simple linear cost; ranges target 90 % two-sided coverage, so the upper
limit is a 95 % limit; this is not a unit-commitment or market study.
