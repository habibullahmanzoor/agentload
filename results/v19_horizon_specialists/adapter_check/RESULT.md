The historical adapter check fails the aggregate three-horizon nMAE criterion.

Each comparison averages seeds within a source/horizon/period block, then uses the geometric mean of block error ratios. Negative changes favor AgentLoad. Statistical significance is assessed separately.

| Horizon | Limiting benchmark | AgentLoad error change | All benchmarks beaten |
|---|---|---:|---|
| 1 h | original panel / ML-Poly+residual | -1.796% | True |
| 24 h | refit, raw + correction | -0.245% | True |
| 168 h | original, raw + correction | +7.022% | False |

There are 4 unfavorable or tied source/horizon/benchmark comparisons and 4 unfavorable or tied individual block comparisons. All are retained in `source_losses.csv` and `period_losses.csv`. Aggregate success does not establish dominance for every source or situation.

| Horizon | Mean nMAE | Interval coverage |
|---|---:|---:|
| 1 h | 0.732 | 90.147% |
| 24 h | 2.063 | 89.807% |
| 168 h | 3.300 | 86.729% |

These metric levels are arithmetic block means. The primary comparison above uses geometric error ratios. Intervals use the unchanged procedure and the documented calibration initialization. Interval coverage is measured against a nominal 90% target.

Secondary reports contain 0 non-finite metric cells and 0 non-finite cost cells. No secondary measure was used to change the model.

This adapter check uses previously examined development data and supplies no independent confirmation evidence. Foundation-model overlap on historical UCI/European sources and actual data publication delays remain unresolved. UCI retains its published daylight-saving conventions.
