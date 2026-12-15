# Combined three-horizon prototype

This successor is selected from development results on already examined tests.
It is not a new confirmation. Every earlier candidate and failure is retained.

1 h: original frozen AgentLoad output.
24 h: equal average of original AgentLoad and the fixed v13/v18 residual learner,
anchored to raw LightGBM refitted every 30 days. The fixed half option is preferred
when both v18 day candidates pass, as written before the five-seed results.
168 h: half original AgentLoad, one quarter direct global LightGBM, one quarter
direct per-series LightGBM, exactly as in v17. Both new week models refit every
30 days. Original AgentLoad remains a self-contained expert, including its
original internal messages. Final day outputs are not substituted into that expert.

Evaluate all five seeds on every historical test and retain every source, period,
horizon and comparator. Compare all 14 original methods, plus the eight stronger
LightGBM variants on tests 4 and 5. Historical GEF weather disclosures apply.
The prototype has a development pass only if aggregate nMAE is lower at each of
the three horizons against each benchmark. Original AgentLoad is a control with
identical 1 h outputs, not an additional hour-ahead win requirement.

No point or interval settings are tuned on a future confirmation. Clean data
provenance, fixed selection/handling rules and a frozen final-test protocol are
required before any successor confirmation claim. The v17 interval check covers
the week branch and original day branch. New day intervals require assessment.
