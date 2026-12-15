# Sensitivity of AgentLoad's fixed numbers: rules written before any result

Written 28 November 2026.

- Data: development data only, tests 1-3. The final test is not used.
- One number changed at a time; everything else as in `agentload_compact.py`.
- **AgentLoad is not changed, whatever the result.** A setting that looks better is reported, not adopted.
- Changes are "half" and "double":
  - forgetting factors: 1 - factor halved and doubled (double / half the memory length);
  - other constants: x 0.5 and x 2;
  - drift threshold 1.35: x 0.8 and x 1.2 (halving would flag almost everything as drift).
- Point-forecast constants: correction (forgetting 0.998, robust threshold 0.05, prior 0.01, size limit 0.5),
  fast ridge (forgetting 0.998, penalty 1), slow ridge (forgetting 0.999, penalty 10), ridge residual floor
  0.02, drift threshold.
- Range constants: errors kept per hour (56), fallback window (672), level step (0.005), minimum errors per
  hour (20).
- Check: with unchanged values the parameterised code must reproduce AgentLoad exactly (difference 0).
- Report: change in nMAE (point constants) or Winkler score and coverage (range constants) against AgentLoad,
  geometric mean over blocks, per horizon and overall, plus the range over the three tests.
