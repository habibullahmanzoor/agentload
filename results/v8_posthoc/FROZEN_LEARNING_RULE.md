# Does learning during testing matter? — comparison and rule written before any result

Status: post-hoc, on used data (tests 1–3 = development, test 4 = final test). Official results unchanged.

## Compared
- **Normal AgentLoad** (6 forecasters): unchanged.
- **Frozen AgentLoad:** everything is identical up to the end of calibration. After that **no learned
  quantity changes**: no test-period outcome updates the horizon agent's weights and memories, the two ridge
  combiners, the supervisor's weights, the correction module's coefficients, or the interval module's error
  store and level. Messages that make temporary updates from stand-in outcomes are therefore inactive; the
  shorter horizon's (frozen) weights are still passed on.
- Fairness: frozen AgentLoad still receives **new inputs**. The forecasters are the same in both, and the
  correction module still reads the latest observed errors as its inputs (only its coefficients are fixed).
- Frozen ranges: for each series and target hour, the 90 % conformal quantile of the last (up to 56)
  calibration errors of that forecast.

## Measures and rule (same as the part-by-part check)
- nMAE: geometric-mean % change, frozen against normal (positive = learning helps).
  Interval (Winkler) score: the same.
- Learning **MATTERS** if the change is positive on at least **3 of 4** data sets and its mean over them is
  at least **+0.10 %**. The same rule is applied to each lead.
- Also reported: the final test alone; Diebold–Mariano tests per data set x source x lead (36 cells),
  Holm-corrected.
- Whatever the outcome, it is reported. If learning does not matter by this rule, it is not presented as a
  main strength.
