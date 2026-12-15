# Part-by-part justification check of AgentLoad (6 forecasters) — rule written before any result

Status: **post-hoc, on used data**. All four data sets have been used to choose or test this design, so
this check shows whether a part's effect is CONSISTENT. It is not independent proof on new data.
The system, the official results and the frozen files are not changed.

## Data
Tests 1–4 (`results/v5_confirm`, `v6_confirm`, `v7_confirm`, `v8_confirm`), each 18 blocks
(3 sources x 3 leads x 2 windows, seeds averaged).

## Measure
Geometric-mean % change in nMAE when the part is removed or replaced (positive = the full system is
better). For the interval agent: the same for the Winkler score, with identical point forecasts.

## Rule (fixed by the user-approved plan)
- A part is **NEEDED** if the change is positive on at least **3 of the 4** data sets AND its mean over the
  4 data sets is at least **+0.10 %**.
- Otherwise it is **NEEDED ONLY AT** every lead (1, 24, 168 h) that passes the same rule by itself.
- Otherwise it is **NOT JUSTIFIED**.
- Parts with two replacements (horizon agent, supervisor) get a verdict only as good as the weaker one.
- Significance (reported, not part of the rule): Diebold–Mariano test per data set x source x lead
  (36 cells per comparison), Holm-corrected within the comparison.
- With three leads tested per part, a "needed only at" verdict is weaker evidence than "needed".

## Comparisons
| Part | Replaced by |
|---|---|
| Horizon agent | (a) equal average of the six forecasts; (b) LightGBM alone. Its output is replaced inside the full system (tools and supervisor stay). Messages cannot exist without it, so they are also off. |
| Horizon-agent memories (hour, day type, drift) | whole-history memory only |
| Messages between horizons | none |
| Correction tool | removed |
| Fast ridge tool (forgetting 0.998) | removed |
| Slow ridge tool (forgetting 0.999) | removed |
| Supervisor | (a) equal weights on the four options; (b) the horizon agent's forecast only |
| Interval agent (per-hour, updates with new errors) | calibration-error intervals: per series, calibration errors only, no new errors, no hour split (its confidence level still adapts) |
| Each of the six forecasters | removed |
