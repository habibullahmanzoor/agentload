"""Offline AgentLoad point prototype with fixed day and week specialist blends."""
import numpy as np
from threadpoolctl import threadpool_limits
import agentload_week_specialist as week
import residual_pilot as day
import screen_v5 as sc


def forecast(cases, core=None, tools=None, supervisor=week.six.v4.SUPERVISOR):
    """Case X contains week_global/week_local at 168 h and day_anchor at 24 h.

    day_anchor is the raw periodically refitted LightGBM forecast, aligned and
    normalized to the same rows as the six base experts. Historical outcomes
    in each case are consumed only through the day learner's maturity masks.
    """
    _, outputs = week.forecast(cases, core=core, tools=tools, supervisor=supervisor)
    for key, case in cases.items():
        if key[1] != 24:
            continue
        anchor = np.asarray(case["X"]["day_anchor"], dtype=float)
        if anchor.shape != case["y"].shape or not np.isfinite(anchor).all():
            raise ValueError(f"Invalid day-ahead anchor for {key}")
        with threadpool_limits(limits=2):
            specialist, _ = day.predict(case, anchor)
        outputs[key] = (outputs[key] + specialist) / 2
    return {k: sc.nmae(cases[k], p) for k, p in outputs.items()}, outputs
