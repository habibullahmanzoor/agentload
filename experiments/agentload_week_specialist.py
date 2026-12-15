"""AgentLoad point-forecast prototype with a fixed week-ahead specialist blend.

At 168 h, case['X'] supplies normalized full-length week_global and week_local
forecasts. Training and issue-time data preparation live in week_models.py and
local_week_models.py. Forecast initialization for intervals requires separate
assessment. This module's return convention matches agentload_compact.forecast.
"""
import numpy as np
import agentload_compact as six
import screen_v5 as sc


def combine(cases, original, specialists):
    """Combine issued point forecasts with equal, fixed weights at 168 h."""
    outputs = dict(original)
    for key, case in cases.items():
        if key[1] != 168:
            continue
        specialist = np.asarray(specialists[key], dtype=float)
        if specialist.shape != original[key].shape or not np.isfinite(specialist).all():
            raise ValueError(f"Invalid week-ahead specialist forecasts for {key}")
        outputs[key] = (original[key] + specialist) / 2
    return outputs


def forecast(cases, core=None, tools=None, supervisor=six.v4.SUPERVISOR):
    """Run the six-expert chain, then combine its 168 h output with specialists."""
    _, original = six.forecast(cases, core=core, tools=tools, supervisor=supervisor)
    specialists = {}
    for key, case in cases.items():
        if key[1] != 168:
            continue
        global_forecast = np.asarray(case["X"]["week_global"], dtype=float)
        local_forecast = np.asarray(case["X"]["week_local"], dtype=float)
        if global_forecast.shape != case["y"].shape or local_forecast.shape != case["y"].shape:
            raise ValueError(f"Specialist forecast dimensions differ from case rows for {key}")
        if not np.isfinite(global_forecast).all() or not np.isfinite(local_forecast).all():
            raise ValueError(f"Non-finite specialist forecast for {key}")
        specialists[key] = (global_forecast + local_forecast) / 2
    outputs = combine(cases, original, specialists)
    return {k: sc.nmae(cases[k], p) for k, p in outputs.items()}, outputs
