"""AgentLoad-6 (candidate): the v4 primary system with its forecaster pool cut from 14 to 6.

Everything else (horizon agents with their memories and messages, tool agents, supervisor, interval
agent) is unchanged. The six were chosen AFTER the post-hoc checks on tests 2 and 3, so only data not
used before can say how good it is (test 4).
"""
import agentload_v4 as v4

POOL = ["lgbm", "chronos", "long", "short", "seasonal", "nbeats"]
CORE = dict(v4.CORE["chronos"], pool=POOL)
assert set(POOL) <= set(v4.CORE["chronos"]["pool"]) and CORE["cross"] == "both" and not CORE["guard"]
load, intervals = v4.load, v4.intervals


def forecast(cases, core=None, tools=None, supervisor=v4.SUPERVISOR):
    return v4.forecast(cases, "chronos", core=core or CORE, tools=tools, supervisor=supervisor)
