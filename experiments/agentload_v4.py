"""AgentLoad v4 (final): v3 without the five naive-variant experts and without the anchor guard.

PRIMARY variant "chronos" (with the Chronos-Bolt expert); SECONDARY "clean" (without it).
Everything else (agents, messages, tools, supervisor, per-hour conformal intervals) is v3.
Both removals were chosen by the rule in screen_v5_round4.py on used data only.
"""
import agentload_v3 as al
import screen_v5 as sc

CORE = {variant: dict(al.CORE[variant], pool=[n for n in al.CORE[variant]["pool"] if n not in sc.NAIVE],
                      guard=False) for variant in ("chronos", "clean")}
PRIMARY = "chronos"
TOOLS, SUPERVISOR = al.TOOLS, al.SUPERVISOR
load, intervals = al.load, al.intervals


def forecast(cases, variant=PRIMARY, core=None, tools=None, supervisor=SUPERVISOR):
    return al.forecast(cases, variant, core=core or CORE[variant], tools=tools or TOOLS, supervisor=supervisor)
