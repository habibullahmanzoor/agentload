"""AgentLoad (v2): the frozen multi-agent design.

Agents
  * expert agents      forecasters fitted offline (classical, neural, the rule-based
                       controller of the first AgentLoad, and naive references)
  * horizon agents     one per lead (1, 24, 168 h): per-series, per-hour online
                       aggregation of the experts, protected by an anchor guard, with
                       early feedback messages from the next shorter-lead agent
  * tool agents        the horizon-agent output, a residual-correction agent, and two
                       online LAD-ridge combiners
  * supervisor agent   learns, from matured outcomes only, how much to trust each tool
  * interval agent     per-hour adaptive conformal intervals
Both variants were selected on development data only (screen_v5, screen_v5_round2).
"""
from pathlib import Path

import numpy as np

import screen_v5 as sc
from screen_v5_round2 import TOOLSETS, Tools

CORE = {
    "clean": dict(pool=[*sc.V4_STREAMS, *sc.NAIVE], combiner="mlpoly", groups=["global", "hour"],
                  residual=False, guard=True, cross="pseudo"),
    "chronos": dict(pool=[*sc.V4_STREAMS, *sc.NAIVE, "chronos"], combiner="mlpoly", groups=list(sc.GROUPS),
                    residual=False, guard=False, cross="both"),
}
TOOLS = TOOLSETS["core+residual+ridge"]
SUPERVISOR = "mlpoly_hour"
INTERVAL_MODE = 2  # aci_hour


def configure(records_dir, data_files, chronos_dir):
    """Point the shared loader at a record set. data_files: {dataset: (path under data/, n_series)}."""
    sc.V4 = Path(records_dir)
    sc.OUT = Path(chronos_dir)
    sc.DATASETS.clear()
    sc.DATASETS.update({d: (f, n, None, None) for d, (f, n) in data_files.items()})
    sc.Raw.cache.clear()


def forecast(cases, variant="clean", core=None, tools=None, supervisor=SUPERVISOR):
    """Final AgentLoad point forecasts (scaled units) and scores for every case."""
    runner = Tools(cases)
    return runner.run(core or CORE[variant], tools or TOOLS, supervisor)


def intervals(case, point):
    return sc.aci(point, case["y"], case["issue"], case["target"], case["release"], case["series"],
                  case["context"]["hour"], case["test"], INTERVAL_MODE)
