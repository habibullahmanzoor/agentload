"""AgentLoad v3: v2 plus the experts adopted in the single improvement round (round 3).

clean:   v2 clean pool + global LightGBM + holiday-aware naive expert
chronos: v2 chronos pool + global LightGBM
Core, messages, guard, tools, supervisor and intervals are exactly those of v2.
"""
from pathlib import Path

import screen_v5 as sc
import agentload_v2 as v2
from screen_v5_round3 import attach_extra

CORE = {
    "clean": dict(v2.CORE["clean"], pool=[*v2.CORE["clean"]["pool"], "lgbm", "nv_holiday"]),
    "chronos": dict(v2.CORE["chronos"], pool=[*v2.CORE["chronos"]["pool"], "lgbm"]),
}
TOOLS, SUPERVISOR = v2.TOOLS, v2.SUPERVISOR
intervals = v2.intervals


def load(records, data_files, chronos_dir, extra_dir, seeds, horizons=(1, 24, 168), origins=("", "_earlier")):
    v2.configure(records, data_files, chronos_dir)
    cases = {}
    for d in data_files:
        for h in horizons:
            for o in origins:
                for s in seeds:
                    case = sc.load_case(d, h, o, s)
                    cases[(d, h, o, s)] = attach_extra(case, Path(records), Path(extra_dir), d, h, o, s)
    return cases


def forecast(cases, variant="clean", core=None, tools=None, supervisor=SUPERVISOR):
    return v2.Tools(cases).run(core or CORE[variant], tools or TOOLS, supervisor)
