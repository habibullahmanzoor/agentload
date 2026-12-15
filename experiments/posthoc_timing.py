"""Running cost of AgentLoad's combination layer (CPU) on the final-test records.

    python experiments/posthoc_timing.py
"""
from pathlib import Path
import json
import platform
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentload_compact as six  # noqa: E402
import agentload_v4 as v4  # noqa: E402
import screen_v5 as sc  # noqa: E402
from analyse_confirm import SEEDS  # noqa: E402
from confirm4_setup import CONFIRM4, FILES4  # noqa: E402

REPEATS = 5


def timed(function):
    function()  # warm-up: compiles
    out = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        function()
        out.append(time.perf_counter() - start)
    return float(np.median(out))


def main():
    cases = v4.load(CONFIRM4, FILES4, CONFIRM4 / "chronos", CONFIRM4 / "extra", seeds=SEEDS)
    rows = sum(len(c["y"]) for c in cases.values())  # every row is forecast once (calibration and test)
    plain = dict(pool=six.CORE["pool"], combiner="mlpoly", groups=["global"], residual=False, guard=False,
                 cross="none")
    points = six.forecast(cases)[1]
    seconds = {
        "AgentLoad point forecast (all modules)": timed(lambda: six.forecast(cases)),
        "AgentLoad ranges": timed(lambda: [v4.intervals(c, points[k]) for k, c in cases.items()]),
        "ML-Poly point forecast": timed(lambda: sc.Evaluator(cases).run(plain)),
    }
    result = dict(cpu=platform.processor(), forecasts=rows, repeats=REPEATS,
                  note="median of repeats; batch replay of stored forecasts; one process; includes scoring",
                  microseconds_per_forecast={k: 1e6 * v / rows for k, v in seconds.items()},
                  total_seconds=seconds)
    fits = {}
    for log in CONFIRM4.glob("*_*_*/console.log"):
        for name, value in re.findall(r"Fitted (\w+): ([\d.]+) s", log.read_text(errors="ignore")):
            fits.setdefault(name, []).append(float(value))
    result["neural_fit_seconds_median"] = {k: float(np.median(v)) for k, v in fits.items()}
    result["neural_fit_note"] = "from the final-test run: laptop GPU, 4 jobs in parallel, CPU turbo off"
    out = sc.ROOT / "results" / "v8_posthoc" / "timing.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
