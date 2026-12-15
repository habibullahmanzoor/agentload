"""Post-hoc check: the ORIGINAL LightGBM comparator without the loader's per-series constant."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentload_compact as six  # noqa: E402
import analyse_confirm5 as ac  # noqa: E402
import screen_v5 as sc  # noqa: E402
import refit_lgbm_report as r  # noqa: E402
from analyse_confirm3 import compare, line  # noqa: E402

for test in ("test4", "test5"):
    cases = ac.load_blocks() if test == "test5" else ac.load_dryrun()
    raw = {}
    for key, case in cases.items():
        d, h, period, _ = key
        folder, _, origin = r.source(test, period)
        p = case["X"]["lgbm"].copy()
        p[case["test"]] = r.lookup(folder / "extra" / f"{d}_{h:03d}{origin}.csv", case, original=True)
        raw[key] = p
    agent = six.forecast(cases)[1]
    score = lambda f: {k: sc.nmae(cases[k], f[k]) for k in cases}
    a, o, n = score(agent), score({k: c["X"]["lgbm"] for k, c in cases.items()}), score(raw)
    print("=====", test)
    print(line("original, no correction vs as used", compare(n, o)))
    print(line("AgentLoad vs original, no correction", compare(a, n)))
