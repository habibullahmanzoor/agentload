"""One exploratory test-4 pilot. See results/v13_residual_pilot/PILOT_RULE.md."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentload_compact as six
import analyse_confirm5 as ac
import lgbm_correction_check as lc
import screen_v5 as sc
import treecap_report as tc
from screen_v5_round2 import residual
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

OUT = sc.ROOT / "results" / "v13_residual_pilot"


def predict(case, anchor):
    """Batch calibration initialization, followed by weekly fits on matured labels."""
    features = np.column_stack([anchor, *[case["X"][n] - anchor for n in six.POOL]])
    assert np.isfinite(features).all()
    result = anchor.copy()
    test_times = np.unique(case["issue"][case["test"]])
    fit_log = []
    for start in test_times[::168]:
        known = ((case["target"] <= start) & (case["issue"] < start)
                 & (case["target"] > start - 2160))
        rows = case["test"] & (case["issue"] >= start) & (case["issue"] < start + 168)
        assert known.sum() >= 192
        assert case["target"][known].max() <= case["issue"][rows].min()
        model = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=60, max_leaf_nodes=7,
            min_samples_leaf=96, learning_rate=0.05, l2_regularization=10,
            random_state=7, early_stopping=False)
        model.fit(features[known], case["y"][known] - anchor[known])
        result[rows] += model.predict(features[rows])
        fit_log.append(dict(issue=int(start), last_target=int(case["target"][known].max()),
                            training_rows=int(known.sum()), issued_rows=int(rows.sum())))
    assert np.isfinite(result).all()
    return result, fit_log


def main():
    ac.SEEDS = [7]
    cases = ac.load_dryrun()
    print(f"Loaded {len(cases)} test-4 cases, seed 7", flush=True)
    current = six.forecast(cases)[1]
    versions = tc.new_versions("test4", cases, lc.versions("test4", cases))
    references = {"frozen AgentLoad": current, **versions}
    references.update({n + " + correction": {k: residual(cases[k], p) for k, p in v.items()}
                       for n, v in versions.items()})
    candidate = dict(current)
    audit = []
    for key, case in cases.items():
        if key[1] == 1:
            continue
        candidate[key], fits = predict(case, versions["refit, raw"][key])
        audit.extend(dict(dataset=key[0], horizon=key[1], period=key[2], **f) for f in fits)
        rows = case["test"]
        pd.DataFrame(dict(issue=case["issue"][rows], target_time=case["target"][rows],
                          series=case["series"][rows], actual=case["y"][rows],
                          prediction=candidate[key][rows])).to_csv(
                              OUT / ("_".join(map(str, key)) + ".csv"), index=False)
        print(f"Completed {key}", flush=True)
    scores = {k: sc.nmae(cases[k], p) for k, p in candidate.items()}
    rows = []
    for name, predictions in references.items():
        baseline = {k: sc.nmae(cases[k], p) for k, p in predictions.items()}
        overall, per, _, _ = sc.change(scores, baseline)
        rows.append(dict(against=name, source="all", overall=overall,
                         **{f"h{h}": per[h] for h in sc.HORIZONS}))
        for dataset in sorted({k[0] for k in cases}):
            select = lambda values: {k: v for k, v in values.items() if k[0] == dataset}
            overall, per, _, _ = sc.change(select(scores), select(baseline))
            rows.append(dict(against=name, source=dataset, overall=overall,
                             **{f"h{h}": per[h] for h in sc.HORIZONS}))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "comparisons.csv", index=False)
    pd.DataFrame(audit).to_csv(OUT / "arrival_audit.csv", index=False)
    aggregate = table[table.source == "all"]
    cells = table[(table.against == "frozen AgentLoad") & (table.source != "all")]
    passed = bool((aggregate[["h24", "h168"]] <= -1).all().all()
                  and (cells[["h24", "h168"]] <= 1).all().all())
    (OUT / "decision.json").write_text(json.dumps(dict(development_only=True, passed=passed,
                                                       seed=7, test="test4"), indent=2))
    print(table.round(3).to_string(index=False), flush=True)
    print(f"Development advancement rule passed: {passed}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
