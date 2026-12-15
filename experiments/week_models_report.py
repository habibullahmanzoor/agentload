"""Score every fixed week-model candidate on test 4, seed 7, without selection."""
import argparse
import json
import numpy as np
import pandas as pd
import week_models as wm
import agentload_compact as six
import analyse_confirm5 as ac
import lgbm_correction_check as lc
import treecap_report as tc
import screen_v5 as sc
from screen_v5_round2 import residual


def main(local=False):
    ac.SEEDS = [7]
    cases = ac.load_dryrun()
    current = six.forecast(cases)[1]
    originals = lc.versions("test4", cases)
    references = {"frozen AgentLoad": current, **originals}
    references.update({n + " + correction": {k: residual(cases[k], p) for k, p in v.items()}
                       for n, v in originals.items()})
    rows, blocks, decisions = [], [], []
    candidates = {}
    out = wm.OUT
    variants = wm.VARIANTS
    if local:
        import local_week_models
        out = local_week_models.OUT
        variants = ("local",)
    for variant in variants:
        forecasts = {}
        for key, case in cases.items():
            dataset, horizon, period, seed = key
            if horizon != 168:
                continue
            suffix = "_earlier" if period == "p1" else "_later"
            frame = pd.read_csv(out / "test4" / f"{dataset}_168{suffix}_{variant}.csv",
                                parse_dates=["timestamp"])
            values = frame.rename(columns={"prediction": "pred_lgbm"})
            p = current[key].copy()
            p[case["test"]] = tc.series_values(values, case, case["test"]) / case["scale"][case["test"]]
            forecasts[key] = p
        candidates[variant] = forecasts
    if local:
        blend = {}
        for key, prediction in candidates["local"].items():
            dataset, horizon, period, seed = key
            case = cases[key]
            suffix = "_earlier" if period == "p1" else "_later"
            frame = pd.read_csv(wm.OUT / "test4" / f"{dataset}_168{suffix}_direct.csv", parse_dates=["timestamp"])
            values = frame.rename(columns={"prediction": "pred_lgbm"})
            global_prediction = tc.series_values(values, case, case["test"]) / case["scale"][case["test"]]
            blended = prediction.copy()
            blended[case["test"]] = (prediction[case["test"]] + global_prediction) / 2
            blend[key] = blended
        candidates["mean_local_global"] = blend
    else:
        candidates["mean_three"] = {k: np.mean([candidates[v][k] for v in wm.VARIANTS], axis=0)
                                      for k in candidates[wm.VARIANTS[0]]}
    for variant, forecasts in candidates.items():
        scores = {k: sc.nmae(cases[k], p) for k, p in forecasts.items()}
        for key, value in scores.items():
            blocks.append(dict(candidate=variant, dataset=key[0], period=key[2], nmae=value))
        for name, reference in references.items():
            for source in ("all", "AUS", "EUR", "UCI"):
                keys = [k for k in forecasts if source == "all" or k[0] == source]
                ratio = [scores[k] / sc.nmae(cases[k], reference[k]) for k in keys]
                change = 100 * (np.exp(np.log(ratio).mean()) - 1)
                rows.append(dict(candidate=variant, against=name, source=source, change_pct=change))
        group = pd.DataFrame([r for r in rows if r["candidate"] == variant])
        aggregate = group[group.source == "all"]
        sources = group[group.source != "all"]
        passed = bool((aggregate.change_pct <= -1).all() and (sources.change_pct <= 1).all())
        decisions.append(dict(candidate=variant, passed=passed))
    table = pd.DataFrame(rows)
    table.to_csv(out / "comparisons.csv", index=False)
    pd.DataFrame(blocks).to_csv(out / "block_scores.csv", index=False)
    (out / "decisions.json").write_text(json.dumps(dict(development_only=True, seed=7,
                                              test="test4", candidates=decisions), indent=2))
    print(table[table.source == "all"].pivot(index="candidate", columns="against", values="change_pct")
          .round(3).to_string(), flush=True)
    print(json.dumps(decisions), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    main(parser.parse_args().local)
