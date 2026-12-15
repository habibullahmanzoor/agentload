"""Replay the new specialists and final blend using audit-only source files."""
import importlib.util
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from leak_audit_models import CUTS, HOUR, MANIFEST, OUT, ROOT, record, rf
import confirmation_replay as replay
import residual_pilot as day
import week_models as week

FINAL = ROOT / "results/v20_confirmation"


def compare(name, source, period, cut, mode, case, baseline, changed):
    test = case["test"]
    stamps = pd.to_datetime(case["issue"][test], unit="h")
    status = record(name, source, period, cut, mode, stamps,
                    abs(baseline[test] - changed[test]), stamps <= cut)
    if status == "FAIL":
        raise SystemExit(2)


def aligned(frame, case, column):
    rows = case["test"]
    return replay.tc.series_values(frame.rename(columns={column: "pred_lgbm"}),
                                   case, rows) / case["scale"][rows]


def anchor_fit(frame, start, steps):
    frames, logs = [], []
    for fit in (start + rf.STEP * index for index in steps):
        first = rf.early_stopped(frame, fit)
        known = frame.target_timestamp <= fit
        issued = (frame.timestamp >= fit) & (frame.timestamp < fit + rf.STEP)
        model = rf.lgb.train(rf.ex.PARAMS, rf.lgb.Dataset(
            frame.loc[known, rf.COLUMNS], frame.loc[known, "target_norm"]),
            num_boost_round=first.best_iteration)
        output = frame.loc[issued, ["timestamp", "series_id"]].copy()
        output["prediction"] = model.predict(frame.loc[issued, rf.COLUMNS]) * frame.loc[issued, "series_scale"]
        frames.append(output)
        split = fit - rf.STOP_WINDOW
        valid = (frame.timestamp >= split) & (frame.timestamp < fit) & known
        train = (frame.timestamp < split) & (frame.target_timestamp <= split)
        logs.append(dict(fit=str(fit), train=str(frame.loc[train, "target_timestamp"].max()),
                         valid=str(frame.loc[valid, "target_timestamp"].max()),
                         full=str(frame.loc[known, "target_timestamp"].max())))
    return pd.concat(frames), logs


def week_fit(frame, start, local, steps):
    frame = week.enrich(frame)
    groups = [group.copy() for _, group in frame.groupby("series_id", observed=True)] if local else [frame]
    return pd.concat([week.fit_predict(group, start + rf.STEP * index, "direct")[0]
                      for group in groups for index in steps])


def planted_check(case, changed, cut, source, period):
    path = OUT / "residual_pilot_planted.py"
    code = (ROOT / "experiments/residual_pilot.py").read_text()
    code = code.replace('((case["target"] <= start) & (case["issue"] < start)\n'
                        '                 & (case["target"] > start - 2160))',
                        '(case["target"] > start - 2160)')
    code = code.replace('        assert case["target"][known].max() <= case["issue"][rows].min()\n', '')
    path.write_text(code)
    spec = importlib.util.spec_from_file_location("residual_pilot_planted", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with threadpool_limits(limits=2):
        baseline, _ = module.predict(case, case["X"]["day_anchor"])
        prediction, logs = module.predict(changed, case["X"]["day_anchor"])
    assert any(row["last_target"] > row["issue"] for row in logs)
    early = case["test"] & (case["issue"] <= cut.value // HOUR)
    difference = abs(baseline - prediction)
    flagged = bool(np.max(difference[early]) >= 1e-9)
    (OUT / "planted_control.json").write_text(json.dumps(dict(
        source=source, period=period, cut=str(cut), flagged=flagged,
        compared=int(early.sum()), maximum=float(np.max(difference[early])),
        first_difference=str(pd.to_datetime(case["issue"][early & (difference >= 1e-9)].min(), unit="h"))
        if flagged else None), indent=2))


def main():
    replay.verify_frozen_sources()
    saved = pd.read_csv(FINAL / "point_summary/prototype_forecasts.csv.gz")
    saved = saved[saved.seed.eq(7)]
    for (source, period), cuts in CUTS.items():
        entry = next(p for p in MANIFEST["periods"] if p["name"] == period)
        manifest = dict(MANIFEST, files={source: MANIFEST["files"][source]}, periods=[entry], seeds=[7])
        try:
            cases = replay.load_cases(manifest)
        except KeyError:
            raise
        original, _ = replay.predictions(manifest, cases)
        for cut in map(pd.Timestamp, cuts):
            for mode in ("a", "b", "d"):
                path = OUT / "data" / f"{source}_{period}_{cut:%Y%m%d_%H}_{mode}.tsf"
                updated = {k: dict(c, X=dict(c["X"])) for k, c in cases.items()}
                for key, case in updated.items():
                    horizon = key[1]
                    run = FINAL / period / f"{source}_{horizon:03}_7"
                    prepared, start = rf.prepare(run, source, str(path), MANIFEST["files"][source][1])
                    targets = case["y"].copy()
                    changed = case["target"] > cut.value // HOUR
                    if mode == "d":
                        changed = ((case["target"] >= cut.value // HOUR - 24)
                                   & (case["target"] < cut.value // HOUR))
                    config = rf.sim.SimulationConfig(data_path=str(path),
                        n_series=MANIFEST["files"][source][1], window_end="2100-01-01")
                    raw = rf.sim.load_real_electricity_dataset(config)
                    raw["hour"] = raw.timestamp.astype("datetime64[ns]").astype("int64") // HOUR
                    lookup = raw.set_index(["hour", "series_id"]).load
                    targets[changed] = lookup.reindex(pd.MultiIndex.from_arrays(
                        [case["target"][changed], case["series"][changed]])).to_numpy() / case["scale"][changed]
                    assert np.isfinite(targets).all()
                    case["y"] = targets
                    boundary = start + rf.STEP
                    steps = (0, 1) if cut + pd.Timedelta(hours=1) == boundary and mode != "b" else (0,)
                    issued = case["test"] & (case["issue"] < (start + rf.STEP * len(steps)).value // HOUR)
                    scoped = dict(case, test=issued)
                    from thermal import wait_until_cool
                    wait_until_cool(f"{source} {period} {horizon}h {mode}")
                    if horizon == 24:
                        frame, logs = anchor_fit(prepared, start, steps)
                        anchor = case["X"]["day_anchor"].copy()
                        anchor[issued] = aligned(frame, scoped, "prediction")
                        compare("24h anchor", source, period, cut, mode, scoped,
                                case["X"]["day_anchor"], anchor)
                        if mode == "a" and not (OUT / "planted_control.json").exists():
                            planted_check(cases[key], case, cut, source, period)
                        with threadpool_limits(limits=2):
                            baseline, _ = day.predict(cases[key], case["X"]["day_anchor"])
                            prediction, day_logs = day.predict(case, anchor)
                        compare("24h learner (recomputed anchor)", source, period, cut, mode, scoped, baseline, prediction)
                        case["X"]["day_anchor"] = anchor
                        (OUT / f"fits_{source}_{period}_{cut:%Y%m%d_%H}_{mode}.json").write_text(
                            json.dumps(dict(anchor=logs, day=day_logs), indent=2))
                    if horizon == 168:
                        for local, name in ((False, "week_global"), (True, "week_local")):
                            frame = week_fit(prepared, start, local, steps)
                            prediction = case["X"][name].copy()
                            prediction[issued] = aligned(frame, scoped, "prediction")
                            compare(name, source, period, cut, mode, scoped, case["X"][name], prediction)
                            case["X"][name] = prediction
                _, prediction = replay.prototype.forecast(updated)
                for key, case in updated.items():
                    horizon = key[1]
                    rows = saved[(saved.dataset == source) & (saved.period == period) & (saved.horizon == horizon)]
                    baseline = original[key].copy()
                    labels = pd.MultiIndex.from_arrays([case["issue"][case["test"]], case["series"][case["test"]]])
                    baseline[case["test"]] = rows.set_index(["issue_hour", "series"]).prediction_normalized.reindex(labels)
                    assert np.isfinite(baseline).all()
                    if horizon != 1:
                        start = pd.to_datetime(case["issue"][case["test"]].min(), unit="h")
                        steps = 2 if cut + pd.Timedelta(hours=1) == start + rf.STEP and mode != "b" else 1
                        scope = case["test"] & (case["issue"] < (start + rf.STEP * steps).value // HOUR)
                        compare(f"blend {horizon}h", source, period, cut, mode,
                                dict(case, test=scope), baseline, prediction[key])
    replay.verify_frozen_sources()


if __name__ == "__main__":
    main()
