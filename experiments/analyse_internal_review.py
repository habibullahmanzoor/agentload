"""Generate all paper-facing statistics from the timestamped review run."""
from collections import deque
from pathlib import Path
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
import platform
import subprocess

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.linear_model import Ridge


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "internal_review"
NEURAL = ["ann", "cnn", "rnn", "lstm", "dlinear", "nbeats", "patchtst"]
ALPHA = 0.10
KEYS = ["timestamp", "target_timestamp", "series_id"]


def qabs(errors, probability=0.90):
    rank = min(len(errors), max(1, math.ceil((len(errors) + 1) * probability)))
    return float(np.partition(errors, rank - 1)[rank - 1])


def level_bounds(y_cal, p_cal, p_test, cal_id, test_id):
    errors = np.abs(y_cal - p_cal)
    widths = {i: qabs(errors[cal_id == i]) for i in np.unique(cal_id)}
    radius = np.array([widths[i] if i in widths else qabs(errors) for i in test_id])
    return p_test - radius, p_test + radius


def opera_predictions(cal, test, columns, rscript, case_dir):
    if len(columns) == 1:
        return test[columns[0]].to_numpy()
    event_rows = pd.concat([cal, test], ignore_index=True).sort_values(
        ["target_timestamp", "series_id"], kind="stable"
    )
    event_matrix = event_rows[["target", *columns]].div(event_rows["series_scale"], axis=0)
    event_file = case_dir / "opera_events.csv"
    weights_file = case_dir / "opera_event_weights.csv"
    event_matrix.to_csv(event_file, index=False)
    with (case_dir / "opera.log").open("w", encoding="utf-8") as log:
        subprocess.run([rscript, str(ROOT / "experiments" / "opera_delayed.R"), str(event_file), str(weights_file)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    weights = np.loadtxt(weights_file, delimiter=",", ndmin=2)
    assert weights.shape == (len(event_rows) + 1, len(columns))
    assert np.allclose(weights.sum(axis=1), 1)
    loss = event_matrix.iloc[:, 1:].to_numpy() - event_matrix.iloc[:, :1].to_numpy()
    log_weight = -np.cumsum(np.abs(loss), axis=0)
    log_weight -= log_weight.max(axis=1, keepdims=True)
    check = np.exp(log_weight)
    check /= check.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(weights[1:], check, atol=1e-9)
    available = np.searchsorted(event_rows["target_timestamp"].to_numpy(), test["timestamp"].to_numpy(), side="right")
    return np.sum(test[columns].to_numpy() * weights[available], axis=1)


def delayed_intervals(cal, test, ensemble, boot_cal, boot_test):
    target = test["target"].to_numpy()
    series = test["series_id"].to_numpy()
    issue = test["timestamp"].to_numpy()
    target_time = test["target_timestamp"].to_numpy()
    order = np.argsort(target_time, kind="stable")
    scale = test["series_scale"].to_numpy()
    cal_norm = (cal["target"] - cal["pred_ensemble"]).abs() / cal["series_scale"]
    cal_series = cal["series_id"].to_numpy()
    scores = {sid: cal_norm[cal_series == sid].to_numpy() for sid in np.unique(series)}
    miss_rate = {sid: ALPHA for sid in scores}
    aci = np.empty((len(test), 2))
    enbpi = np.empty_like(aci)
    residuals = {
        sid: deque(boot_cal.loc[boot_cal["series_id"] == sid, "residual"].to_numpy()[-200:], maxlen=200)
        for sid in scores
    }
    released = 0
    for idx, sid in enumerate(series):
        while released < len(order) and target_time[order[released]] <= issue[idx]:
            j = order[released]
            group = series[j]
            missed = float(not (aci[j, 0] <= target[j] <= aci[j, 1]))
            miss_rate[group] = np.clip(miss_rate[group] + 0.005 * (ALPHA - missed), 0.01, 0.50)
            residuals[group].append((target[j] - boot_test[j]) / scale[j])
            released += 1
        radius = scale[idx] * qabs(scores[sid], 1 - miss_rate[sid])
        aci[idx] = (ensemble[idx] - radius, ensemble[idx] + radius)
        lo, hi = np.quantile(residuals[sid], [ALPHA / 2, 1 - ALPHA / 2])
        enbpi[idx] = (boot_test[idx] + scale[idx] * lo, boot_test[idx] + scale[idx] * hi)
    return aci, enbpi


def bootstrap_ridge(fit, recent_cal, test, columns):
    rng = np.random.default_rng(7)
    to_scaled = lambda frame: frame[columns].div(frame["series_scale"], axis=0).to_numpy()
    x, xc, xt = map(to_scaled, (fit, recent_cal, test))
    y = (fit["target"] / fit["series_scale"]).to_numpy()
    oob_sum = np.zeros(len(fit))
    oob_n = np.zeros(len(fit))
    boot_cal = np.zeros(len(recent_cal))
    boot_test = np.zeros(len(test))
    n_models = 30
    for _ in range(n_models):
        rows = rng.integers(len(fit), size=len(fit))
        model = Ridge(alpha=1.0).fit(x[rows], y[rows])
        oob = np.setdiff1d(np.arange(len(fit)), rows)
        oob_sum[oob] += model.predict(x[oob])
        oob_n[oob] += 1
        boot_cal += model.predict(xc) / n_models
        boot_test += model.predict(xt) / n_models
    valid = oob_n > 0
    early = fit.loc[valid, ["series_id", "target_timestamp"]].copy()
    early["residual"] = y[valid] - oob_sum[valid] / oob_n[valid]
    late = recent_cal[["series_id", "target_timestamp"]].copy()
    late["residual"] = (recent_cal["target"] / recent_cal["series_scale"]).to_numpy() - boot_cal
    residuals = pd.concat([early, late]).sort_values(["target_timestamp", "series_id"], kind="stable")
    return residuals, boot_test * test["series_scale"].to_numpy()


def score_rows(frame, metadata):
    y = frame["target"].to_numpy()
    scale = frame["series_scale"].to_numpy()
    rows = []
    for model, pred, lo, hi in metadata:
        pred, lo, hi = map(np.asarray, (pred, lo, hi))
        loss = np.abs(y - pred)
        covered = np.where(np.isfinite(lo) & np.isfinite(hi), (lo <= y) & (y <= hi), np.nan)
        width = hi - lo
        winkler = width + 2 / ALPHA * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
        metrics = pd.DataFrame({
            "n": 1,
            "mape": 100 * loss / np.maximum(np.abs(y), 10.0),
            "coverage": covered.astype(float),
            "nwidth": 100 * width / scale,
            "winkler": 100 * winkler / scale,
        })
        groups = {"all": np.ones(len(frame), dtype=bool)}
        for regime in ("low", "moderate", "high"):
            groups[regime] = frame["drift_regime"].eq(regime).to_numpy()
        for group, mask in groups.items():
            if np.any(mask):
                value = metrics.loc[mask].mean().to_dict()
                value["n"] = int(mask.sum())
                rows.append(dict(model=model, regime=group, **value))
    return rows


def assert_feedback_clock(test, horizon):
    assert ((test["target_timestamp"] - test["timestamp"]).dt.total_seconds() == horizon * 3600).all()
    available = np.searchsorted(np.sort(test["target_timestamp"].to_numpy()), test["timestamp"].to_numpy(), side="right")
    np.testing.assert_array_equal(test["feedback_released"], available)
    np.testing.assert_allclose(test.filter(regex="^rule_weight_").sum(axis=1), 1)
    before = available == 0
    np.testing.assert_allclose(test.loc[before, "pred_agent_rule"], test.loc[before, "pred_agent_frozen_rule"])
    np.testing.assert_allclose(test.loc[before, "pred_agent"], test.loc[before, "pred_agent_frozen_meta"])


def analyse_case(case, rscript):
    dataset, lead, seed, *period = case.name.split("_")
    horizon = int(lead)
    cal = pd.read_csv(case / "calibration_records.csv", parse_dates=KEYS[:2]).sort_values(KEYS).reset_index(drop=True)
    test = pd.read_csv(case / "forecast_records.csv", parse_dates=KEYS[:2]).sort_values(KEYS).reset_index(drop=True)
    selection = pd.read_csv(case / "meta_agent_oof_predictions.csv", parse_dates=KEYS[:2]).sort_values(KEYS)
    selection = selection.merge(cal[[*KEYS, "series_scale"]], on=KEYS, validate="one_to_one")
    summary = json.loads((case / "run_summary.json").read_text())
    diag = summary["meta_agent_diagnostics"]
    assert cal["target_timestamp"].max() <= test["timestamp"].min()
    assert_feedback_clock(test, horizon)
    candidates = list(dict.fromkeys([*diag["candidate_names_selected"], diag["static_anchor_name"]]))
    columns = [f"pred_{name}" for name in candidates if name]
    for column in test.filter(regex="^matched_pred_"):
        test[column.removeprefix("matched_")] = test[column]
    test["pred_rule_agent"] = test["pred_agent_rule"]
    timestamps = selection["timestamp"].unique()
    cut = timestamps[int(len(timestamps) * 0.67)]
    fit = selection.loc[(selection["timestamp"] < cut) & (selection["target_timestamp"] <= cut)]
    late = selection.loc[selection["timestamp"] >= cut]
    assert len(fit) > 0 and len(late) > 0
    x = fit[columns].div(fit["series_scale"], axis=0)
    y = fit["target"].to_numpy()
    ridge = Ridge(alpha=1.0).fit(x, y / fit["series_scale"].to_numpy())
    selected = min(columns, key=lambda col: np.mean(np.abs(y - fit[col]) / np.maximum(np.abs(y), 10.0)))
    test_scale = test["series_scale"].to_numpy()
    late_scale = late["series_scale"].to_numpy()
    ridge_test = ridge.predict(test[columns].div(test_scale, axis=0)) * test_scale
    ridge_cal = ridge.predict(late[columns].div(late_scale, axis=0)) * late_scale
    ensemble = test["pred_ensemble"].to_numpy()
    opera = opera_predictions(selection, test, columns, rscript, case)
    boot_cal, boot_test = bootstrap_ridge(fit, late, test, columns)
    aci, enbpi = delayed_intervals(cal, test, ensemble, boot_cal, boot_test)
    neural = min(NEURAL, key=lambda name: np.mean(
        np.abs(cal["target"] - cal[f"pred_{name}"]) / np.maximum(np.abs(cal["target"]), 10.0)
    ))
    models = []
    for name, suffix in [("agent", ""), ("rule", "_rule"), ("gate", "_gate"),
                         ("frozen_rule", "_frozen_rule"), ("no_floor", "_no_floor_rule"),
                         ("frozen_meta", "_frozen_meta")]:
        models.append((name, *(test[f"{col}_agent{suffix}"].to_numpy() for col in ("pred", "lower", "upper"))))
    for name, truth, cal_pred, tst_pred, given_cal in [
        ("ensemble", cal["target"], cal["pred_ensemble"], ensemble, cal),
        ("neural", cal["target"], cal[f"pred_{neural}"], test[f"pred_{neural}"], cal),
        ("ridge", late["target"], ridge_cal, ridge_test, late),
        ("selector", late["target"], late[selected], test[selected], late),
    ]:
        bounds = level_bounds(truth.to_numpy(), np.asarray(cal_pred), np.asarray(tst_pred),
                              given_cal["series_id"].to_numpy(), test["series_id"].to_numpy())
        models.append((name, tst_pred, *bounds))
    models.extend([("opera", opera, np.full(len(test), np.nan), np.full(len(test), np.nan)),
                   ("aci", ensemble, *aci.T), ("enbpi", boot_test, *enbpi.T)])
    stats = score_rows(test, models)
    for model, pred, lo, hi in models:
        test[f"eval_{model}"] = pred
        test[f"eval_lo_{model}"] = lo
        test[f"eval_hi_{model}"] = hi
    test.to_csv(case / "evaluated_forecasts.csv", index=False)
    target = test["target"].to_numpy()
    test["dm_loss"] = 100 * (np.abs(target - test["pred_agent"]) - np.abs(target - ensemble)) / np.maximum(np.abs(target), 10.0)
    loss = test.groupby("timestamp")["dm_loss"].mean()
    window = dict(
        dataset=dataset, horizon=horizon, origin=period[0] if period else "primary",
        series=", ".join(map(str, test["series_name"].unique())),
        train=summary["train_rows"], calibration=summary["calibration_rows"], test=summary["test_rows"],
        first=str(test["timestamp"].min()), last_target=str(test["target_timestamp"].max()),
        branch=diag["selected_controller_type"], anchor=diag["static_anchor_name"],
        neural=neural, selector=selected.removeprefix("pred_"),
        pool=", ".join(candidates), feedback_share=float(np.mean(test["feedback_released"] > 0)),
    )
    action = (test.groupby(["drift_regime", "rule_action"]).size().rename("count").reset_index())
    efficiency = pd.read_csv(case / "efficiency_metrics.csv")
    costs = efficiency.set_index("model")
    for smaller, larger in [("short", "agent_rule"), ("agent_rule", "agent_deep_gate"), ("agent_deep_gate", "agent")]:
        for col in ("train_seconds", "inference_seconds", "artifact_megabytes"):
            assert costs.loc[smaller, col] <= costs.loc[larger, col]
    strength = {k: window[k] for k in ("dataset", "horizon", "origin")}
    return (pd.DataFrame(stats).assign(**strength), action.assign(**strength),
            efficiency.assign(**strength), window, loss)


def dm(blocks, horizon):
    """DM statistic with Bartlett HAC within each disjoint test block."""
    mean = float(np.concatenate(blocks).mean())
    centered_blocks = [x - mean for x in blocks]
    n = sum(map(len, blocks))
    lag = max(24, horizon - 1)
    variance = 0.0
    for x in centered_blocks:
        variance += np.dot(x, x)
        for k in range(1, min(lag + 1, len(x))):
            variance += 2 * (1 - k / (lag + 1)) * np.dot(x[k:], x[:-k])
    if variance <= 0:
        return mean, 0.0 if mean == 0 else np.nan, 1.0 if mean == 0 else np.nan
    correction = math.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    stat = mean / (math.sqrt(variance) / n) * correction
    return mean, stat, float(2 * t.sf(abs(stat), df=n - 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    cases = sorted(path.parent for path in RESULTS.glob("*/run_summary.json"))
    if not args.allow_partial and len(cases) != 18:
        raise ValueError(f"Expected 18 finished benchmark cases, found {len(cases)}.")
    scored, acts, efficiency, windows, losses = [], [], [], [], {}
    for path in cases:
        a, b, c, window, loss = analyse_case(path, args.rscript)
        print(f"Validated and scored {path.name}", flush=True)
        scored.append(a)
        acts.append(b)
        efficiency.append(c)
        windows.append(window)
        losses.setdefault((window["dataset"], window["horizon"]), []).append(loss.to_numpy())
    for filename, frames in [("scores.csv", scored), ("actions.csv", acts), ("efficiency.csv", efficiency)]:
        pd.concat(frames, ignore_index=True).to_csv(RESULTS / filename, index=False)
    dates = pd.DataFrame(windows)
    if not args.allow_partial:
        for _, block in dates.groupby(["dataset", "horizon"]):
            assert len(block) == 2
            earlier, primary = block.sort_values("first").itertuples(index=False)
            assert earlier.last_target < primary.first
        for h in (1, 24, 168):
            uci = dates.loc[(dates["dataset"] == "UCI") & (dates["origin"] == "primary") & (dates["horizon"] == h)].iloc[0]
            assert uci["first"] < "2014-10-26" and uci["last_target"] > "2014-12-25"
    dates.to_csv(RESULTS / "windows.csv", index=False)
    dm_rows = []
    for (dataset, horizon), blocks in losses.items():
        mean, stat, p = dm(blocks, horizon)
        dm_rows.append(dict(dataset=dataset, horizon=horizon, dm_delta=mean, dm_stat=stat, p=p))
    tests = pd.DataFrame(dm_rows)
    order = tests["p"].sort_values().index
    tests.loc[order, "p_holm"] = np.minimum(1.0, np.maximum.accumulate(tests.loc[order, "p"] * np.arange(len(order), 0, -1)))
    tests.to_csv(RESULTS / "diebold_mariano.csv", index=False)
    inputs = {
        Path(json.loads((path / "run_summary.json").read_text())["config"]["data_path"])
        for path in cases
    }
    hashes = {}
    for path in sorted(inputs | {ROOT / "agentic_load_forecasting_simulation.py",
                                 ROOT / "experiments/run_internal_review.py",
                                 ROOT / "experiments/analyse_internal_review.py",
                                 ROOT / "experiments/opera_delayed.R"}):
        checksum = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
        hashes[path.relative_to(ROOT).as_posix()] = checksum.hexdigest()
    manifest = {"blocks": len(cases), "python": platform.python_version(), "platform": platform.platform(),
                "packages": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "torch")},
                "sha256": hashes}
    (RESULTS / "run_provenance.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
