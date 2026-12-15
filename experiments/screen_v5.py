"""Step 1: development screen of AgentLoad v2 components on the saved v4 forecasts.

DEVELOPMENT DATA ONLY. Nothing here is confirmatory evidence.

Rules fixed before any result was seen:
  * Metric: nMAE on test rows; averaged over seeds per block (source x lead x window);
    compared as geometric-mean ratios over blocks.
  * Steps run in order A pool, B combiner, C specialists, D residual agent, E guard,
    F cross-horizon messages. At each step a candidate is adopted only if it lowers the
    18-block geometric mean by at least 0.1% and worsens no lead by more than 0.5%;
    if several qualify, the lowest 18-block value is adopted. Every candidate is logged.
  * Two tracks: "clean" (no pretrained model) and "chronos" (adds Chronos-Bolt).
  * GO requires, for each lead, a geometric-mean ratio below 1 against
    (G1) ML-Poly over the original v4 streams, and (G2) ML-Poly over exactly the same
    stream pool as the final design. A per-hour ML-Poly on that pool is also reported.
Cross-horizon messages are only taken from source-horizon issues inside the source
run's own test period, because split dates differ across leads.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import agentic_load_forecasting_simulation as sim  # noqa: E402
from run_v4 import DATASETS  # noqa: E402

V4 = ROOT / "results" / "v4"
OUT = ROOT / "results" / "v5_dev"
SEEDS = [7, 11, 23, 42, 101]
HORIZONS = [1, 24, 168]
ORIGINS = ["", "_earlier"]
NEURAL = ["ann", "cnn", "rnn", "lstm", "dlinear", "nbeats", "patchtst"]
V4_STREAMS = ["long", "short", "seasonal", "ensemble", *NEURAL, "rule_agent"]
NO_RULE = V4_STREAMS[:-1]
NAIVE = ["nv_week", "nv_alt", "nv_mean4", "nv_med4", "nv_adj"]
ALL_STREAMS = [*V4_STREAMS, *NAIVE, "chronos"]
GROUPS = ["global", "hour", "daytype", "drift"]
GROUP_SIZE = {"global": 1, "hour": 24, "daytype": 2, "drift": 2}
ALPHA = 0.10
KEYS = ["timestamp", "target_timestamp", "series_id"]


# --------------------------------------------------------------------------- data
class Raw:
    cache = {}

    @classmethod
    def get(cls, dataset):
        if dataset not in cls.cache:
            filename, n_series, _, _ = DATASETS[dataset]
            config = sim.SimulationConfig(dataset="real", data_path=str(ROOT / "data" / filename),
                                          n_series=n_series, window_end="2100-01-01")
            frame = sim.load_real_electricity_dataset(config)
            table = {}
            for s, g in frame.groupby("series_id"):
                load = g.set_index("timestamp")["load"].sort_index().asfreq("h")
                mean24, mean168 = load.rolling(24, min_periods=12).mean(), load.rolling(168, min_periods=48).mean()
                std24, std168 = load.rolling(24, min_periods=12).std(), load.rolling(168, min_periods=48).std()
                drift = (((mean24 - mean168) / (std168 + 1.0)).abs()
                         + 0.8 * ((std24 + 1e-6) / (std168 + 1e-6) - 1).abs()
                         + 3.2 * (mean24 / np.maximum(mean168, 1.0) - 1).abs())
                table[int(s)] = pd.DataFrame(dict(load=load, mean24=mean24, drift=drift))
            chronos = pd.read_csv(OUT / f"chronos_{dataset}.csv", parse_dates=["timestamp"])
            cls.cache[dataset] = (table, chronos.set_index(["series_id", "timestamp"]).sort_index())
        return cls.cache[dataset]


def add_new_streams(frame, dataset, horizon):
    """Naive references and Chronos, all from information available at issue time."""
    table, chronos = Raw.get(dataset)
    columns = {n: np.full(len(frame), np.nan) for n in [*NAIVE, "chronos", "drift"]}
    for s, positions in frame.groupby("series_id").indices.items():
        data = table[int(s)]
        issue = pd.DatetimeIndex(frame["timestamp"].iloc[positions])
        target = pd.DatetimeIndex(frame["target_timestamp"].iloc[positions])
        take = lambda when: data["load"].reindex(when).to_numpy()
        lags = [168 * k for k in (1, 2, 3, 4)]
        weeks = np.vstack([take(target - pd.Timedelta(hours=lag)) for lag in lags])
        for lag in lags:
            assert (target - pd.Timedelta(hours=lag) <= issue).all()
        week = weeks[0]
        if horizon < 168:
            back = 24 * int(np.ceil(horizon / 24))
            assert (target - pd.Timedelta(hours=back) <= issue).all()
            alt = take(target - pd.Timedelta(hours=back))
        else:
            alt = weeks[1]
        change = (data["mean24"].reindex(issue).to_numpy()
                  - data["mean24"].reindex(issue - pd.Timedelta(hours=168)).to_numpy())
        columns["nv_week"][positions] = week
        columns["nv_alt"][positions] = alt
        columns["nv_mean4"][positions] = np.nanmean(weeks, axis=0)
        columns["nv_med4"][positions] = np.nanmedian(weeks, axis=0)
        columns["nv_adj"][positions] = week + np.nan_to_num(change)
        columns["drift"][positions] = data["drift"].reindex(issue).to_numpy()
        columns["chronos"][positions] = chronos.loc[int(s)].reindex(issue)[f"q50_{horizon}"].to_numpy()
    assert np.isfinite(columns["chronos"]).all(), f"missing Chronos forecasts: {dataset} h={horizon}"
    for name in [*NAIVE, "chronos"]:
        values = columns[name]
        values = np.where(np.isfinite(values), values, columns["nv_week"])
        assert np.isfinite(values).all(), (dataset, horizon, name)
        frame[f"pred_{name}"] = values
    frame["drift"] = np.nan_to_num(columns["drift"])
    return frame


def load_case(dataset, horizon, origin, seed):
    path = V4 / f"{dataset}_{horizon:03d}_{seed}{origin}"
    cal = pd.read_csv(path / "calibration_records.csv", parse_dates=KEYS[:2]).sort_values(KEYS).reset_index(drop=True)
    test = pd.read_csv(path / "forecast_records.csv", parse_dates=KEYS[:2]).sort_values(KEYS).reset_index(drop=True)
    selection = pd.read_csv(path / "meta_agent_oof_predictions.csv", parse_dates=KEYS[:2])
    selection = selection.merge(cal[[*KEYS, "series_scale"]], on=KEYS, validate="one_to_one")
    for column in list(test.filter(regex="^matched_pred_")):
        test[column.removeprefix("matched_")] = test[column]
    test["pred_rule_agent"] = test["pred_agent_rule"]
    cal = add_new_streams(cal, dataset, horizon)
    selection = add_new_streams(selection, dataset, horizon)
    test = add_new_streams(test, dataset, horizon)
    # New streams get the same per-series median calibration correction as the v4 streams.
    for name in [*NAIVE, "chronos"]:
        bias = (cal["target"] - cal[f"pred_{name}"]).groupby(cal["series_id"]).median()
        for frame in (selection, test):
            frame[f"pred_{name}"] = frame[f"pred_{name}"] + frame["series_id"].map(bias).to_numpy()
    columns = ["timestamp", "target_timestamp", "series_id", "target", "series_scale", "drift",
               *[f"pred_{n}" for n in ALL_STREAMS]]
    frame = pd.concat([selection[columns].assign(test=False), test[columns].assign(test=True)], ignore_index=True)
    frame = frame.sort_values(["timestamp", "series_id"], kind="stable").reset_index(drop=True)
    hours = lambda c: (frame[c].astype("datetime64[ns]").astype("int64") // 3_600_000_000_000).to_numpy()
    scale = frame["series_scale"].to_numpy(float)
    series = pd.factorize(frame["series_id"], sort=True)[0].astype(np.int64)
    issue, target = hours("timestamp"), hours("target_timestamp")
    assert (target - issue == horizon).all()
    stamp = frame["target_timestamp"]
    context = dict(global_=np.zeros(len(frame), np.int64), hour=stamp.dt.hour.to_numpy(np.int64),
                   daytype=(stamp.dt.dayofweek >= 5).to_numpy(np.int64),
                   drift=(frame["drift"] > 1.35).to_numpy(np.int64))
    context["global"] = context.pop("global_")
    return dict(
        key=(dataset, horizon, origin, seed), horizon=horizon, issue=issue, target=target, series=series,
        release=np.lexsort((np.arange(len(frame)), target)).astype(np.int64), scale=scale,
        y=frame["target"].to_numpy(float) / scale,
        X={n: frame[f"pred_{n}"].to_numpy(float) / scale for n in ALL_STREAMS},
        context=context, test=frame["test"].to_numpy(bool),
        test_start=int(issue[frame["test"].to_numpy(bool)].min()),
    )


# ------------------------------------------------------------------- aggregators
MLPOLY, BOA, TRACK = 0, 1, 2


@njit(cache=True)
def _weights(kind, R, Q, M, out):
    K = R.shape[0]
    total = 0.0
    if kind == BOA:
        top = -1e300
        for k in range(K):
            if Q[k] <= 0:
                out[k] = 0.0
            else:
                E = 2.0 ** np.ceil(np.log2(max(M[k], 1e-12)))
                eta = min(1.0 / E, np.sqrt(np.log(K) / Q[k]))
                out[k] = np.log(eta) + eta * R[k]
        unseen = True
        for k in range(K):
            if Q[k] > 0:
                unseen = False
                top = max(top, out[k])
        if unseen:
            out[:] = 1.0 / K
            return
        for k in range(K):
            out[k] = np.exp(out[k] - top) if Q[k] > 0 else np.exp(-0.0)
            total += out[k]
    else:
        for k in range(K):
            out[k] = max(R[k], 0.0) / (1.0 + Q[k])
            total += out[k]
    if not (total > 0 and np.isfinite(total)):
        out[:] = 1.0 / K
        return
    for k in range(K):
        out[k] /= total


@njit(cache=True)
def _update(kind, R, Q, M, x, y, mix, weight):
    K = R.shape[0]
    sign = np.sign(mix - y)
    forget = 1.0 - 1.0 / 672.0 if kind == TRACK else 1.0
    for k in range(K):
        r = sign * (mix - x[k])
        if kind == BOA:
            Q[k] += weight * r * r
            M[k] = max(M[k], abs(r))
            E = 2.0 ** np.ceil(np.log2(max(M[k], 1e-12)))
            eta = min(1.0 / E, np.sqrt(np.log(K) / max(Q[k], 1e-12)))
            R[k] += weight * 0.5 * (r - eta * r * r + (E if eta * r > 0.5 else 0.0))
        else:
            R[k] = forget * R[k] + weight * r
            Q[k] = forget * Q[k] + weight * r * r


@njit(cache=True)
def _ridge_weights(A, b, alpha, out):
    K = b.shape[0]
    M = A.copy()
    v = b.copy()
    for k in range(K):
        M[k, k] += alpha
        v[k] += alpha / K
    out[:] = np.linalg.solve(M, v)


@njit(cache=True)
def aggregate(X, y, issue, target, release, series, context, sizes, kind, ridge_lambda, ridge_alpha,
              pseudo_y, source_lead):
    """Hierarchical delayed aggregation.

    context[i, g] indexes the specialist state of grouping g; a supervisor combines the
    groupings. kind >= 10 selects online LAD ridge (IRLS) specialists with an ML-Poly
    supervisor. If source_lead > 0, outcomes still pending but already covered by a
    shorter-lead forecast (pseudo_y) are applied to a temporary copy of the state.
    """
    N, K = X.shape
    G = context.shape[1]
    S = series.max() + 1
    C = sizes.max()
    ridge = kind >= 10
    base = MLPOLY if ridge else kind
    R = np.zeros((S, G, C, K))
    Q = np.zeros((S, G, C, K))
    M = np.zeros((S, G, C, K))
    A = np.zeros((S, G, C, K, K)) if ridge else np.zeros((1, 1, 1, 1, 1))
    b = np.zeros((S, G, C, K)) if ridge else np.zeros((1, 1, 1, 1))
    sR = np.zeros((S, G))
    sQ = np.zeros((S, G))
    sM = np.zeros((S, G))
    out = np.zeros(N)
    parts = np.zeros((N, G))
    global_weights = np.zeros((N, K))
    w = np.zeros(K)
    sw = np.zeros(G)
    pointer = 0
    for i in range(N):
        t = issue[i]
        while pointer < N and target[release[pointer]] <= t:
            j = release[pointer]
            s = series[j]
            for g in range(G):
                c = context[j, g]
                if ridge:
                    iw = 1.0 / max(abs(y[j] - parts[j, g]), 0.02)
                    for k in range(K):
                        b[s, g, c, k] = ridge_lambda * b[s, g, c, k] + iw * X[j, k] * y[j]
                        for l in range(K):
                            A[s, g, c, k, l] = ridge_lambda * A[s, g, c, k, l] + iw * X[j, k] * X[j, l]
                else:
                    _update(base, R[s, g, c], Q[s, g, c], M[s, g, c], X[j], y[j], parts[j, g], 1.0)
            if G > 1:
                _update(base, sR[s], sQ[s], sM[s], parts[j], y[j], out[j], 1.0)
            pointer += 1
        s = series[i]
        look = pointer
        pending = np.zeros(0, np.int64)
        if source_lead > 0:
            found = np.zeros(N - pointer if N - pointer < 4096 else 4096, np.int64)
            count = 0
            while look < N and target[release[look]] <= t + source_lead and count < found.shape[0]:
                j = release[look]
                if series[j] == s and j < i and np.isfinite(pseudo_y[j]):
                    found[count] = j
                    count += 1
                look += 1
            pending = found[:count]
        for g in range(G):
            c = context[i, g]
            if ridge:
                _ridge_weights(A[s, g, c], b[s, g, c], ridge_alpha, w)
            elif pending.shape[0] > 0:
                tR, tQ, tM = R[s, g, c].copy(), Q[s, g, c].copy(), M[s, g, c].copy()
                for j in pending:
                    if context[j, g] == c:
                        _update(base, tR, tQ, tM, X[j], pseudo_y[j], parts[j, g], 1.0)
                _weights(base, tR, tQ, tM, w)
            else:
                _weights(base, R[s, g, c], Q[s, g, c], M[s, g, c], w)
            value = 0.0
            for k in range(K):
                value += w[k] * X[i, k]
            parts[i, g] = value
            if g == 0:
                global_weights[i] = w
        if G == 1:
            out[i] = parts[i, 0]
        else:
            if pending.shape[0] > 0:
                tR, tQ, tM = sR[s].copy(), sQ[s].copy(), sM[s].copy()
                for j in pending:
                    _update(base, tR, tQ, tM, parts[j], pseudo_y[j], out[j], 1.0)
                _weights(base, tR, tQ, tM, sw)
            else:
                _weights(base, sR[s], sQ[s], sM[s], sw)
            value = 0.0
            for g in range(G):
                value += sw[g] * parts[i, g]
            out[i] = value
    return out, global_weights


@njit(cache=True)
def residual_agent(p, y, issue, target, release, series, hour):
    """Online correction from matured residuals: the latest one, and the latest at this hour."""
    N = p.shape[0]
    S = series.max() + 1
    last = np.zeros(S)
    same = np.zeros((S, 24))
    A = np.zeros((S, 2, 2))
    b = np.zeros((S, 2))
    F = np.zeros((N, 2))
    phi_used = np.zeros((N, 2))
    out = np.zeros(N)
    pointer = 0
    for i in range(N):
        while pointer < N and target[release[pointer]] <= issue[i]:
            j = release[pointer]
            s = series[j]
            e = y[j] - p[j]
            miss = abs(e - (phi_used[j, 0] * F[j, 0] + phi_used[j, 1] * F[j, 1]))
            h = min(1.0, 0.05 / max(miss, 1e-12))
            for a in range(2):
                b[s, a] = 0.998 * b[s, a] + h * F[j, a] * e
                for c in range(2):
                    A[s, a, c] = 0.998 * A[s, a, c] + h * F[j, a] * F[j, c]
            last[s] = e
            same[s, hour[j]] = e
            pointer += 1
        s = series[i]
        F[i, 0] = last[s]
        F[i, 1] = same[s, hour[i]]
        m00, m01, m11 = A[s, 0, 0] + 0.01, A[s, 0, 1], A[s, 1, 1] + 0.01
        det = m00 * m11 - m01 * m01
        phi0 = (m11 * b[s, 0] - m01 * b[s, 1]) / det
        phi1 = (m00 * b[s, 1] - m01 * b[s, 0]) / det
        phi_used[i, 0] = phi0
        phi_used[i, 1] = phi1
        out[i] = p[i] + max(-0.5, min(0.5, phi0 * F[i, 0] + phi1 * F[i, 1]))
    return out


def guard(case, p):
    """The v4 anchor guard, unchanged, with the static ensemble as anchor."""
    h = case["horizon"]
    soft, hard, floor = (1.01, 1.04, 0.0) if h <= 24 else (1.015, 1.05, 0.10)
    anchor = case["X"]["ensemble"]
    warm = ~case["test"]
    gap = np.abs(p - anchor)
    threshold = float(np.quantile(gap[warm], 0.75 if h <= 24 else 0.80))
    return _guard(p, anchor, case["y"], case["scale"], case["issue"], case["target"], case["release"],
                  case["series"], case["test"], soft, hard, floor, threshold)


@njit(cache=True)
def _guard(p, anchor, y, scale, issue, target, release, series, test, soft, hard, floor, threshold):
    N = p.shape[0]
    S = series.max() + 1
    gc, ga = np.zeros(144), np.zeros(144)
    sc, sa = np.zeros((S, 48)), np.zeros((S, 48))
    gn = 0
    sn = np.zeros(S, np.int64)

    def push(j, gn):
        s = series[j]
        ec = abs(y[j] - p[j]) * scale[j]
        ea = abs(y[j] - anchor[j]) * scale[j]
        gc[gn % 144], ga[gn % 144] = ec, ea
        sc[s, sn[s] % 48], sa[s, sn[s] % 48] = ec, ea
        sn[s] += 1
        return gn + 1

    for j in range(N):
        if not test[j]:
            gn = push(j, gn)
    out = p.copy()
    pointer = 0
    for i in range(N):
        while pointer < N and target[release[pointer]] <= issue[i]:
            j = release[pointer]
            if test[j]:
                gn = push(j, gn)
            pointer += 1
        if not test[i]:
            continue
        s = series[i]
        n = min(gn, 144)
        m = min(sn[s], 48)
        g_c, g_a = gc[:n].mean(), ga[:n].mean()
        s_c = sc[s, :m].mean() if m else g_c
        s_a = sa[s, :m].mean() if m else g_a
        local = 0.30 if sn[s] < 24 else (0.55 if sn[s] < 72 else 0.70)
        ratio = ((1 - local) * g_c + local * s_c) / max((1 - local) * g_a + local * s_a, 1e-6)
        weight = 1.0
        if ratio >= hard:
            weight = floor
        elif ratio > soft:
            weight = 1.0 - (ratio - soft) / (hard - soft) * (1.0 - floor)
        if abs(p[i] - anchor[i]) > threshold and ratio > 1.0:
            weight = min(weight, max(floor, 0.35))
        out[i] = weight * p[i] + (1.0 - weight) * anchor[i]
    return out


# --------------------------------------------------------------------- intervals
@njit(cache=True)
def aci(p, y, issue, target, release, series, hour, test, mode):
    """Delayed adaptive conformal intervals in scaled units.

    mode 0: fixed calibration scores (the v4 baseline); 1: rolling window;
    mode 2: rolling window per target hour; 3: asymmetric per target hour.
    """
    N = p.shape[0]
    S = series.max() + 1
    signed = mode == 3
    W, WH = 672, 56
    buf = np.zeros((S, W))
    n = np.zeros(S, np.int64)
    hbuf = np.zeros((S, 24, WH))
    hn = np.zeros((S, 24), np.int64)
    for j in range(N):
        if not test[j]:
            s = series[j]
            v = y[j] - p[j] if signed else abs(y[j] - p[j])
            buf[s, n[s] % W] = v
            n[s] += 1
            hbuf[s, hour[j], hn[s, hour[j]] % WH] = v
            hn[s, hour[j]] += 1
    miss = np.full(S, 0.10)
    lower = np.full(N, np.nan)
    upper = np.full(N, np.nan)
    pointer = 0
    for i in range(N):
        while pointer < N and target[release[pointer]] <= issue[i]:
            j = release[pointer]
            pointer += 1
            if not test[j]:
                continue
            s = series[j]
            missed = 0.0 if lower[j] <= y[j] <= upper[j] else 1.0
            miss[s] = min(0.50, max(0.01, miss[s] + 0.005 * (0.10 - missed)))
            if mode > 0:
                v = y[j] - p[j] if signed else abs(y[j] - p[j])
                buf[s, n[s] % W] = v
                n[s] += 1
                hbuf[s, hour[j], hn[s, hour[j]] % WH] = v
                hn[s, hour[j]] += 1
        if not test[i]:
            continue
        s = series[i]
        if mode >= 2 and min(hn[s, hour[i]], WH) >= 20:
            scores = np.sort(hbuf[s, hour[i], :min(hn[s, hour[i]], WH)])
        elif mode == 0:
            scores = np.sort(buf[s, :min(n[s], W)])
        else:
            scores = np.sort(buf[s, :min(n[s], W)])
        m = scores.shape[0]
        if signed:
            hi = min(m, max(1, int(np.ceil((m + 1) * (1 - miss[s] / 2)))))
            lo = min(m, max(1, int(np.floor((m + 1) * miss[s] / 2))))
            lower[i] = p[i] + scores[lo - 1]
            upper[i] = p[i] + scores[hi - 1]
        else:
            rank = min(m, max(1, int(np.ceil((m + 1) * (1 - miss[s])))))
            lower[i] = p[i] - scores[rank - 1]
            upper[i] = p[i] + scores[rank - 1]
    return lower, upper


def fixed_calibration_scores(case, p):
    """Mode 0 keeps every calibration score (no window), exactly as the v4 comparator did."""
    return aci_fixed(p, case["y"], case["issue"], case["target"], case["release"], case["series"], case["test"])


@njit(cache=True)
def aci_fixed(p, y, issue, target, release, series, test):
    N = p.shape[0]
    S = series.max() + 1
    counts = np.zeros(S, np.int64)
    for j in range(N):
        if not test[j]:
            counts[series[j]] += 1
    store = np.zeros((S, counts.max()))
    counts[:] = 0
    for j in range(N):
        if not test[j]:
            s = series[j]
            store[s, counts[s]] = abs(y[j] - p[j])
            counts[s] += 1
    for s in range(S):
        store[s, :counts[s]] = np.sort(store[s, :counts[s]])
    miss = np.full(S, 0.10)
    lower = np.full(N, np.nan)
    upper = np.full(N, np.nan)
    pointer = 0
    for i in range(N):
        while pointer < N and target[release[pointer]] <= issue[i]:
            j = release[pointer]
            pointer += 1
            if test[j]:
                s = series[j]
                missed = 0.0 if lower[j] <= y[j] <= upper[j] else 1.0
                miss[s] = min(0.50, max(0.01, miss[s] + 0.005 * (0.10 - missed)))
        if test[i]:
            s = series[i]
            m = counts[s]
            rank = min(m, max(1, int(np.ceil((m + 1) * (1 - miss[s])))))
            lower[i] = p[i] - store[s, rank - 1]
            upper[i] = p[i] + store[s, rank - 1]
    return lower, upper


# ------------------------------------------------------------------------ designs
COMBINERS = {"mlpoly": (MLPOLY, 0, 0), "boa": (BOA, 0, 0), "mlpoly_track": (TRACK, 0, 0),
             "ladridge_a10_l999": (10, 0.999, 10.0), "ladridge_a1_l998": (10, 0.998, 1.0)}


def run_design(case, design, source=None):
    """Return (final forecast, global weights) in scaled units for every row."""
    names = list(design["pool"])
    X = np.column_stack([case["X"][n] for n in names])
    pseudo = np.full(len(case["y"]), np.nan)
    source_lead = 0
    if source is not None and design["cross"] != "none":
        src_case, src_final, src_weights = source
        lookup = {(int(src_case["series"][r]), int(src_case["issue"][r])): r for r in range(len(src_case["y"]))
                  if src_case["issue"][r] >= src_case["test_start"]}
        if design["cross"] in ("borrow", "both"):
            borrowed = X.mean(axis=1)
            for i in range(len(case["y"])):
                r = lookup.get((int(case["series"][i]), int(case["issue"][i])))
                if r is not None:
                    borrowed[i] = X[i] @ src_weights[r]
            X = np.column_stack([X, borrowed])
        if design["cross"] in ("pseudo", "both"):
            source_lead = src_case["horizon"]
            for i in range(len(case["y"])):
                r = lookup.get((int(case["series"][i]), int(case["target"][i]) - source_lead))
                if r is not None:
                    pseudo[i] = src_final[r] * src_case["scale"][r] / case["scale"][i]
    context = np.column_stack([case["context"][g] for g in design["groups"]]).astype(np.int64)
    sizes = np.array([GROUP_SIZE[g] for g in design["groups"]], dtype=np.int64)
    kind, lam, alpha = COMBINERS[design["combiner"]]
    if kind >= 10:
        source_lead = 0  # pseudo-labels are only defined for the aggregation rules
    p, weights = aggregate(X, case["y"], case["issue"], case["target"], case["release"], case["series"],
                           context, sizes, kind, lam, alpha, pseudo, source_lead)
    if design["residual"]:
        p = residual_agent(p, case["y"], case["issue"], case["target"], case["release"], case["series"],
                           case["context"]["hour"])
    if design["guard"]:
        p = guard(case, p)
    own = weights[:, :len(names)].copy()
    if kind < 10:  # keep borrowed convex weights summing to one after dropping the borrowed column
        total = own.sum(axis=1, keepdims=True)
        own = np.where(total > 1e-12, own / np.maximum(total, 1e-12), 1.0 / len(names))
    return p, own


def nmae(case, p):
    t = case["test"]
    return 100 * float(np.mean(np.abs(case["y"][t] - p[t])))


class Evaluator:
    def __init__(self, cases):
        self.cases = cases
        self.groups = sorted({(d, o, s) for d, _, o, s in cases})
        self.log = []

    def run(self, design):
        """Evaluate one design on every case; shorter leads run first as message sources."""
        scores, outputs = {}, {}
        for d, o, s in self.groups:
            produced = {}
            for h in HORIZONS:
                case = self.cases[(d, h, o, s)]
                source = None
                if design["cross"] != "none" and h > 1:
                    src_h = 1 if h == 24 else 24
                    source = (self.cases[(d, src_h, o, s)], *produced[src_h])
                p, w = run_design(case, design, source)
                produced[h] = (p, w)
                scores[(d, h, o, s)] = nmae(case, p)
                outputs[(d, h, o, s)] = p
        return scores, outputs


def blocks(scores):
    frame = pd.Series(scores)
    frame.index.names = ["dataset", "horizon", "origin", "seed"]
    return frame.groupby(level=["dataset", "horizon", "origin"]).mean()


def change(new, old):
    """Geometric-mean % change of new against old, overall and per lead (negative is better)."""
    ratio = np.log(blocks(new) / blocks(old))
    per = {h: 100 * (np.exp(ratio.xs(h, level="horizon").mean()) - 1) for h in HORIZONS}
    wins = int((ratio < -1e-9).sum())
    losses = int((ratio > 1e-9).sum())
    return 100 * (np.exp(ratio.mean()) - 1), per, wins, losses


def step(evaluator, track, name, current, current_scores, candidates):
    best = None
    for label, design in candidates:
        scores, _ = evaluator.run(design)
        overall, per, wins, losses = change(scores, current_scores)
        qualifies = overall <= -0.1 and max(per.values()) <= 0.5
        evaluator.log.append(dict(track=track, step=name, candidate=label, overall=overall,
                                  h1=per[1], h24=per[24], h168=per[168], wins=wins, losses=losses,
                                  qualifies=qualifies, adopted=False))
        print(f"[{track}] {name:12s} {label:28s} all {overall:+6.2f}%  h1 {per[1]:+6.2f}  h24 {per[24]:+6.2f}"
              f"  h168 {per[168]:+6.2f}  W/L {wins}/{losses}  {'QUALIFIES' if qualifies else ''}", flush=True)
        if qualifies and (best is None or overall < best[0]):
            best = (overall, label, design, scores, len(evaluator.log) - 1)
    if best is None:
        print(f"[{track}] {name}: keep current", flush=True)
        return current, current_scores
    evaluator.log[best[4]]["adopted"] = True
    print(f"[{track}] {name}: ADOPT {best[1]}", flush=True)
    return best[2], best[3]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = {}
    for d in DATASETS:
        for h in HORIZONS:
            for o in ORIGINS:
                for s in SEEDS:
                    cases[(d, h, o, s)] = load_case(d, h, o, s)
        print(f"loaded {d}", flush=True)
    evaluator = Evaluator(cases)
    base = dict(pool=V4_STREAMS, combiner="mlpoly", groups=["global"], residual=False, guard=False, cross="none")
    base_scores, _ = evaluator.run(base)

    # Reproduction check against the v4 comparator computed independently.
    v4_blocks = pd.read_csv(V4 / "summary" / "block_scores.csv")
    v4_blocks = v4_blocks[v4_blocks["model"] == "mlpoly_all"].set_index(["dataset", "horizon", "origin"])["nmae"]
    mine = blocks(base_scores)
    mine.index = pd.MultiIndex.from_tuples([(d, h, "earlier" if o == "_earlier" else "later")
                                            for d, h, o in mine.index], names=v4_blocks.index.names)
    gap = float((mine - v4_blocks.reindex(mine.index)).abs().max())
    print(f"reproduction of v4 ML-Poly (all): max block difference {gap:.2e} nMAE points", flush=True)
    assert gap < 1e-6

    def single(name):
        return {k: nmae(c, c["X"][name]) for k, c in cases.items()}

    references = {"static_ensemble": single("ensemble"), "chronos_alone": single("chronos"),
                  "weekly_naive": single("nv_week"), "mlpoly_v4_all": base_scores}
    final = {}
    for track in ("clean", "chronos"):
        extra = ["chronos"] if track == "chronos" else []
        current, current_scores = dict(base), base_scores
        if track == "chronos":
            current, current_scores = dict(final["clean"][0], pool=final["clean"][2]), None
            current = dict(base, pool=final["clean"][2])
            current_scores, _ = evaluator.run(current)
            options = [("pool+chronos", dict(current, pool=[*current["pool"], "chronos"])),
                       ("norule+naive+chronos", dict(current, pool=[*NO_RULE, *NAIVE, "chronos"]))]
        else:
            options = [("norule", dict(current, pool=NO_RULE)),
                       ("norule+naive", dict(current, pool=[*NO_RULE, *NAIVE])),
                       ("v4+naive", dict(current, pool=[*V4_STREAMS, *NAIVE]))]
        current, current_scores = step(evaluator, track, "A pool", current, current_scores, options)
        pool = list(current["pool"])
        current, current_scores = step(evaluator, track, "B combiner", current, current_scores,
                                       [(n, dict(current, combiner=n)) for n in COMBINERS if n != "mlpoly"])
        current, current_scores = step(
            evaluator, track, "C special", current, current_scores,
            [("+".join(g), dict(current, groups=g)) for g in
             (["global", "hour"], ["global", "daytype"], ["global", "drift"], GROUPS)])
        current, current_scores = step(evaluator, track, "D residual", current, current_scores,
                                       [("residual_agent", dict(current, residual=True))])
        current, current_scores = step(evaluator, track, "E guard", current, current_scores,
                                       [("anchor_guard", dict(current, guard=True))])
        current, current_scores = step(
            evaluator, track, "F messages", current, current_scores,
            [(m, dict(current, cross=m)) for m in ("pseudo", "borrow", "both")])
        same = dict(base, pool=pool)
        same_hour = dict(same, groups=["hour"])
        references[f"{track}:mlpoly_same_pool"], _ = evaluator.run(same)
        references[f"{track}:mlpoly_hour_same_pool"], _ = evaluator.run(same_hour)
        final[track] = (current, current_scores, pool)
        if track == "chronos" and "chronos" not in pool:
            print("[chronos] the pool step did not adopt Chronos", flush=True)

    report = {"log": evaluator.log, "final": {t: {k: v for k, v in f[0].items()} for t, f in final.items()},
              "comparisons": {}, "go": {}}
    for track, (design, scores, _) in final.items():
        rows = {}
        for label in ["mlpoly_v4_all", f"{track}:mlpoly_same_pool", f"{track}:mlpoly_hour_same_pool",
                      "static_ensemble", "chronos_alone", "weekly_naive"]:
            overall, per, wins, losses = change(scores, references[label])
            rows[label] = dict(overall=overall, h1=per[1], h24=per[24], h168=per[168], wins=wins, losses=losses)
            print(f"[{track}] FINAL vs {label:32s} all {overall:+6.2f}%  h1 {per[1]:+6.2f}  h24 {per[24]:+6.2f}"
                  f"  h168 {per[168]:+6.2f}  W/L {wins}/{losses}", flush=True)
        report["comparisons"][track] = rows
        g1 = all(rows["mlpoly_v4_all"][k] < 0 for k in ("h1", "h24", "h168"))
        g2 = all(rows[f"{track}:mlpoly_same_pool"][k] < 0 for k in ("h1", "h24", "h168"))
        report["go"][track] = dict(G1=g1, G2=g2)
        print(f"[{track}] GO check: G1={g1} G2={g2}", flush=True)

    table = {name: blocks(s) for name, s in references.items()}
    table.update({f"{t}:AgentLoad": blocks(f[1]) for t, f in final.items()})
    pd.DataFrame(table).to_csv(OUT / "screen_blocks.csv")

    # Interval screen on the final point forecasts and on the baselines.
    rows = []
    designs = {"static_ensemble": None, "mlpoly_v4_all": base}
    for track, (design, _, pool) in final.items():
        designs[f"{track}:mlpoly_same_pool"] = dict(base, pool=pool)
        designs[f"{track}:AgentLoad"] = design
    for label, design in designs.items():
        if design is None:
            outputs = {k: c["X"]["ensemble"] for k, c in cases.items()}
        else:
            _, outputs = evaluator.run(design)
        for key, case in cases.items():
            p = outputs[key]
            t = case["test"]
            for mode, mode_name in enumerate(["aci_fixed", "aci_rolling", "aci_hour", "aci_hour_asym"]):
                if mode == 0:
                    lo, hi = fixed_calibration_scores(case, p)
                else:
                    lo, hi = aci(p, case["y"], case["issue"], case["target"], case["release"], case["series"],
                                 case["context"]["hour"], t, mode)
                y, lo, hi = case["y"][t], lo[t], hi[t]
                width = hi - lo
                score = width + 2 / ALPHA * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
                rows.append(dict(forecast=label, method=mode_name, dataset=key[0], horizon=key[1], origin=key[2],
                                 seed=key[3], coverage=100 * float(np.mean((lo <= y) & (y <= hi))),
                                 width=100 * float(width.mean()), winkler=100 * float(score.mean())))
        print(f"intervals done: {label}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "screen_intervals.csv", index=False)
    (OUT / "screen_report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print("SCREEN FINISHED", flush=True)


if __name__ == "__main__":
    main()
