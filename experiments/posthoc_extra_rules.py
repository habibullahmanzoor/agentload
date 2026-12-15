"""Post-hoc: AgentLoad (frozen) against BOA, fixed-share and DORM+ on the final test.

Rules: results/v8_posthoc/EXTRA_COMPARATORS_RULE.md (written before any result).
    python experiments/posthoc_extra_rules.py check     artificial data only
    python experiments/posthoc_extra_rules.py run       the real comparison
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import screen_v5 as sc  # noqa: E402

ETAS = 2.0 ** np.arange(-2, 15)
ALPHAS = np.array([1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2])
RULES = ["BOA", "Fixed-share", "DORM+"]


# ---------------------------------------------------------------- fast versions
@njit(cache=True)
def fixed_share(X, y, issue, target, release, series, state, etas, alphas):
    """Delayed fixed-share (gradient trick) with online choice of (eta, alpha) per series."""
    N, K = X.shape
    S = series.max() + 1
    C = state.max() + 1
    E, A = etas.shape[0], alphas.shape[0]
    M = E * A
    W = np.full((S, C, M, K), 1.0 / K)
    loss = np.zeros((S, M))
    mix = np.zeros((N, M))
    out = np.zeros(N)
    chosen = np.zeros(N, np.int64)
    v = np.zeros(K)
    pointer = 0
    for i in range(N):
        while pointer < N and target[release[pointer]] <= issue[i]:
            j = release[pointer]
            s, c = series[j], state[j]
            for m in range(M):
                eta, alpha = etas[m // A], alphas[m % A]
                loss[s, m] += abs(mix[j, m] - y[j])
                sign = np.sign(mix[j, m] - y[j])
                low = 1e300
                for k in range(K):
                    low = min(low, sign * X[j, k])
                total = 0.0
                for k in range(K):
                    v[k] = W[s, c, m, k] * np.exp(-eta * (sign * X[j, k] - low))
                    total += v[k]
                if not total > 0:  # every weight vanished: restart from uniform
                    W[s, c, m, :] = 1.0 / K
                    continue
                for k in range(K):
                    W[s, c, m, k] = alpha / K + (1.0 - alpha) * v[k] / total
            pointer += 1
        s, c = series[i], state[i]
        best = 0
        for m in range(M):
            value = 0.0
            for k in range(K):
                value += W[s, c, m, k] * X[i, k]
            mix[i, m] = value
            if loss[s, m] < loss[s, best]:
                best = m
        out[i] = mix[i, best]
        chosen[i] = best
    return out, chosen


@njit(cache=True)
def dorm_plus(X, y, issue, target, release, series, state):
    """Delayed optimistic regret matching+ (q = 2) with the recent_g hint."""
    N, K = X.shape
    S = series.max() + 1
    C = state.max() + 1
    P = np.zeros((S, C, K))
    Wp = np.full((S, C, K), 1.0 / K)  # latest play
    hint_prev = np.zeros((S, C, K))
    last_g = np.zeros((S, C, K))
    fresh = np.zeros((S, C, K))  # matured regret not yet applied
    pending = np.zeros((S, C), np.int64)
    out = np.zeros(N)
    plays = np.zeros((N, K))
    pointer = 0
    hint = np.zeros(K)
    for i in range(N):
        while pointer < N and target[release[pointer]] <= issue[i]:
            j = release[pointer]
            s, c = series[j], state[j]
            sign = np.sign(out[j] - y[j])
            for k in range(K):
                last_g[s, c, k] = sign * X[j, k]
            played = 0.0
            for k in range(K):
                played += plays[j, k] * last_g[s, c, k]
            for k in range(K):
                fresh[s, c, k] += played - last_g[s, c, k]
            pending[s, c] -= 1
            pointer += 1
        s, c = series[i], state[i]
        played = 0.0
        for k in range(K):
            played += Wp[s, c, k] * last_g[s, c, k]
        total = 0.0
        for k in range(K):
            hint[k] = (pending[s, c] + 1) * (played - last_g[s, c, k])
            P[s, c, k] = max(0.0, P[s, c, k] + fresh[s, c, k] + hint[k] - hint_prev[s, c, k])
            hint_prev[s, c, k] = hint[k]
            fresh[s, c, k] = 0.0
            total += P[s, c, k]
        value = 0.0
        for k in range(K):
            Wp[s, c, k] = P[s, c, k] / total if total > 0 else 1.0 / K
            plays[i, k] = Wp[s, c, k]
            value += Wp[s, c, k] * X[i, k]
        out[i] = value
        pending[s, c] += 1
    return out


def combine(case, pool, rule, per_hour):
    """One combiner forecast (scaled units); returns (forecast, chosen grid member or None)."""
    if rule == "BOA":
        design = dict(pool=pool, combiner="boa", groups=["hour" if per_hour else "global"], residual=False,
                      guard=False, cross="none")
        return sc.run_design(case, design)[0], None
    X = np.column_stack([case["X"][n] for n in pool])
    state = case["context"]["hour"] if per_hour else np.zeros(len(X), np.int64)
    args = (X, case["y"], case["issue"], case["target"], case["release"], case["series"], state)
    if rule == "Fixed-share":
        return fixed_share(*args, ETAS, ALPHAS)
    return dorm_plus(*args), None


# ---------------------------------------------------------------- plain-Python references
def slow(X, y, issue, target, series, state, rule):
    """Each (series, state) learner replayed from scratch with explicit lists."""
    N, K = X.shape
    out = np.zeros(N)
    if rule == "Fixed-share":
        members = [(e, a) for e in ETAS for a in ALPHAS]
        W, mixes = {}, np.zeros((N, len(members)))
        loss = {int(s): np.zeros(len(members)) for s in set(series)}
    else:
        learners = {}
    done = set()
    for i in range(N):
        arrived = sorted([j for j in range(i) if j not in done and target[j] <= issue[i]],
                         key=lambda j: (target[j], j))
        for j in arrived:
            done.add(j)
            key = (int(series[j]), int(state[j]))
            if rule == "Fixed-share":
                loss[key[0]] += np.abs(mixes[j] - y[j])
                for m, (eta, alpha) in enumerate(members):
                    g = np.sign(mixes[j, m] - y[j]) * X[j]
                    v = W.setdefault((key, m), np.ones(K) / K) * np.exp(-eta * (g - g.min()))
                    W[(key, m)] = alpha / K + (1 - alpha) * v / v.sum() if v.sum() > 0 else np.ones(K) / K
            else:
                L = learners[key]
                g = np.sign(out[j] - y[j]) * X[j]
                L["g"] = g
                L["fresh"] = L["fresh"] + (L["plays"][j] @ g - g)
                L["pending"] -= 1
        key = (int(series[i]), int(state[i]))
        if rule == "Fixed-share":
            for m in range(len(members)):
                mixes[i, m] = W.get((key, m), np.ones(K) / K) @ X[i]
            out[i] = mixes[i, int(np.argmin(loss[key[0]]))]
        else:
            L = learners.setdefault(key, dict(p=np.zeros(K), w=np.ones(K) / K, h=np.zeros(K), g=np.zeros(K),
                                              fresh=np.zeros(K), pending=0, plays={}))
            hint = (L["pending"] + 1) * (L["w"] @ L["g"] - L["g"])
            L["p"] = np.maximum(0, L["p"] + L["fresh"] + hint - L["h"])
            L["h"], L["fresh"] = hint, np.zeros(K)
            L["w"] = L["p"] / L["p"].sum() if L["p"].sum() > 0 else np.ones(K) / K
            L["plays"][i] = L["w"]
            out[i] = L["w"] @ X[i]
            L["pending"] += 1
    return out


def toy(seed, horizon, hours=260, n_series=2, K=6):
    rng = np.random.default_rng(seed)
    issue = np.repeat(np.arange(hours), n_series).astype(np.int64)
    series = np.tile(np.arange(n_series), hours).astype(np.int64)
    target = issue + horizon
    y = 1 + 0.3 * np.sin(2 * np.pi * target / 24) + 0.05 * rng.standard_normal(len(issue))
    bias, noise = rng.normal(0, 0.05, K), rng.uniform(0.02, 0.12, K)
    X = {f"m{k}": y + bias[k] + noise[k] * rng.standard_normal(len(y)) for k in range(K)}
    return dict(y=y, issue=issue, target=target, series=series, horizon=horizon, X=X,
                release=np.lexsort((np.arange(len(y)), target)).astype(np.int64),
                context={"global": np.zeros(len(y), np.int64), "hour": (target % 24).astype(np.int64)})


def check():
    pool = [f"m{k}" for k in range(6)]
    for horizon in (1, 24):
        case = toy(3, horizon)
        X = np.column_stack([case["X"][n] for n in pool])
        for rule in ("Fixed-share", "DORM+"):
            for per_hour in (False, True):
                state = case["context"]["hour"] if per_hour else np.zeros(len(X), np.int64)
                fast = combine(case, pool, rule, per_hour)[0]
                ref = slow(X, case["y"], case["issue"], case["target"], case["series"], state, rule)
                gap = float(np.max(np.abs(fast - ref)))
                print(f"h={horizon:3d} {rule:12s} per_hour={per_hour!s:5s} fast vs plain: {gap:.2e}")
                assert gap < 1e-9
        cut = int(case["issue"][len(case["y"]) * 2 // 3])
        changed = dict(case, y=np.where(case["target"] > cut, case["y"] * 3 + 1, case["y"]))
        before = case["issue"] <= cut
        for rule in RULES:
            for per_hour in (False, True):
                a, b = combine(case, pool, rule, per_hour)[0], combine(changed, pool, rule, per_hour)[0]
                assert np.array_equal(a[before], b[before]), (rule, "look-ahead")
                assert not np.array_equal(a[~before], b[~before]), (rule, "test has no power")
                assert np.isfinite(a).all()
                err = np.abs(a - case["y"]).mean()
                mean_err = np.mean([np.abs(case["X"][n] - case["y"]).mean() for n in pool])
                assert err < mean_err, (rule, err, mean_err)
        print(f"h={horizon:3d} no look-ahead (all three rules), finite, better than the average forecaster: OK")
    print("CHECKS PASSED")


# ---------------------------------------------------------------- real comparison
def run():
    import agentload_compact as six
    import agentload_v4 as v4
    import metrics as mt
    from analyse_confirm import SEEDS, holm, issue_loss
    from analyse_confirm3 import compare, line
    from analyse_internal_review import dm
    from confirm4_setup import CONFIRM4, FILES4
    from screen_v5_round2 import residual

    out_dir = sc.ROOT / "results" / "v8_posthoc" / "extra_rules"
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = v4.load(CONFIRM4, FILES4, CONFIRM4 / "chronos", CONFIRM4 / "extra", seeds=SEEDS)
    print(f"loaded {len(cases)} cases", flush=True)
    pool = list(six.CORE["pool"])
    scores, agent = six.forecast(cases)

    plain = sc.Evaluator(cases)
    mlpoly = plain.run(dict(pool=pool, combiner="mlpoly", groups=["global"], residual=False, guard=False,
                            cross="none"))[1]
    stored = pd.read_csv(CONFIRM4 / "summary" / "seed_scores_agentload6.csv", index_col=[0, 1, 2, 3])
    stored.index = [(a, int(b), "" if pd.isna(c) else c, int(d)) for a, b, c, d in stored.index]
    for name, p in (("AgentLoad-6", agent), ("ML-Poly", mlpoly)):
        gap = max(abs(sc.nmae(cases[k], p[k]) - stored.loc[[k], name].iloc[0]) for k in cases)
        print(f"reproduction of stored {name}: max difference {gap:.2e}", flush=True)
        assert gap < 1e-9

    methods, edges = {"AgentLoad": agent, "ML-Poly": mlpoly}, []
    for rule in RULES:
        made, hourly = {}, {}
        for per_hour, store in ((False, made), (True, hourly)):
            for key, case in cases.items():
                store[key], chosen = combine(case, pool, rule, per_hour)
                if chosen is not None:
                    c = chosen[case["test"]]
                    e, a = c // len(ALPHAS), c % len(ALPHAS)
                    edges.append(dict(per_hour=per_hour, dataset=key[0], horizon=key[1],
                                      eta_low=np.mean(e == 0), eta_high=np.mean(e == len(ETAS) - 1),
                                      alpha_low=np.mean(a == 0), alpha_high=np.mean(a == len(ALPHAS) - 1),
                                      median_eta=float(np.median(ETAS[e])),
                                      median_alpha=float(np.median(ALPHAS[a]))))
        methods[rule] = made
        methods[f"{rule}+residual"] = {k: residual(cases[k], made[k]) for k in cases}
        methods[f"{rule} per hour"] = hourly
        print(f"{rule} done", flush=True)

    nmae = {n: {k: sc.nmae(cases[k], p[k]) for k in cases} for n, p in methods.items()}
    new = [n for n in methods if n not in ("AgentLoad", "ML-Poly")]
    summary, tests = [], []
    print("\nnMAE change of AgentLoad against each method (negative = AgentLoad better)")
    for name in new:
        v = compare(scores, nmae[name])
        beats = all(v[k] < 0 for k in ("h1", "h24", "h168"))
        print(f"{line(name, v)}  beats at all leads: {beats}")
        cells = []
        for d in FILES4:
            for h in sc.HORIZONS:
                diffs = [issue_loss(cases, agent, d, h, o) - issue_loss(cases, methods[name], d, h, o)
                         for o in ("_earlier", "")]
                delta, _, p = dm(diffs, h)
                cells.append(dict(comparator=name, dataset=d, horizon=h, delta=delta, p=p))
        for cell, value in zip(cells, holm([c["p"] for c in cells])):
            cell["p_holm"] = float(value)
        tests += cells
        sig = [(c["p_holm"] < 0.05, c["delta"]) for c in cells]
        summary.append(dict(method=name, **v, beats_all_leads=beats,
                            dm_better=sum(s and d < 0 for s, d in sig), dm_worse=sum(s and d > 0 for s, d in sig)))
    summary = pd.DataFrame(summary)
    print("\nDM cells (of 9) significant for / against AgentLoad")
    print(summary[["method", "dm_better", "dm_worse"]].to_string(index=False))

    blocks = mt.table(cases, methods, FILES4, intervals=v4.intervals)
    levels, changes = mt.summarise(blocks, "AgentLoad", (*mt.POINT, "winkler", "pinball"))
    print("\nmean level per lead")
    print(levels[["nMAE", "MAPE", "nRMSE", "coverage", "width", "winkler"]].round(3).to_string())
    print("\n% change by measure (negative = AgentLoad better)")
    print(changes.drop(columns="reference").round(2).to_string(index=False))

    blockwise = pd.DataFrame({n: sc.blocks(v) for n, v in nmae.items()})
    summary.to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(tests).to_csv(out_dir / "dm.csv", index=False)
    blocks.to_csv(out_dir / "metric_blocks.csv")
    levels.to_csv(out_dir / "metric_levels.csv")
    changes.to_csv(out_dir / "metric_changes.csv", index=False)
    blockwise.to_csv(out_dir / "blocks_nmae.csv")
    if edges:
        grid = pd.DataFrame(edges).groupby(["per_hour", "horizon"]).mean(numeric_only=True)
        grid.to_csv(out_dir / "fixed_share_grid_use.csv")
        print("\nfixed-share: share of test forecasts using a grid edge, and typical settings")
        print(grid.round(3).to_string())
    print("EXTRA COMPARISONS FINISHED")


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1]]()
