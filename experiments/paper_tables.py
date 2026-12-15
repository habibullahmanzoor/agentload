"""Build every table and key number of the manuscript from saved results. No model is run or rescored.

    python experiments/paper_tables.py   ->  outputs/tables/*.tex
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results" / "v20_confirmation"
SUM = FINAL / "point_summary"
DEV = ROOT / "results" / "v19_horizon_specialists"
OUT = ROOT / "outputs" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
LEADS = [1, 24, 168]
AHEAD = {1: "1 hour", 24: "1 day", 168: "1 week"}
P = "original panel / "
NAME = {P + "ML-Poly": "ML-Poly", P + "ML-Poly+residual": "ML-Poly + correction", P + "ML-Poly per hour": "ML-Poly per hour",
        P + "BOA": "BOA", P + "BOA+residual": "BOA + correction", P + "BOA per hour": "BOA per hour",
        P + "Fixed-share": "Fixed-share", P + "Fixed-share+residual": "Fixed-share + correction",
        P + "Fixed-share per hour": "Fixed-share per hour", P + "DORM+": "DORM+",
        P + "DORM++residual": "DORM+ + correction", P + "DORM+ per hour": "DORM+ per hour",
        P + "Static ensemble": "Static ensemble", P + "LightGBM": "LightGBM (base forecaster)",
        "original, constant": "LightGBM per period + offset", "original, raw": "LightGBM per period",
        "refit, constant": "LightGBM monthly + offset", "refit, raw": "LightGBM monthly"}
for base in ("original, constant", "original, raw", "refit, constant", "refit, raw"):
    NAME[base + " + correction"] = NAME[base] + " + correction"
ABLATION = "frozen AgentLoad"  # saved name of AgentLoad without module 7


def write(name, text):
    (OUT / name).write_text(text, encoding="utf-8")
    print("table", name)


def tabular(spec, header, rows):
    body = "\n".join(" & ".join(r) + r" \\" if r else r"\midrule" for r in rows)
    return f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"


def signed(v, digits=2):
    v = 0.0 if v == 0 else v  # no negative zero
    return f"${v:+.{digits}f}$"


comps = pd.read_csv(SUM / "comparisons.csv")
blocks = pd.read_csv(SUM / "blocks.csv")
dm = pd.read_csv(SUM / "dm.csv")
levels = pd.read_csv(SUM / "metric_levels.csv").set_index(["method", "horizon"])
metric_blocks = pd.read_csv(SUM / "metric_blocks.csv")
cost = pd.read_csv(SUM / "cost_changes.csv").set_index(["against", "measure"])
panel = [n for n in NAME]


def change(name, h, source="all"):
    r = comps[(comps.against == name) & (comps.horizon == h) & (comps.source == source)]
    assert len(r) == 1, (name, h, source)
    return -float(r.change_pct.iloc[0])  # error reduction of AgentLoad: positive = lower error for AgentLoad


def significant(name, h):
    c = dm[(dm.against == name) & (dm.horizon == h)]
    return (int(((c.p_holm < 0.05) & (c.delta < 0)).sum()), int(((c.p_holm < 0.05) & (c.delta > 0)).sum()))


def nmae(method, h):
    return float(levels.loc[(method, h), "nMAE"])


closest = {h: min(panel, key=lambda n: change(n, h)) for h in LEADS}  # smallest reduction = closest competitor

# ---------------------------------------------------------------- main result
rows = [["AgentLoad", *sum(([f"\\textbf{{{nmae('prototype', h):.3f}}}", "--"] for h in LEADS), [])], []]
chosen = [P + "ML-Poly", P + "ML-Poly+residual", P + "ML-Poly per hour", P + "BOA+residual", P + "Fixed-share+residual",
          P + "DORM++residual", P + "Static ensemble", P + "LightGBM", "refit, raw", "refit, raw + correction"]
for n in chosen:
    cells = []
    for h in LEADS:
        better, _ = significant(n, h)
        mark = "\\textbf{%s}" % signed(change(n, h)) if n == closest[h] else signed(change(n, h))
        cells += [f"{nmae(n, h):.3f}", f"{mark} ({better})"]
    rows.append([NAME[n], *cells])
write("main.tex", tabular(
    "l rr rr rr",
    r" & \multicolumn{2}{c}{1 hour ahead} & \multicolumn{2}{c}{1 day ahead} & \multicolumn{2}{c}{1 week ahead} \\"
    "\n" r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\nMethod & nMAE & change & nMAE & change & nMAE & change",
    rows))

# ---------------------------------------------------------------- all 22 comparators
rows = []
for i, n in enumerate(panel):
    if i == 14:
        rows.append([])
    rows.append([NAME[n], *sum(([signed(change(n, h)), "%d/%d" % significant(n, h)] for h in LEADS), [])])
write("all22.tex", tabular(
    "l rc rc rc",
    r" & \multicolumn{2}{c}{1 hour ahead} & \multicolumn{2}{c}{1 day ahead} & \multicolumn{2}{c}{1 week ahead} \\"
    "\n" r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}"
    "\nComparison method & change & sig. & change & sig. & change & sig.", rows))

# ---------------------------------------------------------------- by source against the closest comparator and ablation
rows = []
for h in LEADS:
    for n, label in [(closest[h], "closest: " + NAME[closest[h]]), ("refit, raw", NAME["refit, raw"]),
                     (ABLATION, "AgentLoad without module 7")]:
        if n == closest[h] == "refit, raw" and label == NAME["refit, raw"]:
            continue
        rows.append([AHEAD[h], label.replace("closest:", "closest competitor:"), *[signed(change(n, h, s)) for s in ("AUS", "UCI", "EUR", "all")]])
    rows.append([])
write("sources.tex", tabular("llrrrr", "Horizon & Compared with & Australia & Portugal & Europe & All", rows[:-1]))

# ---------------------------------------------------------------- development tests
rows = []
for test in ("test1", "test2", "test3", "test4", "test5", "conf"):
    f = comps if test == "conf" else pd.read_csv(DEV / f"replay_{test}" / "comparisons.csv")
    cells = []
    for h in LEADS:
        s = f[(f.source == "all") & (f.horizon == h)]
        others = s[s.against != ABLATION]
        worst = others.loc[others.change_pct.idxmax()]
        to_ablation = float(s[s.against == ABLATION].change_pct.iloc[0])
        without = (100 * ((1 + others.change_pct / 100) / (1 + to_ablation / 100) - 1)).max()
        cells += [signed(-worst.change_pct), signed(-without)]
    label = "Confirmation" if test == "conf" else "Test " + test[-1]
    rows.append([label, str(f[(f.source == "all") & (f.against != ABLATION)].against.nunique()), *cells])
    if test == "test5":
        rows.append([])
write("development.tex", tabular(
    "lr rr rr rr",
    r" & & \multicolumn{2}{c}{1 hour ahead} & \multicolumn{2}{c}{1 day ahead} & \multicolumn{2}{c}{1 week ahead} \\"
    "\n" r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}"
    "\nEvaluation & methods & full & without 7 & full & without 7 & full & without 7", rows))

# ---------------------------------------------------------------- ranges
rows = []
for method, label in [("prototype", "AgentLoad"), (P + "ML-Poly", "ML-Poly"), (P + "ML-Poly+residual", "ML-Poly + correction"),
                      (P + "LightGBM", "LightGBM (base forecaster)"), ("refit, raw", NAME["refit, raw"])]:
    rows.append([label, *sum(([f"{levels.loc[(method, h), 'coverage']:.1f}", f"{levels.loc[(method, h), 'width']:.2f}",
                               f"{levels.loc[(method, h), 'winkler']:.2f}"] for h in LEADS), [])])
write("ranges.tex", tabular(
    "l rrr rrr rrr",
    r" & \multicolumn{3}{c}{1 hour ahead} & \multicolumn{3}{c}{1 day ahead} & \multicolumn{3}{c}{1 week ahead} \\"
    "\n" r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}"
    "\nMethod & cov. & width & score & cov. & width & score & cov. & width & score", rows))

# ---------------------------------------------------------------- reserve cost
rows = []
for n in [P + "ML-Poly", P + "ML-Poly+residual", P + "LightGBM", "refit, raw", "refit, raw + correction"]:
    rows.append([NAME[n], *[signed(-float(cost.loc[(n, m), "overall"])) for m in
                            ("reserve", "shortfall", "cost_r5", "cost_r10", "cost_r20")],
                 *[signed(-float(cost.loc[(n, m), "h168"])) for m in ("cost_r5", "cost_r10", "cost_r20")]])
write("reserve.tex", tabular("lrrrrrrrr", " & \\multicolumn{5}{c}{All horizons} & \\multicolumn{3}{c}{Week ahead} \\\\\n\\cmidrule(lr){2-6}\\cmidrule(lr){7-9}\nCompared with & Reserve & Shortfall & $r{=}5$ & $r{=}10$ & $r{=}20$ & $r{=}5$ & $r{=}10$ & $r{=}20$",
                             rows))
rows = []
for base_name in ("original, raw", "refit, raw", "original, constant", "refit, constant"):
    for suffix in ("", " + correction"):
        n = base_name + suffix
        rows.append([NAME[n], *[signed(-float(cost.loc[(n, m), "h168"])) for m in ("cost_r5", "cost_r10", "cost_r20")]])
write("reserve_week.tex", tabular("lrrr", "Compared with & $r{=}5$ & $r{=}10$ & $r{=}20$", rows))

# ---------------------------------------------------------------- running time
def seconds(pattern):
    files = sorted(ROOT.glob(pattern))
    values = []
    for f in files:
        d = json.loads(f.read_text())
        if "seconds" in d:
            values.append(float(d["seconds"]))
        elif "original" in d:
            values.append(d["original"]["seconds"] + sum(s["seconds"] for s in d["refit"]))
    return len(values), (float(np.median(values)) if values else np.nan), float(np.sum(values))


timing = json.loads((ROOT / "results" / "v8_posthoc" / "timing.json").read_text())["microseconds_per_forecast"]
rows = []
for label, pattern in [("Monthly LightGBM, hour-ahead (10{,}000-tree limit)", "results/v11_treecap/confirmation_p*/*_001.json"),
                       ("Monthly LightGBM, day- and week-ahead", "results/v10_refit_lgbm/confirmation_p*/*.json"),
                       ("Global week-ahead model", "results/v14_week_models/confirmation_p*/*_direct.json"),
                       ("Per-series week-ahead models", "results/v15_local_week/confirmation_p*/*_local.json")]:
    if "v10" in pattern:
        files = [f for f in ROOT.glob(pattern) if not f.stem.endswith("_001")]
        values = [json.loads(f.read_text())["seconds"] for f in files]
        n, med, total = len(values), float(np.median(values)), float(np.sum(values))
    else:
        n, med, total = seconds(pattern)
    rows.append([label, str(n), f"{med / 60:.1f}", f"{total / 3600:.1f}"])
write("time.tex", tabular("lrrr", "Fitting task (three monthly refits each) & Jobs & Median (min) & Total (h)", rows))

# ---------------------------------------------------------------- by source: error measures and ranges (vs monthly LightGBM)
def block_pair(source, h):
    s = metric_blocks[(metric_blocks.dataset == source) & (metric_blocks.horizon == h)]
    mine = s[s.method == "prototype"].set_index("origin").sort_index()
    ref = s[s.method == "refit, raw"].set_index("origin").sort_index()
    assert len(mine) == 4 and mine.index.equals(ref.index)
    return mine, ref


def ratio_change(mine, ref, m):
    return 100 * (np.exp(np.log(mine[m] / ref[m]).mean()) - 1)


SOURCE = {"AUS": "Australia", "UCI": "Portugal", "EUR": "Europe"}
measures = ["nMAE", "MAPE", "sMAPE", "WAPE", "MASE", "nRMSE", "PeakAPE", "P95", "winkler"]
rows, range_rows = [], []
for h in LEADS:
    for source, label in SOURCE.items():
        mine, ref = block_pair(source, h)
        rows.append([label, AHEAD[h], *[signed(-ratio_change(mine, ref, m), 1) for m in measures]])
        range_rows.append([label, AHEAD[h], f"{mine.coverage.mean():.1f}", f"{mine.width.mean():.1f}",
                           signed(-ratio_change(mine, ref, "winkler"), 1)])
    if h != 168:
        rows.append([])
        range_rows.append([])
write("metrics_source.tex", tabular("ll rrrrrrrrr", "Source & Horizon & nMAE & MAPE & sMAPE & WAPE & MASE & nRMSE & Peak & P95 & Winkler",
                                    rows))
write("ranges_source.tex", tabular("llrrr", "Source & Horizon & Coverage (\\%) & Mean width (\\%) & Winkler score reduction (\\%)", range_rows))

# ---------------------------------------------------------------- part checks of the core (supplement)
COLS = ["overall", "h1", "h24", "h168"]
LABEL = {"horizon agent -> equal average": "Horizon module (vs equal average)",
         "horizon agent -> LightGBM": "Horizon module (vs LightGBM in its place)",
         "supervisor -> equal weights": "Supervisor (vs equal weights)",
         "supervisor -> horizon agent only": "Supervisor (vs horizon module only)",
         "interval module -> calibration-error ranges": "Interval module (Winkler score)$^{*}$",
         "interval agent -> calibration-error ranges": "Interval module (Winkler score)$^{*}$",
         "correction tool": "Correction module", "memories (hour, day type, drift)": "Horizon-module memories",
         "messages": "Messages between horizons", "fast ridge tool": "Fast ridge module",
         "slow ridge tool": "Slow ridge module", "forecaster: lgbm": "LightGBM", "forecaster: chronos": "Chronos-Bolt",
         "forecaster: nbeats": "N-BEATS", "forecaster: short": "Short-term", "forecaster: long": "Long-term",
         "forecaster: seasonal": "Seasonal",
         "long-lead refinement (2 ridge tools + messages)": "Group: ridge modules and messages",
         "classical family (long, short, seasonal)": "Group: long-term, short-term, seasonal"}

five = pd.read_csv(ROOT / "results" / "v9_confirm" / "summary" / "parts.csv").set_index("part")
keys = ["horizon agent -> equal average", "horizon agent -> LightGBM", "supervisor -> equal weights",
        "supervisor -> horizon agent only", "interval module -> calibration-error ranges", "correction tool",
        "memories (hour, day type, drift)", "messages", "fast ridge tool", "slow ridge tool", "forecaster: lgbm",
        "forecaster: chronos", "forecaster: nbeats", "forecaster: short", "forecaster: long", "forecaster: seasonal",
        "long-lead refinement (2 ridge tools + messages)", "classical family (long, short, seasonal)"]
rows = []
for i, k in enumerate(keys):
    r = five.loc[k]
    sig = "not tested" if pd.isna(r["sig_full_better"]) else f"{int(r['sig_full_better'])}/{int(r['sig_full_worse'])}"
    if i in (5, 10, 16):
        rows.append([])
    rows.append([LABEL[k], *[signed(float(r[c])) for c in COLS], sig, "yes" if r["overall"] >= 0.10 else "no"])
write("parts_test5.tex", tabular("lrrrrcc", "Component removed or replaced & All & 1 hour & 1 day & 1 week & Sig. & Helps", rows))

post = ROOT / "results" / "v8_posthoc"
single = pd.read_csv(post / "justify_summary.csv").set_index("part")
groups = pd.read_csv(post / "justify_groups_by_test.csv")
group_sig = pd.read_csv(post / "justify_groups_significance.csv").set_index("part")


def counted(value, count, passes):
    text = f"${value:+.2f}$ ({count})"
    return "\\textbf{%s}" % f"{value:+.2f} ({count})" if passes else text


rows = []
for k in ["long-lead refinement (2 ridge tools + messages)", "classical family (long, short, seasonal)"]:
    g = groups[groups.part == k]
    cells = [counted(g[c].mean(), int((g[c] > 0).sum()), (g[c] > 0).sum() >= 3 and g[c].mean() >= 0.10) for c in COLS]
    r = group_sig.loc[k]
    rows.append([LABEL[k], *cells, f"{int(r['sig_full_better'])}/{int(r['sig_full_worse'])}"])
write("parts_groups.tex", tabular("lrrrrc", "Group removed & All & 1 hour & 1 day & 1 week & Sig.", rows))

rows = []
for i, k in enumerate(["horizon agent -> equal average", "horizon agent -> LightGBM", "supervisor -> equal weights",
                       "supervisor -> horizon agent only", "interval agent -> calibration-error ranges",
                       "correction tool", "memories (hour, day type, drift)", "fast ridge tool", "slow ridge tool",
                       "messages", "forecaster: lgbm", "forecaster: chronos", "forecaster: nbeats",
                       "forecaster: short", "forecaster: long", "forecaster: seasonal"]):
    r = single.loc[k]
    if i in (5, 10):
        rows.append([])
    sig = "not tested" if pd.isna(r["cells"]) else f"{int(r['sig_full_better'])}/{int(r['sig_full_worse'])}"
    rows.append([LABEL[k], *[counted(float(r[c]), int(r[c + "_positive_in"]), bool(r[c + "_passes"])) for c in COLS], sig])
write("parts_single.tex", tabular("lrrrrc", "Component removed or replaced & All & 1 hour & 1 day & 1 week & Sig.", rows))

# ---------------------------------------------------------------- selection of the base forecasters (supplement)
loo = pd.read_csv(ROOT / "results" / "v7_posthoc" / "leave_one_expert_out.csv").set_index(["removed", "test"])
CANDIDATE = [("lgbm", "LightGBM"), ("chronos", "Chronos-Bolt"), ("nbeats", "N-BEATS"), ("long", "Long-term"),
             ("short", "Short-term"), ("seasonal", "Seasonal"), None, ("ensemble", "Static ensemble"),
             ("ann", "Feed-forward network"), ("cnn", "Convolutional network"), ("rnn", "Recurrent network"),
             ("lstm", "LSTM"), ("dlinear", "DLinear"), ("patchtst", "PatchTST"), ("rule_agent", "Rule-based selector"),
             None, ("3 classical (long, short, seasonal)", "Group: long-term, short-term, seasonal"),
             ("ALL 7 neural", "Group: all seven neural networks"),
             ("weak neural (CNN, RNN, LSTM)", "Group: convolutional, recurrent, LSTM")]
rows = []
for item in CANDIDATE:
    if item is None:
        rows.append([])
        continue
    key, label = item
    rows.append([label, *[signed(float(loo.loc[(key, t), c])) for t in ("test2", "test3")
                          for c in ("overall", "h1", "h24", "h168")]])
write("selection_removal.tex", tabular(
    "l rrrr rrrr",
    r" & \multicolumn{4}{c}{Test 2} & \multicolumn{4}{c}{Test 3} \\"
    "\n" r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}"
    "\nForecaster removed & All & 1 hour & 1 day & 1 week & All & 1 hour & 1 day & 1 week", rows))

compact = pd.read_csv(ROOT / "results" / "v7_posthoc" / "compact_check.csv")
compact = compact[compact.system == "6 experts, messages"].set_index("data")
rows = [[f"Test {k} (seen when choosing)", *[signed(float(compact.loc[f"test{k}", c]))
                                       for c in ("vs_current", "vs_current_h1", "vs_current_h24", "vs_current_h168")]]
        for k in (1, 2, 3)]
four = pd.read_csv(ROOT / "results" / "v8_confirm" / "summary" / "blocks_agentload6.csv")
four["origin"] = four.origin.fillna("main")
cells = four.groupby(["dataset", "horizon", "origin"])[["AgentLoad-6", "AgentLoad-14"]].mean()
ratio = np.log(cells["AgentLoad-6"] / cells["AgentLoad-14"])
rows += [[], ["Test 4 (unseen, rule set beforehand)",
              *[signed(100 * (np.exp(x.mean()) - 1)) for x in
                (ratio, *[ratio.xs(h, level="horizon") for h in LEADS])]]]
write("selection_size.tex", tabular("lrrrr", "Evaluation & All & 1 hour & 1 day & 1 week", rows))

# ---------------------------------------------------------------- post hoc stand-alone benchmarks
EXTRA_DIR = ROOT / "results" / "v22_extra_benchmarks"
extra = pd.read_csv(EXTRA_DIR / "strongest_form.csv").set_index(["forecaster", "horizon"])
every = pd.read_csv(EXTRA_DIR / "comparisons.csv")
every = every[every.source == "all"]
FORECASTER = {"ann": "Feed-forward network", "cnn": "Convolutional network", "rnn": "Recurrent network",
              "lstm": "LSTM", "dlinear": "DLinear", "nbeats": "N-BEATS", "patchtst": "PatchTST (compact)",
              "rule_agent": "Rule-based selector", "nv_week": "Naive: same hour last week",
              "nv_alt": "Naive: latest same hour", "nv_mean4": "Naive: mean of four weeks",
              "nv_med4": "Naive: median of four weeks", "nv_adj": "Naive: level-adjusted week",
              "nv_holiday": "Naive: holiday-aware week"}
rows = [["AgentLoad", *sum(([f"\\textbf{{{nmae('prototype', h):.3f}}}", "--"] for h in LEADS), [])], []]
for i, key in enumerate(FORECASTER):
    if i == 8:
        rows.append([])
    rows.append([FORECASTER[key], *sum(([f"{extra.loc[(key, h), 'nmae']:.3f}", signed(-float(extra.loc[(key, h), 'change_pct']))]
                                        for h in LEADS), [])])
write("extra.tex", tabular(
    "l rr rr rr",
    r" & \multicolumn{2}{c}{1 hour ahead} & \multicolumn{2}{c}{1 day ahead} & \multicolumn{2}{c}{1 week ahead} \\"
    "\n" r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}"
    "\nForecaster (strongest form) & nMAE & change & nMAE & change & nMAE & change", rows))

SHORT_FORM = {"adjusted": "offset", "adjusted + correction": "offset + correction", "unadjusted": "no offset",
              "unadjusted + correction": "no offset + correction", "as saved": "as saved",
              "as saved + correction": "as saved + correction"}
rows = []
for i, key in enumerate(FORECASTER):
    part = every[every.forecaster == key]
    for form in [f for f in SHORT_FORM if f in set(part.form)]:
        cells = []
        for h in LEADS:
            r = part[(part.form == form) & (part.horizon == h)].iloc[0]
            cells += [signed(-float(r.change_pct)), f"{int(r.sig_better)}/{int(r.sig_worse)}"]
        rows.append([FORECASTER[key], SHORT_FORM[form], *cells])
    if i < len(FORECASTER) - 1:
        rows.append([])
body = tabular("ll rc rc rc",
    r" & & \multicolumn{2}{c}{1 hour ahead} & \multicolumn{2}{c}{1 day ahead} & \multicolumn{2}{c}{1 week ahead} \\"
    "\n" r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}"
    "\nForecaster & Form & change & sig. & change & sig. & change & sig.", rows)
head, rest = body.split("\\midrule\n", 1)
write("extra_all.tex", "\\begin{longtable}{ll rc rc rc}\n" + head.split("\n", 1)[1] + "\\midrule\n\\endhead\n"
      + rest.replace("\\end{tabular}", "\\end{longtable}"))

# ---------------------------------------------------------------- post hoc: pretrained models, tree libraries, Kalman
NEW_DIR = ROOT / "results" / "v23_new_benchmarks"
new = pd.read_csv(NEW_DIR / "comparisons.csv")
new_all = new[new.source == "all"].copy()
new_all["benchmark"] = new_all.forecaster.str.replace("_once|_monthly", "", regex=True)
BENCH = {"chronos2": "Chronos-2", "timesfm": "TimesFM 2.5", "xgboost": "XGBoost", "catboost": "CatBoost",
         "kalman_regression": "Kalman-adapted regression", "kalman_combination": "Kalman combination of six"}
best = new_all.loc[new_all.groupby(["benchmark", "horizon"]).change_pct.idxmax()].set_index(["benchmark", "horizon"])
rows = [["AgentLoad", *sum(([f"\\textbf{{{nmae('prototype', h):.3f}}}", "--"] for h in LEADS), [])], []]
for key, label in BENCH.items():
    rows.append([label, *sum(([f"{best.loc[(key, h), 'nmae']:.3f}",
                               f"{signed(-float(best.loc[(key, h), 'change_pct']))} ({int(best.loc[(key, h), 'sig_better'])})"]
                              for h in LEADS), [])])
write("new.tex", tabular(
    "l rr rr rr",
    r" & \multicolumn{2}{c}{1 hour ahead} & \multicolumn{2}{c}{1 day ahead} & \multicolumn{2}{c}{1 week ahead} \\"
    "\n" r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}"
    "\nBenchmark (strongest form) & nMAE & change & nMAE & change & nMAE & change", rows))

NEW_NAME = {"chronos2": "Chronos-2", "timesfm": "TimesFM 2.5", "xgboost_once": "XGBoost, per period",
            "xgboost_monthly": "XGBoost, monthly", "catboost_once": "CatBoost, per period",
            "catboost_monthly": "CatBoost, monthly", "kalman_regression": "Kalman regression",
            "kalman_combination": "Kalman combination"}
NEW_FORM = {**SHORT_FORM, "plain": "plain", "plain + correction": "plain + correction"}
rows = []
for i, key in enumerate(NEW_NAME):
    part = new_all[new_all.forecaster == key]
    for form in [f for f in NEW_FORM if f in set(part.form)]:
        cells = []
        for h in LEADS:
            r = part[(part.form == form) & (part.horizon == h)].iloc[0]
            cells += [signed(-float(r.change_pct)), f"{int(r.sig_better)}/{int(r.sig_worse)}"]
        rows.append([NEW_NAME[key], NEW_FORM[form], *cells])
    if i < len(NEW_NAME) - 1:
        rows.append([])
body = tabular("ll rc rc rc",
    r" & & \multicolumn{2}{c}{1 hour ahead} & \multicolumn{2}{c}{1 day ahead} & \multicolumn{2}{c}{1 week ahead} \\"
    "\n" r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}"
    "\nBenchmark & Form & change & sig. & change & sig. & change & sig.", rows)
head, rest = body.split("\\midrule\n", 1)
write("new_all.tex", "\\begin{longtable}{ll rc rc rc}\n" + head.split("\n", 1)[1] + "\\midrule\n\\endhead\n"
      + rest.replace("\\end{tabular}", "\\end{longtable}"))

# ---------------------------------------------------------------- every measure against every comparator (supplement)
every_measure = pd.read_csv(SUM / "metric_changes.csv").set_index(["against", "metric"])
measures_header = ("Comparison method & nMAE & MAPE & sMAPE & WAPE & MASE & nRMSE & Peak & P95 & Winkler")
lines = ["\\begin{longtable}{l rrrrrrrrr}", "\\toprule", measures_header + " \\\\", "\\midrule", "\\endhead",
         "\\bottomrule", "\\endfoot"]
for h in LEADS:
    if h != 1:
        lines.append("\\midrule")
    lines.append("\\multicolumn{10}{l}{\\textit{%s ahead}} \\\\*" % AHEAD[h])
    for n in panel:
        short = NAME[n].replace("correction", "correction")
        values = [float(every_measure.loc[(n, m), f"h{h}"]) for m in measures]
        assert max(values) < 0, (n, h)  # the paper states AgentLoad is lower on every measure
        lines.append(" & ".join([short, *[signed(-v, 1) for v in values]]) + " \\\\")
lines.append("\\end{longtable}")
write("measures_all.tex", "\n".join(lines) + "\n")

# ---------------------------------------------------------------- key numbers
main_ref = comps[(comps.source == "all") & (comps.against != ABLATION)]
source_ref = comps[(comps.source != "all") & (comps.against != ABLATION)]
block_ref = blocks[blocks.against != ABLATION]
cells = dm[dm.against != ABLATION]
numbers = {
    "nComparators": str(len(panel)),
    "nAggregate": str(len(main_ref)), "nAggregateWins": str(int((main_ref.change_pct < 0).sum())),
    "nSource": str(len(source_ref)), "nSourceWins": str(int((source_ref.change_pct < 0).sum())),
    "nBlocks": str(len(block_ref)), "nBlockLosses": str(int((block_ref.ratio >= 1).sum())),
    "nCells": str(len(cells)), "nCellsWorse": str(int(((cells.p_holm < .05) & (cells.delta > 0)).sum())),
    "closeOne": f"{change(closest[1], 1):.2f}", "closeDay": f"{change(closest[24], 24):.2f}",
    "closeWeek": f"{change(closest[168], 168):.2f}",
    "sigOne": str(significant(closest[1], 1)[0]), "sigDay": str(significant(closest[24], 24)[0]),
    "sigWeek": str(significant(closest[168], 168)[0]),
    "lgbmLow": f"{min(change(n, 1) for n in panel[14:]):.1f}",
    "lgbmHigh": f"{max(change(n, 1) for n in panel[14:]):.1f}",
    "covOne": f"{levels.loc[('prototype', 1), 'coverage']:.1f}",
    "covDay": f"{levels.loc[('prototype', 24), 'coverage']:.1f}",
    "covWeek": f"{levels.loc[('prototype', 168), 'coverage']:.1f}",
}
for h, word in zip(LEADS, ("One", "Day", "Week")):
    numbers["wins" + word] = str(int(((cells.horizon == h) & (cells.p_holm < .05) & (cells.delta < 0)).sum()))
    numbers["cells" + word] = str(int((cells.horizon == h).sum()))
# smallest margin over any benchmark of any form, prespecified or added later (not the ablation without module 7)
for h, word in zip(LEADS, ("One", "Day", "Week")):
    margins = [change(n, h) for n in panel] + [-float(extra.loc[(k, h), "change_pct"]) for k in FORECASTER]
    margins.append(-float(new_all[new_all.horizon == h].change_pct.max()))
    numbers["small" + word] = f"{min(margins):.2f}"
write("numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in numbers.items()))
print("closest comparators:", {h: NAME[closest[h]] for h in LEADS})
print(numbers)
