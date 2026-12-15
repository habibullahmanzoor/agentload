"""Figures for the paper: ONE system (AgentLoad with its specialist module), final confirmation as the main result.

Rules kept from the earlier set: black text, no gray, no coloured shading patches on data figures, Figure 1 shows the
framework only (no data). Reads saved results; heavy parts come from the cache written by figures_successor_cache.py.

    python figures_successor.py            all figures and the review PDF
    python figures_successor.py 4 9        chosen figures
"""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Wedge
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results" / "v20_confirmation"
SUM = FINAL / "point_summary"
DEV = ROOT / "results" / "v19_horizon_specialists"
OUT = ROOT / "figure_inputs"
CACHE = OUT / "cache"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#000000"
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.titlecolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "legend.labelcolor": INK, "axes.linewidth": 0.6,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})
AG, FROZEN, MLP, MLPR, STAT, LGB, LGBD, CHR = ("#6a4ce2", "#c2185b", "#f47230", "#d99700", "#257de0", "#00946f",
                                                "#005a45", "#00a6c8")
POOL_COLOUR = {"lgbm": LGB, "chronos": CHR, "nbeats": MLP, "short": "#8c564b", "long": STAT, "seasonal": "#b5bd00"}
SRC = {"AUS": "Australia (2025)", "UCI": "Portugal (UCI)", "EUR": "European countries"}
SRC_COL = {"AUS": STAT, "UCI": MLP, "EUR": LGB}
LEADS = [1, 24, 168]
LEAD_COLUMNS = [("overall", "All leads"), ("h1", "1 h"), ("h24", "24 h"), ("h168", "168 h")]
RED_GREEN = matplotlib.colors.LinearSegmentedColormap.from_list(
    "rg", ["#b03a2e", "#f2b8ac", "#ffffff", "#a8d5b5", "#1b7a43"])
GREEN_RED = RED_GREEN.reversed()

NAME = {"original panel / ML-Poly": "ML-Poly", "original panel / ML-Poly+residual": "ML-Poly + correction",
        "original panel / ML-Poly per hour": "ML-Poly per hour", "original panel / BOA": "BOA",
        "original panel / BOA+residual": "BOA + correction", "original panel / BOA per hour": "BOA per hour",
        "original panel / Fixed-share": "Fixed-share", "original panel / Fixed-share+residual": "Fixed-share + correction",
        "original panel / Fixed-share per hour": "Fixed-share per hour", "original panel / DORM+": "DORM+",
        "original panel / DORM++residual": "DORM+ + correction", "original panel / DORM+ per hour": "DORM+ per hour",
        "original panel / Static ensemble": "Static ensemble", "original panel / LightGBM": "LightGBM (as used inside)",
        "original, constant": "LightGBM per period, adjusted", "original, raw": "LightGBM per period, unadjusted",
        "refit, constant": "LightGBM monthly, adjusted", "refit, raw": "LightGBM monthly, unadjusted"}
for base in ("original, constant", "original, raw", "refit, constant", "refit, raw"):
    NAME[base + " + correction"] = NAME[base] + " + correction"
ORIGINAL14 = list(NAME)[:14]
STRONG8 = [b + s for s in ("", " + correction") for b in ("original, constant", "original, raw", "refit, constant",
                                                          "refit, raw")]
FIVE = ["original panel / ML-Poly", "original panel / ML-Poly+residual", "original panel / ML-Poly per hour",
        "original panel / Static ensemble", "original panel / LightGBM", "refit, raw", "refit, raw + correction"]
FIVE_LABEL = ["ML-Poly", "ML-Poly + correction", "ML-Poly per hour", "Static ensemble", "LightGBM (inside)",
              "LightGBM monthly, unadjusted", "LightGBM monthly,\nunadjusted + correction"]


def clean_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.2, width=0.6, labelsize=6.8, colors=INK)


def save(fig, name, *, show_cell_colors=False):
    OUT.mkdir(parents=True, exist_ok=True)
    for label in fig.findobj(matplotlib.text.Text):
        label.set_color(INK)
    for ax in fig.axes:
        if not show_cell_colors:
            for image in ax.images:
                image.set_visible(False)
        ax.grid(False)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("figure", name, flush=True)


def gmean_change(ratio):
    return 100 * (np.exp(np.log(np.asarray(ratio, float)).mean()) - 1)


def tables():
    return dict(blocks=pd.read_csv(SUM / "blocks.csv"), comps=pd.read_csv(SUM / "comparisons.csv"),
                dm=pd.read_csv(SUM / "dm.csv"), changes=pd.read_csv(SUM / "metric_changes.csv"),
                levels=pd.read_csv(SUM / "metric_levels.csv"),
                metric_blocks=pd.read_csv(SUM / "metric_blocks.csv"))


# ------------------------------------------------------------------ Figure 1: the framework only
def figure_framework():
    H_COL, C_COL, RF_COL, RS_COL, S_COL, I_COL, X_COL = ("#5b3fd6", "#d62f4b", "#00805f", "#b97f00", "#a3005a",
                                                         "#005f86", "#5a7d00")
    red, green, blue, purple = "#c00000", "#1b7a43", "#1f5fae", "#3d2a99"
    W_IN, H_IN = 7.25, 5.45
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_IN)
    ax.set_ylim(0, H_IN)
    ax.axis("off")

    def box(x, y, w, h, face, edge, lw=1.0, style="-", z=1, r=0.06):
        ax.add_patch(FancyBboxPatch((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=lw, linestyle=style,
                                    zorder=z, boxstyle=f"round,pad=0,rounding_size={r}"))

    def text(x, y, string, size=6.6, weight="normal", colour=INK, ha="center", va="center", **kw):
        ax.text(x, y, string, fontsize=size, fontweight=weight, color=colour, ha=ha, va=va, linespacing=1.15,
                zorder=9, **kw)

    def arrow(p0, p1, colour=INK, lw=1.3, style="-", scale=9, z=3):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=scale, linewidth=lw, color=colour,
                                     linestyle=style, zorder=z, shrinkA=0, shrinkB=0))

    def towards(p0, p1, r0, r1):
        p0, p1 = np.array(p0, float), np.array(p1, float)
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        return tuple(p0 + u * r0), tuple(p1 - u * r1)

    def module(centre, radius, colour, tag):
        ax.add_patch(Circle(centre, radius, facecolor=colour, edgecolor=INK, linewidth=0.9, zorder=6))
        ax.text(*centre, tag, fontsize=7.0, fontweight="bold", color="white", ha="center", va="center", zorder=9)

    def label(x, y, name, does, colour):
        text(x, y, name, 6.8, "bold", colour)
        if does:
            text(x, y - 0.105, does, 6.0, va="top")

    # ---- Stage 1
    box(0.04, 4.93, 7.17, 0.48, "#eef4fc", blue, 1.0, z=0)
    text(0.12, 5.30, "STAGE 1  Offline (once)", 8.2, "bold", blue, ha="left")
    for x, w, string in [(0.12, 1.88, "1.1  Split the load history by time:\ntraining, then calibration"),
                         (2.30, 2.20, "1.2  Prepare six forecasters per horizon\n(five trained; Chronos-Bolt pretrained)"),
                         (4.80, 2.33, "1.3  Bias-correct them; the agent warms up\nits memory on the calibration days")]:
        box(x, 4.965, w, 0.255, "white", blue, 0.8)
        text(x + w / 2, 5.092, string, 6.4)
    for x0, x1 in [(2.02, 2.28), (4.52, 4.78)]:
        arrow((x0, 5.092), (x1, 5.092), lw=1.4)
    box(0.04, 0.04, 7.17, 4.81, "#f4faf5", green, 1.0, z=0)
    text(0.12, 4.72, "STAGE 2  Online: the agent's loop at every issue time $t$", 8.2, "bold", green, ha="left")

    # ---- the environment (outside the agent)
    box(0.12, 2.18, 0.98, 1.60, "white", INK, 1.2)
    text(0.61, 3.62, "2.1  RECEIVE", 7.4, "bold")
    text(0.61, 3.45, "from the power\nsystem", 6.3, va="top")
    text(0.61, 2.80, "past load\n\ncalendar", 6.8)

    # ---- the agent
    box(1.34, 0.30, 4.66, 4.26, "#f1eefc", purple, 3.0, z=0.5, r=0.14)
    text(3.67, 4.42, "AgentLoad: one learning forecasting agent", 9.4, "bold", purple)
    text(1.46, 4.17, "same pipeline for each horizon:", 6.4, ha="left")
    for i, h in enumerate(("1 h", "24 h", "168 h")):
        x = 3.27 + i * 0.86
        box(x, 4.09, 0.56, 0.17, "white", purple, 1.1)
        text(x + 0.28, 4.175, h, 6.8, "bold", purple)
        if i < 2:
            arrow((x + 0.57, 4.175), (x + 0.85, 4.175), purple, 1.5, scale=9)
    text(3.67, 3.98, "arrows: messages (weights, and forecasts used as stand-ins for outcomes not yet known)", 5.8)
    text(1.46, 3.78, "2.2  DECIDE  (seven modules)", 7.4, "bold", ha="left")

    box(1.44, 1.80, 0.74, 1.76, "white", INK, 0.9, ":")
    text(1.81, 3.45, "6 forecasters", 6.4, "bold")
    names = {"lgbm": "LightGBM", "chronos": "Chronos", "long": "long-term", "short": "short-term",
             "seasonal": "seasonal", "nbeats": "N-BEATS"}
    for i, n in enumerate(["lgbm", "chronos", "long", "short", "seasonal", "nbeats"]):
        y = 3.22 - i * 0.255
        ax.add_patch(plt.Rectangle((1.50, y - 0.043), 0.086, 0.086, facecolor=POOL_COLOUR[n], edgecolor=INK,
                                   linewidth=0.5, zorder=6))
        text(1.62, y, names[n], 6.0, ha="left")

    A1, A2, A3, A4 = (2.72, 3.20), (3.76, 3.20), (3.76, 2.47), (3.76, 1.86)
    A5, BL, A6, A7 = (4.76, 2.47), (5.31, 2.47), (5.70, 2.47), (5.31, 3.02)
    arrow((2.18, A1[1]), (A1[0] - 0.29, A1[1]))
    for y in (A3[1], A4[1]):
        arrow((2.18, y), (A3[0] - 0.18, y), lw=1.0)
    arrow((A1[0] + 0.29, A1[1]), (A2[0] - 0.18, A2[1]), H_COL, 1.6)
    for start, r0, colour in [(A1, 0.29, H_COL), (A2, 0.18, C_COL), (A3, 0.18, RF_COL), (A4, 0.18, RS_COL)]:
        p0, p1 = towards(start, A5, r0, 0.34)
        arrow(p0, p1, colour, 1.6, scale=9)
    ax.plot([A5[0] + 0.32, BL[0] - 0.07], [A5[1], BL[1]], color=S_COL, linewidth=1.6, zorder=3)
    arrow((BL[0] + 0.07, BL[1]), (A6[0] - 0.175, A6[1]), S_COL, 1.6, scale=8)
    arrow((A7[0], A7[1] - 0.185), (BL[0], BL[1] + 0.085), X_COL, 1.6, scale=8)
    module(A1, 0.27, H_COL, "1")
    label(A1[0], 2.82, "Horizon module", "weighs the six forecasts", H_COL)
    module(A2, 0.18, C_COL, "2")
    label(A2[0], 3.58, "Correction module", "fixes recent errors", C_COL)
    module(A3, 0.18, RF_COL, "3")
    text(A3[0], 2.20, "Ridge module, fast", 6.4, "bold", RF_COL)
    module(A4, 0.18, RS_COL, "4")
    text(A4[0], 1.58, "Ridge module, slow", 6.4, "bold", "#8a5e00")
    module(A5, 0.32, S_COL, "5")
    label(A5[0], 2.03, "Supervisor module", "weighs the\nfour options", S_COL)
    ax.add_patch(Circle(BL, 0.07, facecolor=INK, edgecolor=INK, zorder=6))
    text(BL[0], BL[1] - 0.15, "average", 5.3, "bold")
    module(A6, 0.175, I_COL, "6")
    label(A6[0], 2.17, "Interval\nmodule", "", I_COL)
    text(A6[0], 1.95, "90% range", 6.0)
    module(A7, 0.18, X_COL, "7")
    text(A7[0], 3.70, "Specialist module", 6.8, "bold", X_COL)
    text(A7[0] - 0.08, 3.585, "24 h and 168 h only; own models\non past load and calendar, refit\nevery 30 days; averaged with 5", 5.4, va="top")

    # ---- memory
    box(1.46, 1.04, 4.42, 0.34, "#fff6d8", "#8a5e00", 1.4)
    text(3.67, 1.28, "MEMORY (kept between forecasts)", 7.0, "bold", "#6b4a00")
    text(3.67, 1.125, "forecaster weights  |  correction settings  |  ridge fits  |  trust in options  |  recent "
         "errors  |  specialist fits", 5.7)
    for x in (2.72, 4.76):
        arrow((x, 1.39), (x, 1.52), "#8a5e00", 1.8, scale=10)
    text(2.12, 1.52, "modules read memory", 6.0, "bold", "#6b4a00")

    # ---- evaluate and learn
    box(1.46, 0.40, 4.42, 0.40, "#fdeaea", red, 1.5)
    text(3.67, 0.68, "2.5  EVALUATE and LEARN", 7.4, "bold", red)
    text(3.67, 0.50, "compare each earlier forecast with the true load, update every module's memory,\n"
         "and refit the specialist models every 30 days", 6.0)
    arrow((3.67, 0.81), (3.67, 1.03), red, 2.4, scale=13)
    text(3.76, 0.915, "update", 6.4, "bold", red, ha="left")

    # ---- action and delayed outcome (outside the agent)
    box(6.16, 1.88, 0.99, 1.90, "white", INK, 1.2)
    text(6.655, 3.62, "2.3  ACT", 7.4, "bold")
    text(6.655, 3.45, "issue the load\nforecast for $t+h$\nand a 90% range", 6.3, va="top")
    u = np.linspace(0, 1, 240)  # an illustrative sketch drawn from a formula, not from any data set
    gx = 6.23 + 0.85 * u
    shape = np.sin(2 * np.pi * (2 * u - 0.25)) + 0.30 * np.sin(2 * np.pi * (4 * u - 0.1))
    forecast = 2.52 + 0.19 * shape
    half = 0.055 + 0.03 * u
    truth = forecast + 0.028 * np.sin(2 * np.pi * 7 * u) * (0.4 + u)
    ax.plot(gx, forecast - half, color=I_COL, linewidth=0.5, zorder=4)
    ax.plot(gx, forecast + half, color=I_COL, linewidth=0.5, zorder=4)
    ax.plot(gx, forecast, color=I_COL, linewidth=1.2, zorder=5)
    ax.plot(gx, truth, color=INK, linewidth=0.8, linestyle=(0, (2.5, 1)), zorder=5)
    text(6.655, 2.04, "sketch: forecast, range;\ndashed: true load,\nseen only later", 5.9)
    arrow((A6[0] + 0.19, A6[1]), (6.15, A6[1]), I_COL, 2.2, scale=12, z=8)
    box(6.16, 0.40, 0.99, 1.02, "white", red, 1.5)
    text(6.655, 1.26, "2.4  WAIT", 7.4, "bold", red)
    text(6.655, 1.12, "the true load\narrives only\nwhen time $t+h$\nis reached", 6.4, va="top")
    arrow((6.655, 1.87), (6.655, 1.43), red, 2.2, scale=12)
    arrow((6.15, 0.60), (5.89, 0.60), red, 2.4, scale=13, z=8)
    arrow((1.10, 2.98), (1.44, 2.98), INK, 1.8, scale=11, z=8)
    save(fig, "fig1_framework")


# ------------------------------------------------------------------ Figure 2: the confirmation data
def figure_data():
    proposal = json.loads((DEV / "FINAL_TEST_PROPOSAL.json").read_text())
    files = {"AUS": "aemo", "UCI": "uci", "EUR": "europe"}
    fig, axes = plt.subplots(3, 2, figsize=(7.25, 4.1), gridspec_kw=dict(width_ratios=[3.2, 1]))
    for row, ds in enumerate(("AUS", "UCI", "EUR")):
        observed = pd.read_csv(ROOT / "data" / "final_confirmation" / f"{files[ds]}_completed_hours.observed.csv",
                               index_col="timestamp", parse_dates=True)
        ends = [pd.Timestamp(t) for t in proposal["sources"][ds]["test_ends"]]
        first_start = ends[0] - pd.Timedelta(days=90)
        start = first_start - pd.Timedelta(days=200)
        stop = ends[-1] + pd.Timedelta(days=1)
        series = observed.iloc[:, 0].loc[start:stop]
        by_day = series.resample("D")
        daily = by_day.mean().where(by_day.count() == 24)
        ax = axes[row, 0]
        ax.plot(daily.index, daily.values, color=SRC_COL[ds], linewidth=0.7)
        for k, edge in enumerate([first_start] + ends[:-1]):
            ax.axvline(edge, color=INK, linewidth=0.7, linestyle=(0, (3, 2)))
            ax.annotate(f"p{k + 1}", (edge + pd.Timedelta(days=45), 1.0), xycoords=("data", "axes fraction"),
                        ha="center", va="bottom", fontsize=6.2)
        ax.set_title(f"{SRC[ds]}: daily mean load, {observed.columns[0]}", fontsize=7.4, loc="left", pad=9)
        ax.set_ylabel({"AUS": "demand (MW)", "UCI": "load (kW)", "EUR": "load (MW)"}[ds], fontsize=6.8)
        ax.xaxis.set_major_locator(matplotlib.dates.AutoDateLocator(maxticks=8))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
        clean_axes(ax)
        span = observed.loc[ends[-1] - pd.Timedelta(days=365):ends[-1]]
        norm = span / span.median()
        profile = norm.groupby(norm.index.hour).mean()
        for column in profile:
            axes[row, 1].plot(profile.index, profile[column], color=SRC_COL[ds], linewidth=0.7, alpha=0.85)
        axes[row, 1].set_title(f"daily profile ({observed.shape[1]} series)", fontsize=7.4, loc="left")
        axes[row, 1].set_xticks([0, 6, 12, 18, 23])
        clean_axes(axes[row, 1])
    fig.suptitle("Confirmation data. Dashed lines: start of each 90-day test period (p1 to p4).", fontsize=7.4,
                 y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=1.0, w_pad=0.8)
    save(fig, "fig2_data")


# ------------------------------------------------------------------ Figure 3: all methods on the confirmation
def figure_heatmap(t):
    blocks, experts = t["blocks"], pd.read_csv(CACHE / "experts_blocks.csv")
    cols = [(d, h) for h in LEADS for d in ("AUS", "UCI", "EUR")]
    rows = {}
    frozen = blocks[blocks.against == "frozen AgentLoad"]
    rows["AgentLoad"] = frozen.groupby(["dataset", "horizon"]).candidate_nmae.mean()
    for key, label in [("lgbm", "LightGBM (per period, adjusted)"), ("chronos", "Chronos-Bolt"),
                       ("long", "Long-term"), ("short", "Short-term"), ("seasonal", "Seasonal"),
                       ("nbeats", "N-BEATS")]:
        rows[label] = experts[experts.method == key].groupby(["dataset", "horizon"]).nmae.mean()
    for key in ["original panel / ML-Poly", "original panel / ML-Poly+residual", "original panel / ML-Poly per hour",
                "original panel / Static ensemble", "refit, raw", "refit, raw + correction"]:
        rows[NAME.get(key, key)] = blocks[blocks.against == key].groupby(["dataset", "horizon"]).reference_nmae.mean()
    table = pd.DataFrame({k: [v[c] for c in cols] for k, v in rows.items()}, index=pd.MultiIndex.from_tuples(cols)).T
    ranked = table.rank(axis=0).mean(axis=1).sort_values().index.drop("AgentLoad")
    table = table.loc[["AgentLoad", *ranked]]
    ratio = table / table.min(axis=0)
    table.to_csv(OUT / "heatmap_values.csv")
    fig, ax = plt.subplots(figsize=(7.25, 4.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "column_rank", ["#92c7ee", "#d4e9fb", "#ffffff"])
    ax.imshow(np.clip(ratio.values, 1, 1.6), cmap=cmap, aspect="auto", vmin=1, vmax=1.6)
    for i in range(len(table.index)):
        for j in range(len(cols)):
            best = np.isclose(table.values[i, j], table.values[:, j].min())
            ax.text(j, i, f"{table.values[i, j]:.2f}", ha="center", va="center", fontsize=6.4,
                    color=INK, fontweight="bold" if best else "normal")
            if best:
                ax.add_patch(plt.Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, fill=False, edgecolor=INK,
                                           linewidth=1.6))
    ax.set_xticks(range(len(cols)), [f"{h} h\n{d}" for d, h in cols], fontsize=7)
    ax.set_yticks(range(len(table.index)), list(table.index), fontsize=7)
    for tick, name in zip(ax.get_yticklabels(), table.index):
        if name == "AgentLoad":
            tick.set_fontweight("bold")
            tick.set_color(AG)
    for x in (2.5, 5.5):
        ax.axvline(x, color="white", linewidth=2)
    ax.tick_params(length=0)
    ax.set_title("nMAE (%) on the confirmation, mean of four test periods and five seeds.  Bold and outlined: best in "
                 "column.\nDeeper blue: closer to the best in that column. AgentLoad first, then comparators by mean rank.",
                 fontsize=7.4, loc="left")
    save(fig, "fig3_all_models", show_cell_colors=True)


# ------------------------------------------------------------------ Figure 4: main result against 22 comparators
def dev_means(comparator_names):
    """Mean over development tests 4 and 5 of the revised system's change (all sources)."""
    out = {}
    for test in ("test4", "test5"):
        frame = pd.read_csv(DEV / f"replay_{test}" / "comparisons.csv")
        frame = frame[frame.source == "all"]
        for name in comparator_names:
            for h in LEADS:
                value = frame[(frame.against == name) & (frame.horizon == h)].change_pct
                out.setdefault((name, h), []).append(float(value.iloc[0]) if len(value) else np.nan)
    return {k: float(np.nanmean(v)) for k, v in out.items()}


def figure_main_results(t):
    blocks, comps, dm = t["blocks"], t["comps"], t["dm"]
    names = ORIGINAL14 + STRONG8
    ypos = {n: (i if i < 14 else i + 1) for i, n in enumerate(names)}
    dev = dev_means(names)
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 6.0), sharey=True)
    for ax, h in zip(axes, LEADS):
        lows, highs = [], []
        for n in names:
            r = blocks[(blocks.against == n) & (blocks.horizon == h)]
            points = 100 * (r.ratio.values - 1)
            mean = float(comps[(comps.against == n) & (comps.horizon == h) & (comps.source == "all")].change_pct.iloc[0])
            lows.append(points.min())
            highs.append(points.max())
            y = ypos[n]
            for source, marker, shift in zip(SRC, ("o", "s", "^"), (-0.17, 0, 0.17)):
                source_points = points[r.dataset.eq(source).to_numpy()]
                assert len(source_points) == 4
                ax.plot(source_points, np.full(len(source_points), y + shift), marker,
                        color=SRC_COL[source], markersize=2.5, linestyle="none")
            if not np.isnan(dev[(n, h)]):
                ax.plot(dev[(n, h)], y + 0.30, "D", color="white", markeredgecolor=INK, markersize=3.6,
                        markeredgewidth=0.8, zorder=4)
            ax.plot(mean, y, "D", color=AG, markersize=4.8, markeredgecolor="white", markeredgewidth=0.5, zorder=5)
            cells = dm[(dm.against == n) & (dm.horizon == h)]
            sig = int(((cells.p_holm < 0.05) & (cells.delta < 0)).sum())
            ax.annotate(f"{mean:+.1f}", (1.0, y), xycoords=("axes fraction", "data"), xytext=(2, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=5.8, color=AG, fontweight="bold")
            ax.annotate(f"{sig}/3", (1.0, y), xycoords=("axes fraction", "data"), xytext=(26, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=5.8)
        pad = 0.06 * (max(highs) - min(lows))
        ax.set_xlim(min(lows) - pad, max(max(highs), 0) + pad)
        ax.axvline(0, color=INK, linewidth=0.9)
        ax.axhline(14, color=INK, linewidth=0.5)
        ax.set_title(f"{h} h ahead", fontsize=8, fontweight="bold", pad=10)
        ax.annotate("mean", (1.0, 1.0), xycoords="axes fraction", xytext=(2, 3), textcoords="offset points",
                    fontsize=5.8, ha="left", va="bottom", color=AG, fontweight="bold")
        ax.annotate("sig.", (1.0, 1.0), xycoords="axes fraction", xytext=(26, 3), textcoords="offset points",
                    fontsize=5.8, ha="left", va="bottom")
        ax.set_xlabel("error change of AgentLoad (%)", fontsize=6.8)
        clean_axes(ax)
    axes[0].set_yticks([ypos[n] for n in names], [NAME[n] for n in names], fontsize=6.2)
    axes[0].set_ylim(23.6, -0.9)
    handles = [Line2D([], [], marker="D", color=AG, linestyle="none", label="confirmation: mean of 12 blocks"),
               *[Line2D([], [], marker=marker, color=SRC_COL[source], linestyle="none", markersize=3,
                        label=source) for source, marker in zip(SRC, ("o", "s", "^"))],
               Line2D([], [], marker="D", color="white", markeredgecolor=INK, linestyle="none", markersize=4,
                      label="development tests 4 and 5: mean")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=6.6)
    fig.suptitle("Left of zero: AgentLoad has lower error. Markers show source-period blocks. Diamonds pool all sources by lead.  "
                 "'sig.' = source cells of 3 where it is significantly better\n(Diebold-Mariano, Holm).  Above the "
                 "line: the 14 standard comparison methods; below it: 8 stronger LightGBM versions.", fontsize=6.8,
                 y=0.998)
    fig.tight_layout(rect=(0, 0.035, 0.96, 0.965), w_pad=2.6)
    save(fig, "fig4_main_results")


# ------------------------------------------------------------------ Figure 5: example week
def figure_traces():
    ex = pd.read_csv(CACHE / "example_week.csv")
    fig, axes = plt.subplots(3, 3, figsize=(9, 6.1))
    shown = [("lightgbm_refit", LGBD, "--", "LightGBM monthly, unadjusted"),
             ("mlpoly", MLP, ":", "ML-Poly"), ("agentload", AG, "-", "AgentLoad")]
    titles = {"AUS": "Australia (NSW)", "UCI": "Portugal (MT_204)", "EUR": "Europe (BG)"}
    for row, source in enumerate(SRC):
        for col, h in enumerate(LEADS):
            ax = axes[row, col]
            d = ex[(ex.dataset == source) & (ex.horizon == h)].sort_values("target_hour")
            assert len(d) == 168
            when = pd.to_datetime(d.target_hour, unit="h")
            ax.plot(when, d.observed, color=INK, linewidth=1.0, label="Observed")
            for column, colour, style, label in shown:
                ax.plot(when, d[column], color=colour, linestyle=style, linewidth=0.85, label=label)
            ax.set_title(f"{titles[source]} | {h} h", fontsize=8, loc="left")
            ax.xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=2))
            ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
            if col == 0:
                ax.set_ylabel("Load (kW)" if source == "UCI" else "Load (MW)", fontsize=7)
            clean_axes(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle("Forecast examples by source and lead\n"
                 "First series of each source, forecasts issued in week 3 of the last confirmation period, seed 7. "
                 "Dates show target times.", fontsize=9, y=0.995)
    fig.tight_layout(rect=(0, 0.055, 1, 0.94), h_pad=1.25)
    save(fig, "fig5_forecast_examples")


# ------------------------------------------------------------------ Figure 6: all error measures
def source_table(fig, rect, labels, rows, title):
    ax = fig.add_axes(rect)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=7.3, pad=3)
    table = ax.table(cellText=rows, colLabels=labels, bbox=[0, 0, 1, 1], cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(6.4)
    for (row, _), cell in table.get_celld().items():
        cell.set_facecolor("white")
        cell.set_edgecolor(INK)
        cell.set_linewidth(0.35 if row == 0 else 0)
        if row == 0:
            cell.set_text_props(weight="bold")


def metric_pair(t, source, h, comparator):
    blocks = t["metric_blocks"]
    subset = blocks[(blocks.dataset == source) & (blocks.horizon == h)]
    mine = subset[subset.method == "prototype"].set_index("origin").sort_index()
    reference = subset[subset.method == comparator].set_index("origin").sort_index()
    assert len(mine) == 4 and mine.index.equals(reference.index)
    return mine, reference


def figure_metrics(t):
    changes = t["changes"]
    metrics = [("nMAE", "nMAE"), ("MAPE", "MAPE"), ("sMAPE", "sMAPE"), ("WAPE", "WAPE"), ("MASE", "MASE"),
               ("nRMSE", "nRMSE"), ("PeakAPE", "Daily-peak error"), ("P95", "95th-pct. error"),
               ("winkler", "Range (Winkler) score")]
    labels = ["ML-Poly", "+ correction", "per hour", "Static", "LGBM inside", "LGBM monthly", "monthly + corr."]
    fig, axes = plt.subplots(1, 4, figsize=(7.25, 5.9), sharey=True)
    for ax, (column, title) in zip(axes, LEAD_COLUMNS):
        values = np.array([[changes[(changes.against == b) & (changes.metric == m)][column].iloc[0] for b in FIVE]
                           for m, _ in metrics])
        ax.imshow(np.clip(values, -8, 8), cmap=GREEN_RED, norm=matplotlib.colors.TwoSlopeNorm(0, -8, 8),
                  aspect="auto")
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                ax.text(j, i, f"{values[i, j]:+.1f}", ha="center", va="center", fontsize=5.4,
                        color="white" if abs(values[i, j]) > 5.5 else INK,
                        fontweight="bold" if values[i, j] > 0 else "normal")
        ax.set_title(title if column == "overall" else f"{title} ahead", fontsize=8, fontweight="bold")
        ax.set_xticks(range(len(FIVE)), labels, rotation=60, ha="right", fontsize=6.0)
        ax.axhline(len(metrics) - 1.5, color=INK, linewidth=0.8)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(metrics)), [label for _, label in metrics], fontsize=7)
    fig.suptitle("Confirmation, pooled across sources: AgentLoad's change (%) in each measure against each baseline.  Negative values favour AgentLoad; " 
                 " bold positive: AgentLoad worse.\nLGBM = LightGBM; 'monthly' = retrained "
                 "monthly, unadjusted.", fontsize=7.2, y=0.995)
    fig.tight_layout(rect=(0, 0.42, 1, 0.96), w_pad=0.4)
    rows = []
    for h in LEADS:
        for source in SRC:
            mine, ref = metric_pair(t, source, h, "refit, raw")
            rows.append([source, str(h), *[f"{gmean_change(mine[m] / ref[m]):+.1f}" for m, _ in metrics]])
    source_table(fig, (0.10, 0.015, 0.88, 0.30),
                 ["Source", "Lead (h)", "nMAE", "MAPE", "sMAPE", "WAPE", "MASE", "nRMSE", "Peak", "P95", "Range"],
                 rows, "By source and lead: AgentLoad change (%) vs monthly unadjusted LightGBM")
    save(fig, "fig6_all_metrics")


# ------------------------------------------------------------------ Figure 7: ranges
def figure_intervals(t):
    changes, levels = t["changes"], t["levels"].set_index(["method", "horizon"])
    colours = [MLP, MLPR, "#8c6d1f", STAT, LGB, LGBD, "#7aa800"]
    fig = plt.figure(figsize=(7.25, 7.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    ax = fig.add_subplot(grid[0, :])
    k_n = len(FIVE)
    for k, (name, label, colour) in enumerate(zip(FIVE, FIVE_LABEL, colours)):
        row = changes[(changes.against == name) & (changes.metric == "winkler")].iloc[0]
        values = [row[c] for c, _ in LEAD_COLUMNS]
        x = np.arange(4) + (k - (k_n - 1) / 2) * 0.12
        ax.bar(x, values, width=0.115, color=colour, label=label.replace("\n", " "))
        for xi, v in zip(x, values):
            ax.annotate(f"{v:+.1f}", (xi, v), xytext=(0, 2 if v >= 0 else -2), textcoords="offset points",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=5.0)
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_xticks(range(4), [label for _, label in LEAD_COLUMNS])
    ax.set_ylabel("range-score change\nof AgentLoad (%)", fontsize=6.8)
    ax.set_title("AgentLoad range (Winkler) score, pooled across sources", fontsize=7.4, loc="left")
    ax.legend(frameon=False, fontsize=5.8, ncol=4, loc="lower left")
    ax.set_ylim(min(-14, ax.get_ylim()[0] - 4), ax.get_ylim()[1] + 1)
    clean_axes(ax)
    shown = [("prototype", "AgentLoad", AG),
             *zip(FIVE, [f.replace("\n", " ") for f in FIVE_LABEL], colours)]
    for cell, column, title in [(grid[1, 0], "coverage", "coverage, % (target 90)"),
                                (grid[1, 1], "width", "mean range width (scaled load, %)")]:
        ax = fig.add_subplot(cell)
        for k, (name, label, colour) in enumerate(shown):
            values = [levels.loc[(name, h), column] for h in LEADS]
            ax.plot(np.arange(3) + (k - 3.5) * 0.095, values, "o", color=colour, label=label, markersize=3.8)
        for i, h in enumerate(LEADS):
            value = levels.loc[("prototype", h), column]
            ax.annotate(f"{value:.1f}", (i - 3.5 * 0.095, value), xytext=(-3, 0), textcoords="offset points", ha="right",
                        va="center", fontsize=6.0, color=AG, fontweight="bold")
        if column == "coverage":
            ax.axhline(90, color=INK, linewidth=0.8, linestyle=(0, (3, 2)))
            legend_handles, legend_labels = ax.get_legend_handles_labels()
        ax.set_xticks(range(3), ["1 h", "24 h", "168 h"])
        ax.set_xlim(-0.9, 2.5)
        ax.set_title(title, fontsize=7.4, loc="left")
        clean_axes(ax)
    fig.legend(legend_handles, legend_labels, loc="lower center", bbox_to_anchor=(0.5, 0.29),
               ncol=5, frameon=False, fontsize=6.0)
    fig.tight_layout(rect=(0, 0.36, 1, 1), w_pad=1.2, h_pad=1.2)
    rows = []
    for h in LEADS:
        for source in SRC:
            mine, ref = metric_pair(t, source, h, "refit, raw")
            rows.append([source, str(h), f"{mine.coverage.mean():.1f}", f"{mine.width.mean():.1f}",
                         f"{gmean_change(mine.winkler / ref.winkler):+.1f}"])
    source_table(fig, (0.08, 0.02, 0.90, 0.21),
                 ["Source", "Lead (h)", "Coverage (%)", "Scaled width (%)", "Range score change (%)"],
                 rows, "AgentLoad by source and lead. Range score change vs monthly unadjusted LightGBM.")
    save(fig, "fig7_ranges")


# ------------------------------------------------------------------ Figure 8: what the specialist module adds
def figure_specialist(t):
    blocks, comps = t["blocks"], t["comps"]
    ablation = comps[comps.against == "frozen AgentLoad"].set_index(["source", "horizon"])
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.95), sharey=True)
    for ax, h in zip(axes, LEADS):
        for i, source in enumerate(SRC):
            rows = blocks[(blocks.against == "frozen AgentLoad") & (blocks.horizon == h)
                          & (blocks.dataset == source)]
            assert len(rows) == 4
            value = float(ablation.loc[(source, h), "change_pct"])
            ax.plot(100 * (rows.ratio - 1), np.full(len(rows), i - 0.13), "o",
                    color=SRC_COL[source], markersize=3, markerfacecolor="white")
            ax.plot(value, i, "D", color=SRC_COL[source], markersize=5,
                    markeredgecolor=INK, markeredgewidth=0.5)
            ax.text(0.97, i + 0.20, f"{value:+.2f}%", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=7.5, fontweight="bold")
        ax.axvline(0, color=INK, linewidth=0.65)
        ax.set_title(f"{h} h ahead", fontsize=8.5)
        ax.set_yticks(range(3), list(SRC))
        ax.set_ylim(2.5, -0.55)
        ax.set_xlabel("nMAE change (%)", fontsize=7)
        if h == 1:
            ax.set_xlim(-0.5, 0.5)
            ax.set_xticks([-0.5, 0, 0.5])
        else:
            ax.margins(x=0.20)
        clean_axes(ax)
    fig.suptitle("AgentLoad against AgentLoad without module 7\n"
                 "Confirmation: diamonds and labels show source means; circles show periods. "
                 "The 1 h forecasts are identical.", fontsize=8, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save(fig, "fig8_specialist_module")


# ------------------------------------------------------------------ Figure 9: all six evaluations
def figure_evaluations(t):
    def frame_of(test):
        if test == "conf":
            return t["comps"]
        return pd.read_csv(DEV / f"replay_{test}" / "comparisons.csv")

    labels = ["Test 1", "Test 2", "Test 3", "Test 4", "Test 5", "Confirmation"]
    tests = ["test1", "test2", "test3", "test4", "test5", "conf"]
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 3.0), sharey=True)
    for ax, h in zip(axes, LEADS):
        new, old = [], []
        for test in tests:
            f = frame_of(test)
            f = f[(f.source == "all") & (f.horizon == h)]
            to_frozen = float(f[f.against == "frozen AgentLoad"].change_pct.iloc[0])
            panel = f[f.against != "frozen AgentLoad"].change_pct.to_numpy(float)
            new.append(panel.max())
            old.append(100 * ((1 + panel / 100) / (1 + to_frozen / 100) - 1).max())
        ax.plot(range(6), old, "o-", color=FROZEN, linewidth=1.0, markersize=6.2, markerfacecolor="white",
                linestyle="--", label="AgentLoad without module 7")
        ax.plot(range(6), new, "D-", color=AG, linewidth=1.0, markersize=4.8, label="AgentLoad")
        for x, (a, b) in enumerate(zip(new, old)):
            ax.annotate(f"{a:+.1f}", (x, a), xytext=(0, -7), textcoords="offset points", ha="center", va="top",
                        fontsize=5.6, color=AG, fontweight="bold")
            if h != 1:
                ax.annotate(f"{b:+.1f}", (x, b), xytext=(0, 5), textcoords="offset points", ha="center",
                            va="bottom", fontsize=5.6, color=FROZEN, fontweight="bold")
        ax.axhline(0, color=INK, linewidth=0.9)
        ax.axvline(4.5, color=INK, linewidth=0.6, linestyle=(0, (3, 2)))
        ax.set_xticks(range(6), labels, rotation=40, ha="right", fontsize=6.4)
        ax.set_title(f"{h} h ahead", fontsize=8, fontweight="bold")
        ax.margins(y=0.2)
        clean_axes(ax)
    axes[0].set_ylabel("change vs the strongest comparator (%)", fontsize=6.6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=7)
    fig.suptitle("Pooled across sources: strongest comparator on each evaluation (14 standard methods on tests 1-3; plus 8 stronger LightGBM "
                 "versions on tests 4, 5 and the confirmation).\nBelow zero: lower error than every comparator.  "
                 "Dashed line: tests 1-5 were development data for AgentLoad.", fontsize=6.6, y=1.0)
    fig.tight_layout(rect=(0, 0.075, 1, 0.9), w_pad=0.6)
    save(fig, "fig9_all_evaluations")


STEPS = {"1": lambda t: figure_framework(), "2": lambda t: figure_data(), "3": figure_heatmap,
         "4": figure_main_results, "5": lambda t: figure_traces(), "6": figure_metrics, "7": figure_intervals,
         "8": figure_specialist, "9": figure_evaluations}


def main():
    only = sys.argv[1:]
    t = tables()
    for key, step in STEPS.items():
        if not only or key in only:
            step(t)


if __name__ == "__main__":
    main()
