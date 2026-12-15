"""Readable versions of the approved AgentLoad figures, drawn at their printed size (no shrinking in LaTeX).

Same data and same content as figures_successor*.py. Changes: larger text (7.8 pt or more), titles that repeated the
captions removed, tables that were drawn inside figures moved to LaTeX (paper_tables.py), crowded layouts reorganised.
No model is run. The approved set in paper_final/figures_successor is not touched.

    python experiments/figures_readable.py            all figures
    python experiments/figures_readable.py main s1    chosen figures
"""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures_successor as fs  # noqa: E402
from figures_successor import (AG, CACHE, DEV, FIVE, FROZEN, INK, LEADS, LEAD_COLUMNS, LGB, LGBD, MLP, MLPR, NAME,  # noqa
                               ORIGINAL14, POOL_COLOUR, ROOT, SRC, SRC_COL, STAT, STRONG8, GREEN_RED)

for _k, _v in list(NAME.items()):   # "bias offset" wording for the LightGBM variants
    NAME[_k] = _v.replace(", unadjusted", "").replace(", adjusted", " + offset")

OUT = ROOT / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
WIDE = 6.5      # text width of an A4 portrait page, inches
LAND = 9.6      # width on a landscape page, inches
MIN_PT = 7.8

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8.5})

LEAD_NAME = {1: "1 hour ahead", 24: "1 day ahead", 168: "1 week ahead"}
SHORT = {"overall": "all", "h1": "1 hour", "h24": "1 day", "h168": "1 week"}
SRC_SHORT = {"AUS": "Australia", "UCI": "Portugal", "EUR": "Europe"}
FIVE_NAME = ["ML-Poly", "ML-Poly + correction", "ML-Poly per hour", "Static ensemble", "LightGBM (base forecaster)",
             "LightGBM monthly", "LightGBM monthly + correction"]
FIVE_COLOUR = [MLP, MLPR, "#8c6d1f", STAT, LGB, LGBD, "#5a7d00"]
REPORT = []


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.5, width=0.6, colors=INK)


def overlaps(fig):
    """Pairs of visible text labels whose boxes overlap by more than a small amount, and the smallest font used."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    items = []
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip():
            items.append((t.get_text().replace("\n", " "), t.get_window_extent(renderer), t.get_fontsize()))
    bad = []
    for i, (a, ba, _) in enumerate(items):
        for b, bb, _ in items[i + 1:]:
            w = min(ba.x1, bb.x1) - max(ba.x0, bb.x0)
            h = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)
            if w > 3 and h > 3 and not (a == b and abs(ba.x0 - bb.x0) < 1 and abs(ba.y0 - bb.y0) < 1):
                bad.append((a[:30], b[:30]))
    return bad, min(s for _, _, s in items)


def save(fig, name, *, cells=False):
    for label in fig.findobj(matplotlib.text.Text):
        if matplotlib.colors.to_hex(label.get_color()) != "#ffffff":
            if not getattr(label, "keep_colour", False):
                label.set_color(INK)
    for ax in fig.axes:
        if not cells:
            for image in ax.images:
                image.set_visible(False)
        ax.grid(False)
    bad, smallest = overlaps(fig)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight", pad_inches=0.02)
    from pypdf import PdfReader
    width = float(PdfReader(OUT / f"{name}.pdf").pages[0].mediabox.width) / 72
    REPORT.append((name, round(width, 2), smallest, len(bad)))
    print(f"{name}: width {width:.2f} in, smallest font {smallest} pt, overlapping labels {len(bad)}", bad[:6],
          flush=True)
    plt.close(fig)


# ------------------------------------------------------------------ framework (no data): drawn in LaTeX (TikZ)
def framework():
    """Figure 1 is figures/fig_framework.tex; compile it and make the PNG preview."""
    import shutil
    import subprocess
    import tempfile
    miktex = Path.home() / "AppData/Local/Programs/MiKTeX/miktex/bin/x64/pdflatex.exe"
    latex = shutil.which("pdflatex") or str(miktex)
    with tempfile.TemporaryDirectory() as work:
        subprocess.run([latex, "-interaction=nonstopmode", "-halt-on-error", "-disable-installer",
                        f"-output-directory={work}", "fig_framework.tex"], cwd=OUT, check=True, capture_output=True)
        shutil.copy(Path(work) / "fig_framework.pdf", OUT / "fig_framework.pdf")
    subprocess.run(["pdftoppm", "-r", "170", "-png", "-singlefile", str(OUT / "fig_framework.pdf"),
                    str(OUT / "fig_framework")], check=True)
    print("fig_framework: compiled from fig_framework.tex", flush=True)


def timeline():
    """Delayed-feedback timeline: figures/fig_timeline.tex compiled to PDF and PNG preview."""
    import shutil
    import subprocess
    import tempfile
    miktex = Path.home() / "AppData/Local/Programs/MiKTeX/miktex/bin/x64/pdflatex.exe"
    latex = shutil.which("pdflatex") or str(miktex)
    with tempfile.TemporaryDirectory() as work:
        subprocess.run([latex, "-interaction=nonstopmode", "-halt-on-error", "-disable-installer",
                        f"-output-directory={work}", "fig_timeline.tex"], cwd=OUT, check=True, capture_output=True)
        shutil.copy(Path(work) / "fig_timeline.pdf", OUT / "fig_timeline.pdf")
    subprocess.run(["pdftoppm", "-r", "170", "-png", "-singlefile", str(OUT / "fig_timeline.pdf"),
                    str(OUT / "fig_timeline")], check=True)
    print("fig_timeline: compiled from fig_timeline.tex", flush=True)


NAME["original panel / LightGBM"] = "LightGBM (base forecaster)"
SERIES = {"AUS": "New South Wales", "UCI": "client MT_204", "EUR": "Bulgaria"}


# ------------------------------------------------------------------ data
def data():
    proposal = json.loads((DEV / "FINAL_TEST_PROPOSAL.json").read_text())
    files = {"AUS": "aemo", "UCI": "uci", "EUR": "europe"}
    fig, axes = plt.subplots(3, 2, figsize=(WIDE, 5.6), gridspec_kw=dict(width_ratios=[2.7, 1]))
    for row, ds in enumerate(("AUS", "UCI", "EUR")):
        observed = pd.read_csv(ROOT / "data" / "final_confirmation" / f"{files[ds]}_completed_hours.observed.csv",
                               index_col="timestamp", parse_dates=True)
        ends = [pd.Timestamp(t) for t in proposal["sources"][ds]["test_ends"]]
        first = ends[0] - pd.Timedelta(days=90)
        series = observed.iloc[:, 0].loc[first - pd.Timedelta(days=200):ends[-1] + pd.Timedelta(days=1)]
        by_day = series.resample("D")
        daily = by_day.mean().where(by_day.count() == 24)
        ax = axes[row, 0]
        ax.plot(daily.index, daily.values, color=SRC_COL[ds], linewidth=0.8)
        for k, edge in enumerate([first] + ends[:-1]):
            ax.axvline(edge, color=INK, linewidth=0.7, linestyle=(0, (3, 2)))
            ax.annotate(f"p{k + 1}", (edge + pd.Timedelta(days=45), 1.0), xycoords=("data", "axes fraction"),
                        ha="center", va="bottom", fontsize=8)
        assert observed.columns[0] == {"AUS": "T1_NSW", "UCI": "MT_204", "EUR": "BG"}[ds]
        ax.set_title(f"{SRC[ds]}: {SERIES[ds]}", loc="left", pad=13, fontweight="bold")
        ax.set_ylabel({"AUS": "demand (MW)", "UCI": "load (kW)", "EUR": "load (MW)"}[ds])
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
        tidy(ax)
        span = observed.loc[ends[-1] - pd.Timedelta(days=365):ends[-1]]
        norm = span / span.median()
        profile = norm.groupby(norm.index.hour).mean()
        for column in profile:
            axes[row, 1].plot(profile.index, profile[column], color=SRC_COL[ds], linewidth=0.8, alpha=0.85)
        axes[row, 1].set_title(f"daily profile ({observed.shape[1]} series)", loc="left", pad=13)
        axes[row, 1].set_xticks([0, 6, 12, 18, 23])
        tidy(axes[row, 1])
    axes[2, 1].set_xlabel("hour of day")
    fig.tight_layout(h_pad=0.9, w_pad=1.2)
    save(fig, "fig_data")


# ------------------------------------------------------------------ all forecasters and methods
def all_methods(t):
    table = pd.read_csv(fs.OUT / "heatmap_values.csv", index_col=0, header=[0, 1])  # approved figure values
    assert table.shape[1] == 9 and list(table.index)[0] == "AgentLoad"
    label = {"LightGBM (per period, adjusted)": "LightGBM (base forecaster)",
             "LightGBM monthly, unadjusted + correction": "LightGBM monthly + correction",
             "LightGBM monthly, unadjusted": "LightGBM monthly"}
    names = [label.get(n, n) for n in table.index]
    values = table.to_numpy(float)
    ratio = values / values.min(axis=0)
    fig, ax = plt.subplots(figsize=(WIDE, 4.7))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("rank", ["#92c7ee", "#d4e9fb", "#ffffff"])
    ax.imshow(np.clip(ratio, 1, 1.6), cmap=cmap, aspect="auto", vmin=1, vmax=1.6)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            best = np.isclose(values[i, j], values[:, j].min())
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=8.4,
                    fontweight="bold" if best else "normal")
            if best:
                ax.add_patch(plt.Rectangle((j - 0.47, i - 0.45), 0.94, 0.90, fill=False, edgecolor=INK, linewidth=1.6))
    ax.set_xticks(range(9), ["Austr.", "Portug.", "Europe"] * 3, fontsize=8)
    ax.xaxis.tick_top()
    for k, h in enumerate(LEADS):
        ax.annotate(LEAD_NAME[h], (3 * k + 1, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 19),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_yticks(range(len(names)), names, fontsize=8.4)
    ax.get_yticklabels()[0].set_fontweight("bold")
    for x in (2.5, 5.5):
        ax.axvline(x, color="white", linewidth=3)
    ax.tick_params(length=0)
    fig.tight_layout()
    save(fig, "fig_all_methods", cells=True)


# ------------------------------------------------------------------ main result
def main_result(t):
    blocks, comps, dm = t["blocks"], t["comps"], t["dm"]
    names = ORIGINAL14 + STRONG8
    ypos = {n: (i if i < 14 else i + 1) for i, n in enumerate(names)}
    dev = fs.dev_means(names)
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 8.3), sharey=True)
    for ax, h in zip(axes, LEADS):
        lows, highs = [], []
        for n in names:
            r = blocks[(blocks.against == n) & (blocks.horizon == h)]
            points = -100 * (r.ratio.values - 1)
            mean = -float(comps[(comps.against == n) & (comps.horizon == h) & (comps.source == "all")].change_pct.iloc[0])
            lows.append(points.min())
            highs.append(points.max())
            y = ypos[n]
            for source, marker, shift in zip(SRC, ("o", "s", "^"), (-0.22, 0, 0.22)):
                p = points[r.dataset.eq(source).to_numpy()]
                assert len(p) == 4
                ax.plot(p, np.full(len(p), y + shift), marker, color=SRC_COL[source], markersize=2.8, linestyle="none")
            if not np.isnan(dev[(n, h)]):
                ax.plot(-dev[(n, h)], y + 0.30, "D", color="white", markeredgecolor=INK, markersize=4,
                        markeredgewidth=0.8, zorder=4)
            ax.plot(mean, y, "D", color=AG, markersize=5.5, markeredgecolor="white", markeredgewidth=0.5, zorder=5)
            cells = dm[(dm.against == n) & (dm.horizon == h)]
            sig = int(((cells.p_holm < 0.05) & (cells.delta < 0)).sum())
            ax.annotate(f"{mean:+.1f}", (1.0, y), xycoords=("axes fraction", "data"), xytext=(26, 0),
                        textcoords="offset points", ha="right", va="center", fontsize=8.2, fontweight="bold")
            ax.annotate(f"{sig}", (1.0, y), xycoords=("axes fraction", "data"), xytext=(36, 0),
                        textcoords="offset points", ha="center", va="center", fontsize=8.2)
        pad = 0.06 * (max(highs) - min(lows))
        ax.set_xlim(min(min(lows), 0) - pad, max(highs) + pad)
        ax.axvline(0, color=INK, linewidth=0.9)
        ax.axhline(14, color=INK, linewidth=0.6)
        ax.set_title(LEAD_NAME[h], fontweight="bold", pad=17, fontsize=9.5)
        ax.annotate("mean", (1.0, 1.0), xycoords="axes fraction", xytext=(26, 3), textcoords="offset points",
                    ha="right", va="bottom", fontsize=8.2, fontweight="bold")
        ax.annotate("sig.", (1.0, 1.0), xycoords="axes fraction", xytext=(37, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.2)
        ax.set_xlabel("error reduction (%)")
        tidy(ax)
    short = {n: NAME[n].replace("LightGBM", "LGBM") for n in names}
    axes[0].set_yticks([ypos[n] for n in names], [short[n] for n in names], fontsize=8.2)
    axes[0].set_ylim(23.6, -0.8)
    handles = [Line2D([], [], marker="D", color=AG, linestyle="none", label="mean over 12 blocks"),
               *[Line2D([], [], marker=m, color=SRC_COL[s], linestyle="none", markersize=4, label=SRC_SHORT[s])
                 for s, m in zip(SRC, ("o", "s", "^"))],
               Line2D([], [], marker="D", color="white", markeredgecolor=INK, linestyle="none", markersize=4.5,
                      label="development tests 4 and 5")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 0.0))
    fig.subplots_adjust(left=0.365, right=0.905, top=0.955, bottom=0.115, wspace=0.70)
    for ax in axes:
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0, 10]))
        ax.tick_params(axis="y", length=0)
    save(fig, "fig_main_result")


# ------------------------------------------------------------------ all evaluations
def evaluations(t):
    tests = ["test1", "test2", "test3", "test4", "test5", "conf"]
    labels = ["Test 1", "Test 2", "Test 3", "Test 4", "Test 5", "Confirmation"]
    fig, axes = plt.subplots(3, 1, figsize=(WIDE, 6.0), sharex=True)
    for ax, h in zip(axes, LEADS):
        full, core = [], []
        for test in tests:
            f = t["comps"] if test == "conf" else pd.read_csv(DEV / f"replay_{test}" / "comparisons.csv")
            f = f[(f.source == "all") & (f.horizon == h)]
            to_core = float(f[f.against == "frozen AgentLoad"].change_pct.iloc[0])
            panel = f[f.against != "frozen AgentLoad"].change_pct.to_numpy(float)
            full.append(-panel.max())
            core.append(-100 * ((1 + panel / 100) / (1 + to_core / 100) - 1).max())
        x = np.arange(6)
        ax.plot(x, core, "o--", color=FROZEN, linewidth=1.1, markersize=7, markerfacecolor="white",
                label="AgentLoad without module 7")
        ax.plot(x, full, "D-", color=AG, linewidth=1.2, markersize=5.5, label="AgentLoad")
        box = dict(facecolor="white", edgecolor="none", pad=0.6)
        for i, (a, b) in enumerate(zip(full, core)):
            fa, fb = (f"{v:+.1f}".replace("-0.0", "0.0") for v in (a, b))
            if h == 1:
                ax.annotate(fa, (i, a), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom")
            else:
                ax.annotate(fa, (i, a), xytext=(0, 8), textcoords="offset points", ha="center", va="bottom", bbox=box,
                            zorder=5)
                ax.annotate(fb, (i, b), xytext=(0, -8), textcoords="offset points", ha="center", va="top", bbox=box,
                            zorder=5)
        ax.axhline(0, color=INK, linewidth=0.9)
        ax.axvline(4.5, color=INK, linewidth=0.7, linestyle=(0, (3, 2)))
        ax.set_title(LEAD_NAME[h], loc="left", fontweight="bold")
        low, high = min(full + core + [0]), max(full + core + [0])
        span = high - low
        ax.set_ylim(low - 0.30 * span, high + 0.30 * span)
        ax.set_xlim(-0.5, 5.6)
        ax.set_ylabel("error reduction (%)")
        tidy(ax)
    axes[2].set_xticks(range(6), labels)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=1.0)
    save(fig, "fig_evaluations")


# ------------------------------------------------------------------ example week
def examples():
    ex = pd.read_csv(CACHE / "example_week.csv")
    # 3 x 3 grid: rows = sources, columns = horizons; the first four days of each forecast week are drawn so that the
    # curves can be told apart at print size.
    fig, axes = plt.subplots(3, 3, figsize=(WIDE, 5.6))
    shown = [("lightgbm_refit", LGBD, "--", "LightGBM monthly"), ("mlpoly", MLP, ":", "ML-Poly"),
             ("agentload", AG, "-", "AgentLoad")]
    rows = {"AUS": "Australia (NSW)\nMW", "UCI": "Portugal (MT_204)\nkW", "EUR": "Europe (Bulgaria)\nMW"}
    shown_hours = 96
    for r, source in enumerate(SRC):
        for c, h in enumerate(LEADS):
            ax = axes[r, c]
            d = ex[(ex.dataset == source) & (ex.horizon == h)].sort_values("target_hour").iloc[:shown_hours]
            assert len(d) == shown_hours
            when = pd.to_datetime(d.target_hour, unit="h")
            ax.plot(when, d.observed, color=INK, linewidth=1.5, label="Observed")
            for column, colour, style, label in shown:
                ax.plot(when, d[column], color=colour, linestyle=style, linewidth=1.3, label=label)
            if r == 0:
                ax.set_title(LEAD_NAME[h], fontsize=9, pad=4, fontweight="bold")
            if c == 0:
                ax.set_ylabel(rows[source], fontsize=8.2)
            ax.xaxis.set_major_locator(matplotlib.dates.DayLocator())
            ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d"))
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            ax.set_xlim(when.iloc[0], when.iloc[-1])
            tidy(ax)
            if r == 2:
                ax.set_xlabel("day of October", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.4)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.9, w_pad=0.8)
    save(fig, "fig_examples")


# ------------------------------------------------------------------ error measures
METRICS = [("nMAE", "nMAE"), ("MAPE", "MAPE"), ("sMAPE", "sMAPE"), ("WAPE", "WAPE"), ("MASE", "MASE"),
           ("nRMSE", "nRMSE"), ("PeakAPE", "Daily-peak error"), ("P95", "95th-percentile error"),
           ("winkler", "Range score")]


def measures(t):
    changes = t["changes"]
    columns = ["nMAE", "MAPE", "sMAPE", "WAPE", "MASE", "nRMSE", "Daily\npeak", "95th\npct.", "Winkler\nscore"]
    fig, axes = plt.subplots(4, 1, figsize=(WIDE, 8.3), sharex=True)
    for ax, (column, title) in zip(axes, LEAD_COLUMNS):
        values = -np.array([[changes[(changes.against == b) & (changes.metric == m)][column].iloc[0]
                             for m, _ in METRICS] for b in FIVE]) + 0.0
        ax.imshow(np.clip(values, -8, 8), cmap=fs.RED_GREEN, norm=matplotlib.colors.TwoSlopeNorm(0, -8, 8), aspect="auto")
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                dark = abs(values[i, j]) > 5.5
                ax.text(j, i, f"{values[i, j]:+.1f}", ha="center", va="center", fontsize=8.4,
                        color="white" if dark else INK, fontweight="bold" if values[i, j] < 0 else "normal")
        ax.set_title("All horizons together" if column == "overall" else LEAD_NAME[int(column[1:])],
                     fontweight="bold", fontsize=9.2, loc="left")
        ax.axvline(len(METRICS) - 1.5, color=INK, linewidth=1.0)
        ax.tick_params(length=0)
        ax.set_yticks(range(len(FIVE)), FIVE_NAME, fontsize=8.2)
    axes[0].xaxis.set_tick_params(labeltop=True)
    axes[3].set_xticks(range(len(METRICS)), columns, fontsize=8.4)
    fig.tight_layout(h_pad=0.8)
    save(fig, "fig_measures", cells=True)


# ------------------------------------------------------------------ ranges
def ranges(t):
    changes, levels = t["changes"], t["levels"].set_index(["method", "horizon"])
    fig = plt.figure(figsize=(WIDE, 5.0))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.1], left=0.275, right=0.99, top=0.92, bottom=0.066,
                             hspace=0.6)
    top = outer[0].subgridspec(1, 4, wspace=0.12)
    y = np.arange(7)
    first = None
    for k, (column, title) in enumerate(LEAD_COLUMNS):
        ax = fig.add_subplot(top[0, k], sharey=first)
        first = first or ax
        values = [-float(changes[(changes.against == n) & (changes.metric == "winkler")].iloc[0][column]) for n in FIVE]
        ax.barh(y, values, color=FIVE_COLOUR, height=0.7)
        for yi, v in zip(y, values):
            ax.annotate(f"{v:+.1f}", (v, yi), xytext=(2, 0), textcoords="offset points", ha="left", va="center")
        ax.axvline(0, color=INK, linewidth=0.9)
        ax.set_xlim(-0.3, 19.5)
        ax.set_xticks([0, 10])
        ax.set_title("all" if column == "overall" else SHORT[column])
        tidy(ax)
        if k == 0:
            ax.set_yticks(y, FIVE_NAME)
            ax.set_ylim(6.6, -0.6)
        else:
            ax.tick_params(labelleft=False)
    shown = [("prototype", "AgentLoad", AG), *zip(FIVE, FIVE_NAME, FIVE_COLOUR)]
    heads = []
    # no coverage panel: the shared adaptive interval rule gives every method almost the same coverage (see the table)
    for row, column in ((1, "width"),):
        grid = outer[row].subgridspec(1, 3, wspace=0.12)
        first = None
        for k, h in enumerate(LEADS):
            ax = fig.add_subplot(grid[0, k], sharey=first)
            first = first or ax
            values = [float(levels.loc[(n, h), column]) for n, _, _ in shown]
            for i, ((_, _, colour), v) in enumerate(zip(shown, values)):
                ax.plot(v, i, "D" if i == 0 else "o", color=colour, markersize=5.5)
                ax.annotate(f"{v:.1f}", (v, i), xytext=(6, 0), textcoords="offset points", ha="left", va="center",
                            fontweight="bold" if i == 0 else "normal")
            spread = max(values) - min(values)
            lo, hi = min(values) - 0.2 * spread, max(values) + 0.95 * spread
            ax.set_xlim(lo, hi)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
            ax.set_title(SHORT[f"h{h}"])
            tidy(ax)
            if k == 0:
                ax.set_yticks(range(8), [n for _, n, _ in shown])
                ax.set_ylim(7.6, -0.6)
                ax.get_yticklabels()[0].set_fontweight("bold")
                heads.append(ax)
            else:
                ax.tick_params(labelleft=False)
    for ax, s in zip([fig.axes[0], *heads],
                     ["(a) Winkler score: error reduction of AgentLoad (%); positive is better",
                      "(b) Mean interval width (% of the series scale)"]):
        box = ax.get_position()
        fig.text(0.0, box.y1 + 0.048, s, fontsize=9, fontweight="bold", ha="left", va="bottom")
    save(fig, "fig_ranges")


# ------------------------------------------------------------------ what module 7 adds
def specialists(t):
    blocks, comps = t["blocks"], t["comps"]
    ablation = comps[comps.against == "frozen AgentLoad"].set_index(["source", "horizon"])
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.9), sharey=True)
    limits = {1: (-1.0, 1.0), 24: (-0.55, 2.5), 168: (-2.0, 11.2)}
    for ax, h in zip(axes, LEADS):
        for i, source in enumerate(SRC):
            rows = blocks[(blocks.against == "frozen AgentLoad") & (blocks.horizon == h) & (blocks.dataset == source)]
            assert len(rows) == 4
            value = -float(ablation.loc[(source, h), "change_pct"]) + 0.0
            ax.plot(-100 * (rows.ratio - 1), np.full(len(rows), i + 0.20), "o", color=SRC_COL[source], markersize=4,
                    markerfacecolor="white")
            ax.plot(value, i, "D", color=SRC_COL[source], markersize=6, markeredgecolor=INK, markeredgewidth=0.5)
            ax.annotate(f"{value:.2f}%" if value == 0 else f"{value:+.2f}%", (value, i), xytext=(0, 6),
                        textcoords="offset points", ha="center", va="bottom", fontweight="bold")
        ax.axvline(0, color=INK, linewidth=0.7, zorder=0) if h != 1 else None
        ax.set_xlim(*limits[h])
        if h == 1:
            ax.set_xticks([-1, 0, 1])
        ax.set_title(LEAD_NAME[h], fontweight="bold")
        ax.set_yticks(range(3), [SRC_SHORT[s] for s in SRC])
        ax.set_ylim(2.5, -0.75)
        ax.set_xlabel("error reduction (%)")
        tidy(ax)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_specialists")


# ------------------------------------------------------------------ supplement
def s_modules():
    m = pd.read_csv(CACHE / "modules_at_work.csv", parse_dates=["day"])
    fig, axes = plt.subplots(3, 2, figsize=(WIDE, 6.0))
    pool = ["lgbm", "chronos", "long", "short", "seasonal", "nbeats"]
    names = ["LightGBM", "Chronos-Bolt", "Long-term", "Short-term", "Seasonal", "N-BEATS"]
    options = ["horizon_module", "correction", "ridge_fast", "ridge_slow"]
    option_names = ["Horizon (1)", "Correction (2)", "Fast ridge (3)", "Slow ridge (4)"]
    option_colours = ["#5b3fd6", "#d62f4b", "#00805f", "#b97f00"]
    for i, h in enumerate(LEADS):
        for j, (kind, columns, colours) in enumerate([("forecasters", pool, [POOL_COLOUR[n] for n in pool]),
                                                      ("options", options, option_colours)]):
            d = m[(m.horizon == h) & (m.kind == kind)].set_index("day")
            ax = axes[i, j]
            for column, colour in zip(columns, colours):
                ax.plot(d.index, d[column], color=colour, linewidth=1.1)
            ax.set_ylim(0, 1.02)
            ax.set_xlim(d.index[0], d.index[-1])
            ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
            ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
            ax.set_title(f"{LEAD_NAME[h]}: " + ("forecaster weights" if j == 0 else "candidate weights"), loc="left")
            ax.set_ylabel("weight" if j == 0 else "")
            tidy(ax)
    fig.legend(handles=[Line2D([], [], color=POOL_COLOUR[n], linewidth=4, label=s) for n, s in zip(pool, names)],
               loc="lower left", bbox_to_anchor=(0.02, 0.0), ncol=2, frameon=False)
    fig.legend(handles=[Line2D([], [], color=c, linewidth=4, label=s) for s, c in zip(option_names, option_colours)],
               loc="lower right", bbox_to_anchor=(0.99, 0.0), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 1), h_pad=1.0, w_pad=1.5)
    save(fig, "supp_modules_at_work")


def s_learning():
    now = pd.read_csv(fs.ROOT / "results" / "v9_confirm" / "summary" / "frozen_learning.csv").set_index("measure")
    old = pd.read_csv(fs.ROOT / "results" / "v8_posthoc" / "frozen_learning.csv")
    old = old[old.test == "test4"].set_index("measure")
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.9))
    for ax, measure, title in [(axes[0], "error", "Forecast error (nMAE)"), (axes[1], "range score", "Winkler score")]:
        x = np.arange(4)
        for offset, source, colour, name in [(-0.2, old, "#00946f", "test 4"), (0.2, now, AG, "test 5")]:
            values = source.loc[measure, [c for c, _ in LEAD_COLUMNS]].to_numpy(float)
            ax.bar(x + offset, values, width=0.38, color=colour, label=name)
            for xi, v in zip(x + offset, values):
                ax.annotate(f"{v:.1f}", (xi, v), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                            fontsize=8)
        ax.set_xticks(x, ["all", "1 hour", "1 day", "1 week"])
        ax.set_title(title, loc="left")
        ax.margins(y=0.14)
        tidy(ax)
    axes[0].set_ylabel("increase without\ncontinued learning (%)")
    axes[1].legend(frameon=False)
    fig.tight_layout(w_pad=1.5)
    save(fig, "supp_learning")


def s_calibration():
    t = pd.read_csv(fs.ROOT / "results" / "v12_calibration" / "agent_vs_14.csv")
    fig, axes = plt.subplots(2, 2, figsize=(WIDE, 4.4), sharey=True)
    tests = ["test1", "test2", "test3", "test4", "test5"]
    for ax, (column, title) in zip(axes.flat, LEAD_COLUMNS):
        for k, (version, colour, label) in enumerate([("A", AG, "with offsets (as run)"),
                                                      ("B", MLP, "offsets removed")]):
            counts = [int((t[(t.test == test) & (t.version == version)][column] < 0).sum()) for test in tests]
            x = np.arange(5) + (k - 0.5) * 0.38
            ax.bar(x, counts, width=0.36, color=colour, label=label)
            for xi, v in zip(x, counts):
                ax.annotate(str(v), (xi, v), xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom",
                            fontsize=8)
        ax.set_xticks(range(5), [f"Test {i}" for i in range(1, 6)])
        ax.set_title("All horizons" if column == "overall" else LEAD_NAME[int(column[1:])], loc="left")
        ax.set_ylim(0, 16.5)
        ax.set_yticks([0, 7, 14])
        tidy(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("methods outperformed (of 14)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=1.0)
    save(fig, "supp_calibration")


def s_audit():
    path = fs.ROOT / "results" / "v21_leak_audit" / "attempt2" / "checks.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    d = pd.DataFrame(rows).drop_duplicates(["component", "source", "period", "cut", "perturbation"], keep="last")
    d["maximum"] = pd.to_numeric(d["maximum"], errors="coerce")
    nice = {"feature frame 1h": "feature matrix, 1 h", "feature frame 24h": "feature matrix, 24 h",
            "feature frame 168h": "feature matrix, 168 h", "neural sequence 1h": "N-BEATS input, 1 h",
            "neural sequence 24h": "N-BEATS input, 24 h", "neural sequence 168h": "N-BEATS input, 168 h",
            "Chronos context": "Chronos-Bolt input", "past-only fill": "past-only gap filling",
            "1h online replay (cached base experts)": "1 h online agent", "24h anchor": "24 h tree model (monthly)",
            "24h learner (fixed saved inputs)": "24 h learner, stored inputs",
            "24h learner (recomputed anchor)": "24 h learner, rebuilt inputs",
            "week_global": "168 h pooled model", "week_local": "168 h per-series model",
            "blend 24h": "final 24 h forecast", "blend 168h": "final 168 h forecast"}
    nice = {k: v.replace("168 h", "week-ahead").replace("24 h", "day-ahead").replace("1 h", "hour-ahead") for k, v in nice.items()}
    order = [c for c in nice if c in set(d.component)]
    assert len(order) == d.component.nunique()
    fig, ax = plt.subplots(figsize=(WIDE, 4.6))
    floor = 1e-17
    for i, comp in enumerate(order):
        for pert, colour, marker, dy in [("a", AG, "o", -0.16), ("b", MLP, "s", 0.16), ("c", FROZEN, "^", 0.0)]:
            s = d[(d.component == comp) & (d.perturbation == pert)]
            if not s.empty:
                ax.plot(np.maximum(s.maximum.fillna(0).to_numpy(), floor), np.full(len(s), i + dy), marker,
                        color=colour, markersize=4.2, alpha=0.8, linestyle="none")
    ax.axvline(1e-9, color=INK, linewidth=1.0, linestyle=(0, (3, 2)))
    ax.annotate("tolerance $10^{-9}$", (1e-9, -0.65), xytext=(4, 0), textcoords="offset points", va="center")
    ax.set_xscale("log")
    ax.set_xlim(5e-18, 1e-6)
    ax.set_yticks(range(len(order)), [nice[c] for c in order])
    ax.set_ylim(len(order) - 0.4, -1.0)
    ax.set_xlabel("largest deviation at or before the cut-off (zero plotted at $10^{-17}$)")
    marks = [Line2D([], [], marker="o", color=AG, linestyle="none", label="random perturbation of future load"),
             Line2D([], [], marker="s", color=MLP, linestyle="none", label="future load multiplied by 1000")]
    if (d.perturbation == "c").any():
        marks.append(Line2D([], [], marker="^", color=FROZEN, linestyle="none", label="future values missing"))
    ax.legend(handles=marks, frameon=False, loc="lower right")
    tidy(ax)
    fig.tight_layout()
    save(fig, "supp_audit")


def s_history():
    from confirm_setup import ENDS
    from confirm2_setup import ENDS2
    from confirm3_setup import ENDS3
    from confirm4_setup import ends4
    spec5 = json.loads((ROOT / "data" / "confirm5" / "confirm5_data.json").read_text())["test_ends"]
    spec4 = ends4()
    proposal = json.loads((DEV / "FINAL_TEST_PROPOSAL.json").read_text())["sources"]
    evaluations_ = {
        "AUS": {"Test 1": ENDS["AUS"], "Test 2": ENDS2["AUS"], "Test 3": ENDS3["AUS"], "Test 4": spec4["AUS"],
                "Test 5": spec5["AUS"], "Confirm.": proposal["AUS"]["test_ends"]},
        "UCI": {"Test 1": ENDS["UCI"], "Test 2": ENDS2["UCI"], "Test 3": ENDS3["UCI"], "Test 4": spec4["UCI"],
                "Test 5": spec5["UCI"], "Confirm.": proposal["UCI"]["test_ends"]},
        "EUR": {"Test 4": spec4["EUR"], "Test 5": spec5["EUR"], "Confirm.": proposal["EUR"]["test_ends"]},
        "GEF": {"Test 1": ENDS["GEF"], "Test 2": ENDS2["GEF"], "Test 3": ENDS3["GEF"]}}
    labels = {"AUS": "Australia", "UCI": "Portugal (UCI)", "EUR": "European countries", "GEF": "GEFCom2014 (one US zone)"}
    fig, axes = plt.subplots(4, 1, figsize=(WIDE, 6.2), gridspec_kw=dict(height_ratios=[6, 6, 3.6, 3.6]))
    for ax, (src, tests) in zip(axes, evaluations_.items()):
        for k, (test, ends) in enumerate(tests.items()):
            for end in ends:
                end = pd.Timestamp(end)
                ax.plot([end - pd.Timedelta(days=90), end], [k, k], color=AG if test == "Confirm." else MLP,
                        linewidth=6, solid_capstyle="butt")
        every = [pd.Timestamp(e) for ends in tests.values() for e in ends]
        ax.set_yticks(range(len(tests)), list(tests))
        ax.set_ylim(len(tests) - 0.4, -0.6)
        ax.set_title(labels[src], loc="left", fontweight="bold")
        long = (max(every) - min(every)).days > 3 * 365
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(3) if long else
                                   matplotlib.dates.MonthLocator(bymonth=[1, 4, 7, 10]))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y" if long else "%b %Y"))
        if ax.xaxis.get_major_locator() and (max(every) - min(every)).days > 700 and not long:
            ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 7]))
        ax.set_xlim(min(every) - pd.Timedelta(days=110), max(every) + pd.Timedelta(days=30))
        tidy(ax)
    fig.tight_layout(h_pad=0.8)
    save(fig, "supp_history")


STEPS = {"framework": lambda t: framework(), "data": lambda t: data(), "all": all_methods, "main": main_result,
         "evals": evaluations, "timeline": lambda t: timeline(), "examples": lambda t: examples(), "measures": measures, "ranges": ranges,
         "specialists": specialists, "s1": lambda t: s_modules(), "learning": lambda t: s_learning(),
         "calibration": lambda t: s_calibration(), "audit": lambda t: s_audit(), "history": lambda t: s_history()}

if __name__ == "__main__":
    only = sys.argv[1:]
    t = fs.tables()
    for key, step in STEPS.items():
        if not only or key in only:
            step(t)
