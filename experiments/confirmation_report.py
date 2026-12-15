"""Report the complete fixed confirmation result, including unfavorable cells."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def report(folder):
    decision = json.loads((folder / "decision.json").read_text())
    comparisons = pd.read_csv(folder / "comparisons.csv")
    blocks = pd.read_csv(folder / "blocks.csv")
    metrics = pd.read_csv(folder / "metric_levels.csv")
    qualifications = json.loads((folder / "secondary_qualification.json").read_text())
    controls = {"frozen AgentLoad"}
    panel = comparisons[~comparisons.against.isin(controls)]
    aggregate = panel[panel.source == "all"]
    expected = {(name, horizon) for name in aggregate.against.unique() for horizon in (1, 24, 168)}
    found = set(zip(aggregate.against, aggregate.horizon))
    if found != expected or len(found) != len(aggregate):
        raise ValueError("Incomplete or duplicated aggregate comparisons")
    if not np.isfinite(aggregate.change_pct).all():
        raise ValueError("Non-finite primary comparisons")
    passed = bool((aggregate.change_pct < 0).all())
    if passed != decision["all_three_leads_lower_than_every_benchmark"]:
        raise ValueError("Stored decision disagrees with primary comparison table")
    summary = []
    for horizon in (1, 24, 168):
        values = aggregate[aggregate.horizon == horizon]
        limiting = values.sort_values(["change_pct", "against"], ascending=[False, True]).iloc[0]
        summary.append(dict(horizon=horizon, limiting_benchmark=limiting.against,
                            change_pct=float(limiting.change_pct),
                            better_than_all=bool((values.change_pct < 0).all())))
    pd.DataFrame(summary).to_csv(folder / "primary_summary.csv", index=False)
    source_losses = panel[(panel.source != "all") & (panel.change_pct >= 0)].sort_values("change_pct", ascending=False)
    source_losses.to_csv(folder / "source_losses.csv", index=False)
    period_losses = blocks[~blocks.against.isin(controls) & (blocks.ratio >= 1)].sort_values("ratio", ascending=False)
    period_losses.to_csv(folder / "period_losses.csv", index=False)
    scope = "The historical adapter check" if decision.get("development_only", False) else "The fixed confirmation"
    lines = [scope + " " + ("passes" if passed else "fails") + " the aggregate three-horizon nMAE criterion.", "",
             "Each comparison averages seeds within a source/horizon/period block, then uses the geometric mean of block error ratios. Negative changes favor AgentLoad. Statistical significance is assessed separately.", "",
             "| Horizon | Limiting benchmark | AgentLoad error change | All benchmarks beaten |",
             "|---|---|---:|---|"]
    for row in summary:
        lines.append(f"| {row['horizon']} h | {row['limiting_benchmark']} | {row['change_pct']:+.3f}% | {row['better_than_all']} |")
    lines += ["", f"There are {len(source_losses)} unfavorable or tied source/horizon/benchmark comparisons and {len(period_losses)} unfavorable or tied individual block comparisons. All are retained in `source_losses.csv` and `period_losses.csv`. Aggregate success does not establish dominance for every source or situation.", ""]
    dm_path = folder / "dm.csv"
    if dm_path.exists():
        dm = pd.read_csv(dm_path)
        rows = []
        for horizon in (1, 24, 168):
            limiting_name = summary[(1, 24, 168).index(horizon)]["limiting_benchmark"]
            cells = dm[(dm.against == limiting_name) & (dm.horizon == horizon)]
            rows.append(dict(horizon=horizon, benchmark=limiting_name,
                             significant_better=int(((cells.p_holm < .05) & (cells.delta < 0)).sum()),
                             significant_worse=int(((cells.p_holm < .05) & (cells.delta > 0)).sum()), cells=len(cells)))
        pd.DataFrame(rows).to_csv(folder / "limiting_benchmark_significance.csv", index=False)
        lines += ["DM tests use the predeclared HLN/HAC procedure and Holm adjustment across source-by-horizon cells within each comparator. The limiting-benchmark significance counts are saved separately.", ""]
    prototype = metrics[metrics.method == "prototype"]
    lines += ["| Horizon | Mean nMAE | Interval coverage |",
              "|---|---:|---:|"]
    for _, row in prototype.sort_values("horizon").iterrows():
        lines.append(f"| {int(row.horizon)} h | {row.nMAE:.3f} | {row.coverage:.3f}% |")
    lines += ["", "These metric levels are arithmetic block means. The primary comparison above uses geometric error ratios. Intervals use the unchanged procedure and the documented calibration initialization. Interval coverage is measured against a nominal 90% target.", "",
              f"Secondary reports contain {qualifications['nonfinite_metric_cells']} non-finite metric cells and {qualifications['nonfinite_cost_cells']} non-finite cost cells. No secondary measure was used to change the model.", "",
              ("This adapter check uses previously examined development data and supplies no independent confirmation evidence. "
               if decision.get("development_only", False) else "The cohort and model were fixed before this confirmation. ")
              + "Foundation-model overlap on historical UCI/European sources and actual data publication delays remain unresolved. UCI retains its published daylight-saving conventions."]
    if not decision.get("development_only", False):
        lines += ["", "Disclosure addendum (2 December 2026): disclosure text and report-generator wording were edited after the completion audit at 08:24:13 UTC. See results/v20_confirmation/REVIEWER_DISCLOSURES.txt and POST_AUDIT_ADDENDUM.txt. The eight strengthened LightGBM variants have saved numerical results; a full future-information audit of the newly added components remains outstanding."]
    (folder / "RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dict(passed=passed, summary=summary, source_losses=len(source_losses), period_losses=len(period_losses))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.folder)), flush=True)
