"""Smallest margin of AgentLoad over the 22 prespecified comparison methods, by measure and horizon.

Reads results/v20_confirmation/point_summary/metric_changes.csv (relative change of AgentLoad, %, negative = lower error;
reported here as error reduction, positive = lower error)
and writes outputs/tables/margins_main.tex. For each measure and horizon the value is the change against
the closest of the 22 methods, i.e. the smallest reduction. No model is run.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT / "results" / "v20_confirmation" / "point_summary" / "metric_changes.csv")
data = data[data.against != "frozen AgentLoad"]
assert data.against.nunique() == 22, data.against.nunique()

measures = ["nMAE", "MAPE", "sMAPE", "WAPE", "MASE", "nRMSE", "PeakAPE", "P95", "winkler"]
header = "Horizon & nMAE & MAPE & sMAPE & WAPE & MASE & nRMSE & Peak & P95 & Winkler"
lines = ["\\begin{tabular}{l ccccccccc}", "\\toprule", header + " \\\\", "\\midrule"]
for h, label in [(1, "1 hour"), (24, "1 day"), (168, "1 week")]:
    values = []
    for m in measures:
        column = data[data.metric == m][f"h{h}"]
        assert len(column) == 22 and column.max() < 0, (m, h)
        values.append(float(-column.max()))
    lines.append(" & ".join([label, *[f"${v:+.2f}$" for v in values]]) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
out = ROOT / "outputs" / "tables" / "margins_main.tex"
out.write_text("\n".join(lines) + "\n")
print(out.read_text())
