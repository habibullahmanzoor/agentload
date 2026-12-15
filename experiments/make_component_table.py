"""Compact component table for the main paper, built from the supplementary tables (no new numbers)."""
import re
from pathlib import Path

T = Path(__file__).resolve().parents[1] / "outputs/tables"


def rows(name):
    out = {}
    for line in (T / name).read_text(encoding="utf-8").splitlines():
        if line.rstrip().endswith("\\\\") and "&" in line and "Component" not in line and "Group removed" not in line:
            cells = [c.strip() for c in line.rstrip()[:-2].split("&")]
            out[cells[0]] = cells[1:]
    return out


def number(cell):
    match = re.search(r"[+-]\d+\.\d+", cell)
    return match.group(0) if match else None


def show(value):
    return "n/a" if value is None else f"${value}$"


test5 = rows("parts_test5.tex")
early = {**rows("parts_single.tex"), **rows("parts_groups.tex")}
lines = ["\\begin{tabular}{lrrrrrc}", "\\toprule",
         " & Tests 1--4 & \\multicolumn{4}{c}{Test 5} & \\\\",
         "\\cmidrule(lr){3-6}",
         "Component removed or replaced & All & All & 1 hour & 1 day & 1 week & Helps \\\\", "\\midrule"]
for label, cells in test5.items():
    all5, h1, h24, h168, _sig, helps = cells
    lines.append(" & ".join([label, show(number(early[label][0])), show(number(all5)), show(number(h1)),
                             show(number(h24)), show(number(h168)), helps]) + " \\\\")
    if label in ("Interval module (Winkler score)$^{*}$", "Slow ridge module", "Seasonal"):
        lines.append("\\midrule")
lines +=["\\bottomrule", "\\end{tabular}"]
(T / "components_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
