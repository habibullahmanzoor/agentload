"""Check that the stored results reproduce the reported numbers (no model is trained).

    python scripts/verify_reproduction.py            run all checks (a few minutes)
    python scripts/verify_reproduction.py --quick    skip the table regeneration

Checks
  1. SHA-256 of every file listed in CHECKSUMS.sha256 (stored inputs are unchanged).
  2. AgentLoad's block nMAE recomputed from the stored forecasts equals the stored block values.
  3. The error reduction against each of the 22 comparison methods, recomputed from the stored block values, gives the
     the reported margins (smallest margin per horizon).
  4. All 23 result tables regenerate identically (experiments/paper_tables.py and the two make_* scripts); compared by SHA-256
     against expected_tables.sha256.
"""
import hashlib
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUM = ROOT / "results" / "v20_confirmation" / "point_summary"
failures = []


def report(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (("  " + detail) if detail else ""), flush=True)
    if not ok:
        failures.append(name)


# 1 ---------------------------------------------------------------- checksums
bad, n = [], 0
for line in (ROOT / "CHECKSUMS.sha256").read_text().splitlines():
    if not line.strip():
        continue
    digest, name = line.split("  ", 1)
    path = ROOT / name
    n += 1
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        bad.append(name)
report(f"checksums of {n} stored files", not bad, ", ".join(bad[:5]))

# 2 ---------------------------------------------------------------- nMAE from the stored forecasts
frame = pd.read_csv(SUM / "prototype_forecasts.csv.gz")
frame["abs_err"] = (frame.target_normalized - frame.prediction_normalized).abs()
per_series = frame.groupby(["dataset", "horizon", "period", "seed", "series"]).abs_err.mean()
per_run = per_series.groupby(level=["dataset", "horizon", "period", "seed"]).mean() * 100
recomputed = per_run.groupby(level=["dataset", "horizon", "period"]).mean()
blocks = pd.read_csv(SUM / "blocks.csv")
stored = (blocks[blocks.against == "frozen AgentLoad"].set_index(["dataset", "horizon", "period"]).candidate_nmae)
gap = float((recomputed.reindex(stored.index) - stored).abs().max())
report("AgentLoad block nMAE recomputed from the stored forecasts", gap < 1e-9 and len(stored) == 36,
       f"({len(stored)} blocks, largest difference {gap:.1e})")
for h, v in recomputed.groupby(level="horizon").mean().items():
    print(f"      mean nMAE, horizon {h:>3} h: {v:.3f}")

# 3 ---------------------------------------------------------------- margins over the 22 comparison methods
panel = blocks[blocks.against != "frozen AgentLoad"]
ratio = np.log(panel.candidate_nmae / panel.reference_nmae)
reduction = (1 - np.exp(ratio.groupby([panel.against, panel.horizon]).mean())) * 100
print(f"      {panel.against.nunique()} comparison methods, {len(panel)} block comparisons")
REPORTED = {"closeOne": "1.64", "closeDay": "1.15", "closeWeek": "2.22", "nComparators": "22"}  # reported margins (%)
expected = REPORTED
for h, key in ((1, "closeOne"), (24, "closeDay"), (168, "closeWeek")):
    smallest = reduction.xs(h, level="horizon").min()
    report(f"smallest error reduction at {h} h", f"{smallest:.2f}" == expected[key], f"{smallest:.2f} % (reported: {expected[key]} %)")
report("AgentLoad better than all comparison methods at every horizon", bool((reduction > 0).all()))
report("number of comparison methods", panel.against.nunique() == int(expected["nComparators"]), str(panel.against.nunique()))

# 4 ---------------------------------------------------------------- tables
if "--quick" not in sys.argv:
    out = ROOT / "outputs" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for script in ("paper_tables.py", "make_margin_table.py", "make_component_table.py"):
        run = subprocess.run([sys.executable, str(ROOT / "experiments" / script)], cwd=ROOT, capture_output=True, text=True)
        report(f"ran experiments/{script}", run.returncode == 0, run.stderr.strip().splitlines()[-1] if run.returncode else "")
    expected_hash = dict(line.split("  ", 1)[::-1] for line in (ROOT / "expected_tables.sha256").read_text().split("\n") if line.strip())
    differ = []
    for name, digest in sorted(expected_hash.items()):
        got = out / name
        if not got.exists() or hashlib.sha256(got.read_text(encoding="utf-8").replace("\r", "").encode()).hexdigest() != digest:
            differ.append(name)
    report(f"{len(expected_hash)} regenerated tables match the stored checksums", not differ, ", ".join(differ))

print()
print("ALL CHECKS PASSED" if not failures else "FAILED: " + "; ".join(failures))
sys.exit(1 if failures else 0)
