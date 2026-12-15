"""Write CHECKSUMS.sha256 for the stored inputs (results, data, figure inputs)."""
import hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
lines = []
for top in ("results", "data", "figure_inputs"):
    for p in sorted((ROOT / top).rglob("*")):
        if p.is_file():
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}")
(ROOT / "CHECKSUMS.sha256").write_text("\n".join(lines) + "\n")
print(len(lines), "files")
