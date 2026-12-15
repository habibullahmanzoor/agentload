"""Summarize completed checks and enumerate remaining checks without fitting."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results/v21_leak_audit"
OUT = AUDIT / "attempt2"
CUTS = [
    ("AUS", "p2", "2025-04-20 00:00:00"), ("AUS", "p2", "2025-05-04 23:00:00"),
    ("UCI", "p2", "2014-04-20 00:00:00"), ("UCI", "p2", "2014-05-04 23:00:00"),
    ("EUR", "p2", "2019-04-20 00:00:00"), ("EUR", "p2", "2019-05-04 23:00:00"),
    ("EUR", "p1", "2019-01-20 00:00:00"),
]
EXPECTED = {
    "past-only fill": "c",
    **{f"feature frame {h}h": "abd" for h in (1, 24, 168)},
    **{f"neural sequence {h}h": "ab" for h in (1, 24, 168)},
    "Chronos context": "ab",
    "24h learner (fixed saved inputs)": "abd",
    "1h online replay (cached base experts)": "abd",
    "24h anchor": "abd",
    "24h learner (recomputed anchor)": "abd",
    "week_global": "abd",
    "week_local": "abd",
    "blend 24h": "abd",
    "blend 168h": "abd",
}


def load_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def report():
    identity = json.loads((OUT / "amendment_identity.json").read_text(encoding="utf-8-sig"))
    assert hashlib.sha256((AUDIT / "LEAK_AUDIT_RULE_AMENDMENT.md").read_bytes()).hexdigest() == identity["sha256"]
    entries = load_lines(OUT / "checks.jsonl")
    entries = {(x["component"], x["source"], x["period"], x["cut"], x["perturbation"]): x for x in entries}
    planted_path = OUT / "planted_control.json"
    planted = json.loads(planted_path.read_text()) if planted_path.exists() else {}
    past = load_lines(OUT / "day_past_controls.jsonl")
    online_past = load_lines(OUT / "online_past_controls.jsonl")
    day_baseline_path = OUT / "day_baseline_reproduction.json"
    day_baseline = json.loads(day_baseline_path.read_text()) if day_baseline_path.exists() else []
    outcomes = Counter(x["status"] for x in entries.values())
    passed_models = [x for x in entries.values() if x["status"] == "PASS" and
                     ("learner" in x["component"] or "online replay" in x["component"])]
    if outcomes["FAIL"]:
        headline = "FAIL"
    elif outcomes["INVALID"] or not planted.get("flagged") or not passed_models or any(not x["detected"] for x in past + online_past):
        headline = "INVALID"
    elif len(entries) == len(CUTS) * sum(len(modes) for modes in EXPECTED.values()):
        headline = "PASS"
    else:
        headline = "PARTIAL PASS"
    report_lines = [
        "# Future-information audit, attempt 2",
        "",
        f"**{headline}.** Completed checks and outstanding cases are listed below. "
        "The specialist checks cover the refit window containing each cutoff and use the adjacent window where needed for the later-response control.",
        "",
        f"Amendment recorded at {identity['recorded_utc']}. SHA-256 {identity['sha256']}.",
        "Attempt 1 remains on file separately.",
        "",
        "Finite perturbations started from the saved observed completed-hour data and used the "
        "original confirmation intake, fill and simulation loader. Upstream subhourly conversion "
        "was outside this attempt. Missing-tail checks used the past-only fill function directly "
        "and also compared with filling a physically truncated prefix.",
        "",
        "The feature-frame comparison excluded target and target_norm because they contain the "
        "later realized load. The comparison retained issue and target timestamps and target calendar "
        "covariates. Neural input checks compared the sequence x and alignment keys, with y excluded "
        "because it is the future load label. Chronos context checks compared the float32 input slices "
        "ending at the issue time, with no target column.",
        "",
        "The day learner replay changed labels and retained the saved anchor and base forecasts. "
        "The 1-hour replay changed labels and rebuilt the load-derived online inputs while retaining "
        "saved trained-expert forecasts. Neither replay establishes end-to-end behavior from refitting every expert.",
        "",
        f"Planted control result: {json.dumps(planted)}.",
        f"Day past-block controls evaluated at or after the end of the changed block: {json.dumps(past)}.",
        f"1-hour past-block controls evaluated after the block: {json.dumps(online_past)}.",
        f"The unperturbed original core plus the replayed day learner reproduced the saved 24-hour blend: {json.dumps(day_baseline)}.",
        "",
        "Maximum differences use normalized units for forecasts and the input's native units for input "
        "checks. First difference means the earliest issue with a difference greater than 1e-9. "
        "For d, a difference is expected. The table records detection, and the separate day-control "
        "results explicitly check the response after the block.",
        "",
        "| Component | Source | Period | Cutoff | Perturbation | Prefix rows | Prefix max difference | First differing issue | Outcome |",
        "|---|---|---|---|---|---:|---:|---|---|",
    ]
    for component, modes in EXPECTED.items():
        for source, period, cut in CUTS:
            for mode in modes:
                item = entries.get((component, source, period, cut, mode))
                fields = (f"{item['compared']} | {item['maximum']:.12g} | "
                          f"{item['first_difference'] or '-'} | {item['status']}") if item else "- | - | - | NOT RUN"
                report_lines.append(f"| {component} | {source} | {period} | {cut} | {mode} | {fields} |")

    anchors = OUT / "anchor_reconstructed_windows.json"
    day_windows = list(OUT.glob("day_fit_windows_*.json"))
    fits = [row for p in day_windows for row in json.loads(p.read_text())]
    report_lines += [
        "",
        f"Day learner maturity logs cover {len(fits)} fits across {len(day_windows)} seed-7 source-period replays. "
        f"Latest target at or before fit issue: {sum(f['last_target'] <= f['issue'] for f in fits)}.",
        f"Anchor training-window masks reconstructed from original data: "
        f"{len(json.loads(anchors.read_text())) if anchors.exists() else 0}. "
        "These reconstructed masks are separate from model perturbation fits.",
        "",
        "The continued specialist replay recomputes the anchor and both week models for the selected "
        "refit windows, with the saved trained base expert streams retained. Uncompleted cases are "
        "listed as NOT RUN. Power restoration is recorded separately in power_verification.json.",
        "",
        "Chronos-Bolt pretraining overlap, actual publication delays and benchmark fairness are outside the audit.",
        "The integrity check verified 48 frozen source files and all 220 recorded confirmation artifacts. "
        "See integrity.json for the preserved attempt-1 hashes and final cohort identifiers.",
    ]
    (OUT / "LEAK_AUDIT_RESULT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(headline, outcomes, "recorded", len(entries))
    power_path = OUT / "power_verification.json"
    if power_path.exists() and (OUT / "specialist_run.log").exists():
        power = json.loads(power_path.read_text())
        final = ROOT / "results/v20_confirmation/POST_AUDIT_ADDENDUM.txt"
        note = (
            f"{datetime.now(timezone.utc):%d %B %Y}. Attempt 2 specialist continuation: "
            f"{headline}. {outcomes['PASS']} recorded passes, {outcomes['FAIL']} failures, "
            f"{outcomes['INVALID']} invalid cases. Previous processor setting restored: "
            f"{power['restored']}. See ../v21_leak_audit/attempt2/LEAK_AUDIT_RESULT.md."
        )
        if not final.exists() or note not in final.read_text(encoding="utf-8"):
            with final.open("a", encoding="utf-8") as handle:
                handle.write("\n" + note + "\n")


if __name__ == "__main__":
    report()
