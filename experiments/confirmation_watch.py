"""Monitor an existing confirmation controller and write its final report.

This process launches no models, retries no jobs and changes no settings.
"""
import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from confirmation_report import report
from final_confirmation_setup import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results/v20_confirmation"
RESEARCH = ROOT / "results/v19_horizon_specialists"


def process_alive(pid):
    """Query the actual controller process; an unqueryable process is unknown."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetExitCodeProcess.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return False if ctypes.get_last_error() == 87 else None
    try:
        code = wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            return None
        return code.value == 259
    finally:
        kernel.CloseHandle(handle)


def snapshot(controller_pid):
    marker = FINAL / "point.done.json"
    alive = process_alive(controller_pid)
    status = dict(updated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  controller_pid=controller_pid, controller_alive=alive,
                  completed_base_jobs=len(list(FINAL.glob("p*/*/run_summary.json"))),
                  total_base_jobs=180,
                  extra_stages_complete=len(list(FINAL.glob("extra_p*.done.json"))),
                  chronos_stages_complete=len(list(FINAL.glob("chronos_p*.done.json"))),
                  specialists_complete=(FINAL / "specialists.done.json").exists(),
                  final_scoring_complete=marker.exists())
    if marker.exists():
        committed = json.loads(marker.read_text())
        for filename, expected in committed["artifacts"].items():
            if digest(filename) != expected:
                raise ValueError(f"Final committed artifact changed: {filename}")
        result = report(FINAL / "point_summary")
        status.update(state="completed", criterion_passed=result["passed"], result=result)
        (FINAL / "RESULT.md").write_text((FINAL / "point_summary/RESULT.md").read_text(encoding="utf-8"), encoding="utf-8")
    elif alive is False:
        status.update(state="stopped_before_final_scoring", criterion_passed=None)
    else:
        status.update(state="running" if alive else "controller_state_unknown", criterion_passed=None)
    atomic_json(FINAL / "RUN_STATUS.json", status)
    lines = [f"Confirmation status: {status['state']}", "", f"Updated {status['updated_utc']}", "",
             f"Base model jobs complete: {status['completed_base_jobs']}/180",
             f"LightGBM/holiday stages complete: {status['extra_stages_complete']}/4",
             f"Chronos stages complete: {status['chronos_stages_complete']}/4",
             f"Specialist fitting complete: {status['specialists_complete']}",
             f"Final scoring complete: {status['final_scoring_complete']}", ""]
    if status["state"] == "completed":
        lines += [f"The fixed three-horizon aggregate criterion passed: {status['criterion_passed']}",
                  "See RESULT.md and point_summary for all comparisons, including unfavorable cells."]
    elif status["state"] == "stopped_before_final_scoring":
        lines += ["The controller stopped before completing final scoring. Inspect expert_jobs.json and the attempt logs. No final win can be claimed."]
    else:
        lines += ["No final result is available. The model settings and cohort remain fixed."]
    (FINAL / "RUN_STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if status["state"] in ("completed", "stopped_before_final_scoring"):
        state_path = RESEARCH / "research_state.json"
        state = json.loads(state_path.read_text())
        state.update(status=("independent confirmation criterion passed; inspect qualifications and source losses"
                             if status["criterion_passed"] else "independent confirmation criterion failed" if status["state"] == "completed"
                             else "confirmation controller stopped before final scoring"),
                     new_confirmation_scored=status["final_scoring_complete"], research_compute_finished=True,
                     active_research_processes=[], confirmation_run_status="results/v20_confirmation/RUN_STATUS.json")
        atomic_json(state_path, state)
    return status


def main(once=False):
    controller_pid = int((FINAL / "pipeline.lock").read_text())
    own_lock = FINAL / "watcher.lock"
    descriptor = os.open(own_lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        while True:
            status = snapshot(controller_pid)
            print(json.dumps(status), flush=True)
            if once or status["state"] in ("completed", "stopped_before_final_scoring"):
                return
            time.sleep(30)
    finally:
        own_lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    main(parser.parse_args().once)
