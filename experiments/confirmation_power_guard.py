"""Temporarily limit AC CPU performance for the running confirmation jobs.

Uses the workspace's existing 99% maximum-processor-state setting. Restores
the captured plan after the tracked processes exit, preserving later user
changes and never switching the user's active power plan during restoration.
No model, data or forecast setting is changed.
"""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import re
import time

import turbo
from final_confirmation_setup import atomic_json

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "results/v20_confirmation/power_guard_state.json"


def scheme():
    output = turbo.powercfg("/getactivescheme")
    match = re.search(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", output.stdout)
    if output.returncode or not match:
        raise RuntimeError("Cannot identify the current power plan")
    return match.group(0)


def values(plan):
    result = {}
    for name in turbo.SETTINGS:
        output = turbo.powercfg("/qh", plan, "SUB_PROCESSOR", name)
        ac = re.search(r"Current AC Power Setting Index:\s*0x([0-9a-fA-F]+)", output.stdout)
        dc = re.search(r"Current DC Power Setting Index:\s*0x([0-9a-fA-F]+)", output.stdout)
        if not output.returncode and ac and dc:
            result[name] = dict(ac=int(ac.group(1), 16), dc=int(dc.group(1), 16))
    if "PROCTHROTTLEMAX" not in result:
        raise RuntimeError("Cannot read maximum processor state")
    return result


def set_ac(plan, name, value):
    output = turbo.powercfg("/setacvalueindex", plan, "SUB_PROCESSOR", name, str(value))
    if output.returncode:
        raise RuntimeError(f"Cannot set {name}: {output.stderr or output.stdout}")


def refresh_if_active(plan):
    if scheme().lower() == plan.lower():
        output = turbo.powercfg("/setactive", plan)
        if output.returncode:
            raise RuntimeError("Cannot refresh the current power plan")


def restore(state):
    now = values(state["plan_guid"])
    restored, preserved = [], []
    for name, previous in state["before"].items():
        if now.get(name, {}).get("ac") == state["applied_ac"]:
            set_ac(state["plan_guid"], name, previous["ac"])
            restored.append(name)
        else:
            preserved.append(name)
    refresh_if_active(state["plan_guid"])
    state.update(status="restored", restored_fields=restored, later_user_changes_preserved=preserved,
                 after=values(state["plan_guid"]))
    atomic_json(STATE, state)
    print(json.dumps(state), flush=True)


def main():
    if STATE.exists():
        raise RuntimeError("Power guard state already exists; inspect it before starting another guard")
    folder = STATE.parent
    pids = [int((folder / name).read_text()) for name in ("pipeline.lock", "prefetch.lock")]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetExitCodeProcess.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handles = []
    state = None
    try:
        for pid in pids:
            handle = kernel.OpenProcess(0x1000, False, pid)
            if not handle:
                raise RuntimeError(f"Cannot track running process {pid}")
            handles.append(handle)
        plan = scheme()
        state = dict(status="applying", guard_pid=os.getpid(), tracked_pids=pids, plan_guid=plan,
                     before=values(plan), applied_ac=99, model_settings_changed=False,
                     reason="Firmware thermal zone near 100 C; original thermal gate holding auxiliary fits")
        atomic_json(STATE, state)
        for name in state["before"]:
            set_ac(plan, name, 99)
        refresh_if_active(plan)
        state.update(status="active", effective=values(plan))
        atomic_json(STATE, state)
        print(json.dumps(state), flush=True)
        while True:
            live = []
            for handle in handles:
                code = wintypes.DWORD()
                if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                    raise RuntimeError("Lost process observation")
                live.append(code.value == 259)
            if not any(live):
                break
            time.sleep(30)
    finally:
        try:
            if state is not None:
                restore(state)
        finally:
            for handle in handles:
                kernel.CloseHandle(handle)


if __name__ == "__main__":
    main()
