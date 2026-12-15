"""Pace the existing auxiliary Chronos process using unchanged thermal limits.

Suspend/resume preserves the running inference state. Only the selected child
of the known early-Chronos wrapper is controlled. No model or data is changed.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import psutil
from thermal import PAUSE_GPU, RESUME_GPU

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results/v20_confirmation"


def save(path, state):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temporary.replace(path)


def gpu_temperature():
    result = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return float(result.stdout.strip().splitlines()[0])


def main(period):
    parent = psutil.Process(int((FINAL / "early_chronos.lock").read_text()))
    candidates = [p for p in parent.children(recursive=True)
                  if any(Path(arg).name == "chronos_generic_v8.py" for arg in p.cmdline())]
    if not candidates:
        raise RuntimeError("No auxiliary Chronos child found; no process changed")
    # The Windows venv launcher can have the same argv. Select the actual model
    # process by its resident memory, within the verified wrapper's own tree.
    process = max(candidates, key=lambda p: p.memory_info().rss)
    lock = FINAL / "gpu_pacing.lock"
    descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    state_path = FINAL / f"{period}_gpu_pacing.json"
    suspended = False
    state = dict(guard_pid=os.getpid(), parent_pid=parent.pid, target_pid=process.pid,
                 target_create_time=process.create_time(), pause_gpu_c=PAUSE_GPU,
                 resume_gpu_c=RESUME_GPU, events=[], model_settings_changed=False)
    try:
        while process.is_running():
            try:
                temperature = gpu_temperature()
            except Exception as error:
                state.update(state="sensor_error", sensor_error=str(error), suspended=suspended)
                save(state_path, state)
                time.sleep(5)
                continue
            if temperature >= PAUSE_GPU and not suspended:
                process.suspend()
                suspended = True
                event = dict(action="suspended_for_cooling", gpu_c=temperature, time_ns=time.time_ns())
                state["events"].append(event)
                print(json.dumps(event), flush=True)
            elif temperature <= RESUME_GPU and suspended:
                process.resume()
                suspended = False
                event = dict(action="resumed", gpu_c=temperature, time_ns=time.time_ns())
                state["events"].append(event)
                print(json.dumps(event), flush=True)
            state.update(state="cooling" if suspended else "running", gpu_c=temperature, suspended=suspended)
            save(state_path, state)
            time.sleep(5)
    finally:
        try:
            if suspended and process.is_running():
                process.resume()
            state.update(state="guard_finished", suspended=False, target_still_running=process.is_running())
            save(state_path, state)
        finally:
            lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", choices=("p1", "p2", "p3", "p4"), required=True)
    main(parser.parse_args().period)
