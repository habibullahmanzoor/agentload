"""Temperature logging and a cool-down gate for long runs (Windows laptop).

CPU value is the firmware thermal zone (not per-core). `python thermal.py` logs every 20 s and prints
only alerts and a half-hourly summary. `wait_until_cool()` delays the next job while hot.
"""
from datetime import datetime
from pathlib import Path
import csv
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "results" / "thermal" / "temperature.csv"
PAUSE_GPU, PAUSE_CPU = 83.0, 90.0     # do not start a new job at or above these
RESUME_GPU, RESUME_CPU = 75.0, 82.0   # resume below these
FIELDS = ["time", "cpu_c", "cpu_passive_limit_pct", "cpu_throttle_flags", "gpu_c", "gpu_util_pct", "gpu_power_w",
          "gpu_thermal_throttle"]


def read():
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,power.draw,"
         "clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout.strip().split(", ")
    cpu = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "$z = Get-CimInstance Win32_PerfFormattedData_Counters_ThermalZoneInformation | Select-Object -First 1; "
         "\"$($z.HighPrecisionTemperature),$($z.PercentPassiveLimit),$($z.ThrottleReasons)\""],
        capture_output=True, text=True, timeout=60).stdout.strip().split(",")
    return dict(time=datetime.now().isoformat(timespec="seconds"), cpu_c=round(float(cpu[0]) / 10 - 273.15, 1),
                cpu_passive_limit_pct=int(cpu[1]), cpu_throttle_flags=int(cpu[2]), gpu_c=float(gpu[0]),
                gpu_util_pct=float(gpu[1]), gpu_power_w=float(gpu[2]),
                gpu_thermal_throttle=int(any(v.strip() == "Active" for v in gpu[3:5])))


def wait_until_cool(label=""):
    try:
        now = read()
        if now["gpu_c"] < PAUSE_GPU and now["cpu_c"] < PAUSE_CPU:
            return
        print(f"HOT before {label}: cpu {now['cpu_c']} C, gpu {now['gpu_c']} C; waiting", flush=True)
        while now["gpu_c"] >= RESUME_GPU or now["cpu_c"] >= RESUME_CPU:
            time.sleep(30)
            now = read()
        print(f"COOL again: cpu {now['cpu_c']} C, gpu {now['gpu_c']} C", flush=True)
    except Exception as error:  # a sensor failure must not kill a run
        print(f"thermal sensor unavailable: {error}", flush=True)


def main():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    window, last_summary, hot = [], time.time(), False
    with LOG.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        if new:
            writer.writeheader()
        while True:
            try:
                row = read()
            except Exception as error:
                print(f"sensor read failed: {error}", flush=True)
                time.sleep(60)
                continue
            writer.writerow(row)
            handle.flush()
            window.append(row)
            now_hot = row["gpu_c"] >= PAUSE_GPU or row["cpu_c"] >= PAUSE_CPU
            if now_hot != hot:
                print(f"{'ALERT hot' if now_hot else 'back to normal'} {row['time']}: cpu {row['cpu_c']} C, "
                      f"gpu {row['gpu_c']} C", flush=True)
                hot = now_hot
            if time.time() - last_summary > 1800:
                print(f"summary {row['time']}: cpu max {max(r['cpu_c'] for r in window)} C, gpu max "
                      f"{max(r['gpu_c'] for r in window)} C, gpu throttle samples "
                      f"{sum(r['gpu_thermal_throttle'] for r in window)}, cpu limited samples "
                      f"{sum(r['cpu_passive_limit_pct'] < 100 for r in window)}", flush=True)
                window, last_summary = [], time.time()
            time.sleep(20)


if __name__ == "__main__":
    main()
