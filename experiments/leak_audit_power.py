"""Run the audit workload with scoped power and temperature logging."""
import json
import subprocess
import sys
import threading

from pathlib import Path
import csv
import thermal
import turbo

OUT = Path(__file__).resolve().parents[1] / "results/v21_leak_audit/attempt2"


def temperatures(stop):
    with (OUT / "temperature.csv").open("a", newline="") as stream:
        writer = csv.DictWriter(stream, thermal.FIELDS)
        if stream.tell() == 0:
            writer.writeheader()
        while not stop.is_set():
            try:
                writer.writerow(thermal.read())
                stream.flush()
            except Exception as error:
                print(f"Temperature reading failed: {error}", flush=True)
            stop.wait(20)


def main():
    turbo.SAVED = OUT / "power_settings_before.json"
    before = turbo.current()
    stop = threading.Event()
    thread = threading.Thread(target=temperatures, args=(stop,), daemon=True)
    try:
        turbo.main("off")
        thread.start()
        thermal.wait_until_cool("future-information audit")
        code = subprocess.call([sys.executable, "-B", "-u", str(
            Path(__file__).with_name("leak_audit_specialists.py"))])
    finally:
        stop.set()
        turbo.main("restore")
        turbo.main("show")
        after = turbo.current()
        (OUT / "power_verification.json").write_text(json.dumps(
            dict(before=before, after=after, restored=before == after), indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
