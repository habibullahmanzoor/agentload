"""Turn CPU turbo off for a long run (Windows 'maximum processor state' 99%), and restore it afterwards.

usage: python turbo.py off | restore | show
`off` records the previous values first; `restore` puts exactly those values back. Changes only these
settings of the active power plan.
"""
from pathlib import Path
import json
import re
import subprocess
import sys

SAVED = Path(__file__).resolve().parents[1] / "results" / "thermal" / "power_settings_before.json"
# maximum processor state: all cores, and the second core class of hybrid Intel CPUs
SETTINGS = ["PROCTHROTTLEMAX", "PROCTHROTTLEMAX1"]


def powercfg(*args):
    return subprocess.run(["powercfg", *args], capture_output=True, text=True)


def current():
    values = {}
    for name in SETTINGS:
        out = powercfg("/qh", "SCHEME_CURRENT", "SUB_PROCESSOR", name).stdout
        ac = re.search(r"Current AC Power Setting Index:\s*0x([0-9a-fA-F]+)", out)
        dc = re.search(r"Current DC Power Setting Index:\s*0x([0-9a-fA-F]+)", out)
        if ac and dc:
            values[name] = dict(ac=int(ac.group(1), 16), dc=int(dc.group(1), 16))
    return values


def apply(values):
    for name, value in values.items():
        result = powercfg("/setacvalueindex", "SCHEME_CURRENT", "SUB_PROCESSOR", name, str(value))
        if result.returncode:
            sys.exit(f"could not set {name}: {result.stderr.strip() or result.stdout.strip()}")
    powercfg("/setactive", "SCHEME_CURRENT")


def main(action):
    if action == "off":
        before = current()
        assert "PROCTHROTTLEMAX" in before, "could not read the current setting; nothing changed"
        if not SAVED.exists():  # never overwrite the original values with our own
            SAVED.parent.mkdir(parents=True, exist_ok=True)
            SAVED.write_text(json.dumps(before, indent=2), encoding="utf-8")
        apply({name: 99 for name in before})
    elif action == "restore":
        if not SAVED.exists():
            print("nothing to restore")
            return
        apply({name: v["ac"] for name, v in json.loads(SAVED.read_text()).items()})
        SAVED.rename(SAVED.with_name("power_settings_restored.json"))
    print(action, "-> plugged-in maximum processor state now:", {n: f"{v['ac']}%" for n, v in current().items()})


if __name__ == "__main__":
    main(sys.argv[1])
