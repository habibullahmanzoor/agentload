"""Reconstruct day and anchor maturity cutoffs from frozen inputs without fitting."""
import json
import pandas as pd

from leak_audit_models import MANIFEST, OUT, ROOT, rf


def main():
    rows = []
    for period in MANIFEST["periods"]:
        for source, (file, count) in MANIFEST["files"].items():
            run = ROOT / period["records"] / f"{source}_024_7"
            frame, start = rf.prepare(run, source, str(ROOT / "data" / file), count)
            for refit in (start + rf.STEP * index for index in range(3)):
                boundary = refit - rf.STOP_WINDOW
                train = (frame.timestamp < boundary) & (frame.target_timestamp <= boundary)
                valid = ((frame.timestamp >= boundary) & (frame.timestamp < refit)
                         & (frame.target_timestamp <= refit))
                known = frame.target_timestamp <= refit
                last_train = frame.loc[train, "target_timestamp"].max()
                last_valid = frame.loc[valid, "target_timestamp"].max()
                last_known = frame.loc[known, "target_timestamp"].max()
                assert last_train <= boundary and last_valid <= refit and last_known <= refit
                rows.append(dict(source=source, period=period["name"], fit=str(refit),
                                 train_last_target=str(last_train), valid_last_target=str(last_valid),
                                 full_last_target=str(last_known)))
            print(source, period["name"], "three anchor masks verified", flush=True)
    (OUT / "anchor_reconstructed_windows.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
