"""POST-HOC (after the final test): what is each AgentLoad expert worth? Descriptive only.

Removes one expert, or one family, from the frozen v4 PRIMARY system and reports how much the error
rises. Run on the data of tests 2 and 3. The system and the official results are not changed.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentload_v4 as al  # noqa: E402
import screen_v5 as sc  # noqa: E402
from analyse_confirm import SEEDS  # noqa: E402
from confirm2_setup import CONFIRM2, FILES2  # noqa: E402
from confirm3_setup import CONFIRM3, FILES3  # noqa: E402

OUT = sc.ROOT / "results" / "v7_posthoc"
NEURAL = ["ann", "cnn", "rnn", "lstm", "dlinear", "nbeats", "patchtst"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    core = al.CORE[al.PRIMARY]
    pool = core["pool"]
    assert len(pool) == 14
    changes = {name: [name] for name in pool}
    changes.update({"ALL 7 neural": NEURAL, "weak neural (CNN, RNN, LSTM)": ["cnn", "rnn", "lstm"],
                    "3 classical (long, short, seasonal)": ["long", "short", "seasonal"]})
    rows = []
    for test, folder, files in [("test2", CONFIRM2, FILES2), ("test3", CONFIRM3, FILES3)]:
        cases = al.load(folder, files, folder / "chronos", folder / "extra", seeds=SEEDS)
        full = al.forecast(cases)[0]
        for label, names in changes.items():
            reduced = al.forecast(cases, core=dict(core, pool=[n for n in pool if n not in names]))[0]
            overall, per, _, _ = sc.change(reduced, full)  # positive: error rises without it
            blocks = np.log(sc.blocks(reduced) / sc.blocks(full))
            rows.append(dict(test=test, removed=label, overall=overall, h1=per[1], h24=per[24], h168=per[168],
                             blocks_worse=int((blocks > 1e-9).sum()), blocks=len(blocks)))
            print(f"{test} without {label:38s} error {overall:+6.2f}%  h1 {per[1]:+6.2f}  h24 {per[24]:+6.2f}  "
                  f"h168 {per[168]:+6.2f}  worse in {rows[-1]['blocks_worse']}/{len(blocks)} blocks", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "leave_one_expert_out.csv", index=False)
    print("POSTHOC FINISHED", flush=True)


if __name__ == "__main__":
    main()
