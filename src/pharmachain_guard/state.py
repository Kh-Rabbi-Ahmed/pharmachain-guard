import json
import os
import time
import traceback

import pandas as pd

from .config import BS, K, MAXEP, NBOOT, OUT, PAT, QUICK, SEEDS, SEEDS_STAT, WIN

os.makedirs(OUT, exist_ok=True)

BASE = None
df0 = None
MED_LEAD = None
HW = None

R = {
    "config": {
        "seeds": SEEDS,
        "seeds_stat": SEEDS_STAT,
        "K": K,
        "WIN_days": WIN,
        "max_epochs": MAXEP,
        "patience": PAT,
        "batch": BS,
        "quick": QUICK,
        "n_boot": NBOOT,
    }
}
STORE = {}
EXPERIMENTS = []


def save():
    with open(f"{OUT}/results.json", "w") as handle:
        json.dump(R, handle, indent=1, default=float)


def tocsv(name, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(f"{OUT}/{name}.csv", index=False)
    print(f"[saved {name}.csv: {len(frame)} rows]")
    return frame


def experiment(title):
    def register(fn):
        fn.title = title
        EXPERIMENTS.append(fn)
        return fn

    return register


def run_experiment(fn):
    started = time.time()
    print(f"\n===== {fn.title} =====", flush=True)
    try:
        fn()
        print(f"===== {fn.title} done in {time.time() - started:.0f}s =====")
    except Exception as error:
        print(f"!!!! {fn.title} FAILED: {type(error).__name__}: {error}")
        traceback.print_exc()
        R.setdefault("failed", []).append(fn.__name__)
    save()
