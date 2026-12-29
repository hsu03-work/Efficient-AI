"""Compare saved measurements. Python 3.9+, standard library only."""
import csv
from pathlib import Path

def rows(name):
    with Path(__file__).with_name(name).open() as f:
        return list(csv.DictReader(f))

def main():
    pre, pruned, tuned = rows("pruning.csv")
    assert pruned["parameters"] == tuned["parameters"]
    print(f"Parameter reduction: {1-int(tuned['parameters'])/int(pre['parameters']):.2%}")
    for row in (pre, pruned, tuned):
        print(row["stage"], f"{int(row['correct'])/int(row['total']):.2%}")
    base, ptq, qat = rows("racing.csv")
    for row in (ptq, qat):
        print(row["model"])
        print(f"Weight reduction: {1-int(row['weight_bytes'])/int(base['weight_bytes']):.2%}")
        delta = int(row["completed"])/int(row["runs"]) - int(base["completed"])/int(base["runs"])
        print(f"Completion change: {100*delta:+.1f} percentage points")
        for k in ("p95_fast_us", "p95_launch_us"):
            print(k, f"{float(row[k])-float(base[k]):+.1f} us vs pruned FP32")

if __name__ == "__main__":
    main()
