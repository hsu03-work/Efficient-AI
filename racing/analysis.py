"""Recompute the reported deltas and QAT checkpoint selection with Python 3.9+."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def history(actor):
    points = rows(HERE / "data" / f"{actor}_dev.csv")
    if [int(p["epoch"]) for p in points] != list(range(101)):
        raise ValueError("Expected the initialization and 100 epochs")
    score = [float(p["rmse"]) + 0.25 * float(p["mae"]) for p in points]
    return score, min(range(1, len(score)), key=score.__getitem__)


def main():
    for rec in rows(HERE / "data/offline.csv"):
        actor = rec["actor"]
        _, selected = history(actor)
        if selected != int(rec["selected_epoch"]):
            raise ValueError(f"{actor}: saved epoch disagrees with the dev scores")
        reduction = 1 - float(rec["qat_mae"]) / float(rec["initial_mae"])
        print(f"{actor}: epoch {selected}, held-out action MAE reduction {reduction:.1%}")

    data = {r["model"]: r for r in rows(HERE.parent / "racing.csv")}
    fp = data["Pruned FP32"]
    nw = 58 * 16 + 16 * 32 + 32 * 2 + 40 * 12 + 12 * 16 + 16 * 2
    nb = 16 + 32 + 2 + 12 + 16 + 2
    if 4 * (nw + nb) != int(fp["weight_bytes"]):
        raise ValueError("Check FP32 accounting")

    def finish_rate(row):
        return int(row["completed"]) / int(row["runs"])

    for name in ("PTQ INT8", "QAT INT8"):
        model = data[name]
        if nw + 4 * nb != int(model["weight_bytes"]):
            raise ValueError("Check INT8 accounting")
        reduction = 1 - int(model["weight_bytes"]) / int(fp["weight_bytes"])
        delta = 100 * (finish_rate(model) - finish_rate(fp))
        lap = float(model["lap_seconds"]) - float(fp["lap_seconds"])
        print(f"{name} vs pruned FP32: {reduction:.2%} less weight storage, "
              f"{delta:+.1f} pp completion, {lap:+.2f} s per completed lap")
        for role in ("fast", "launch"):
            key = "p95_" + role + "_us"
            latency = float(model[key]) - float(fp[key])
            print(f"  {role} p95 change {latency:+.1f} us")
    print("QAT minus PTQ finishes:",
          int(data["QAT INT8"]["completed"]) - int(data["PTQ INT8"]["completed"]))


if __name__ == "__main__":
    main()
