import csv
import heapq
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent


def model(repeats, workers):
    with (HERE / "EXPERIMENTS.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    records = {
        row["unit"]: (float(row["wall_s"]), float(row["cpu_s"]))
        for row in rows if row["status"] == "ok"
    }
    load = sum(records[f"{repeats}_{group}"][0] for group in ("E", "F"))
    full = sorted(value[0] for key, value in records.items()
                  if key.startswith(f"rate_{repeats}_") and key.endswith("_-1"))
    bench = {key.removesuffix("_0"): value for key, value in records.items()
             if key.startswith(f"rate_{repeats}_") and key.endswith("_0")}
    if len(full) != 8 or len(bench) != 8:
        raise ValueError("Need eight full-data and eight leave-one measurements")
    occupied = [0.0] * workers
    for _ in range(20):
        for duration, _ in bench.values():
            heapq.heapreplace(occupied, occupied[0] + duration)
    remainder = load + max(occupied)
    alpha = max(full) + max(value[0] for value in bench.values())
    print(f"{repeats} repeats, {workers} workers")
    print(f"Load {load:.2f} s, all-data units {full[0]:.2f} to {full[-1]:.2f} s wall")
    print(f"Leave-one units {min(value[0] for value in bench.values()):.2f} to "
          f"{max(value[0] for value in bench.values()):.2f} s wall, "
          f"{min(value[1] for value in bench.values()):.2f} to "
          f"{max(value[1] for value in bench.values()):.2f} s CPU")
    print(f"Estimated from scratch {(remainder + alpha) / 60:.2f} min, "
          f"remaining with reusable units {remainder / 60:.2f} min")


if __name__ == "__main__":
    model(int(sys.argv[1]), int(sys.argv[2]))
