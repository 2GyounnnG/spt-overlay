"""Recompute selected numerical tables from the archived aggregate inputs."""

import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parent / "figures/data"


def summary(rows, reading, original):
    values = np.array([float(row[reading]) for row in rows])
    baseline = np.array([float(row[original]) for row in rows])
    percent = 100 * np.expm1(np.minimum(9, np.abs(values)))
    good = np.isfinite(values) & (np.abs(values) <= .25 * np.abs(baseline))
    return len(rows), *np.quantile(percent, (.5, .9)), 100 * good.mean()


def main():
    with (FIGURES / "figure_2.json").open() as stream:
        archive = json.load(stream)
    writer = csv.writer(sys.stdout)
    writer.writerow(("analysis", "estimate", "method", "count", "median_pct", "p90_pct",
                     "within_quarter_pct"))
    all_rows = archive["conditions"]
    unresolved = [row for row in all_rows
                  if abs(float(row["arch"]["raw"])) <= float(row["arch"]["raw_e"])]
    for label, group in (("all", all_rows), ("unresolved", unresolved)):
        for method in ("raw", "old_ring", "old_g2", "ring", "g2"):
            writer.writerow(("equal_noise", label, method, *summary(group, method, "raw")))
    groups = {"all": []}
    for row in archive["padding"]:
        if abs(float(row["rec"])) > float(row["rec_e"]):
            groups["all"].append(row)
            groups.setdefault(row["reading"], []).append(row)
    for label, group in groups.items():
        for method in ("rec", "alone2", "two", "threeN"):
            writer.writerow(("padded_noise", label, method, *summary(group, method, "rec")))


if __name__ == "__main__":
    main()
