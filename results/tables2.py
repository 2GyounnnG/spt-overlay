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
    if reading == "own":
        baseline -= np.array([float(row["alone2"]) for row in rows])
    percent = 100 * np.expm1(np.minimum(9, np.abs(values)))
    good = np.isfinite(values) & (np.abs(values) <= .25 * np.abs(baseline))
    return len(rows), *np.quantile(percent, (.5, .9)), 100 * good.mean()


def padded_groups(rows):
    resolved = []
    for row in rows:
        if abs(float(row["rec"])) <= float(row["rec_e"]):
            continue
        row = row.copy()
        for method in ("two", "three"):
            if row[f"warn_{method}"] or not np.isfinite(float(row[method])):
                row[method] = "9"
                if method == "two":
                    row["own"] = "9"
        resolved.append(row)
    yield "all", resolved
    for reading in ("koff", "kon", "D", "F"):
        yield reading, [row for row in resolved if row["reading"] == reading]
    bounds = np.quantile([float(row["kept"]) for row in resolved], (1/3, 2/3))
    # Assign ties to the higher retained fraction so each estimate occurs once.
    bins = np.searchsorted(bounds, [float(row["kept"]) for row in resolved], side="right")
    for index, label in ((2, "hidden 1-16%"), (1, "hidden 16-31%"), (0, "hidden 31-65%")):
        yield label, [row for row, bin_index in zip(resolved, bins) if bin_index == index]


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
            stats = summary(group, method, "raw")
            writer.writerow(("equal_noise", label, method, *stats))
    for label, group in padded_groups(archive["padding"]):
        for method in ("rec", "alone2", "own", "two", "three"):
            original = "pad" if method == "own" else "rec"
            writer.writerow(("padded_noise", label, method, *summary(group, method, original)))


if __name__ == "__main__":
    main()
