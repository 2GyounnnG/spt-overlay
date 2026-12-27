"""Summarize the padded-noise rows of Table 2 from the 64 archived seeds."""

import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
READOUTS = ("k_off", "k_on", "D_free", "F_bound")


def values(log_estimates):
    return np.r_[np.exp(log_estimates[:3]), expit(log_estimates[3])]


def main():
    with (Path(os.environ["SPT_RESULTS"]) / "table_2_reference.csv").open() as stream:
        reference = {
            (int(row["seed"]), int(row["density"])):
                np.array([float(row[f"{key}_reference"]) for key in READOUTS])
            for row in csv.DictReader(stream)
        }
    with (HERE / "gnu/table2.json").open() as stream:
        by_seed = json.load(stream)
    print(f"{len(by_seed)} seeds; max raw log-scale difference {max(r['raw_off'] for r in by_seed.values()):.3g}")
    print("density gate k_off k_on D_free F_bound combined (RMSE, %)")
    for density in (1, 2):
        for gate in (.30, .40):
            key = f"{density}_{gate:.2f}"
            errors = [values(row[key]["three"]) / reference[int(seed), density] - 1
                      for seed, row in by_seed.items()]
            squared = np.square(errors)
            rmse = 100 * np.sqrt(np.r_[squared.mean(axis=0), squared.mean()])
            print(density, f"{gate:.2f}", *(f"{value:.2f}" for value in rmse))


if __name__ == "__main__":
    main()
