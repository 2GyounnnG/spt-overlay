"""Fit the sparse self-copy change at the measured true-dense neighbor count."""

from itertools import product
import sys

import numpy as np

import run
from prepare import SEED, measured
from summarize import diffusion_inputs, labels, task_keys, write_results
from track import GATES
from infer import confidence, extrapolate, fit


def estimate(hist, counts, gate, method):
    base = (0, 1)
    additions = (3, 4) if method == "image" else (6, 7)
    branches = (base, (2,), additions)
    densities = []
    diffusivities = []
    for branch in branches:
        points, neighbors = counts[list(branch)].sum(axis=0)
        densities.append(neighbors / points)
        diffusivities.append(fit(hist[list(branch)].sum(axis=0), gate)[0])
    sparse, dense, added = diffusivities
    x, target, x_added = densities
    log_at_target = extrapolate(np.log(sparse), np.log(added), x - target, x_added - target)
    matched = np.exp(log_at_target)
    return np.array([dense - sparse]), np.array([matched - sparse]), (densities, diffusivities, matched)


def main(cells):
    keys = task_keys(cells, 8)
    rows = []
    for (group, pairs, parts), gate_index, method in product(
            labels(cells), range(2), ("image", "points")):
        if len(parts) != 2:
            continue
        gate = GATES[gate_index]
        with measured("matched_density", f"{group}/{gate}/{method}", SEED):
            hist, counts = diffusion_inputs(
                [key for key in keys if key[0] in pairs and key[1] in parts])
            hist = hist[:, :, gate_index]
            h, c = hist.sum(axis=0), counts.sum(axis=0)
            full = estimate(h, c, gate, method)
            leave = [estimate(h - hh, c - cc, gate, method)
                     for hh, cc in zip(hist, counts)]
            interval = confidence(full, leave, 0)
            densities, diffusions, matched = full[2]
            rows.append(dict(group=group, gate_um=gate, method=method, densities=densities,
                             diffusivities=diffusions, matched_D=matched, **interval))
    write_results("matched_density_8", rows)


if __name__ == "__main__":
    main(tuple(sys.argv[1:]))
