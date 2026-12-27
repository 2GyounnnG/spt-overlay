from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from scipy.optimize import minimize

from data import (BRANCHES, GATES, OUT, SOURCES, branch_inputs, extrapolate, inputs,
                  measured, multiplier, result_rows, save_json, save_rows, source_paths)
from infer import D_BOUNDS, EFFECTIVE_DT, F_BOUNDS, SLOW_SCALE, component, fit


def fit_signed(counts, gate, start):
    edges = np.linspace(0, gate**2, len(counts) + 1)
    slow = component(edges, SLOW_SCALE)[0]
    net = counts.sum()

    def objective(parameters):
        diffusion, fraction = np.exp(parameters[0]), parameters[1]
        fast, derivative = component(edges, SLOW_SCALE + 4 * EFFECTIVE_DT * diffusion)
        mixture = slow + fraction * (fast - slow)
        mass = mixture.sum()
        gradient = np.stack((fraction * derivative * 4 * EFFECTIVE_DT * diffusion, fast - slow))
        value = net * np.log(mass) - counts @ np.log(mixture)
        return value, net * gradient.sum(axis=1) / mass - gradient @ (counts / mixture)

    bounds = (tuple(np.log(D_BOUNDS)), F_BOUNDS)
    initial = ([np.log(start[0]), start[1]], [np.log(.3), .75], [np.log(.02), .20],
               [np.log(2), .99])
    fits = [minimize(objective, guess, method="L-BFGS-B", jac=True, bounds=bounds,
                     options={"ftol": 1e-13, "gtol": 1e-9}) for guess in initial]
    best = min((candidate for candidate in fits if candidate.success), key=lambda item: item.fun)
    boundary = [name for name, value, (lo, hi) in zip(("D", "mobile"), best.x, bounds)
                if min(value-lo, hi-value) < 1e-6]
    return [float(np.exp(best.x[0]))], boundary


def estimate(hist, counts, gate, method):
    branches, points, density = branch_inputs(hist, counts, method)
    raw = [fit(branch, gate) for branch in branches]
    result = dict(base=[[row[0]] for row in raw[:2]], new=[], old=[], diagnostics=[])
    for k in range(2):
        c = multiplier(density[k], density[k+2])
        signed = (1+c) * branches[k]/points[k] - c * branches[k+2]/points[k+2]
        new, boundary = fit_signed(signed, gate, raw[k])
        old = np.exp(extrapolate(np.log(raw[k][0]), np.log(raw[k+2][0]),
                                 density[k], density[k+2]))
        result["new"].append(new)
        result["old"].append([old])
        result["diagnostics"].append(dict(c=c, negative_bins=int((signed < 0).sum()),
                                          net=signed.sum(), boundary=boundary,
                                          h0=signed.tolist()))
    return result


def calculate(task):
    group, label, pairs, gate_index, method = task
    gate = GATES[gate_index]
    key = f"{label}_{gate:.2f}_{method}"
    with measured("diffusion", key):
        blocks, counts = inputs(source_paths(group, pairs, 8))
        blocks = blocks[:, :, gate_index]
        all_hist, all_counts = blocks.sum(axis=0), counts.sum(axis=0)
        full = estimate(all_hist, all_counts, gate, method)
        leave = [estimate(all_hist-h, all_counts-c, gate, method) for h, c in zip(blocks, counts)]
        save_json(f"diffusion_{key}", {"full": full, "leave": leave})
        return [dict(group=label, gate_um=gate, method=method, replicates=8, **row)
                for row in result_rows(full, leave, ("D",))]


def main():
    OUT.mkdir(exist_ok=True)
    tasks = []
    for group, (_, pairs) in SOURCES.items():
        groups = [(pair, (pair,)) for pair in pairs]
        if len(pairs) > 1:
            groups.insert(0, (f"{group}_all", pairs))
        tasks.extend((group, label, selected, gate, method)
                     for (label, selected), gate, method in product(groups, range(2), BRANCHES))
    with ProcessPoolExecutor(max_workers=24) as pool:
        rows = [row for batch in pool.map(calculate, tasks) for row in batch]
    save_rows("DIFFUSION", rows)


if __name__ == "__main__":
    main()
