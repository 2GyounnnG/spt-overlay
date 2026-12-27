import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
from itertools import product
import json
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from data import (BRANCHES, GATES, HERE, OUT, SOURCES, branch_inputs, extrapolate, inputs,
                  measured, multiplier, result_rows, save_json, save_rows, source_paths)
from infer import EFFECTIVE_DT, SLOW_SCALE, component


DT = 0.02174
BOUNDS = (tuple(np.log((0.005, 5.0))), *((tuple(logit((.0001, .9999))),) * 2))
START = np.array([np.log(.3), logit(.22), logit(.12)])
PARTS = {}
LIB = None


def library():
    native = ctypes.CDLL(str(HERE / "likelihood.so"))
    octets = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    counts = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    number = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    size = ctypes.c_size_t
    real = ctypes.c_double
    native.pack.argtypes = [octets, size, octets, counts, counts]
    native.pack.restype = size
    native.forward.argtypes = [octets, size, number, number, number, real, real, number]
    native.forward.restype = None
    native.score_short.argtypes = [counts, counts, number, number, number, real, real, real, number]
    native.score_short.restype = None
    return native


def self_test():
    raw = np.array([255, 8, 255, 0, 14, 255, 1, 3, 5, 255, 0, 14, 255, 8],
                   dtype=np.uint8)
    longer = np.empty_like(raw)
    one = np.zeros(100, dtype=np.int64)
    two = np.zeros((100, 100), dtype=np.int64)
    n = LIB.pack(raw, len(raw), longer, one, two)
    edges = np.linspace(0, .42**2, 101)
    bound = emission(edges, 0)[0]
    free, derivative = emission(edges, .3)
    reference = np.zeros(4)
    actual = np.zeros(4)
    LIB.forward(raw, len(raw), bound, free, derivative, .24, .13, reference)
    LIB.forward(longer[:n], n, bound, free, derivative, .24, .13, actual)
    LIB.score_short(one, two, bound, free, derivative, .24, .13, 1, actual)
    np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-12)


def setup(group, repeats):
    paths = list(source_paths(group, SOURCES[group][1], repeats))
    hist, counts = inputs(paths)
    shapes = (2, 21, 9)
    singles = np.zeros((*shapes, 100), dtype=np.int64)
    doubles = np.zeros((*shapes, 100, 100), dtype=np.int64)
    sequences = {index: [] for index in np.ndindex(shapes)}
    for segment, _, archive in paths:
        with np.load(archive) as data:
            for gate, branch in product(range(2), range(9)):
                raw = data[f"{branch}_{gate}"]
                scratch = np.empty_like(raw)
                index = gate, segment, branch
                length = LIB.pack(raw, len(raw), scratch, singles[index], doubles[index])
                sequences[index].append(scratch[:length].copy())
    longer = {index: np.concatenate(parts) for index, parts in sequences.items()}
    return hist, counts, singles, doubles, longer


def emission(edges, diffusion):
    values, derivative = component(edges, SLOW_SCALE + 4 * EFFECTIVE_DT * diffusion)
    total = values.sum()
    prob = values / total
    return prob, (derivative - prob * derivative.sum()) * (4 * EFFECTIVE_DT / total)


def likelihood(params, curves, edges, bound, fixed, normalization):
    d = np.exp(params[0]) if fixed is None else fixed
    off, on = expit(params[-2:])
    free, derivative = emission(edges, d)
    total = np.zeros(4, dtype=np.float64)
    for (single, double, longer, _), weight in curves:
        subtotal = np.zeros(4, dtype=np.float64)
        LIB.score_short(single, double, bound, free, derivative, off, on, 1.0, subtotal)
        for sequence in longer:
            LIB.forward(sequence, len(sequence), bound, free, derivative, off, on, subtotal)
        total += weight * subtotal
    gradient = total[1:] * (d, off*(1-off), on*(1-on))
    return -total[0]/normalization, -gradient[-len(params):]/normalization


def optimize(curves, gate, initial, normalization, fixed=None):
    edges = np.linspace(0, gate**2, 101)
    args = curves, edges, emission(edges, 0)[0], fixed, normalization
    bounds = BOUNDS if fixed is None else BOUNDS[-2:]
    start = initial if fixed is None else initial[-2:]
    result = minimize(likelihood, start, args=args, method="L-BFGS-B", jac=True, bounds=bounds,
                      options={"ftol": 1e-11, "gtol": 1e-7})
    if not result.success and np.linalg.norm(result.jac, ord=np.inf) > 1e-5:
        raise ValueError(f"Two-state optimizer failed: {result.message}")
    d = np.exp(result.x[0]) if fixed is None else fixed
    values = [d, *(expit(result.x[-2:]) / DT)]
    boundary = [name for name, x, (lo, hi) in zip(("D", "k_off", "k_on")[-len(bounds):], result.x, bounds)
                if min(x-lo, hi-x) < 1e-5]
    return dict(values=values, x=result.x.tolist(), loss=result.fun, calls=result.nfev, boundary=boundary)


def curves_for(data, gate, mask, method, hist):
    _, _, singles, doubles, longer = data
    curves = []
    for ids in BRANCHES[method]:
        selected = [(gate, s, i) for s in np.flatnonzero(mask) for i in ids]
        one = np.sum([singles[index] for index in selected], axis=0)
        two = np.sum([doubles[index] for index in selected], axis=0)
        sequences = [longer[index] for index in selected]
        steps = int(hist[list(ids)].sum())
        if one.sum() + 2*two.sum() > steps:
            raise ValueError("Compressed paths have more steps than the independent histogram")
        curves.append((one, two, sequences, steps))
    return curves


def evaluate(group, index, method, omitted, initial=None):
    dataset = PARTS[group]
    hist, counts = dataset[:2]
    mask = np.arange(21) != omitted
    hist = hist[mask, :, index].sum(axis=0)
    counts = counts[mask].sum(axis=0)
    _, points, density = branch_inputs(hist, counts, method)
    gate = GATES[index]
    curves = curves_for(dataset, index, mask, method, hist)
    raw = [optimize([(curve, 1)], gate, START if initial is None else initial["raw"][i]["x"],
                    curve[3]) for i, curve in enumerate(curves)]
    new, old, fixed_rows, factors = [], [], [], []
    for k in range(2):
        c = multiplier(density[k], density[k+2])
        factors.append(c)
        weighted = [(curves[k], (1+c)/points[k]), (curves[k+2], -c/points[k+2])]
        normalizer = curves[k][3] / points[k]
        if initial is None:
            candidates = [optimize(weighted, gate, x, normalizer) for x in (raw[k]["x"], START)]
            combined = min(candidates, key=lambda row: row["loss"])
        else:
            combined = optimize(weighted, gate, initial["weighted"][k]["x"], normalizer)
        new.append(combined)
        old_d = np.exp(extrapolate(np.log(raw[k]["values"][0]), np.log(raw[k+2]["values"][0]),
                                   density[k], density[k+2]))
        fixed = []
        for j, branch in enumerate((k, k+2)):
            start = raw[branch]["x"] if initial is None else initial["fixed"][k][j]["x"]
            fixed.append(optimize([(curves[branch], 1)], gate, start, curves[branch][3], fixed=old_d))
        fixed_rows.append(fixed)
        rates = np.exp(extrapolate(np.log(fixed[0]["values"][1:]), np.log(fixed[1]["values"][1:]),
                                   density[k], density[k+2]))
        old.append([old_d, *rates])
    return dict(base=[row["values"] for row in raw[:2]], new=[row["values"] for row in new], old=old,
                raw=raw, weighted=new, fixed=fixed_rows, coefficients=factors,
                points=points.tolist(), densities=density.tolist(),
                steps=[curve[3] for curve in curves])


def process(task):
    repeats, group, index, method, omitted = task
    key = f"rate_{repeats}_{group}_{GATES[index]:.2f}_{method}"
    path = OUT / f"{key}_{omitted}.json"
    if path.exists():
        return
    with measured("rates", path.stem):
        initial = None if omitted < 0 else json.loads((OUT / f"{key}_-1.json").read_text())
        save_json(path.stem, evaluate(group, index, method, omitted, initial))


def collect(repeats, groups):
    results = []
    for group, gate, method in product(groups, GATES, BRANCHES):
        key = f"rate_{repeats}_{group}_{gate:.2f}_{method}"
        rows = [json.loads((OUT / f"{key}_{i}.json").read_text()) for i in range(-1, 21)]
        fitted = result_rows(rows[0], rows[1:], ("D_HMM", "k_off", "k_on"))
        results.extend(dict(group=f"{group}_all", gate_um=gate, method=method,
                            replicates=repeats, **row) for row in fitted if row["readout"] != "D_HMM")
    save_rows(f"RATES_{repeats}", results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("bench", "full"))
    parser.add_argument("repeats", type=int, choices=(2, 8))
    parser.add_argument("--workers", type=int, choices=range(1, 30), default=28)
    args = parser.parse_args()
    global LIB
    LIB = library()
    with measured("self_test", "short_path_likelihood"):
        self_test()
    started = time.monotonic()
    groups = ("E", "F")
    for group in groups:
        with measured("load_sequences", f"{args.repeats}_{group}"):
            PARTS[group] = setup(group, args.repeats)
    units = list(product((args.repeats,), groups, range(2), BRANCHES))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for omitted in ((-1,), (0,) if args.stage == "bench" else range(21)):
            list(pool.map(process, [(*unit, i) for i in omitted for unit in units], chunksize=1))
    wall = time.monotonic() - started
    if args.stage == "bench":
        save_json(f"bench_{args.repeats}", dict(total_wall=wall, full_units=8,
                                                leave_units=8, workers=args.workers))
    else:
        collect(args.repeats, groups)


if __name__ == "__main__":
    main()
