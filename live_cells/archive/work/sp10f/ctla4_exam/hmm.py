import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import ctypes
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import optimize, special

from prepare import HERE, SCRATCH, SEED, choices, measured, save_json
from summarize import diffusion_inputs, intervals, labels, path_key, task_keys, write_results
from infer import component, extrapolate
from track import BINS, GATES, OUT


DT = 0.02174
DIFFUSION_SCALE = 4 * (DT - 0.020 / 3)
BOUND_SCALE = 4 * 0.015**2
READOUTS = ("D", "k_off", "k_on", "bound_fraction")
CAPS = (tuple(np.log((0.005, 5.0))),) + (tuple(special.logit((0.0001, 0.9999))),) * 2
INITIAL = np.array([np.log(0.3), special.logit(0.22), special.logit(0.12)])
SCORER = None


def c_scorer():
    library = ctypes.CDLL(str(HERE / "forward.so"))
    scorer = library.forward
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    octets = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=1, flags="C_CONTIGUOUS")
    scorer.argtypes = [octets, ctypes.c_size_t, doubles, doubles, doubles,
                       ctypes.c_double, ctypes.c_double, doubles]
    scorer.restype = None
    return scorer


def emission(edges, diffusion):
    scale = BOUND_SCALE + diffusion * DIFFUSION_SCALE
    mass, derivative = component(edges, scale)
    norm = mass.sum()
    return mass / norm, (derivative - mass * derivative.sum() / norm) / norm * DIFFUSION_SCALE


def objective(params, arrays, edges, bound, n_steps, fixed_d=None):
    diffusion = np.exp(params[0]) if fixed_d is None else fixed_d
    off, on = special.expit(params[-2:])
    free, derivative = emission(edges, diffusion)
    totals = np.zeros(4, dtype=np.float64)
    for sequence in arrays:
        SCORER(sequence, len(sequence), bound, free, derivative, off, on, totals)
    gradient = totals[1:] * (diffusion, off*(1-off), on*(1-on))
    return -totals[0] / n_steps, -gradient[-len(params):] / n_steps


def fit_hmm(arrays, edges, n_steps, fixed_d=None, starting=None):
    if n_steps < 200:
        raise ValueError(f"HMM received only {n_steps} observed steps")
    bound = emission(edges, 0)[0]
    args = arrays, edges, bound, n_steps, fixed_d
    start = INITIAL.copy() if starting is None else np.array([
        np.log(starting[0]), *special.logit(np.clip(starting[1:3] * DT, .0001, .9999))])
    bounds = CAPS
    if fixed_d is not None:
        start = start[-2:]
        bounds = bounds[-2:]
    fitted = optimize.minimize(objective, start, args=args, jac=True, method="L-BFGS-B",
                               bounds=bounds, options={"ftol": 1e-11, "gtol": 1e-7})
    if not fitted.success and np.linalg.norm(fitted.jac, ord=np.inf) > 1e-5:
        raise ValueError(f"HMM fit failed: {fitted.message}")
    diffusion = np.exp(fitted.x[0]) if fixed_d is None else fixed_d
    off, on = special.expit(fitted.x[-2:])
    boundary = [i for i, (x, (lo, hi)) in enumerate(zip(fitted.x, bounds))
                if min(abs(x-lo), abs(x-hi)) < 1e-5]
    return np.array([diffusion, off / DT, on / DT, on / (off + on)]), fitted.nfev, boundary


def simulate(edges, rng, diffusion, off, on, tracks=20_000, frames=31):
    states = np.empty((tracks, frames), dtype=bool)
    states[:, 0] = rng.random(tracks) < off/(off+on)
    draws = rng.random((tracks, frames - 1))
    for k in range(1, frames):
        states[:, k] = draws[:, k-1] < np.where(states[:, k-1], 1 - on, off)
    scale = BOUND_SCALE + states * DIFFUSION_SCALE * diffusion
    squared = -scale * np.log1p(-rng.random(states.shape) * -np.expm1(-edges[-1]/scale))
    sequence = np.full((tracks, frames + 1), 255, dtype=np.uint8)
    sequence[:, 1:] = np.searchsorted(edges, squared, side="right") - 1
    return sequence.reshape(-1)


def test():
    truth = np.array([0.33, 0.29 / DT, 0.17 / DT, 0.17 / (0.29 + 0.17)])
    results = []
    with measured("hmm_selftest", "both_gates", SEED):
        for gate, edges in zip(GATES, BINS):
            sequence = simulate(edges, np.random.default_rng([SEED, 3, int(gate*100)]),
                                truth[0], truth[1]*DT, truth[2]*DT)
            n_steps = int(np.count_nonzero(sequence != 255))
            bound = emission(edges, 0)[0]
            args = ([sequence[:2048]], edges, bound, 2048)
            numerical = optimize.check_grad(lambda p: objective(p, *args)[0],
                                            lambda p: objective(p, *args)[1], INITIAL)
            assert numerical < 2e-6, numerical
            inferred, evaluations, boundary = fit_hmm([sequence], edges, n_steps)
            fixed, _, fixed_boundary = fit_hmm([sequence], edges, n_steps, fixed_d=truth[0])
            np.testing.assert_allclose(inferred, truth, rtol=.03)
            np.testing.assert_allclose(fixed, truth, rtol=.03)
            assert not boundary and not fixed_boundary
            results.append(dict(gate_um=gate, true=truth.tolist(), fitted=inferred.tolist(),
                                fixed_D=fixed.tolist(), gradient_error=numerical, objective_calls=evaluations))
        save_json(OUT / "hmm_selftest.json", dict(readouts=READOUTS, result=results))


def gather(keys, gate, method):
    sequences = defaultdict(list)
    for key in keys:
        with np.load(SCRATCH / path_key(key)) as data:
            for i in (0, 1, 2, *(range(3, 6) if method == "image" else range(6, 9))):
                sequences[key[-1], i].append(data[f"{i}_{gate}"])
    return {index: np.concatenate(parts) for index, parts in sequences.items()}


def hmm_evaluate(group, gate_index, method, omitted, seq, hist, counts, start_from=None):
    edges = BINS[gate_index]
    ix = 3 if method == "image" else 6
    branches = ((0, 1), (2,), (ix, ix+1), (ix+2,))
    selected = [i for i in range(21) if i != omitted]
    curves = []
    neighbors = []
    fitted, evaluations, boundaries = [], [], []
    for k, branch in enumerate(branches):
        series = [seq[i, j] for i in selected for j in branch if (i, j) in seq]
        n = int(hist[selected][:, branch].sum())
        points, ordered_pairs = counts[selected][:, branch].sum(axis=(0, 1))
        neighbors.append(ordered_pairs / points)
        curves.append((series, n))
        start = None if start_from is None else np.asarray(start_from["all_raw"][k])
        values, calls, limits = fit_hmm(series, edges, n, starting=start)
        fitted.append(values)
        evaluations.append(calls)
        boundaries.append(limits)
    corrected, fixed_fits = [], []
    for k in range(2):
        raw, added = fitted[k], fitted[k+2]
        x, y = neighbors[k], neighbors[k+2]
        d_zero = np.exp(extrapolate(np.log(raw[0]), np.log(added[0]), x, y))
        start_a = raw if start_from is None else np.asarray(start_from["fixed_fits"][2*k])
        start_b = added if start_from is None else np.asarray(start_from["fixed_fits"][2*k+1])
        a, calls_a, limits_a = fit_hmm(curves[k][0], edges, curves[k][1], fixed_d=d_zero, starting=start_a)
        b, calls_b, limits_b = fit_hmm(curves[k+2][0], edges, curves[k+2][1],
                                       fixed_d=d_zero, starting=start_b)
        off, on = np.exp(extrapolate(np.log(a[1:3]), np.log(b[1:3]), x, y))
        corrected.append([d_zero, off, on, on/(off+on)])
        evaluations.extend((calls_a, calls_b))
        boundaries.extend((limits_a, limits_b))
        fixed_fits.extend((a.tolist(), b.tolist()))
    original, corrected = np.asarray(fitted[:2]), np.asarray(corrected)
    return dict(group=group, gate_um=GATES[gate_index], method=method, omitted=omitted,
                before=(original[1]-original[0]).tolist(),
                after=(corrected[1]-corrected[0]).tolist(), original=original.tolist(),
                corrected=corrected.tolist(), neighbors=neighbors,
                evaluation_counts=evaluations, boundary_parameters=boundaries,
                all_raw=[row.tolist() for row in fitted], fixed_fits=fixed_fits)


def fit_task(task):
    group, keys, gate, method, repeat, omitted = task
    filename = f"hmm_{repeat}_{group}_{gate}_{method}_{omitted}.json"
    target = OUT / filename
    if target.exists():
        return
    with measured("hmm_fit", filename, SEED):
        hist, counts = diffusion_inputs(keys)
        seq = gather([key for key in keys if key[-1] != omitted], gate, method)
        full = OUT / f"hmm_{repeat}_{group}_{gate}_{method}_-1.json"
        start = json.loads(full.read_text()) if omitted >= 0 else None
        result = hmm_evaluate(group, gate, method, omitted, seq, hist[:, :, gate], counts, start)
        save_json(target, result)


def exam_verdicts(rows, cells):
    indexed = {(row["group"], row["gate_um"], row["method"], row["readout"]): row
               for row in rows}
    results = {}
    for name in READOUTS[:3]:
        gates = []
        for gate in GATES:
            image = indexed["all_pairs", gate, "image", name]
            points = indexed["all_pairs", gate, "points", name]
            pair_ratios = [indexed[label, gate, "image", name]["residual"]
                           for label, selected, parts in labels(cells)
                           if len(selected) == 1 and parts == (0, 1)]
            interval = image["residual_95ci"]
            control = points["residual_95ci"]
            gates.append(dict(
                gate_um=gate,
                positive_raw_bias=image["raw_absolute_bias_95ci"][0] > 0,
                nonmerging_above_quarter=control is not None and control[0] > .25,
                pooled_within_quarter=interval is not None and interval[0] >= -.25 and interval[1] <= .25,
                pooled_outside_quarter=interval is not None and (interval[0] > .25 or interval[1] < -.25),
                pairs_within_quarter=all(value is not None and abs(value) <= .25 for value in pair_ratios)))
        informative = all(gate["positive_raw_bias"] and gate["nonmerging_above_quarter"] for gate in gates)
        verdict = "indeterminate"
        if informative:
            if all(gate["pooled_within_quarter"] and gate["pairs_within_quarter"] for gate in gates):
                verdict = "pass"
            elif any(gate["pooled_outside_quarter"] for gate in gates):
                verdict = "fail"
        results[name] = dict(verdict=verdict, gates=gates)
    return results


def run(cells, repeats, workers, bench=False):
    pairs = task_keys(cells, repeats)
    tasks = [(label, [key for key in pairs if key[0] in selected and key[1] in parts],
              gate, method, repeats, omitted)
             for label, selected, parts in labels(cells)
             for gate, method, omitted in product(range(2), ("image", "points"), range(-1, 21))]
    if bench:
        tasks = [tasks[0]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in ([task for task in tasks if task[-1] == -1],
                      [task for task in tasks if task[-1] >= 0]):
            for _ in pool.map(fit_task, batch, chunksize=1):
                pass
    if bench:
        return
    results = []
    for group, _, _ in labels(cells):
        for gate, method in product(range(2), ("image", "points")):
            paths = (OUT / f"hmm_{repeats}_{group}_{gate}_{method}_{omitted}.json"
                     for omitted in range(-1, 21))
            rows = [json.loads(path.read_text()) for path in paths]
            estimates = [tuple(np.asarray(row[name]) for name in ("before", "after", "original", "corrected"))
                         for row in rows]
            limits = sum(bool(any(row["boundary_parameters"])) for row in rows)
            selected = intervals(estimates[0], [item[:3] for item in estimates[1:]], READOUTS)
            results.extend(dict(group=group, gate_um=GATES[gate], method=method,
                                fits_with_a_boundary=limits, **row) for row in selected)
    suffix = str(repeats) if len(cells) == 2 else f"{'-'.join(cells)}_{repeats}"
    write_results(f"readouts_{suffix}", results)
    if len(cells) == 3:
        save_json(OUT / f"three_pair_verdicts_{suffix}.json", exam_verdicts(results, cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("selftest", "bench", "fit"))
    parser.add_argument("cells", nargs="*")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--replicates", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--workers", type=int, choices=range(1, 24), default=20)
    opts = parser.parse_args()
    SCORER = c_scorer()
    if opts.stage == "selftest":
        test()
    else:
        if len(opts.cells) not in (2, 3) or any(cell not in choices(opts.manifest) for cell in opts.cells):
            parser.error("Pass two or three cells from the selected manifest")
        run(opts.cells, opts.replicates, opts.workers, opts.stage == "bench")
