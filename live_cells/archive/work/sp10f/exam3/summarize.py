import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import combinations
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from scipy import stats

from prepare import HERE, SEED, choices, measured, save_json
from track import GATES, OUT

sys.path.insert(0, str(HERE.parent / "cd86_restore"))
from infer import confidence, estimate


def task_keys(cells, replicates):
    return [(pair, part, repeat, segment) for pair in combinations(cells, 2)
            for part in (0, 1) for repeat in range(1, replicates + 1) for segment in range(21)]


def path_key(key):
    pair, part, repeat, segment = key
    return f"track_{'-'.join(pair)}_{part}_{repeat}_{segment:02d}.npz"


def diffusion_inputs(keys):
    first = np.zeros((21, 9, 2, 100), dtype=np.int64)
    second = np.zeros((21, 9, 2), dtype=np.int64)
    for key in keys:
        with np.load(OUT / path_key(key)) as rows:
            first[key[-1]] += rows["hist"]
            second[key[-1]] += rows["counts"]
    return first, second


def labels(cells):
    pairs = list(combinations(cells, 2))
    for pair in pairs:
        name = "-".join(pair)
        for part in (0, 1):
            yield f"{name}_part{part}", (pair,), (part,)
        yield name, (pair,), (0, 1)
    if len(pairs) == 3:
        yield "all_pairs", pairs, (0, 1)


def intervals(full, leave, names):
    results = []
    for i, name in enumerate(names):
        c = confidence(full, leave, i)
        base = full[2][0, i]
        relative = full[0][i] / base if base else None
        draws = np.array([a[i] / values[0, i] for a, _, values in leave])
        margin = stats.t.ppf(.975, len(leave)-1) * math.sqrt((len(leave)-1)*draws.var())
        results.append(dict(
            readout=name,
            raw_sparse=base, raw_dense=full[2][1, i],
            corrected_sparse=full[3][0, i], corrected_dense=full[3][1, i],
            raw_relative_bias=relative, raw_relative_bias_95ci=[relative-margin, relative+margin],
            raw_absolute_bias=c["delta_before"], raw_absolute_bias_95ci=c["delta_before_95ci"],
            corrected_absolute_bias=c["delta_after"], residual=c["residual_ratio"],
            residual_95ci=c["fieller95"]))
    return results


def diffusion_rows(task):
    group, keys, gate_index, method = task
    gate = GATES[gate_index]
    with measured("diffusion_fit", f"{group}/{gate}/{method}", SEED):
        hist, counts = diffusion_inputs(keys)
        hist = hist[:, :, gate_index]
        h, c = hist.sum(axis=0), counts.sum(axis=0)
        def evaluate(hh, cc):
            before, after, original, corrected, _ = estimate(hh, cc, gate, method)
            return before, after, original, corrected
        full = evaluate(h, c)
        leave = [evaluate(h - hh, c - cc)[:3] for hh, cc in zip(hist, counts)]
        return [dict(group=group, gate_um=gate, method=method, **row)
                for row in intervals(full, leave, ("D", "mobile"))]


def write_results(name, results):
    save_json(OUT / f"{name}.json", results)
    target = OUT / f"{name}.csv"
    temporary = target.with_suffix(".csv.writing")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, list) else value
                          for key, value in row.items()} for row in results)
    os.replace(temporary, target)


def run_diffusion(cells, replicates, workers):
    pairs = task_keys(cells, replicates)
    tasks = [(label, [key for key in pairs if key[0] in selected and key[1] in parts], gate, method)
             for label, selected, parts in labels(cells)
             for gate in range(2) for method in ("image", "points")]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = [row for group in pool.map(diffusion_rows, tasks) for row in group]
    suffix = str(replicates) if len(cells) == 2 else f"{'-'.join(cells)}_{replicates}"
    write_results(f"diffusion_{suffix}", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cells", nargs="+")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--replicates", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--workers", type=int, choices=range(1, 24), default=8)
    args = parser.parse_args()
    if len(args.cells) not in (2, 3) or any(cell not in choices(args.manifest) for cell in args.cells):
        parser.error("Pass two or three cells from the selected manifest")
    run_diffusion(args.cells, args.replicates, args.workers)
