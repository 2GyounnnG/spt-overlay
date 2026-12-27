from reproduction_paths import archive as _archive, scratch as _scratch
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
sys.path.append(str(HERE.parent / "cd86_restore"))
from infer import confidence, extrapolate

GATES = (0.42, 0.50)
SOURCES = {
    "S": ("cd86_exam", ("S51-S52",)),
    "E": ("cd86_exam/posthoc", ("E1-E2", "E1-E3", "E2-E3")),
    "F": ("ctla4_exam", ("F1-F2", "F1-F3", "F2-F3")),
    "G": ("exam3", ("G1-G2", "G1-G3", "G1-G4", "G2-G3", "G2-G4", "G3-G4")),
}
BRANCHES = {
    "image": ((0, 1), (2,), (3, 4), (5,)),
    "points": ((0, 1), (2,), (6, 7), (8,)),
}


def source_paths(group, pairs, repeats):
    subdirectory, _ = SOURCES[group]
    stats = HERE.parent / subdirectory / "out"
    sequences = Path(_scratch('work/sp10f')) / subdirectory
    for part in range(2):
        for repeat in range(1, repeats + 1):
            for pair in pairs:
                for segment in range(21):
                    name = f"track_{pair}_{part}_{repeat}_{segment:02d}.npz"
                    yield segment, stats / name, sequences / name


def inputs(paths):
    hist = np.zeros((21, 9, 2, 100), dtype=np.int64)
    counts = np.zeros((21, 9, 2), dtype=np.int64)
    for segment, source, _ in paths:
        with np.load(source) as rows:
            hist[segment] += rows["hist"]
            counts[segment] += rows["counts"]
    return hist, counts


def branch_inputs(hist, counts, method):
    branches = BRANCHES[method]
    by_branch = np.stack([hist[list(ids)].sum(axis=0) for ids in branches])
    points, neighbors = np.stack([counts[list(ids)].sum(axis=0) for ids in branches]).T
    return by_branch, points, neighbors / points


def multiplier(n1, n2):
    return -extrapolate(0, 1, n1, n2)


def result_rows(full, leave, names):
    base = np.array(full["base"])
    original = np.log(base[1]) - np.log(base[0])
    output = []
    for algorithm in ("new", "old"):
        def deltas(estimate):
            before = np.diff(np.log(estimate["base"]), axis=0)[0]
            after = np.diff(np.log(estimate[algorithm]), axis=0)[0]
            return before, after
        nominal = deltas(full)
        samples = [deltas(estimate) for estimate in leave]
        for i, name in enumerate(names):
            interval = confidence(nominal, samples, i)
            row = dict(algorithm=algorithm, readout=name, raw_sparse=base[0, i],
                       raw_dense=base[1, i], corrected_sparse=full[algorithm][0][i],
                       corrected_dense=full[algorithm][1][i],
                       raw_relative_bias=np.expm1(original[i]),
                       raw_relative_bias_95ci=np.expm1(interval["delta_before_95ci"]).tolist(),
                       corrected_relative_bias=np.expm1(interval["delta_after"]), **interval)
            output.append(row)
    return output


def save_json(name, value):
    path = OUT / f"{name}.json"
    draft = path.with_suffix(".writing")
    draft.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    draft.replace(path)


def save_rows(name, rows):
    save_json(name, rows)
    with (OUT / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, list) else value
                             for key, value in row.items()})


@contextmanager
def measured(stage, unit):
    start = datetime.now(timezone.utc).isoformat()
    time_start, cpu_start = time.monotonic(), time.process_time()
    status, detail = "ok", ""
    try:
        yield
    except BaseException as error:
        status, detail = "failed", repr(error)
        raise
    finally:
        wall, cpu = time.monotonic() - time_start, time.process_time() - cpu_start
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with (HERE / "EXPERIMENTS.csv").open("a+", newline="") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            writer = csv.writer(stream)
            if stream.tell() == 0:
                writer.writerow(("start_utc", "stage", "unit", "wall_s", "cpu_s",
                                 "process_max_rss_kib", "status", "detail"))
            writer.writerow((start, stage, unit, wall, cpu, rss, status, detail))
        print(f"{stage} {unit}: {status}, {wall:.2f} s wall, {cpu:.2f} s CPU", flush=True)
