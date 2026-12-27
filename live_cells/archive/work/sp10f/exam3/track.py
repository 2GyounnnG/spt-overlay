import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
import os
from pathlib import Path

import numpy as np
from scipy import spatial

from noise import OUT, SHAPE, SHIFTS, calibration, colored, dog, peaks
from prepare import N_FRAMES, SCRATCH, SEED, choices, measured


GATES = (0.42, 0.50)
BINS = np.array([np.linspace(0, gate**2, 101) for gate in GATES])
NAMES = ("A", "B", "C", "A_image", "B_image", "C_image", "A_points", "B_points", "C_points")
BLOCK = N_FRAMES // 21


def detect(frame, threshold):
    response = dog(frame)
    return peaks(response, np.median(response), threshold) * 0.158


def link(previous, current):
    candidates = previous.sparse_distance_matrix(current, GATES[1], output_type="ndarray")
    ordered = np.sort(candidates, order=["v", "i", "j"])
    used_previous = np.zeros(previous.n, dtype=bool)
    used_current = np.zeros(current.n, dtype=bool)
    take = np.zeros(len(ordered), dtype=bool)
    for k, (i, j, _) in enumerate(ordered.tolist()):
        if not used_previous[i] and not used_current[j]:
            used_previous[i] = used_current[j] = take[k] = True
    return ordered[take]


class Tracks:
    def __init__(self):
        self.previous = None
        self.ids = [None, None]
        self.next_id = 0
        self.records = [[], []]
        self.counts = np.zeros(2, dtype=np.int64)

    def add(self, points, reset):
        tree = spatial.cKDTree(points)
        self.counts += (tree.n, tree.count_neighbors(tree, 2.0) - tree.count_neighbors(tree, 0.8))
        identifiers = np.arange(self.next_id, self.next_id + tree.n, dtype=np.int32)
        self.next_id += tree.n
        current = [identifiers.copy(), identifiers]
        if self.previous is not None and not reset:
            wide = link(self.previous, tree)
            narrow = wide[wide["v"] <= GATES[0]]
            for k, matched in enumerate((narrow, wide)):
                ids = self.ids[k][matched["i"]]
                current[k][matched["j"]] = ids
                edges = matched["v"]**2
                bins = np.minimum(np.searchsorted(BINS[k], edges, side="right") - 1, 99)
                self.records[k].append(np.column_stack((ids, bins.astype(np.int32))))
        self.previous, self.ids = tree, current

    def finish(self, gate):
        if not self.records[gate]:
            return np.zeros(100, dtype=np.int64), np.empty(0, dtype=np.uint8)
        rows = np.concatenate(self.records[gate])
        rows = rows[np.argsort(rows[:, 0], kind="stable")]
        bins = rows[:, 1]
        hist = np.bincount(bins, minlength=100)
        starts = np.empty(len(bins), dtype=bool)
        if len(starts):
            starts[0] = True
            starts[1:] = rows[1:, 0] != rows[:-1, 0]
        positions = np.arange(len(bins)) + np.cumsum(starts)
        sequence = np.full(len(bins) + starts.sum(), 255, dtype=np.uint8)
        sequence[positions] = bins
        return hist, sequence


def process(task):
    cells, part, replicate, segment, bench = task
    pair = "-".join(cells)
    suffix = f"{pair}_{part}_{replicate + 1}_{segment:02d}"
    stage = "track_bench" if bench else "track"
    result = OUT / f"{stage}_{suffix}.npz"
    geometry = SCRATCH / f"{stage}_{suffix}.npz"
    if result.exists() and geometry.exists():
        return
    with measured(stage, suffix, SEED):
        stacks = [np.load(SCRATCH / f"{cell}_{part}.npy", mmap_mode="r") for cell in cells]
        roots, _, threshold, sigma = calibration(cells, part)
        trackers = [Tracks() for _ in NAMES]
        start = segment * BLOCK
        stop = start + (64 if bench else BLOCK)
        shift = int(SHIFTS[replicate])
        rng = np.random.default_rng([SEED, 2, part, replicate, segment])
        for t in range(start, stop):
            shifted = (t + shift) % N_FRAMES
            a, b = [stack[t].astype(np.float32) for stack in stacks]
            ax, bx = [stack[shifted].astype(np.float32) for stack in stacks]
            c, cx = a + b, ax + bx
            images = (a, b, c, ax, bx, cx, a + ax, b + bx, c + cx)
            white = rng.standard_normal((4, *SHAPE), dtype=np.float32)
            na, nb, nax, nbx = colored(white, roots) * sigma
            pads = (nb + nax + nbx, na + nax + nbx, nax + nbx, na + nb + nbx,
                    na + nb + nax, na + nb, nb + nbx, na + nax, 0)
            points = [detect(image + pad, threshold) for image, pad in zip(images, pads)]
            added = [np.concatenate((a, b)) for a, b in zip(points[:3], points[3:6])]
            for index, (tracker, locations) in enumerate(zip(trackers, points[:3] + points[6:] + added)):
                tracker.add(locations, bool(index >= 3 and shifted == 0))
        hist = np.zeros((len(NAMES), 2, 100), dtype=np.int64)
        sequences = {}
        for i, tracker in enumerate(trackers):
            for gate in range(2):
                hist[i, gate], sequences[f"{i}_{gate}"] = tracker.finish(gate)
        for target, data in (
                (geometry, sequences),
                (result, dict(hist=hist, counts=np.stack([tracker.counts for tracker in trackers]),
                              n_frames=stop-start))):
            temporary = target.with_suffix(f".{os.getpid()}.writing")
            with temporary.open("xb") as stream:
                np.savez(stream, **data)
            temporary.rename(target)


def run(stage, cells, workers):
    if len(set(cells)) != len(cells) or len(cells) not in (2, 3, 4):
        raise ValueError("Pass two to four distinct permitted cells")
    pairs = list(combinations(cells, 2))
    for pair in pairs:
        summaries = json.loads((OUT / f"noise_summary_{'-'.join(pair)}.json").read_text())
        if not all(summary["passed"] for summary in summaries):
            raise RuntimeError(f"Noise validation failed for {pair}")
    bench = stage == "bench"
    replicates = {"bench": (0,), "single": (0,), "extra": range(1, 8)}[stage]
    tasks = [(pair, part, rep, segment, bench)
             for pair in pairs for rep in replicates
             for part in (0, 1) for segment in ((0, 10) if bench else range(21))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(process, tasks, chunksize=1):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("bench", "single", "extra"))
    parser.add_argument("cells", nargs="+")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 24), default=20)
    args = parser.parse_args()
    if any(cell not in choices(args.manifest) for cell in args.cells):
        parser.error("Every cell must be in the selected manifest")
    run(args.stage, args.cells, args.workers)
