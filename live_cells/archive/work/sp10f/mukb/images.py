from reproduction_paths import archive as _archive, scratch as _scratch
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import resource
import time

import numpy as np
from scipy import ndimage, spatial


RAW = Path(_archive('external/claude_checks_20261225/rate_scout/raw'))
PIXEL = 0.106
GATE = 0.30
BLOCK = 500
START = 1500
SHIFT = 1000
LAGS = (2, 4, 8)
EDGES = GATE**2 * np.linspace(0, 1, 33)**2
N = len(EDGES) - 1
MODES = ("A", "B", "C", "dense", "A_image", "B_image", "C_image", "dense_image",
         "A_points", "B_points", "C_points", "dense_points")
OFFSETS = np.indices((5, 5)).reshape(2, -1).T - 2
CENTROID = np.indices((3, 3)).reshape(2, -1).T - 1


def locate(response, threshold, frame_total):
    candidates = np.argwhere(response[:, 3:-3, 3:-3] > threshold)
    candidates[:, 1:] += 3
    t, y, x = candidates.T
    near = response[t[:, None], y[:, None] + OFFSETS[:, 0], x[:, None] + OFFSETS[:, 1]]
    selected = near.max(axis=1) == response[t, y, x]
    t, y, x = candidates[selected].T
    weight = response[t[:, None], y[:, None] + CENTROID[:, 0], x[:, None] + CENTROID[:, 1]]
    np.maximum(weight, 0, out=weight)
    xy = (np.column_stack((y, x)) + (weight @ CENTROID) / weight.sum(axis=1)[:, None]) * PIXEL
    boundaries = np.searchsorted(t, np.arange(1, frame_total))
    return np.split(xy, boundaries)


def detect(stack, extra_sigma, threshold, rng):
    import cv2

    cv2.setNumThreads(1)
    points = []
    for start in range(0, len(stack), 25):
        chunk = stack[start:start + 25]
        if extra_sigma is not None:
            chunk = chunk + rng.standard_normal(chunk.shape, dtype=np.float32) * extra_sigma
        response = np.empty_like(chunk)
        for i, frame in enumerate(chunk):
            narrow = cv2.GaussianBlur(frame, (9, 9), 1, borderType=cv2.BORDER_REFLECT)
            broad = cv2.GaussianBlur(frame, (25, 25), 3, borderType=cv2.BORDER_REFLECT)
            response[i] = narrow - broad
        points.extend(locate(response, threshold, len(response)))
    return points


def link(a, b, tree):
    index = np.full(len(a), -1, dtype=np.int32)
    bins = np.full(len(a), -1, dtype=np.int16)
    squared = np.zeros(len(a))
    if len(a) and len(b):
        candidates = spatial.cKDTree(a).sparse_distance_matrix(tree, GATE, output_type="ndarray")
        used = np.zeros(len(b), dtype=bool)
        for i, j, distance in candidates[np.argsort(candidates["v"], kind="stable")]:
            if index[i] == -1 and not used[j]:
                used[j] = True
                index[i], squared[i] = j, distance**2
        valid = index >= 0
        bins[valid] = np.minimum(np.searchsorted(EDGES, squared[valid], side="right") - 1, N - 1)
    return index, bins, squared


def summarize(points):
    trees = [spatial.cKDTree(p) for p in points]
    count = sum(len(p) for p in points)
    neighbors = sum(tree.count_neighbors(tree, 2.0) - tree.count_neighbors(tree, 0.8)
                    for tree in trees if tree.n > 1)
    links = [link(a, b, tree) for a, b, tree in zip(points[:-1], points[1:], trees[1:])]
    single = np.zeros(N, dtype=np.int64)
    paired = np.zeros((len(LAGS), N, N), dtype=np.int64)
    squared_sum = 0
    for frame, (next_index, bins, squared) in enumerate(links):
        original = bins >= 0
        single += np.bincount(bins[original], minlength=N)
        squared_sum += squared.sum()
        first, positions = bins[original], next_index[original]
        for lag in range(1, min(LAGS[-1] + 1, len(links) - frame)):
            nxt, nxt_bin, _ = links[frame + lag]
            valid = nxt[positions] >= 0
            first, positions = first[valid], positions[valid]
            if not len(first):
                break
            if lag in LAGS:
                codes = first.astype(np.int32) * N + nxt_bin[positions]
                paired[LAGS.index(lag)] += np.bincount(codes, minlength=N*N).reshape(N, N)
            positions = nxt[positions]
    return (count, neighbors, squared_sum), single, paired


def noise_variance(node, end):
    sample = np.linspace(START, end - 2, 300, dtype=int)
    differences = np.stack([node[i + 1].astype(np.float32) - node[i] for i in sample])
    med = np.median(differences, axis=0)
    return (1.4826 * np.median(abs(differences - med), axis=0))**2 / 2


def background_corrected(node, start):
    image = node[start:start + BLOCK].astype(np.float32)
    image -= np.median(image, axis=0)
    return image


def run_block(task):
    import tables

    path, starts, offset, threshold_multiple, variance = task
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    rng = np.random.default_rng([1559000, offset])
    with tables.open_file(path, mode="r") as handle:
        node = handle.root.ImageData
        base = [background_corrected(node, start + offset) for start in starts]
        donor = [background_corrected(node, start + offset + SHIFT) for start in starts]
    target = 6 * variance
    sigmas = {n: np.sqrt(np.maximum(target - n * variance, 0)) for n in (1, 2, 3)}
    threshold = threshold_multiple * np.sqrt(np.median(target))
    dense = base[0] + base[1] + base[2]
    donor_dense = donor[0] + donor[1] + donor[2]
    dense_twice = dense + donor_dense
    pairs = [a + b for a, b in zip(base, donor, strict=True)]
    point_base = [detect(x, sigmas[1], threshold, rng) for x in base]
    point_base.append(detect(dense, sigmas[3], threshold, rng))
    point_donor = [detect(x, sigmas[1], threshold, rng) for x in donor]
    point_donor.append(detect(donor_dense, sigmas[3], threshold, rng))
    point_image = [detect(x, sigmas[2], threshold, rng) for x in pairs]
    point_image.append(detect(dense_twice, None, threshold, rng))
    point_union = [[np.concatenate((a, b)) for a, b in zip(first, second, strict=True)]
                   for first, second in zip(point_base, point_donor, strict=True)]
    counts, single, paired = zip(*(summarize(points) for points in point_base + point_image + point_union))
    return counts, single, paired, (
        time.perf_counter() - started_wall,
        time.process_time() - started_cpu,
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def run(film, mode, multiple, output, workers):
    import tables

    path = RAW / f"JM41_{film}.h5"
    if path.with_name(path.name + ".part").exists():
        raise ValueError(f"Download incomplete: {path}")
    wall = time.perf_counter()
    cpu = time.process_time()
    with tables.open_file(path, mode="r") as file:
        node = file.root.ImageData
        frames = node.shape[0]
        if tuple(node.shape[1:]) != (511, 134) or node.dtype != np.uint16:
            raise ValueError(f"Unexpected image format: {node.shape}, {node.dtype}")
        length = min(6000, BLOCK * ((frames - START) // (3 * BLOCK)))
        if length < 2 * SHIFT:
            raise ValueError(f"Insufficient frames: {frames}")
        starts = [START + i * length for i in range(3)]
        variance = noise_variance(node, START + 3 * length)
    offsets = list(range(0, length - SHIFT, BLOCK))
    if mode == "bench":
        offsets = [offsets[i] for i in (0, len(offsets) - 1)]
    jobs = [(str(path), starts, offset, multiple, variance) for offset in offsets]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        counts, single, paired, timing = zip(*pool.map(run_block, jobs, chunksize=1))
    with output.open("xb") as stream:
        np.savez_compressed(stream, counts=counts, single=single, paired=paired, offsets=offsets,
                            modes=MODES, edges=EDGES, lags=LAGS)
    metadata = dict(film=film, stage=mode, frames=int(frames), starts=starts, length=length,
                    offsets=offsets, shift=SHIFT, threshold_multiple=multiple,
                    median_target_noise=float(np.sqrt(6 * np.median(variance))),
                    wall_s=time.perf_counter() - wall, parent_cpu_s=time.process_time() - cpu,
                    block_timings=timing, source_size=path.stat().st_size)
    with output.with_suffix(".json").open("x") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")
    print(json.dumps(metadata), flush=True)


def self_test():
    t, y, x = np.indices((15, 50, 50))
    image = (1000 * np.exp(-((y - 20)**2 + (x - 10 - t)**2) / 2)).astype(np.float32)
    points = detect(image, None, 50, np.random.default_rng(0))
    response = ndimage.gaussian_filter(image, (0, 1, 1)) - ndimage.gaussian_filter(image, (0, 3, 3))
    expected = locate(response, 50, len(response))
    np.testing.assert_allclose(np.concatenate(points), np.concatenate(expected), atol=1e-6)
    counts, single, paired = summarize(points)
    assert counts[:2] == (15, 0) and single.sum() == 14
    np.testing.assert_allclose(counts[2], 14 * PIXEL**2)
    np.testing.assert_array_equal(paired.sum(axis=(1, 2)), (12, 10, 6))
    print("PASS: point detection, known physical displacement and lagged pairing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("film", choices=["self-test", *(f"rep{r}_{f}" for r in (1, 2, 3) for f in "CFI")])
    parser.add_argument("mode", nargs="?", choices=("bench", "full"))
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--threshold", type=float, default=1.2)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.film == "self-test":
        self_test()
    elif args.mode == "bench" and not args.film.startswith("rep1_"):
        parser.error("Benchmarking is restricted to repetition 1")
    else:
        run(args.film, args.mode, args.threshold, args.output, args.workers)
