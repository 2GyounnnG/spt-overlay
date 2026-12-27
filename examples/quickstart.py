"""Simulate a small two-state movie and compare recorded and corrected fits."""

import argparse
import time

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from overlay import (Steps, count_neighbours, cut_seam, fit_three_terms,
                     fit_weighted, overlay_movie, pad_noise)

DT = 0.025
PIXEL = 0.12
DIFFUSION = 0.085
OFF, ON = 4.0, 1.5
FRAME_COUNT, SIDE, MOLECULES = 750, 76, 40
NOISE = 0.30
LOCALISATION = 0.001
GATE = 0.30


def make_movie(rng):
    xy = rng.uniform(5, SIDE - 5, size=(MOLECULES, 2))
    free = rng.random(MOLECULES) < OFF / (OFF + ON)
    movie = np.empty((FRAME_COUNT, SIDE, SIDE), dtype=np.float32)
    for index in range(FRAME_COUNT):
        switches = rng.random(MOLECULES) < np.where(free, ON, OFF) * DT
        free ^= switches
        particle_diffusion = np.where(free, DIFFUSION, 0.001)
        xy += rng.normal(size=xy.shape) * np.sqrt(2 * particle_diffusion[:, None] * DT) / PIXEL
        xy = (xy - 5) % (SIDE - 10) + 5
        frame = np.zeros((SIDE, SIDE), dtype=np.float32)
        centres = xy + rng.normal(0, 0.04, size=xy.shape)
        base = centres.astype(int)
        fraction = centres - base
        for dy in (0, 1):
            for dx in (0, 1):
                wy = fraction[:, 0] if dy else 1 - fraction[:, 0]
                wx = fraction[:, 1] if dx else 1 - fraction[:, 1]
                np.add.at(frame, (base[:, 0] + dy, base[:, 1] + dx), 55 * wx * wy)
        movie[index] = gaussian_filter(frame, 0.9) + rng.normal(0, NOISE, frame.shape)
    return movie


def detect(movie, noise):
    spots = []
    for frame in movie:
        filtered = gaussian_filter(frame, 0.8) - gaussian_filter(frame, 2.1)
        peaks = np.argwhere((filtered == maximum_filter(filtered, size=3))
                            & (filtered > 2.9 * noise))
        peaks = peaks[np.all((peaks >= 1) & (peaks < SIDE - 1), axis=1)]
        y, x = peaks.T
        window = np.maximum(0, frame[y[:, None, None] + np.arange(-1, 2)[None, :, None],
                                     x[:, None, None] + np.arange(-1, 2)[None, None, :]])
        weights = window.sum(axis=(1, 2))
        dy = (window * np.arange(-1, 2)[None, :, None]).sum(axis=(1, 2)) / weights
        dx = (window * np.arange(-1, 2)[None, None, :]).sum(axis=(1, 2)) / weights
        spots.append((peaks + np.column_stack((dy, dx))) * PIXEL)
    return spots


def track(frames, *, shift=None):
    offsets = np.r_[0, np.cumsum([len(frame) for frame in frames])]
    links = np.full(offsets[-1], -1, dtype=int)
    for index, (left, right) in enumerate(zip(frames, frames[1:])):
        distances = cdist(left, right, "sqeuclidean")
        costs = np.where(distances <= GATE**2, distances, 1e6)
        src, dst = linear_sum_assignment(costs)
        keep = costs[src, dst] < 1e6
        links[offsets[index] + src[keep]] = offsets[index + 1] + dst[keep]
    if shift is not None:
        links = cut_seam(links, offsets, shift)
    heads = np.ones(len(links), dtype=bool)
    heads[links[links >= 0]] = False
    xy = np.concatenate(frames)
    tracks = []
    for head in np.flatnonzero(heads):
        selected = [head]
        while (after := links[selected[-1]]) >= 0:
            selected.append(after)
        if len(selected) >= 5:
            jump = np.diff(xy[selected], axis=0)
            tracks.append(np.einsum("ij,ij->i", jump, jump))
    return Steps(tracks)


def run(seed):
    rng = np.random.default_rng(seed)
    movie = make_movie(rng)
    shift = len(movie) // 3
    padded = pad_noise(movie, NOISE**2, rng=rng)
    summed = overlay_movie(movie, shift)
    spots = [detect(movie, NOISE), detect(padded, np.sqrt(2) * NOISE),
             detect(summed, np.sqrt(2) * NOISE)]
    counts = [count_neighbours(frame_spots, 2 * GATE) for frame_spots in spots]
    tracks = [track(spots[0]), track(spots[1]), track(spots[2], shift=shift)]
    parameters = {"dt": DT, "localisation_error": LOCALISATION}
    recorded = fit_weighted(tracks[:1], [1 / counts[0].spots], **parameters)
    corrected = fit_three_terms(*tracks, counts, start=recorded.parameters, **parameters)
    physical = [OFF, ON, DIFFUSION, ON / (OFF + ON)]
    return physical, recorded, corrected, counts


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--seed", type=int, default=7304)
    args = argument_parser.parse_args()
    start = time.perf_counter()
    truth, raw, corrected, counts = run(args.seed)
    print("                           k_off (/s)   k_on (/s)  D (um²/s)   bound fraction")
    for name, values in (("Simulation inputs", truth), ("Recorded fit", raw.estimates),
                         ("Corrected fit (Eq. 3)", corrected.estimates)):
        print(f"{name:25s}", " ".join(f"{v:11.4f}" for v in values))
    print("Neighbours per spot:", ", ".join(f"{item.mean:.3f}" for item in counts))
    print(f"Copy spot gain: {counts[2].spots / counts[1].spots - 1:.1%}")
    print(f"Fit status: converged={corrected.status.converged}, "
          f"local maximum={corrected.status.is_maximum}, boundary={corrected.status.at_boundary}")
    print(f"Elapsed: {time.perf_counter() - start:.2f} s")
