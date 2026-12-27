"""Detector calibration, 4.3 controls, and a timed optical pilot."""
import argparse
import csv
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from imaging import (BACKGROUND, MARGIN, NONE, PIXEL, READ_NOISE, ROOT, SCENE,
                     SIDE, SIGMA, detect, emitters, isolated, lognormal,
                     render_check, synthetic)


def ready():
    status = subprocess.check_output(["pmset", "-g", "batt"], text=True)
    if "'AC Power'" not in status or os.getloadavg()[0] > 12:
        print("Paused: requires AC power and one-minute load at most 12", file=sys.stderr)
        raise SystemExit(75)


def static_sources(frames, seed):
    rng = np.random.default_rng(seed)
    center = 4+PIXEL*rng.random((frames, 2))
    unit = lognormal(rng, frames)*lognormal(rng, frames)
    return center, unit


def isolated_stat(photons, seed, frames=5000):
    truth, unit = static_sources(frames, seed)
    source = synthetic(np.repeat(truth[:, None, None], 5, axis=2), (unit*photons)[:, None])
    spots, times = detect(source, seed, side=15, margin=7.5*PIXEL-4.08, crop=False)
    f = spots.film
    real = f.identity != NONE
    residual = f.xy[real]-truth[f.frame[real]]
    return float(np.sqrt(np.mean(residual**2))), int(real.sum()), residual, times


def fisher(photons):
    rows = []
    edges = np.arange(-4, 6)*PIXEL
    for x in np.linspace(0, PIXEL, 17):
        scaled = (edges-x)/SIGMA
        px = np.diff(ndtr(scaled))
        derivative = -np.diff(np.exp(-scaled**2/2)/np.sqrt(2*np.pi))/SIGMA
        mean = photons*np.outer(px, px)+BACKGROUND
        grad = np.column_stack([photons*np.outer(px, derivative).ravel(),
                                photons*np.outer(derivative, px).ravel(),
                                np.outer(px, px).ravel(), np.ones(mean.size)])
        variance = 2*mean.ravel()+READ_NOISE**2
        weight = 1/variance+2/variance**2
        information = (grad.T*weight)@grad
        rows.append(np.linalg.inv(information)[0, 0])
    return float(np.sqrt(np.mean(rows)))


def run_checks():
    ready()
    render_error = float(render_check())
    target = SCENE.noise
    # Common random draws for the scalar fit, then an independent check.
    scale = brentq(lambda n: isolated_stat(n, 80613)[0]-target, 80, 160, xtol=.25)
    sigma, detected, error, _ = isolated_stat(scale, 80614, 15000)
    rows = [
        dict(check="render_reference", value=render_error, unit="max relative difference"),
        dict(check="photon_scale", value=scale, unit="photoelectrons/emitter/frame"),
        dict(check="static_localization", value=sigma, unit="µm per axis",
             details=f"{detected}/15000 found, mean dx,dy={error.mean(axis=0)}"),
        dict(check="static_fisher", value=fisher(scale), unit="µm per axis at mean flux"),
    ]
    ready()
    n_blank = 3000
    empty = synthetic(np.empty((n_blank, 0, 5, 2)), np.empty(0))
    blank, _ = detect(empty, 7128)
    rows.append(dict(check="noise_only", value=len(blank.film.xy)/n_blank,
                     unit="false spots/frame", details=f"{len(blank.film.xy)}/{n_blank}"))
    light = emitters(3500, 1230185, 0, scale, None)
    found, _ = isolated(light, 7311)
    truth_xy = light.pulse.mean(axis=1)
    eligible = np.all((truth_xy >= 0) & (truth_xy < SCENE.side), axis=1)
    found_index = {(t, i): p for t, i, p in zip(found.film.frame, found.film.identity, found.film.xy)}
    for state in range(2):
        subset = np.flatnonzero(eligible & (light.state == state))
        frame = light.frame
        errors = np.array([found_index[(frame[j], light.ids[j])]-truth_xy[j] for j in subset
                           if (frame[j], light.ids[j]) in found_index])
        rows.append(dict(check=f"moving_isolated_state_{state}", value=len(errors)/len(subset),
                         unit="detection fraction",
                         details=f"{len(errors)}/{len(subset)}; centroid bias {errors.mean(axis=0)} µm; "
                                 f"per-axis RMSE {np.sqrt(np.mean(errors**2)):.6f} µm"))
    ready()
    check_pairs(scale)
    # Run the detector again after an exactly flat donor and after a
    # noise-only independent donor, with the same base-image noise.
    base, _ = detect(light, 7311)
    flat, _ = detect(light, 7311, mode=3, shift=1097)
    noisy, _ = detect(light, 7311, mode=4, shift=1097)
    unchanged = all(np.array_equal(getattr(base.film, key), getattr(flat.film, key))
                    for key in ("xy", "offsets", "identity", "states"))
    unchanged &= np.array_equal(base.bright, flat.bright)
    assert unchanged
    rows.append(dict(check="blank_overlay", value=int(unchanged), unit="1=bitwise identical",
                     details=f"{len(base.film.xy)} localizations after subtracting the flat donor background"))
    base_true = (base.film.identity != NONE).sum()
    noisy_true = (noisy.film.identity != NONE).sum()
    rows.append(dict(check="noisy_blank_overlay", value=noisy_true/base_true-1,
                     unit="relative change in truth-assigned peak count",
                     details=f"{base_true} before and {noisy_true} after adding noise"))
    (ROOT / "calibration.json").write_text(json.dumps(dict(photons=scale, checks=rows), indent=2)+"\n")
    print(json.dumps(rows, ensure_ascii=False), flush=True)


def check_pairs(photons):
    n = 400
    repeats = 20
    rng = np.random.default_rng(448290)
    center = 4+PIXEL*np.repeat(rng.uniform(0, 1, (n//repeats, 2)), repeats, axis=0)
    angles = np.repeat(rng.uniform(0, 2*np.pi, n//repeats), repeats)
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    results = []
    for ratio in (1., 1.5, 2., 3.):
        for separation in np.linspace(0., 2., 41):
            positions = center[:, None, :] + directions[:, None, :]*separation*np.array([-.5,.5])[None,:,None]
            for flicker in (False, True):
                if separation == 0:
                    ready()
                brightness = np.tile([photons, photons*ratio], (n, 1))
                if flicker:
                    fixed = lognormal(rng, 2*n//repeats).reshape(-1, 2)
                    brightness *= np.repeat(fixed, repeats, axis=0)*lognormal(rng, 2*n).reshape(n, 2)
                source = synthetic(np.repeat(positions[:, :, None, :], 5, axis=2), brightness)
                found, _ = detect(source, 30061491, side=29, margin=14.5*PIXEL-4.08, crop=False)
                film = found.film
                count = np.bincount(film.frame[film.identity != NONE], minlength=n)
                idx = np.flatnonzero((count[film.frame] == 1) & (film.identity != NONE))
                f = film.frame[idx]
                nearest = film.identity[idx].astype(int)
                strictly_brighter = brightness[f, 0] != brightness[f, 1]
                follows = nearest == (brightness[f, 1] > brightness[f, 0])
                order = np.argsort(f)
                consecutive = (np.diff(f[order]) == 1) & (f[order][1:] % repeats != 0)
                flips = np.diff(nearest[order]) != 0
                bright_flips = np.diff((brightness[f[order], 1] > brightness[f[order], 0]).astype(int)) != 0
                dist = np.linalg.norm(film.xy[idx]-positions[f, nearest], axis=1)
                axial = np.einsum("ij,ij->i", film.xy[idx]-positions[f, nearest], directions[f])
                toward_midpoint = axial*np.where(nearest == 0, 1, -1)
                results.append(dict(ratio=ratio, distance_um=separation, frame_jitter=int(flicker),
                                    n=n, none=int((count == 0).sum()), one=int((count == 1).sum()),
                                    two=int((count >= 2).sum()),
                                    single_right=int(nearest.sum()),
                                    single_follows_brightness=(follows[strictly_brighter].mean()
                                     if strictly_brighter.any() and separation > 0 else np.nan),
                                    consecutive_single=int(consecutive.sum()),
                                    single_flip_rate=flips[consecutive].mean() if consecutive.any() else np.nan,
                                    brighter_flip_rate=(bright_flips[consecutive].mean()
                                                        if flicker and consecutive.any() else np.nan),
                                    single_bias_um=dist.mean() if len(dist) else np.nan,
                                    single_toward_midpoint_um=toward_midpoint.mean() if len(axial) else np.nan))
    with (ROOT / "pair_checks.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


def pilot(frames):
    ready()
    scale = json.loads((ROOT / "calibration.json").read_text())["photons"]
    started, cpu = time.perf_counter(), time.process_time()
    source = emitters(frames, 389461, 0, scale, .15)
    geometry = time.process_time()-cpu
    spots, base = detect(source, 279348)
    _, shifted = detect(source, 279348, 1, frames//3, spots)
    _, pasted = detect(source, 279348, 2, frames//3, spots)
    _, alone = isolated(source, 36495)
    result = dict(frames=frames, spots=len(spots.film.xy), geometry=geometry, base=base,
                  shifted=shifted, pasted=pasted, alone=alone,
                  rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  pid=os.getpid(), cpu_s=time.process_time()-cpu, wall_s=time.perf_counter()-started)
    (ROOT / "pilot.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("checks", "pilot"))
    parser.add_argument("--frames", type=int, default=1000)
    args = parser.parse_args()
    if args.stage == "checks":
        run_checks()
    else:
        pilot(args.frames)
