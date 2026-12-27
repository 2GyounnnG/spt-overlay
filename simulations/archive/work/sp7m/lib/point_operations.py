"""Synthetic superposition and zero-neighbor extrapolation."""
import argparse
import csv
import ctypes as ct
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import uuid

import numpy as np
from scipy.optimize import isotonic_regression

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "lib"))
from bacteria import definitions
from grid import fit_pieces
from readouts import hmm_data
from twin import D, I, LIB, P, Film, Scene, ptr, simulate

LIB.radial_counts.argtypes = [P, P, I, I, P, I, P, P]
LIB.radial_counts.restype = I
LIB.merge_partners.argtypes = [P, P, I, P, ct.c_bool, P, P, I, ct.c_uint64, P]
LIB.merge_partners.restype = None

SCENARIOS = ("0", "1", "2", "4")
SYSTEMS = ("CTCF", "PBP1b")
METHODS = ("A", "B", "Cbright", "Cmid", "Cdrop", "D")
METRICS = ("k_off", "k_on", "D_free", "F_bound")
LAGS = (127, 193, 257, 331)
NONE = np.iinfo(np.uint64).max
CENTERS = np.array([[-.29, -.22], [.19, -.26], [-.13, .23], [.32, .16]])
DESIRED = {"CTCF": 200_000, "PBP1b": 350_000}


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def checkpoint(path, payload):
    partial = path.with_suffix(f".{uuid.uuid4().hex}.partial")
    with partial.open("x") as stream:
        json.dump(payload, stream, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(partial, path)


def timing(wall, cpu):
    elapsed = time.perf_counter() - wall
    active = time.process_time() - cpu
    return dict(pid=os.getpid(), wall_s=elapsed, cpu_s=active,
                cpu_pct=100*active/elapsed, utc=utc())


def from_points(xy, frames, identity, states, side, n_frames):
    order = np.argsort(frames, kind="stable")
    counts = np.bincount(frames, minlength=n_frames)
    offsets = np.zeros(n_frames+1, np.int32)
    np.cumsum(counts, out=offsets[1:])
    return Film(xy[order], offsets, identity[order], states[order], side, False)


def subset(film, keep):
    positions = np.r_[0, np.cumsum(keep, dtype=np.int32)]
    return Film(film.xy[keep], positions[film.offsets], film.identity[keep],
                film.states[keep], film.side, film.periodic_space)


def apply_scenario(film, scenario, seed, shared_seed, region_side):
    if scenario not in ("3", "5a", "5b"):
        return film
    rng = np.random.default_rng(seed)
    _, first, group = np.unique(film.identity, return_index=True, return_inverse=True)
    frames = film.frame
    if scenario == "3":
        keep = rng.random(len(first)) < 1 - (2/3)*frames[first]/(film.n_frames-1)
        return subset(film, keep[group])
    if scenario == "5a":
        paired = rng.random(len(first)) < 1/19
        angle = rng.uniform(0, 2*np.pi, len(first))
        displacement = .06*np.column_stack((np.cos(angle), np.sin(angle)))
        keep = paired[group]
        new_id = film.identity[keep] + np.uint64(1 << 40)
        return from_points(np.concatenate([film.xy, film.xy[keep]+displacement[group[keep]]]),
                           np.r_[frames, frames[keep]], np.r_[film.identity, new_id],
                           np.r_[film.states, film.states[keep]], film.side, film.n_frames)
    # Independently selected molecules born during a burst share a cluster
    # center. Translate each entire trajectory by one vector to preserve jumps.
    schedule = np.random.default_rng(shared_seed)
    burst = frames[first] // 16
    centers = schedule.uniform(-.35, .35, (1+(film.n_frames-1)//16, 2))*region_side
    centers += film.side/2
    selected = rng.random(len(first)) < .15
    target = centers[burst] + rng.normal(0, .75, (len(first), 2))
    shift = np.where(selected[:, None], target-film.xy[first], 0.)
    return replace(film, xy=film.xy + shift[group])


def crop(film, region_side, rotation=0, translation=(0., 0.), brightness=None):
    x, y = (film.xy-film.side/2).T
    rotations = ((x, y), (-y, x), (-x, -y), (y, -x))
    xy = np.column_stack(rotations[rotation]) + translation + region_side/2
    mask = np.all((xy >= 0) & (xy < region_side), axis=1)
    retained = subset(replace(film, xy=xy, side=region_side, periodic_space=False), mask)
    return retained, None if brightness is None else brightness[mask]


@dataclass
class Spots:
    film: Film
    other_id: np.ndarray
    layer: np.ndarray


def unmerged(film):
    return Spots(film, np.empty((len(film.xy), 0), np.uint64),
                 np.zeros(len(film.xy), np.uint8))


def overlay(movie_layers, shifts=None):
    n_frames = movie_layers[0].film.n_frames
    shifts = shifts or [0]*len(movie_layers)
    point_frames = [((spots.film.frame + shift) % n_frames)
                    for spots, shift in zip(movie_layers, shifts)]
    seams = [shift for shift in shifts if shift]
    frame = np.concatenate(point_frames)
    mask = ~np.isin(frame, seams) if seams else np.ones(len(frame), bool)
    order = np.flatnonzero(mask)
    order = order[np.argsort(frame[order], kind="stable")]
    offsets = np.zeros(n_frames+1, np.int32)
    np.cumsum(np.bincount(frame[order], minlength=n_frames), out=offsets[1:])
    xy = np.concatenate([s.film.xy for s in movie_layers])[order]
    labels = np.concatenate([s.film.identity + np.uint64(i << 52)
                             for i, s in enumerate(movie_layers)])[order]
    width = max(s.other_id.shape[1] for s in movie_layers)
    other = np.full((len(frame), width), NONE, np.uint64)
    start = 0
    for i, spots in enumerate(movie_layers):
        length, labels_per_spot = spots.other_id.shape
        other[start:start+length, :labels_per_spot] = np.where(
            spots.other_id == NONE, NONE, spots.other_id + np.uint64(i << 52))
        start += length
    states = np.concatenate([s.film.states for s in movie_layers])[order]
    layers = np.concatenate([np.full(len(s.film.xy), i, dtype=np.uint8)
                             for i, s in enumerate(movie_layers)])[order]
    return Spots(Film(xy, offsets, labels, states, movie_layers[0].film.side, False), other[order], layers)


def lognormal(rng, size):
    variance = np.log1p(.3**2)
    return rng.lognormal(-variance/2, np.sqrt(variance), size)


def true_brightness(film, seed):
    rng = np.random.default_rng(seed)
    ids, inverse = np.unique(film.identity, return_inverse=True)
    return lognormal(rng, len(ids))[inverse]*lognormal(rng, len(inverse))


def overlay_brightness(movie_layers, shifts, light):
    n_frames = movie_layers[0].film.n_frames
    frames = np.concatenate([(spots.film.frame+shift) % n_frames
                             for spots, shift in zip(movie_layers, shifts)])
    keep = np.flatnonzero(~np.isin(frames, [s for s in shifts if s]))
    return np.concatenate(light)[keep[np.argsort(frames[keep], kind="stable")]]


def track_labels(film, links):
    source = np.flatnonzero(links >= 0)
    # The C++ traversal assigns an ID to every spot, including isolated ones.
    starts = np.ones(len(links), dtype=bool)
    starts[links[source]] = False
    heads = np.flatnonzero(starts).astype(np.int32)
    order = np.empty(len(links), np.int32)
    offsets = np.zeros(len(heads)+1, np.int32)
    LIB.track_order(ptr(links), ptr(heads), len(heads), ptr(order), ptr(offsets))
    labels = np.empty(len(links), np.int32)
    labels[order] = np.repeat(np.arange(len(heads), dtype=np.int32), np.diff(offsets))
    return labels, len(heads)


def collapse(spots, curve, seed, rule, cross=False, brightness=None):
    if curve is None:
        return spots, 0
    film = spots.film
    radius, values = curve
    partner = np.full(len(film.xy), -1, np.int32)
    LIB.merge_partners(ptr(film.xy), ptr(film.offsets), film.n_frames, ptr(spots.layer),
                       cross, ptr(radius), ptr(values), len(radius), seed, ptr(partner))
    indices = np.arange(len(partner))
    left = np.flatnonzero(partner > indices)
    right = partner[left]
    if not len(left):
        return spots, 0
    keep = np.ones(len(indices), bool)
    if rule == "bright":
        swap = brightness[right] > brightness[left]
        dark = np.where(swap, left, right)
        keep[dark] = False
        return Spots(subset(film, keep), spots.other_id[keep], spots.layer[keep]), len(left)
    if rule == "drop":
        keep[left] = False
        keep[right] = False
        return Spots(subset(film, keep), spots.other_id[keep], spots.layer[keep]), len(left)
    # Midpoints retain the union of the contributing identities.
    a = spots.other_id
    ids = np.column_stack([film.identity, a])
    joined = np.full((len(indices), 2*ids.shape[1]-1), NONE, np.uint64)
    joined[:, :a.shape[1]] = a
    joined[left, a.shape[1]:] = ids[right]
    xy = film.xy.copy()
    xy[left] = (film.xy[left]+film.xy[right])/2
    keep[right] = False
    joined = joined[keep]
    used = np.any(joined != NONE, axis=0)
    joined = joined[:, used]
    return Spots(subset(replace(film, xy=xy), keep), joined, spots.layer[keep]), len(left)


def pair_counts(film, edges, lag=0):
    counts = np.zeros(len(edges)-1, np.uint64)
    mass = np.zeros(len(edges)-1)
    eligible = LIB.radial_counts(ptr(film.xy), ptr(film.offsets), film.n_frames, lag,
                                 ptr(edges), len(counts), ptr(counts), ptr(mass))
    return counts, mass, eligible


def input_curve(system):
    condition, limit = ("C59_133", 1.2) if system == "CTCF" else ("PBP1b_G0", .8)
    with (ROOT / "pair_curves.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["condition"] == condition]
    edges = np.array([float(rows[0]["r_lo_um"]), *[float(r["r_hi_um"]) for r in rows]])
    values = np.array([float(r["same_over_long"]) for r in rows])
    return edges, smooth_curve(edges, values, np.ones(len(values)), limit), limit


def smooth_curve(edges, values, weights, limit):
    radius = (edges[:-1]+edges[1:])/2
    use = (radius < limit) & np.isfinite(values) & (weights > 0)
    fitted = isotonic_regression(values[use], weights=weights[use]).x if use.any() else []
    return (np.r_[radius[use], limit], np.r_[np.clip(fitted, 0, 1), 1.])


def observed_curve(film, edges, limit, lags=LAGS):
    same, same_mass, same_windows = pair_counts(film, edges)
    distant = [pair_counts(film, edges, lag) for lag in lags]
    ref_count = sum(item[0] for item in distant)
    ref_windows = sum(item[2] for item in distant)
    ref = sum(item[1] for item in distant)/max(ref_windows, 1)
    raw = np.divide(same_mass/max(same_windows, 1), ref,
                    out=np.full_like(ref, np.nan), where=ref > 0)
    curve = smooth_curve(edges, raw, ref_count.astype(float), limit)
    details = dict(edges_um=edges.tolist(), raw=[float(v) if np.isfinite(v) else None for v in raw],
                   same_pairs=same.tolist(), distant_pairs=ref_count.tolist(),
                   same_windows=same_windows, distant_windows=ref_windows,
                   smooth_radius_um=curve[0].tolist(), smooth=curve[1].tolist(), lags=list(lags))
    return curve, details


def span_summary(film):
    frames = film.frame
    _, inverse = np.unique(film.identity, return_inverse=True)
    first = np.full(inverse.max()+1, film.n_frames, np.int32)
    last = np.zeros_like(first)
    np.minimum.at(first, inverse, frames)
    np.maximum.at(last, inverse, frames)
    return dict(ids=len(first), span_p99_frames=float(np.quantile(last-first+1, .99)),
                span_max_frames=int(np.max(last-first+1)))


def patch_density(film):
    xy = film.xy-film.side/2
    inside = np.zeros(len(xy), bool)
    for center in CENTERS:
        inside |= np.all(np.abs(xy-center*film.side) < .875, axis=1)
    n = int(inside.sum())
    return (n/(4*1.75**2))/((len(xy)-n)/(film.side**2-4*1.75**2))


def fit(spots, scene, gate, limit, truth=False):
    film = spots.film
    start = time.process_time()
    links = film.truth(gate) if truth else film.links(gate, laptrack=True)
    source = np.flatnonzero(links >= 0)
    target = links[source]
    ids = film.identity[:, None]
    others = spots.other_id
    correct = ids[source, 0] == ids[target, 0]
    for column in range(others.shape[1]):
        correct |= (others[source, column] == ids[target, 0])
        correct |= (others[target, column] == ids[source, 0])
        active = others[source, column] != NONE
        for second in range(others.shape[1]):
            correct |= active & (others[source, column] == others[target, second])
    data = hmm_data(film.paths(links))
    after_link = time.process_time()
    readout = fit_pieces([data], scene, "R-HMM")
    readout["values"] = {key: val if np.isfinite(val) else None
                         for key, val in readout["values"].items()}
    n = len(film.xy)
    after_hmm = time.process_time()
    pairs, _, _ = pair_counts(film, np.array([limit, 2.]))
    return dict(readout=readout, points=n, x=2*int(pairs[0])/n,
                wrong=int(np.count_nonzero(~correct)), links=len(source),
                fit_tracks=len(data[1])-1, stages_cpu_s={
                    "track": after_link-start, "hmm": after_hmm-after_link,
                    "neighbors": time.process_time()-after_hmm})


def get_scene(system):
    if system == "CTCF":
        scene = Scene(**json.loads((ROOT / "ctcf_scene.json").read_text()))
        return replace(scene, density=3*scene.density), scene.f95
    return next(definitions()), .40


def zero_measure(spots, system, scene, gate, limit, *, full_links=None):
    film = spots.film
    stride = 3 if system == "CTCF" else 2
    if full_links is None:
        full_links = film.links(gate, laptrack=True)
    labels, count = track_labels(film, full_links)
    first = np.full(count, film.n_frames, np.int32)
    last = np.full(count, -1, np.int32)
    frame = film.frame
    np.minimum.at(first, labels, frame)
    np.maximum.at(last, labels, frame)
    if system == "CTCF":
        skip_gate = np.sqrt(-4*(scene.df*(scene.dt*stride-scene.pulse/3)+scene.noise**2)*np.log(.05))
    else:
        source = np.flatnonzero(full_links >= 0)
        target = full_links[source]
        tail = full_links[target]
        inside = tail >= 0
        d1 = np.linalg.norm(film.xy[target]-film.xy[source], axis=1)
        d2 = np.linalg.norm(film.xy[tail[inside]]-film.xy[source[inside]], axis=1)
        skip_gate = gate*np.quantile(d2, .95)/np.quantile(d1, .95)
    sample = np.flatnonzero(frame % stride == 0)
    shorter = from_points(film.xy[sample], frame[sample]//stride, film.identity[sample],
                          film.states[sample], film.side, (film.n_frames+stride-1)//stride)
    links = shorter.links(skip_gate, laptrack=True)
    source = np.flatnonzero(links >= 0)
    target = links[source]
    a, b = sample[source], sample[target]
    pa, pb = labels[a], labels[b]
    # Full-rate tracks contain consecutive frames, so endpoints give exact
    # membership at each of the two retained frames.
    wrong = (pa != pb) & ((last[pa] >= frame[b]) | (first[pb] <= frame[a]))
    pairs, _, _ = pair_counts(shorter, np.array([limit, 2.]))
    return dict(points=len(sample), x=2*int(pairs[0])/len(sample), gate=float(skip_gate),
                links=len(source), wrong=int(wrong.sum()), Y=float(wrong.mean()))


def zero_test(observed, labels, ntracks, system, scene, gate, edges, limit, random_seed):
    rng = np.random.default_rng(random_seed)
    stride = 3 if system == "CTCF" else 2
    n_frames = observed.film.n_frames
    shifts = stride*rng.choice(np.arange(int(.28*n_frames/stride), int(.38*n_frames/stride)),
                               size=2, replace=False)
    lags = (3000, 5000, 7000) if system == "CTCF" else (300, 400, 500)
    curve, curve_info = observed_curve(observed.film, edges, limit, lags)
    base = zero_measure(observed, system, scene, gate, limit)
    rows = {name: [] for name in ("B", "Cbright", "Cmid", "Cdrop")}
    for shift in shifts:
        layers = [observed, observed]
        offsets = [0, int(shift)]
        stacked = overlay(layers, offsets)
        light = overlay_brightness(layers, offsets, [lognormal(rng, ntracks)[labels]
                                                    for _ in layers])
        shared_seed = int(rng.integers(2**62))
        for name, rule in (("B", None), ("Cbright", "bright"), ("Cmid", "mid"), ("Cdrop", "drop")):
            spots, merged = (stacked, 0) if rule is None else collapse(
                stacked, curve, shared_seed, rule, True, light)
            result = zero_measure(spots, system, scene, gate, limit)
            delta_x = result["x"]-base["x"]
            remaining = 1-base["x"]*(result["Y"]-base["Y"])/(delta_x*base["Y"]) if delta_x and base["Y"] else None
            rows[name].append(dict(shift=int(shift), L=remaining, merged=merged, **result))
    return dict(baseline=base, overlays=rows, curve=curve_info)


def run(system, scenario, replicate, out):
    out.mkdir(parents=True, exist_ok=True)
    reported = out / "complete.json"
    if reported.exists():
        return
    wall, cpu = time.perf_counter(), time.process_time()
    seed = 43233911 + 99181*replicate + 10010003*SYSTEMS.index(system)
    rng = np.random.default_rng(seed)
    seeds = rng.integers(2**31, 2**62, size=22)
    scene, gate = get_scene(system)
    edges, true_curve, limit = input_curve(system)
    if scenario == "0":
        true_curve = None
    frames = round(DESIRED[system]/scene.mean_count)
    side = scene.side
    density = scene.density
    if scenario not in ("0", "1"):
        # Preserve the target mean inside the fixed analysis window.
        density *= (1+2*4*1.75**2/(side+4)**2)/(1+2*4*1.75**2/side**2)
    source_scene = replace(scene, side=side+4, density=density)
    landscape = None if scenario in ("0", "1") else side
    latent = []
    for group in range(3):
        latent.append(simulate(source_scene, frames, int(seeds[group]), region_side=landscape))
    light = [None if true_curve is None else true_brightness(f, int(s))
             for f, s in zip(latent, seeds[3:6])]
    # Three equal-intensity independent source groups are exchangeable. Randomly
    # order them once, then take prefixes to nest D/1, D/2 and D/3.
    order = np.random.default_rng(int(seeds[16])).permutation(3)
    cropped = [crop(latent[i], side, brightness=light[i]) for i in order]
    nested = [unmerged(film) for film, _ in cropped]
    base = nested[0]
    true_rule = "mid" if scenario == "4" else "bright"
    observed, merged_1 = collapse(base, true_curve, int(seeds[6]), true_rule, brightness=cropped[0][1])
    step_wall, step_cpu = time.perf_counter(), time.process_time()
    inferred, curve_info = observed_curve(observed.film, edges, limit)
    curve_timing = timing(step_wall, step_cpu)
    detail = dict(system=system, scenario=scenario, replicate=replicate, seed=seed,
                  frames=frames, gate=gate, density=scene.density,
                  scope_side_um=side, input_mean_count=scene.mean_count,
                  acquisition=dict(first_segment_points=int(base.film.offsets[frames//10]),
                                   last_segment_points=int(len(base.film.xy)-base.film.offsets[-1-frames//10]),
                                   patch_density_ratio=patch_density(base.film),
                                   **span_summary(base.film)),
                  curve=curve_info, curve_timing=curve_timing,
                  input_radius_um=None if true_curve is None else true_curve[0].tolist(),
                  input_curve=None if true_curve is None else true_curve[1].tolist(),
                  nested_source_order=order.tolist(), overlays={})

    def measure(label, get_spots, oracle=False):
        path = out / f"{label}.json"
        if path.exists():
            return json.loads(path.read_text())
        start, used = time.perf_counter(), time.process_time()
        spots, merged = get_spots()
        result = fit(spots, scene, gate, limit, truth=oracle)
        result.update(merged=merged, **timing(start, used))
        checkpoint(path, result)
        print(f"{system}/{scenario}/{replicate} {label} {result['wall_s']:.3f}s "
              f"HMM CPU {result['stages_cpu_s']['hmm']:.3f}s "
              f"{result['readout']['status']} {result['readout'].get('iterations')} iter", flush=True)
        return result

    detail["theta"] = measure("theta", lambda: (base, 0), oracle=True)
    detail["Y1"] = measure("Y1", lambda: (observed, merged_1))
    for_i = rng.uniform(-1.25, 1.25, (2, 2))
    rotations = rng.integers(0, 4, 2)
    other_cells = [observed]
    for i, group in enumerate(order[1:]):
        transformed, intensity = crop(latent[group], side, int(rotations[i]), for_i[i], light[group])
        other_cells.append(collapse(unmerged(transformed), true_curve, int(seeds[7+i]),
                                    true_rule, brightness=intensity)[0])
    shifts = [0, frames//3, (2*frames)//3]
    if min(np.diff(shifts)) <= detail["acquisition"]["span_max_frames"]:
        raise ValueError("Time shift is shorter than the longest detected molecule span")
    detail.update(shifts=shifts, rotations_quarter_turns=rotations.tolist(),
                  translations_um=for_i.tolist())
    labels, n_tracks = track_labels(observed.film, observed.film.links(gate, laptrack=True))
    brightness_rng = np.random.default_rng(int(seeds[17]))
    drawn_brightness = [lognormal(brightness_rng, n_tracks)[labels] for _ in range(3)]
    for level in (2, 3):
        layers = [observed]*level
        shifted = overlay(layers, shifts[:level])
        intensity = overlay_brightness(layers, shifts[:level], drawn_brightness[:level])
        def real():
            bright = (None if true_curve is None else overlay_brightness(
                nested[:level], [0]*level, [b for _, b in cropped[:level]]))
            return collapse(overlay(nested[:level]), true_curve, int(seeds[12+level]), true_rule,
                            brightness=bright)

        def corrected(rule):
            return lambda: collapse(shifted, inferred, int(seeds[9+level]), rule,
                                    cross=True, brightness=intensity)

        jobs = [("Cbright", corrected("bright")), ("D", real)]
        if level == 2:
            jobs = [("A", lambda: (overlay(other_cells[:level]), 0)),
                    ("B", lambda: (shifted, 0)),
                    ("Cbright", corrected("bright")), ("Cmid", corrected("mid")),
                    ("Cdrop", corrected("drop")), ("D", real)]
        for method, make in jobs:
            key = f"{method}{level}"
            detail["overlays"][key] = measure(key, make)
    zero_path = out / "zero.json"
    if zero_path.exists():
        detail["zero"] = json.loads(zero_path.read_text())
    else:
        step_wall, step_cpu = time.perf_counter(), time.process_time()
        detail["zero"] = zero_test(observed, labels, n_tracks, system, scene, gate, edges, limit,
                                   int(seeds[18]))
        detail["zero"]["timing"] = timing(step_wall, step_cpu)
        checkpoint(zero_path, detail["zero"])
    detail["timing"] = timing(wall, cpu)
    checkpoint(reported, detail)
    print(json.dumps(dict(system=system, scenario=scenario, replicate=replicate,
                          baseline_points=detail["Y1"]["points"], **detail["timing"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=SYSTEMS)
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("replicate", type=int, choices=range(3))
    args = parser.parse_args()
    run(args.system, args.scenario, args.replicate,
        ROOT / "runs" / f"{args.system}_{args.scenario}_{args.replicate}")
