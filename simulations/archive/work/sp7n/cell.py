"""Optical acquisition and per-field analyses for the CTCF single cell."""
import argparse
import ctypes as ct
import csv
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
from scipy.optimize import isotonic_regression

from imaging import (LAYER_STEP, LIB, NONE, ROOT, SCENE, Spots, combine, detect,
                     emitters, isolated)
from twin import Film, I, P, ptr
from readouts import hmm_data
from selfcheck import ready

LIB.radial_counts.argtypes = [P, P, I, I, P, I, P, P]
LIB.radial_counts.restype = I
LIB.merge_partners.argtypes = [P, P, I, P, ct.c_bool, P, P, I, ct.c_uint64, P]
LIB.merge_partners.restype = None
LIB.visible_flags.argtypes = [P, P, I, P, ct.c_double, P]
LIB.visible_flags.restype = None

GATE = SCENE.f95
METRICS = ("k_off", "k_on", "D_free", "F_bound")
OUTERS = (1.4, 2., 3.)
# Preserve the first-step frame count and double the field count.
N_FRAMES = round(200000/(1593/1000)/10)
SEED = 7930189
FIELDS = 20
SCENARIOS = ("uniform", "patch", "decay", "dark15", "dark30", "bright30",
             "flicker", "transient", "wide_gate", "pairs")
LIMIT = 1.2
LAGS = (3000, 5000, 7000)
FIXTURE = ROOT / "C59_133_curve.csv"


def real_curve():
    with FIXTURE.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["condition"] == "C59_133"]
    return (np.array([float(rows[0]["r_lo_um"]), *[float(r["r_hi_um"]) for r in rows]]),
            np.array([float(r["same_over_long"]) for r in rows]))


def checkpoint(path, data, save):
    temporary = path.with_name(f"{path.name}.{os.getpid()}.partial")
    save(temporary, data)
    os.replace(temporary, path)


def save_json(path, payload):
    checkpoint(path, payload, lambda p, d: p.write_text(json.dumps(d, indent=2)+"\n"))


def cache_spots(path, field, function, timings):
    if path.exists():
        return Spots.load(path)
    ready()
    start = time.process_time()
    spots, stages = function()
    checkpoint(path, spots, lambda p, s: s.save(p, field))
    timings[path.stem] = dict(cpu_s=time.process_time()-start, **stages)
    save_json(path.with_suffix(".json"), timings[path.stem])
    return spots


def radial(film, edges, lag=0):
    counts = np.zeros(len(edges)-1, np.uint64)
    mass = np.zeros(len(counts))
    windows = LIB.radial_counts(ptr(film.xy), ptr(film.offsets), film.n_frames, lag,
                                ptr(edges), len(counts), ptr(counts), ptr(mass))
    return counts, mass, windows


def curve_stats(film, edges, lags=LAGS):
    same = radial(film, edges)
    delayed = [radial(film, edges, lag) for lag in lags if lag < film.n_frames]
    if not delayed:
        delayed = [radial(film, edges, max(1, film.n_frames//3))]
    return dict(same_counts=same[0].tolist(), same_mass=same[1].tolist(), same_windows=same[2],
                lag_counts=sum(r[0] for r in delayed).tolist(),
                lag_mass=sum(r[1] for r in delayed).tolist(), lag_windows=sum(r[2] for r in delayed))


def curve_fit(stats, edges):
    counts = np.sum([s["lag_counts"] for s in stats], axis=0)
    same_mass = np.sum([s["same_mass"] for s in stats], axis=0)
    lag_mass = np.sum([s["lag_mass"] for s in stats], axis=0)
    same_windows = sum(s["same_windows"] for s in stats)
    lag_windows = sum(s["lag_windows"] for s in stats)
    same = same_mass/max(same_windows, 1)
    lag = lag_mass/max(lag_windows, 1)
    ratio = np.divide(same, lag, out=np.full_like(lag, np.nan), where=lag > 0)
    centers = (edges[1:]+edges[:-1])/2
    use = (centers < LIMIT) & np.isfinite(ratio)
    if np.any(use):
        result = isotonic_regression(ratio[use], weights=counts[use]).x
    else:
        result = np.empty(0)
    return (np.r_[centers[use], LIMIT], np.r_[result.clip(0, 1), 1.]), ratio


def stack(movies, shifts):
    n_frames = movies[0].film.n_frames
    stamp = np.concatenate([(s.film.frame+h)%n_frames for s, h in zip(movies, shifts)])
    selected = np.flatnonzero(~np.isin(stamp, [h for h in shifts if h]))
    order = selected[np.argsort(stamp[selected], kind="stable")]
    offsets = np.r_[0, np.cumsum(np.bincount(stamp[order], minlength=n_frames))].astype(np.int32)
    def identities(arrays):
        layers = [np.where(ids == NONE, np.uint64(NONE), ids+LAYER_STEP*np.uint64(i))
                  for i, ids in enumerate(arrays)]
        return np.concatenate(layers)[order]
    ids = identities(s.film.identity for s in movies)
    other = identities(s.other_id for s in movies)
    xy = np.concatenate([s.film.xy for s in movies])[order]
    state = np.concatenate([s.film.states for s in movies])[order]
    layer = np.repeat(np.arange(len(movies), dtype=np.uint8), [len(s.film.xy) for s in movies])[order]
    bright = np.concatenate([s.bright for s in movies])[order]
    return Spots(Film(xy, offsets, ids, state, SCENE.side, False), other, bright, layer), order


def track_labels(film, links):
    head = np.ones(len(links), dtype=bool)
    head[links[links >= 0]] = False
    starts = np.flatnonzero(head).astype(np.int32)
    offsets = np.zeros(len(starts)+1, np.int32)
    order = np.empty(len(links), np.int32)
    LIB.track_order(ptr(links), ptr(starts), len(starts), ptr(order), ptr(offsets))
    labels = np.empty(len(links), np.int32)
    labels[order] = np.repeat(np.arange(len(starts), dtype=np.int32), np.diff(offsets))
    return labels, len(starts)


def merge_pairs(stacked, curve, seed):
    film = stacked.film
    radius, values = curve
    partners = np.full(len(film.xy), -1, np.int32)
    LIB.merge_partners(ptr(film.xy), ptr(film.offsets), film.n_frames, ptr(stacked.layer),
                       True, ptr(radius), ptr(values), len(radius), seed, ptr(partners))
    left = np.flatnonzero(partners > np.arange(len(partners)))
    return left, partners[left]


def collapse(stacked, curve, seed, kind, brightness, pairs=None):
    film = stacked.film
    left, right = merge_pairs(stacked, curve, seed) if pairs is None else pairs
    swap = brightness[right] > brightness[left]
    keep = np.ones(len(film.xy), bool)
    if kind == "drop":
        keep[left] = keep[right] = False
    else:
        winners = np.where(swap, right, left)
        losers = np.where(swap, left, right)
        keep[losers] = False
        if kind in ("C", "Cjitter"):
            from two_spot import offset, table
            delta = film.xy[losers]-film.xy[winners]
            distance = np.sqrt((delta**2).sum(axis=1))
            shift = offset(distance, brightness[losers]/brightness[winners], table())
            xy = film.xy.copy()
            xy[winners] += (shift/np.maximum(distance, 1e-9))[:, None]*delta
            stacked = Spots(Film(xy, film.offsets, film.identity, film.states, film.side, False),
                            stacked.other_id, stacked.bright, stacked.layer)
    return stacked.select(keep)


def shift_sets(n_frames, max_span, seed):
    shifts = [0, 3*round(n_frames/9), 3*round(2*n_frames/9)]
    rng = np.random.default_rng(seed)
    choices = np.arange(int(.28*n_frames/3), int(.38*n_frames/3))
    choices = 3*choices
    choices = choices[(choices != shifts[1]) & (choices > max_span)]
    candidate = rng.choice(choices, 2, replace=False)
    if min(np.diff([*shifts, n_frames])) <= max_span:
        raise ValueError(f"Nominal shifts shorter than maximum emitter span {max_span}")
    return shifts, candidate


def span(source):
    _, labels = np.unique(source.ids, return_inverse=True)
    first = np.full(labels.max()+1, source.n_frames, np.int32)
    last = np.zeros_like(first)
    f = source.frame
    np.minimum.at(first, labels, f)
    np.maximum.at(last, labels, f)
    return int(np.max(last-first+1))


def independent_overlay(base, other, rng):
    f = other.film
    angle = rng.uniform(0, 2*np.pi)
    c, s = np.cos(angle), np.sin(angle)
    xy = (f.xy - SCENE.side / 2) @ np.array([[c, -s], [s, c]])
    xy += SCENE.side/2+rng.uniform(-1.25, 1.25, 2)
    transformed = Spots(Film(xy, f.offsets, f.identity, f.states, f.side, False),
                        other.other_id, other.bright, other.layer)
    # Sheet coordinates are preserved without wrapping or clipping.
    return stack([base, transformed], [0, 0])[0]


def alternatives(base, curve, shifts, alternate, seed, gate=GATE):
    rng = np.random.default_rng(seed)
    f = base.film
    labels, n = track_labels(f, f.links(gate, laptrack=True))
    fixed = [rng.lognormal(-.29**2/2, .29, n)[labels] for _ in range(3)]
    jitter = [values*rng.lognormal(-.29**2/2, .29, len(labels)) for values in fixed]
    flicker = rng.random(3*len(labels))

    def over(shifts, rules, merge_seed=seed):
        points, order = stack([base]*len(shifts), shifts)
        values = {"Cjitter": np.concatenate(jitter)[order], "Crandom": flicker[order]}
        pairs = merge_pairs(points, curve, merge_seed)
        return {name: points if name == "B" else
                collapse(points, curve, merge_seed, name, values.get(name, points.bright), pairs)
                for name in rules}

    double = over(shifts[:2], ("B", "C", "Cjitter", "Cold", "Crandom"))
    triple = over(shifts, ("B", "C", "Cjitter", "Cold"))
    choices = {**{f"{k}2": v for k, v in double.items()},
               **{f"{k}3": v for k, v in triple.items()}}
    choices["C_alt2"] = over([0, int(alternate[0])], ("C",))["C"]
    half = base.select((rng.random(n) < .5)[labels])
    half_stack, _ = stack([base, half], shifts[:2])
    choices["C15"] = collapse(half_stack, curve, seed, "C", half_stack.bright)
    for number, offset in enumerate(alternate, 1):
        for kind, spots in over([0, int(offset)], ("B", "C", "Cjitter", "drop")).items():
            choices[f"zero_{kind}{number}"] = spots
    return choices


def wrong_links(spots, links):
    f = spots.film
    a = np.flatnonzero(links >= 0)
    b = links[a]
    a_ids = (f.identity[a], spots.other_id[a])
    b_ids = (f.identity[b], spots.other_id[b])
    correct = np.zeros(len(a), bool)
    for i in a_ids:
        for j in b_ids:
            correct |= (i != NONE) & (i == j)
    primary_correct = (a_ids[0] != NONE) & (a_ids[0] == b_ids[0])
    return (len(a), int((~primary_correct).sum()), int((~correct).sum()),
            int((spots.layer[a] != spots.layer[b]).sum()))


def neighbor_counts(film):
    counts = radial(film, np.array([LIMIT, *OUTERS]))[0]
    return (2*np.cumsum(counts)).astype(int).tolist()


def zero_measure(spots, gate=GATE):
    f = spots.film
    labels, n = track_labels(f, f.links(gate, laptrack=True))
    first = np.full(n, f.n_frames, np.int32)
    last = np.full(n, -1, np.int32)
    frames = f.frame
    np.minimum.at(first, labels, frames)
    np.maximum.at(last, labels, frames)
    mask = np.flatnonzero(frames % 3 == 0)
    keep = frames[mask]//3
    offsets = np.r_[0, np.cumsum(np.bincount(keep, minlength=(f.n_frames+2)//3))].astype(np.int32)
    short = Film(f.xy[mask], offsets, f.identity[mask], f.states[mask], f.side, False)
    if gate == GATE:
        gate = np.sqrt(-4*(SCENE.df*(3*SCENE.dt-SCENE.pulse/3)+SCENE.noise**2)*np.log(.05))
    links = short.links(gate, laptrack=True)
    a = np.flatnonzero(links >= 0)
    b = mask[links[a]]
    a = mask[a]
    pa, pb = labels[a], labels[b]
    wrong = (pa != pb) & ((last[pa] >= frames[b]) | (first[pb] <= frames[a]))
    return dict(links=len(a), wrong=int(wrong.sum()), points=len(mask), neighbors=neighbor_counts(short)[1])


def measure(spots, theta=False, gate=GATE):
    f = spots.film
    start = time.process_time()
    links = f.truth(gate) if theta else f.links(gate, laptrack=True)
    n_links, wrong, wrong_overlap, cross = wrong_links(spots, links)
    flags = np.zeros(len(links), np.uint8)
    LIB.visible_flags(ptr(f.xy), ptr(f.offsets), f.n_frames, ptr(links), gate, ptr(flags))
    sources = np.flatnonzero(links >= 0)
    ids = f.identity[sources]
    incorrect = (ids == NONE) | (ids != f.identity[links[sources]])
    visible = np.bincount(flags[sources], minlength=4).tolist()
    visible_wrong = np.bincount(flags[sources[incorrect]], minlength=4).tolist()
    if theta:
        assert wrong == cross == 0
    squared, offsets = hmm_data(f.paths(links))
    end = time.process_time()
    return dict(points=len(f.xy), neighbors=neighbor_counts(f), links=n_links, wrong=wrong,
                wrong_overlap=wrong_overlap, visible=visible, visible_wrong=visible_wrong,
                cross=cross, false=int((f.identity == NONE).sum()),
                blended=int((spots.other_id != NONE).sum()), link_cpu_s=end-start), (squared, offsets)


def landscape(source):
    xy = source.pulse.mean(axis=1)
    selected = np.all((xy >= 0) & (xy < SCENE.side), axis=1)
    xy = xy[selected]-SCENE.side/2
    centers = np.array([[-.29,-.22], [.19,-.26], [-.13,.23], [.32,.16]])*SCENE.side
    inner = (np.abs(xy[:, None, :]-centers[None, :, :]) < .875).all(axis=2).any(axis=1)
    state = source.state[selected]
    return dict(inner=int(inner.sum()), outside=int((~inner).sum()),
                bound_inner=int((inner & (state == 0)).sum()),
                bound_out=int((~inner & (state == 0)).sum()))


def field_path(output, scene, field):
    return output / scene / f"field_{field:02d}"


def field_seed(seed_index, field):
    return SEED+seed_index*1000003+field*11887


def acquire(output, scene, field, frames, amplitude, seed_index=0):
    ready()
    path = field_path(output, scene, field)
    path.mkdir(parents=True, exist_ok=True)
    if (path / "acquired.json").exists():
        return
    started, cpu = time.perf_counter(), time.process_time()
    if scene == "wide_gate":
        original = field_path(output, "patch", field)
        properties = json.loads((original/"acquired.json").read_text())
        for name in ("D1", "D2", "D3", "isolated_0", "isolated_1", "isolated_2"):
            destination = path/f"{name}.npz"
            if not destination.exists():
                os.link(original/f"{name}.npz", destination)
        properties.update(pid=os.getpid(), wall_s=time.perf_counter()-started,
                          cpu_s=time.process_time()-cpu, stages={}, reused_from=str(original.relative_to(ROOT)))
        save_json(path/"acquired.json", properties)
        return
    seed = field_seed(seed_index, field)
    patch = None if scene in ("uniform", "transient") else .15
    stage = {}
    primary = emitters(frames, seed, 0, amplitude, patch, scenario=scene)
    maximum = span(primary)
    shifts, alternate = shift_sets(frames, maximum, seed+372)
    base = cache_spots(path/"D1.npz", field, lambda: detect(primary, seed), stage)
    edges, _ = real_curve()
    stats = curve_stats(base.film, edges)
    xy = base.film.xy
    edge = int(np.count_nonzero(np.any((xy < .1) | (xy >= SCENE.side-.1), axis=1)))
    properties = dict(span=maximum, shifts=shifts, alternate=alternate.tolist(),
                      stats=stats, density=landscape(primary), points=len(xy), edge=edge,
                      neighbors=neighbor_counts(base.film)[1])
    group2 = emitters(frames, seed+491, 1, amplitude, patch, scenario=scene)
    group3 = emitters(frames, seed+987, 2, amplitude, patch, scenario=scene)
    groups = [primary, group2, group3]
    alone = []
    for i, group in enumerate(groups):
        alone.append(cache_spots(path/f"isolated_{i}.npz", field,
                                 lambda: isolated(group, seed+903+i), stage))
    for i in (2, 3):
        cache_spots(path/f"D{i}.npz", field, lambda: detect(combine(groups[:i]), seed), stage)
    if scene == "patch":
        rng = np.random.default_rng(seed+335)
        retain = rng.random(int(primary.ids.max())+1) < .5
        cache_spots(path/"D05.npz", field, lambda: detect(primary.select(retain[primary.ids]), seed), stage)
        cache_spots(path/"isolated_05.npz", field,
                    lambda: (alone[0].select(retain[alone[0].film.identity]), {}), stage)
    properties.update(pid=os.getpid(), wall_s=time.perf_counter()-started,
                      cpu_s=time.process_time()-cpu, stages=stage,
                      rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save_json(path/"acquired.json", properties)
    print(scene, field, len(base.film.xy), properties["wall_s"], properties["cpu_s"], flush=True)


def displacement_alarm(spots, gate=GATE):
    f = spots.film
    links = f.links(gate, laptrack=True)
    keep = np.flatnonzero(links >= 0)
    d = f.xy[links[keep]]-f.xy[keep]
    squared = np.einsum("ij,ij->i", d, d)
    prefix = np.r_[0, np.cumsum(np.bincount(f.frame[keep], minlength=f.n_frames))]
    series = ([], [])
    for slot, lag in enumerate((0, f.n_frames//3)):
        for frame in range(f.n_frames-lag):
            a = np.arange(prefix[frame], prefix[frame+1])
            b = np.arange(prefix[frame+lag], prefix[frame+lag+1])
            if not len(a) or not len(b) or (lag == 0 and len(a) < 2):
                continue
            distance = f.xy[keep[a], None, :]-f.xy[keep[b]][None, :, :]
            radius = np.einsum("ijk,ijk->ij", distance, distance)
            eligible = (radius >= LIMIT**2) & (radius < 4)
            if lag == 0:
                eligible = np.triu(eligible, 1)
            x, y = np.nonzero(eligible)
            series[slot].extend(zip(squared[a[x]], squared[b[y]]))
    return [np.asarray(s).reshape(-1, 2) for s in series]


def process(output, scene, field, count, recompute=False, seed_index=0):
    ready()
    path = field_path(output, scene, field)
    if (path/"measured.json").exists() and not recompute:
        return
    started, cpu = time.perf_counter(), time.process_time()
    edges, _ = real_curve()
    cohort = [json.loads((field_path(output, scene, j)/"acquired.json").read_text()) for j in range(count)]
    curve, raw = curve_fit([r["stats"] for r in cohort], edges)
    info = cohort[field]
    gate = 1.0 if scene == "wide_gate" else GATE
    base = Spots.load(path/"D1.npz")
    branches = alternatives(base, curve, info["shifts"], info["alternate"],
                            field_seed(seed_index, field)+537, gate)
    names = ("D1", "D2", "D3", "D05") if scene == "patch" else ("D1", "D2", "D3")
    summaries = {}
    data = {}
    zero = {"D1": zero_measure(base, gate)}

    def collect(name, spots, oracle=False):
        summaries[name], (squared, offsets) = measure(spots, oracle, gate)
        data[f"{name}_squared"], data[f"{name}_offsets"] = squared, offsets

    alone = [Spots.load(path/f"isolated_{i}.npz") for i in range(3)]
    for name in names:
        spots = base if name == "D1" else Spots.load(path/f"{name}.npz")
        theta = (Spots.load(path/"isolated_05.npz") if name == "D05" else
                 stack(alone[:int(name[1])], [0]*int(name[1]))[0])
        collect(name, spots)
        collect(f"oracle_{name}", spots, True)
        collect(f"theta_{name}", theta, True)
    for name, spots in branches.items():
        if name.startswith("zero_"):
            zero[name] = zero_measure(spots, gate)
            continue
        if name == "C2" and seed_index == 0:
            checkpoint(path/"C2.npz", spots, lambda p, s: s.save(p, field))
        collect(name, spots)
    data["displacements_same"], data["displacements_lag"] = displacement_alarm(base, gate)
    def save_data(filename, arrays):
        with filename.open("wb") as stream:
            np.savez(stream, **arrays)
    checkpoint(path/"hmm.npz", data, save_data)
    result = dict(summaries=summaries, zero=zero, C=raw.tolist(),
                  wall_s=time.perf_counter()-started, cpu_s=time.process_time()-cpu,
                  pid=os.getpid(), rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save_json(path/"measured.json", result)
    print("measure", scene, field, result["wall_s"], result["cpu_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("acquire", "measure"))
    parser.add_argument("scene", choices=SCENARIOS)
    parser.add_argument("fields", nargs="+", type=int)
    parser.add_argument("--count", type=int, default=FIELDS)
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--frames", type=int, default=N_FRAMES)
    parser.add_argument("--output", type=Path, default=ROOT/"runs")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    started, cpu = time.perf_counter(), time.process_time()
    photons = json.loads((ROOT/"calibration.json").read_text())["photons"]
    output = args.output/f"seed_{args.seed_index:02d}"
    for index in args.fields:
        if args.stage == "acquire":
            acquire(output, args.scene, index, args.frames, photons, args.seed_index)
        else:
            process(output, args.scene, index, args.count, args.recompute, args.seed_index)
    wall_s, cpu_s = time.perf_counter()-started, time.process_time()-cpu
    print(dict(pid=os.getpid(), fields=args.fields, wall_s=wall_s, cpu_s=cpu_s,
               cpu_percent=100*cpu_s/wall_s), flush=True)
