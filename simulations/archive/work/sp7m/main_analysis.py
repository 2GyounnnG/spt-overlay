"""Measure the SP5M per-field overlays and pool their HMM readouts."""
import ctypes as ct
import json
import os
import time

import numpy as np

from analysis import (Points, add_layers, correlation, first_crossing, intercept,
                      inv, jackknife, movement, reference_curve, transform, zero_summary,
                      METRICS, OUTER, LIB, ptr)
from generate import FIELDS, ROOT, SCENE, SEED, SIDE
from grid import combine_hmm
from imaging import power_check, write_json, write_npz
from main_fields import cell_dir
from peak_rule import merge
from point_operations import Spots, pair_counts, smooth_curve, track_labels, zero_measure
from readouts import hmm_data, hmm_fit

LIB.visible_competitors.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p,
                                    ct.c_double, ct.c_void_p]
LIB.visible_competitors.restype = None
LAGS = (127, 193, 257, 331)
RULES = ("none", "old", "peak", "jitter")
COUNTS = ("points", "pairs_1.4", "pairs_2", "pairs_3", "links", "wrong_primary",
          "wrong_legacy", "competitor_start", "competitor_end", "competitor_either",
          "wrong_competitor_start", "wrong_competitor_end", "wrong_competitor_either")
POS = {key: i for i, key in enumerate(COUNTS)}


def gates(scene):
    return (.30, .60) if scene == "8" else (.30, .40)


def filenames(scene, repeat, field):
    path = cell_dir(scene, repeat) / f"field_{field:02d}.npz"
    return path, path.with_suffix(".json")


def read_points(scene, repeat, field):
    path, side = filenames(scene, repeat, field)
    frames = json.loads(side.read_text())["frames"]
    with np.load(path) as source:
        return {name: Points(source[name], frames) for name in source.files if name != "quality_D1"}


def ring_counts(table):
    return 2*np.cumsum(pair_counts(table.film(), np.array([.8, *OUTER]))[0]).astype(np.int64)


def curve_inputs(scene, repeat):
    folder = cell_dir(scene, repeat)
    path = folder/"curve.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if "check_counts" in cached:
            return cached
    power_check()
    edges, real = reference_curve()
    ring = (edges[:-1] >= .8) & (edges[1:] <= 2.)
    radius = (edges[:-1]+edges[1:])/2
    counts = np.zeros((2, len(real)))
    mass = np.zeros_like(counts)
    frames = np.zeros(2)
    quality = []
    n, rim, inner_rim, neighbors = 0, 0, 0, 0
    for field in range(FIELDS):
        points, side = filenames(scene, repeat, field)
        info = json.loads(side.read_text())
        with np.load(points) as archive:
            base = Points(archive["D1"], info["frames"])
            quality.append(archive["quality_D1"])
        film = base.film()
        for lag in (0, *LAGS):
            c, m, f = pair_counts(film, edges, lag)
            j = int(lag > 0)
            counts[j] += c
            mass[j] += m
            frames[j] += f
        xy = film.xy
        n += len(xy)
        neighbors += ring_counts(base)[1]
        border_distance = np.min(np.minimum(xy, SIDE-xy), axis=1)
        rim += np.count_nonzero(border_distance < .1)
        inner_rim += np.count_nonzero((border_distance >= .1) & (border_distance < .5))
    density = mass/frames[:, None]
    raw = density[0]/density[1]
    c_radius, c_survival = smooth_curve(edges, raw, counts[1], .8)
    result = dict(radius=radius.tolist(), real=real.tolist(), raw=raw.tolist(),
                  curve=[c_radius.tolist(), c_survival.tolist()],
                  ring_same_over_lag=float(density[0, ring].sum()/density[1, ring].sum()),
                  x=float(neighbors/n), points=n, rim=rim/n, rim_area=1-(1-.2/SIDE)**2,
                  half=first_crossing(radius, raw, counts[1]),
                  quality=float(np.median(np.concatenate(quality))),
                  check_counts=dict(points=n, rim=rim, inner_rim=inner_rim, neighbors=int(neighbors),
                                    mass=mass.tolist(), pairs=counts.tolist(), frames=frames.tolist()))
    write_json(path, result)
    return result


def oracle_links(table, film, gate):
    ids, brightness, frame = table.rows["true_id"], table.rows["bright"], table.rows["frame"]
    use = np.flatnonzero(ids >= 0)
    ordered = use[np.lexsort((-brightness[use], frame[use], ids[use]))]
    unique = np.r_[True, (np.diff(ids[ordered]) != 0) | (np.diff(frame[ordered]) != 0)]
    ordered = ordered[unique[:len(ordered)]]
    a, b = ordered[:-1], ordered[1:]
    delta = film.xy[b]-film.xy[a]
    ok = (ids[a] == ids[b]) & (frame[b]-frame[a] == 1) & ((delta**2).sum(axis=1) <= gate**2)
    links = np.full(len(table.rows), -1, np.int32)
    links[a[ok]] = b[ok]
    return links


def measurement(table, gate, oracle=False, competitors=True, *, film=None, links=None, ring=None):
    if film is None:
        film = table.film()
    if links is None:
        links = oracle_links(table, film, gate) if oracle else film.links(gate, laptrack=True)
    a = np.flatnonzero(links >= 0)
    b = links[a]
    i, j = table.rows["true_id"], table.rows["true_id2"]
    primary = (i[a] < 0) | (i[a] != i[b])
    any_same = ((i[a] >= 0) & ((i[a] == i[b]) | (i[a] == j[b])))
    any_same |= (j[a] >= 0) & ((j[a] == i[b]) | (j[a] == j[b]))
    c = np.zeros(len(COUNTS), np.int64)
    c[:7] = [len(i), *(ring_counts(table) if ring is None else ring), len(a),
             primary.sum(), (~any_same).sum()]
    if competitors:
        marks = np.zeros(len(i), np.uint8)
        LIB.visible_competitors(ptr(film.xy), ptr(film.offsets), film.n_frames,
                                ptr(links), gate, ptr(marks))
        flags = np.asarray([(marks[a] & 1) != 0, (marks[a] & 2) != 0, marks[a] != 0])
        c[7:10] = flags.sum(axis=1)
        c[10:13] = flags[:, primary].sum(axis=1)
    return c, hmm_data(film.paths(links))


def overlays(base, curve, gate, rng):
    film = base.film()
    labels, ntracks = track_labels(film, film.links(gate, laptrack=True))
    scale = float(np.median(base.rows["bright"]))
    fixed = rng.normal(0, .29, (3, ntracks))
    frames = base.frames
    shifts = (0, frames//3, 2*frames//3)
    for copies in (2, 3):
        stacked, layers, order = add_layers([base]*copies, shifts[:copies])
        seed = int(rng.integers(2**62))
        varying = fixed[:copies, labels].ravel()[order] + rng.normal(0, .29, len(order))
        simulated = scale*np.exp(varying)
        for rule in RULES:
            yield f"{rule}{copies}", merge(stacked, layers, curve, rule, seed,
                                            simulated if rule == "jitter" else None)
        if copies == 2:
            keep_tracks = rng.random(ntracks) < .5
            keep = (layers == 0) | keep_tracks[labels[order % len(labels)]]
            half = Points(stacked.rows[keep], frames)
            yield "peak15", merge(half, np.ascontiguousarray(layers[keep]), curve, "peak", seed)
            yield "random2", merge(stacked, layers, curve, "random", seed, rng.random(len(order)))
    # Even shifts preserve the phase of the subsampling test.
    alt = 2*int(.29*frames/2)
    stacked, layers, _ = add_layers([base]*2, (0, alt))
    yield "alt2", merge(stacked, layers, curve, "peak", 0)


def preparation(job):
    scene, repeat, field, gate, curve = job
    folder = cell_dir(scene, repeat)
    path = folder/f"g{gate:.2f}_field_{field:02d}.npz"
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists():
        return json.loads(meta.read_text())["timing"]
    power_check()
    cpu, wall = time.process_time(), time.perf_counter()
    raw = read_points(scene, repeat, field)
    base = raw["D1"]
    rng = np.random.default_rng([SEED, repeat, field, 489])
    raw.update(overlays(base, curve, gate, rng))
    records = {key: measurement(table, gate, key.startswith("t"), not key.startswith("t"))
               for key, table in raw.items()}
    records.update({f"oracle{key[1:]}": measurement(table, gate, True, False)
                    for key, table in raw.items() if key.startswith("D")})
    zeroes = {label: zero_measure(Spots(raw[key].film(), np.empty((0, 0)), np.empty(0)),
                                  "PBP1b", SCENE, gate, .8)
              for label, key in (("base", "D1"), ("overlay1", "peak2"), ("overlay2", "alt2"))}
    moves = movement(base, gate)
    arrays = {}
    for key, (counts, (jumps, offsets)) in records.items():
        arrays[f"{key}_counts"] = counts
        arrays[f"{key}_jumps"] = jumps
        arrays[f"{key}_offsets"] = offsets
    write_npz(path, **arrays)
    elapsed, used = time.perf_counter()-wall, time.process_time()-cpu
    timing = dict(wall_s=elapsed, cpu_s=used, cpu_pct=100*used/elapsed)
    out = dict(timing=timing, pid=os.getpid(), keys=list(records),
               zero=zeroes, moves=moves.tolist())
    write_json(meta, out)
    return timing


def get_data(scene, repeat, gate):
    records, zeroes, motions = [], [], []
    for field in range(FIELDS):
        path = cell_dir(scene, repeat)/f"g{gate:.2f}_field_{field:02d}.npz"
        meta = json.loads(path.with_suffix(".json").read_text())
        with np.load(path) as archive:
            fields = {key: tuple(archive[f"{key}_{q}"] for q in ("counts", "jumps", "offsets"))
                      for key in meta["keys"]}
        records.append(fields)
        zeroes.append(meta["zero"])
        motions.append(np.asarray(meta["moves"]))
    return records, zeroes, np.sum(motions, axis=0)


def get_diagnostics(scene, repeat, gate):
    folder = cell_dir(scene, repeat)
    fields = [json.loads((folder/f"g{gate:.2f}_field_{field:02d}.json").read_text())
              for field in range(FIELDS)]
    return [f["zero"] for f in fields], np.sum([f["moves"] for f in fields], axis=0)


def fit_tables(records, fixed_free=None, only=None, scene=SCENE, check_power=False):
    result = {}
    for key in records[0] if only is None else only:
        if check_power:
            power_check()
        rows = [f[key] for f in records]
        data = combine_hmm([r[1:] for r in rows])
        fit, info = hmm_fit(data, scene, fixed_free)
        result[key] = dict(counts=np.sum([r[0] for r in rows], axis=0),
                           values=fit[[3, 4, 1, 2]], status=info["status"])
    return result


def x(t, outer=2.):
    return t["counts"][POS[f"pairs_{outer:g}"]]/t["counts"][0]


def transformed(t, scale):
    return transform(np.asarray(t["values"])[None], scale)[0]


def back(y, scale):
    return inv(y[None], scale)[0]


def contrast(tables, name, scale, outer=2.):
    d1, d2, theta = (tables[q] for q in ("D1", "D2", "tD1"))
    d = tables[name]
    base = transformed(d1, scale)
    ref = transformed(theta, scale)
    b1 = base-ref
    b2 = transformed(d2, scale)-transformed(tables["tD2"], scale)
    true_change = x(d1, outer)*(b2-b1)/(x(d2, outer)-x(d1, outer))
    overlay_change = x(d1, outer)*(transformed(d, scale)-base)/(x(d, outer)-x(d1, outer))
    return np.vstack((b1, true_change, overlay_change, base, ref))


def make_mhr(parts, scale):
    bias, truth, over, baseline, reference = parts
    with np.errstate(divide="ignore", invalid="ignore"):
        m, h, r = 1-over/truth, 1-truth/bias, 1-over/bias
        delta = r-(h+m*(1-h))
        if np.any(np.abs(delta[np.isfinite(delta)]) > 1e-10):
            raise ArithmeticError(f"MHR identity failed: {delta}")
    corrected = back(baseline-over, scale)
    isolated = back(reference, scale)
    return np.stack((m, h, r, bias, corrected, (corrected/isolated-1)*100, delta))


def fit_fold(job):
    scene, repeat, gate, unit, records = job
    folder = cell_dir(scene, repeat)
    path = folder/f"g{gate:.2f}_{unit}.json"
    if path.exists():
        return json.loads(path.read_text())
    power_check()
    wall, cpu = time.perf_counter(), time.process_time()
    subset = records if unit == "full" else records[int(unit[-1])::2]
    fitted = fit_tables(subset)
    free = make_mhr(contrast(fitted, "peak2", "log"), "log")[4, 2]
    fixed = fit_tables(subset, free, ("D1", "D2", "tD1", "tD2", "peak2"))
    out = dict(fits={k: dict(counts=v["counts"].tolist(), values=v["values"].tolist(), status=v["status"])
                     for k, v in fitted.items()},
               fixed={k: v.tolist() for k, v in
                      zip(("M", "H", "R", "bias", "corrected", "corrected_pct", "identity"),
                          make_mhr(contrast(fixed, "peak2", "log"), "log"))},
               wall_s=time.perf_counter()-wall, cpu_s=time.process_time()-cpu, pid=os.getpid())
    write_json(path, out)
    return out


def first_half_density_oracle(gate):
    """Add the newly requested D0.5 oracle without changing any first-cell fit."""
    path = cell_dir("2", 0)/f"g{gate:.2f}_oracle05.json"
    if path.exists():
        return
    power_check()
    started = time.process_time()
    records = []
    for field in range(FIELDS):
        counts, jumps = measurement(read_points("2", 0, field)["D05"], gate, True, False)
        records.append({"oracle05": (counts, *jumps)})
    fit = fit_tables(records)["oracle05"]
    write_json(path, dict(counts=fit["counts"].tolist(), values=fit["values"].tolist(),
                          status=fit["status"], cpu_s=time.process_time()-started))


def aperture_diagnostics(zeroes, moves, gate):
    zero = zero_summary(zeroes, gate)
    # These diagnostics are collected for the full cell without additional
    # fits. Only the model readouts use the seed or half-cell jackknife.
    zero["motion_same"] = correlation(moves[0])
    zero["motion_shifted"] = correlation(moves[1])
    return zero
