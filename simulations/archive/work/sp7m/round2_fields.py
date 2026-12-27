"""Image, link, and checkpoint one SP7M field without persisting images."""
import csv
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import json
import os
import time

import numpy as np

from analysis import Points, add_layers, movement
from generate import FIELDS, FRAMES, ROOT, SCENE, SEED, SIDE, brightness, expand_parts, simulate
from imaging import power_check, write_npz
from main_analysis import LAGS, contrast, fit_tables, measurement, oracle_links, x
from main_fields import DENSITY_MULTIPLIER, field_seed, latent_fields, render_tables
from peak_rule import merge
from point_operations import Spots, pair_counts, track_labels, zero_measure
from verify_round2 import CUTS

CONDITIONS = ROOT.parents[1] / "external/claude_checks_20261223/round1_checks/round2_conditions_A.csv"
CONDITIONS_SHA = "affb0f35e80f61d2039689e5faaff69184df7dd1180f61f587babee1015a2804"
MAIN_SEEDS = range(100, 164)
EXPORT_SEEDS = (100, 131, 163)
DATA = ROOT / "round2"
BASE_TABLES = ("D1", "D2", "tD1", "tD2", "peak2", "peak3", "alt2", "jitter2", "none2")
FIXED_TABLES = ("D1", "D2", "tD1", "tD2", "peak2", "peak3")
RING = np.array([.8, 1.4, 2., 3.])


@lru_cache(maxsize=1)
def conditions():
    if sha256(CONDITIONS.read_bytes()).hexdigest() != CONDITIONS_SHA:
        raise SystemExit("Frozen condition A hash mismatch")
    with CONDITIONS.open(newline="") as stream:
        return {r["id"]: {k: float(v) if k != "id" else v for k, v in r.items()}
                for r in csv.DictReader(stream)}


@lru_cache(maxsize=1)
def camera_config():
    return json.loads((ROOT / "camera.json").read_text())


def physical_scene(row):
    if row is None:
        return SCENE
    on, off = row["k_on"], row["k_off"]
    return replace(SCENE, df=row["D_free"], koff=off, fraction=on/(on+off),
                   pulse=row["pulse_ms"]/1000)


def random_latent(seed, row, scene):
    """Render with the specified birth cohorts and add same-path hidden pairs."""
    hidden = row["hidden_pair_share"]
    density = SCENE.density * 3 * DENSITY_MULTIPLIER * row["density_mult"] * (1-hidden/2)
    patch = row["patch_delta"] if row["patches"] else None
    cohorts = (row["decay_to"], row["burst_share"], row["burst_sd_um"])
    offsets, paths, ids, states = simulate(FRAMES, seed, density, patch, scene=scene, cohorts=cohorts)
    frames = np.repeat(np.arange(FRAMES), np.diff(offsets))
    n = int(ids.max())+1
    level = np.random.default_rng(seed+139).random(n)
    rng = np.random.default_rng(seed+499)
    if hidden:
        pair = rng.random(n)[ids] < hidden/(2-hidden)
        angle = rng.uniform(0, 2*np.pi, n)
        delta = .06*np.column_stack((np.cos(angle), np.sin(angle)))
        paths = np.concatenate((paths, paths[pair]+delta[ids[pair], None, :]))
        level = np.r_[level, level]
        ids, states, frames = (np.r_[ids, ids[pair]+n], np.r_[states, states[pair]],
                               np.r_[frames, frames[pair]])
        order = np.argsort(frames, kind="stable")
        paths, ids, states, frames = paths[order], ids[order], states[order], frames[order]
    offsets = np.r_[0, np.cumsum(np.bincount(frames, minlength=FRAMES))]
    return offsets, paths, ids, states, level


def gates_for(row):
    if row is None:
        return (.30, .40)
    gate = row["gate_um"]
    alternate = .40 if gate <= .35 else .30
    f95 = gate/row["gate_over_F95"]
    return (gate, alternate) if alternate >= 1.2*f95 else (gate,)


def field_path(label, seed, field):
    return DATA / label / f"s{seed:03d}_f{field:02d}.npz"


def meta_from(archive):
    return json.loads(str(archive["metadata"]))


def load_meta(path):
    with np.load(path) as archive:
        return meta_from(archive)


def with_overlays(tables, base_film, base_links, rng):
    base = tables["D1"]
    labels, ntracks = track_labels(base_film, base_links)
    scale = float(np.median(base.rows["bright"]))
    fixed = rng.normal(0, .29, (3, ntracks))
    frames = base.frames
    shifts = (0, frames//3, 2*frames//3)
    stacked, layers, order = add_layers([base]*2, shifts[:2])
    rng_seed = int(rng.integers(2**62))
    simulated = scale*np.exp(fixed[:2, labels].ravel()[order] + rng.normal(0, .29, len(order)))
    tables["none2"] = stacked
    tables["peak2"] = merge(stacked, layers, None, "peak", rng_seed)
    tables["jitter2"] = merge(stacked, layers, None, "jitter", rng_seed, simulated)
    stacked, layers, _ = add_layers([base]*3, shifts)
    tables["peak3"] = merge(stacked, layers, None, "peak", 0)
    alternate = 2*int(.29*frames/2)
    stacked, layers, _ = add_layers([base]*2, (0, alternate))
    tables["alt2"] = merge(stacked, layers, None, "peak", 0)


def paired_ring(film):
    edges = np.array([.8, 2.])
    same = 2*int(pair_counts(film, edges)[0][0])
    late = sum(int(pair_counts(film, edges, lag)[0][0]) for lag in LAGS)
    return same, late, film.n_frames, sum(film.n_frames-lag for lag in LAGS)


def field_job(job):
    label, repeat, field = job
    path = field_path(label, repeat, field)
    if path.exists():
        return load_meta(path)
    power_check()
    cpu, wall = time.process_time(), time.perf_counter()
    row = None if label == "main" else conditions()[label]
    scene = physical_scene(row)
    config = camera_config()
    if row is None:
        seed = field_seed("2", repeat, field)
        latent = latent_fields("2", seed)
        flux = brightness(seed+141, latent[2], config["flux"])
    else:
        seed = int(np.random.SeedSequence([SEED, int(label[1:]), repeat, field, 7327])
                   .generate_state(1, dtype=np.uint64)[0] % np.uint64(2**61))
        latent = random_latent(seed, row, scene)
        flux = brightness(seed+141, latent[2], config["flux"]*row["brightness_mult"],
                          row["flicker_cv"])
        flux[latent[3] == 1] *= row["free_brightness"]
    parts, details = render_tables(seed, *latent, flux, config, CUTS)
    tables = {key: Points(expand_parts(parts[key]), FRAMES) for key in ("D1", "D2", "tD1", "tD2")}
    image_cpu = time.process_time()-cpu
    base_film = tables["D1"].film()
    gates = gates_for(row)
    primary_links = base_film.links(gates[0], laptrack=True)
    with_overlays(tables, base_film, primary_links, np.random.default_rng([seed, 489]))
    films = {key: (base_film if key == "D1" else table.film()) for key, table in tables.items()}
    rings = {key: 2*np.cumsum(pair_counts(film, RING)[0]).astype(np.int64)
             for key, film in films.items()}
    arrays = {}
    diagnostics = []
    fitting_keys = []
    for gi, gate in enumerate(gates):
        keys = BASE_TABLES if gi == 0 or row is None else ("D1", "peak2")
        fitting_keys.append(keys)
        zeroes = {}
        for key in keys:
            film, table = films[key], tables[key]
            if key == "D1" and gi == 0:
                links = primary_links
            else:
                links = (oracle_links(table, film, gate) if key.startswith("t")
                         else film.links(gate, laptrack=True))
            counts, (jumps, offsets) = measurement(
                table, gate, competitors=False, film=film, links=links, ring=rings[key])
            stem = f"g{gi}_{key}"
            arrays.update({f"{stem}_counts": counts, f"{stem}_jumps": jumps,
                           f"{stem}_offsets": offsets})
            if key in ("D1", "peak2", "alt2") and (gi == 0 or row is None):
                zeroes[key] = zero_measure(Spots(film, np.empty((0, 0)), np.empty(0)), "PBP1b",
                                           scene, gate, .8, full_links=links)
            if key == "D1" and (gi == 0 or row is None):
                moves = movement(table, gate, film=film, links=links)
        diagnostics.append(dict(zero=zeroes, moves=moves.tolist()) if zeroes else {})
    if label == "main" and repeat in EXPORT_SEEDS:
        for key in ("D1", "D2", "peak2", "tD1", "tD2"):
            arrays[f"points_{key}"] = tables[key].rows
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(label=label, repeat=repeat, field=field, pid=os.getpid(), seed=seed,
                keys=fitting_keys, diagnostics=diagnostics, ring=paired_ring(base_film),
                geometry=details, image_cpu_s=image_cpu, cpu_s=time.process_time()-cpu,
                wall_s=time.perf_counter()-wall)
    arrays["metadata"] = np.asarray(json.dumps(meta))
    write_npz(path, **arrays)
    meta.update(cpu_s=time.process_time()-cpu, wall_s=time.perf_counter()-wall,
                bytes=path.stat().st_size)
    print(json.dumps({k: meta[k] for k in ("label", "repeat", "field", "pid", "image_cpu_s",
                                          "cpu_s", "wall_s", "bytes")}), flush=True)
    return meta


def fit_unit(paths, gate_index, row, alarm_only=False):
    scene = physical_scene(row)
    records = []
    metadata = []
    for path in paths:
        with np.load(path) as archive:
            meta = meta_from(archive)
            metadata.append(meta)
            keys = ("D1", "peak2") if alarm_only else meta["keys"][gate_index]
            records.append({key: tuple(archive[f"g{gate_index}_{key}_{suffix}"]
                                       for suffix in ("counts", "jumps", "offsets"))
                            for key in keys})
    free = fit_tables(records, scene=scene, check_power=True)
    if "tD1" in free:
        bias, truth, over, base, theta = contrast(free, "peak2", "log")
        d_star = float(np.exp(base[2]-over[2]))
        fixed = fit_tables(records, d_star, FIXED_TABLES, scene, True) if np.isfinite(d_star) else {}
    else:
        from main_analysis import transformed
        a, b = free["D1"], free["peak2"]
        left, right = transformed(a, "log"), transformed(b, "log")
        d_star = float(np.exp((left-x(a)*(right-left)/(x(b)-x(a)))[2]))
        fixed = (fit_tables(records, d_star, ("D1", "peak2"), scene, True)
                 if np.isfinite(d_star) and not alarm_only else {})

    def serialize(result):
        return {key: {**rec, "counts": rec["counts"].tolist(), "values": rec["values"].tolist()}
                for key, rec in result.items()}

    return dict(free=serialize(free), fixed=serialize(fixed), d_star=d_star,
                fields=[[m["repeat"], m["field"]] for m in metadata])
