"""One independent block of the synthetic gate, thinning, and overlay series."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time

import numpy as np
from readouts import ex_data, ex_fit, hmm_data, hmm_fit, jump_counts, merge_ex, spot_fit
from readouts import threshold_counts, threshold_fit
from twin import Scene, overlay, simulate

BLOCKS = 8
FIXED_GATES = [str(x) for x in ("0.20", "0.26", "0.35", "0.50", "0.75", "1.00", "1.25", "F95")]
KEYS = {
    "R-thr": ("F_bound", "k_off", "k_on"),
    "R-Spot": ("D_free", "F_bound"),
    "R-HMM": ("D_bound", "D_free", "F_bound", "k_off", "k_on"),
    "R-Ex": ("D_bound", "D_free", "F_bound", "k_off", "k_on"),
}


def combine_hmm(pieces):
    values = np.concatenate([squared for squared, _ in pieces])
    lengths = np.concatenate([np.diff(offsets) for _, offsets in pieces])
    offsets = np.zeros(len(lengths) + 1, np.uint32)
    np.cumsum(lengths, out=offsets[1:])
    return values, offsets


def fit_pieces(pieces, scene, readout):
    if readout == "R-thr":
        payload = np.sum(pieces, axis=0)
        estimates = threshold_fit(payload, scene.dt)
        details = {"status": "counts", "counts": payload.tolist()}
    elif readout == "R-Spot":
        payload = [np.sum(group, axis=0) for group in zip(*pieces)]
        estimates, details = spot_fit(payload, scene)
    elif readout == "R-HMM":
        estimates, details = hmm_fit(combine_hmm(pieces), scene)
    else:
        estimates, details = ex_fit(merge_ex(pieces), scene, accelerated=True)
    return dict(values=dict(zip(KEYS[readout], map(float, estimates))), **details)


def collect(films, gates, scene, readouts):
    sources = defaultdict(lambda: defaultdict(list))
    agreement = defaultdict(lambda: [0, 0, 0])
    for film in films:
        truth = film.truth()
        methods = {"A": truth}
        valid = truth >= 0
        ends = truth[valid]
        delta = film.xy[ends] - film.xy[valid]
        delta -= film.side * np.rint(delta / film.side)
        squared = np.einsum("ij,ij->i", delta, delta)
        for name in gates:
            gate = scene.f95 if name == "F95" else float(name)
            inside = truth.copy()
            inside[np.flatnonzero(valid)[squared > gate**2]] = -1
            lap = film.links(gate)
            laptrack = film.links(gate, laptrack=True)
            methods.update({f"B/{name}": inside, f"lap/{name}": lap, f"laptrack/{name}": laptrack})
            agreement[name][0] += int(np.sum((lap == laptrack) & (lap >= 0)))
            agreement[name][1] += int(np.sum(lap >= 0))
            agreement[name][2] += int(np.sum(laptrack >= 0))
        cache = {}
        for method, links in methods.items():
            signature = links.tobytes()
            if signature not in cache:
                paths = film.paths(links)
                kwargs = {}
                if "R-thr" in readouts:
                    kwargs["R-thr"] = threshold_counts(paths, scene)
                if "R-Spot" in readouts:
                    kwargs["R-Spot"] = jump_counts(paths)
                if "R-HMM" in readouts:
                    kwargs["R-HMM"] = hmm_data(paths)
                if "R-Ex" in readouts:
                    kwargs["R-Ex"] = ex_data(paths)
                cache[signature] = kwargs
            for readout, piece in cache[signature].items():
                sources[readout][method].append(piece)
    return sources, agreement


def operations(films, seed, pilot):
    if pilot:
        yield "gate", 1., films, ["0.20", "1.00", "F95"]
        yield "thin", .25, [f.thin(.25, seed + j) for j, f in enumerate(films)], ["1.00", "F95"]
        yield "overlay", 4., [overlay(films, seed + 100)], ["1.00", "F95"]
        return
    yield "gate", 1., films, FIXED_GATES
    for retain in (.75, .5, .25):
        thinned = [f.thin(retain, seed + j) for j, f in enumerate(films)]
        yield "thin", retain, thinned, ["1.00", "F95"]
    for count in (2, 4):
        merged = [overlay(films[j:j+count], seed + 100 + j) for j in range(0, len(films), count)]
        yield "overlay", float(count), merged, ["1.00", "F95"]


def execute(index, size, block, readouts, pilot):
    scene = Scene(**json.loads(Path(f"cal_{index}.json").read_text())["scene"])
    wall, cpu = time.perf_counter(), time.process_time()
    seed = 81090347 + 10_000*index + 1000*size + 40*block + (300_000 if pilot else 0)
    desired = scene.detections * size / BLOCKS / 4
    if pilot:
        desired *= .16
    frames = max(2000, round(desired / scene.mean_count))
    films = [simulate(scene, frames, seed + j) for j in range(4)]
    values, times, agreement, dets = {}, defaultdict(list), {}, {}
    shape_wall = time.perf_counter() - wall
    for op, level, inputs, gates in operations(films, seed + 20, pilot):
        started = time.perf_counter()
        sources, links_agreement = collect(inputs, gates, scene, readouts)
        shape_wall += time.perf_counter() - started
        group = f"{op}/{level:g}"
        agreement[group] = links_agreement
        dets[group] = sum(len(f.xy) for f in inputs)
        values[group] = {}
        for readout, methods in sources.items():
            values[group][readout] = {}
            cache = {}
            for method, pieces in methods.items():
                cache_key = tuple(map(id, pieces))
                if cache_key not in cache:
                    w, c = time.perf_counter(), time.process_time()
                    cache[cache_key] = fit_pieces(pieces, scene, readout)
                    times[readout].append([method, group, time.perf_counter()-w, time.process_time()-c,
                                           cache[cache_key].get("tracks", cache[cache_key].get(
                                               "steps", cache[cache_key].get("jumps", 0)))])
                values[group][readout][method] = cache[cache_key]
    elapsed, consumed = time.perf_counter() - wall, time.process_time() - cpu
    return dict(scene=index, size=size, block=block, seed=seed, pilot=pilot, dets=dets,
                readouts=values, agreement=agreement, times=times, prepare_s=shape_wall,
                pid=os.getpid(), wall_s=elapsed, cpu_s=consumed, cpu_pct=100*consumed/elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=int)
    parser.add_argument("size", type=int, choices=(1, 4))
    parser.add_argument("block", type=int, choices=range(BLOCKS))
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--readouts", nargs="+", choices=KEYS, default=list(KEYS))
    args = parser.parse_args()
    if os.getloadavg()[0] > 12:
        raise SystemExit(75)
    result = execute(args.scene, args.size, args.block, args.readouts, args.pilot)
    with args.output.open("x") as handle:
        json.dump(result, handle)
    print({k: result[k] for k in ("scene", "size", "block", "pid", "wall_s", "cpu_s", "cpu_pct")},
          flush=True)


if __name__ == "__main__":
    main()
