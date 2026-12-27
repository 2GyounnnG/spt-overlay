"""Synthetic bacterial scenes and paired adjacent-frame and gap-closing pilots."""
import argparse
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

from grid import fit_pieces
from readouts import ex_data, hmm_data
from twin import Scene, periodic, simulate, overlay

BLOCKS = 8
GATES = (.2, .3, .4, .6, .8)
PBP_D1 = .073
PBP_POINTS = 4_855_177
SRP_POINTS = 49_279 + 35_007


def definitions():
    for dt in (.025, .060):
        yield Scene(f"PBP1b_370pct_{round(1000*dt)}ms", dt, .015, 0., PBP_D1**2/(2*dt),
                    .019, 1.5/(1.5+8.8), 8.8, 3275**.5, .0251, PBP_POINTS, np.nan, np.nan,
                    np.nan, bleach=.13, blink=.06, height=.8, depth=.5)
    # The whole-image density uses the combined LD655/Cy5 retained-coordinate
    # coverage, with active view counts added to convert frame pairs to frames.
    density = (76_658 + 35_007) / ((159_745+301+46_802+676)*(512*160*.08**2))
    yield Scene("SRP_WT", .020, .0015, .4, 4.5, .035, 1/(1+1.9), 1., 524.288**.5,
                density, SRP_POINTS, np.nan, np.nan, np.nan, bleach=.055,
                blink=.08, height=.8, depth=.7)


def truth_gap(film, gate, max_gap=2):
    frames = film.frame
    order = np.lexsort((frames, film.identity)).astype(np.int32)
    left, right = order[:-1], order[1:]
    times = frames[right]-frames[left]
    displacement = periodic(film.xy[right]-film.xy[left], film.side)
    distance = np.einsum("ij,ij->i", displacement, displacement)
    keep = ((film.identity[left] == film.identity[right]) & (times > 0)
            & (times <= max_gap + 1) & (distance <= gate**2))
    result = np.full(len(order), -1, dtype=np.int32)
    result[left[keep]] = right[keep]
    return result


def trackmate_settings(film, gate=.4, max_gap=2):
    """Two-stage sparse LAP with the reported TrackMate Simple LAP cutoffs."""
    links = film.links(gate, laptrack=True)
    frames = film.frame
    tails = np.flatnonzero(links < 0)
    heads_mask = np.ones(len(links), dtype=bool)
    heads_mask[links[links >= 0]] = False
    heads = np.flatnonzero(heads_mask)
    if not len(heads):
        return links
    box = [film.side, film.side, film.n_frames+5]
    right = cKDTree(np.column_stack((film.xy[heads], frames[heads])), boxsize=box)
    source, target, costs = [], [], []
    for lag in range(2, 2+max_gap):
        left = cKDTree(np.column_stack((film.xy[tails], frames[tails]+lag)), boxsize=box)
        pairs = left.sparse_distance_matrix(right, gate, output_type="coo_matrix")
        source.append(pairs.row)
        target.append(pairs.col)
        costs.append(pairs.data**2)
    rows, cols, dist = map(np.concatenate, (source, target, costs))
    if not len(dist):
        return links
    # In the augmented LAP the reverse dummy edge costs the global minimum.
    alt_cost = 1.05*float(np.percentile(dist, 90, method="lower"))
    min_cost = float(dist.min())
    dummy = np.arange(len(tails), dtype=np.int32)
    values = np.r_[dist + 1e-12, np.full(len(dummy), max(2*alt_cost-min_cost, 1e-12))]
    matrix = coo_matrix((values, (np.r_[rows, dummy], np.r_[cols, dummy+len(heads)])),
                        shape=(len(tails), len(heads)+len(tails))).tocsr()
    chosen, assigned = min_weight_full_bipartite_matching(matrix)
    accepted = assigned < len(heads)
    links[tails[chosen[accepted]]] = heads[assigned[accepted]]
    return links


def contiguous(film, links):
    result = links.copy()
    source = np.flatnonzero(links >= 0)
    frames = film.frame
    result[source[frames[links[source]]-frames[source] > 1]] = -1
    return result


def design(scene, block, scale):
    frames = max(80, round(scene.detections*scale/(BLOCKS*4*scene.mean_count)))
    seed = 60558300 + 100*block + round(scene.dt*1e6)
    films = [simulate(scene, frames, seed+j) for j in range(4)]
    for n in (1, 2, 4):
        yield n, [overlay(films[j:j+n], seed+20+j) for j in range(0, 4, n)]


def stages(scene, block, pilot, readouts, only_overlay=None, save_fit=None):
    scale = (.055 if "PBP1b" in scene.name else .45) if pilot else 1.
    rows = []
    shape = []
    fits = []
    for n, films in design(scene, block, scale):
        if only_overlay is not None and n != only_overlay:
            continue
        started = time.perf_counter()
        by_key, counts = {}, {}
        for key in ("A", *[f"{mode}/{g:g}" for g in GATES for mode in ("C", "B")],
                    *(("C/TrackMate", "B/TrackMate") if "PBP1b" in scene.name else ())):
            by_key[key] = []
        for fi, film in enumerate(films):
            links = {"A": film.truth()}
            for gate in GATES:
                links[f"B/{gate:g}"] = film.truth(gate)
                links[f"C/{gate:g}"] = film.links(gate)
            if "PBP1b" in scene.name:
                links["B/TrackMate"] = truth_gap(film, .4)
                links["C/TrackMate"] = trackmate_settings(film)
            cache = {}
            frames = film.frame
            for key in by_key:
                edge = links[key]
                active = np.flatnonzero(edge >= 0)
                wrong = np.count_nonzero(film.identity[active] != film.identity[edge[active]])
                gaps = np.count_nonzero(frames[edge[active]]-frames[active] > 1)
                counts.setdefault(key, []).append([len(active), wrong, gaps])
                consecutive = contiguous(film, edge) if key.endswith("TrackMate") else edge
                signature = consecutive.tobytes()
                if signature not in cache:
                    paths = film.paths(consecutive)
                    cache[signature] = {
                        r: (ex_data(paths) if r == "R-Ex" else hmm_data(paths)) for r in readouts
                    }
                by_key[key].append(cache[signature])
        shape.append(dict(overlay=n, seconds=time.perf_counter()-started,
                          detections=sum(len(f.xy) for f in films), counts=counts))
        for tool in readouts:
            cache = {}
            actual_keys = by_key if not pilot or tool == "R-HMM" else (
                ("A", "B/0.4", "C/0.4") if n == 1 else ("C/0.4",) if n == 4 else ()
            )
            for key in actual_keys:
                observations = [payload[tool] for payload in by_key[key]]
                ids = tuple(map(id, observations))
                if ids not in cache:
                    clock, cpu = time.perf_counter(), time.process_time()
                    estimate = (fit_pieces(observations, scene, tool) if save_fit is None
                                else save_fit(tool, n, key, observations, scene))
                    cache[ids] = estimate
                    fits.append(dict(overlay=n, mode=key, readout=tool,
                                     seconds=time.perf_counter()-clock,
                                     cpu=time.process_time()-cpu, **estimate))
                rows.append(dict(overlay=n, mode=key, readout=tool, **cache[ids]))
    return dict(scene=asdict(scene), block=block, pilot=pilot, scale=scale, shapes=shape,
                unique_fits=fits, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=int, choices=(0, 1, 2))
    parser.add_argument("block", type=int, choices=range(BLOCKS))
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--hmm-only", action="store_true")
    parser.add_argument("--overlay", type=int, choices=(1, 2, 4))
    args = parser.parse_args()
    if os.getloadavg()[0] > 12:
        raise SystemExit(75)
    wall, cpu = time.perf_counter(), time.process_time()
    def checkpoint(tool, n, key, payload, scene):
        path = args.output.parent / f"{args.output.stem}_{tool}_{key.replace('/', '_')}.fit"
        if path.exists():
            return json.loads(path.read_text())["estimate"]
        start = time.perf_counter()
        cpu_start = time.process_time()
        estimate = fit_pieces(payload, scene, tool)
        detail = dict(estimate=estimate, wall=time.perf_counter()-start,
                      cpu=time.process_time()-cpu_start, pid=os.getpid())
        atomic_output(path, detail)
        return estimate

    result = stages(list(definitions())[args.scene], args.block, args.pilot,
                    ("R-HMM",) if args.hmm_only else ("R-HMM", "R-Ex"),
                    only_overlay=args.overlay, save_fit=None if args.pilot else checkpoint)
    result.update(pid=os.getpid(), wall=time.perf_counter()-wall, cpu=time.process_time()-cpu)
    atomic_output(args.output, result)
    print(json.dumps({k: result[k] for k in ("pid", "wall", "cpu", "scale")}), flush=True)


def atomic_output(path, result):
    partial = path.with_suffix(f"{path.suffix}.{os.getpid()}.partial")
    with partial.open("x") as stream:
        json.dump(result, stream)
    partial.replace(path)


if __name__ == "__main__":
    main()
