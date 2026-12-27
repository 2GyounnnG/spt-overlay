"""Izeddin et al. radius selection and weighted one-lag displacement CDF."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
import json
import time

import numpy as np
from scipy.optimize import least_squares

from analysis import Points
from baselines import GATE, adjacent_candidates, fidl_and_izeddin
from compare import result_row, readout
from grid import combine_hmm
from main_analysis import oracle_links
from store import HERE, measure
from twin import ptr

BIN = .05
EDGES = BIN * np.arange(21)
CENTERS = (EDGES[:-1] + EDGES[1:])/2
PAIRS = ct.CDLL(str(HERE/"lib/pair_histograms.so"))
PAIRS.iz_background.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_double,
                                ct.c_int, ct.c_int, ct.c_double, ct.c_void_p]
PAIRS.iz_background.restype = None
DT = .025


def adjacent_to_one_um(film):
    size = np.diff(film.offsets)
    source = np.repeat(np.arange(len(film.xy)), np.repeat(np.r_[size[1:], 0], size))
    products = size[:-1]*size[1:]
    ends = np.r_[0, np.cumsum(products)]
    nonempty = products > 0
    target = np.repeat(film.offsets[1:-1][nonempty], products[nonempty])
    target += ((np.arange(ends[-1]) - np.repeat(ends[:-1], products))
               % np.repeat(size[1:][nonempty], products[nonempty]))
    delta = film.xy[target] - film.xy[source]
    distance2 = np.einsum("ij,ij->i", delta, delta)
    keep = distance2 <= EDGES[-1]**2
    return source[keep], target[keep], np.sqrt(distance2[keep])


def background(film):
    weights = np.zeros(len(CENTERS))
    PAIRS.iz_background(ptr(film.xy), ptr(film.offsets), film.n_frames, film.side,
                        round(5/DT), len(CENTERS), BIN, ptr(weights))
    return weights


def conservative(film, candidates, radius):
    source, target, distance = candidates
    a, b = source[distance <= radius], target[distance <= radius]
    out_degree = np.bincount(a, minlength=len(film.xy))
    in_degree = np.bincount(b, minlength=len(film.xy))
    unique = (out_degree[a] == 1) & (in_degree[b] == 1) & (in_degree[a] <= 1)
    links = np.full(len(film.xy), -1, np.int32)
    links[a[unique]] = b[unique]
    return links


def weighted_steps(film, links, probabilities):
    xy, offsets, lengths = film.paths(links)
    if len(xy) == 0:
        return np.empty(0), np.empty(0)
    starts = np.repeat(offsets[:-1], lengths)
    ends = np.repeat(offsets[1:]-1, lengths)
    index = np.flatnonzero(np.arange(len(xy)) != starts)
    delta = xy[index] - xy[index-1]
    squared = np.einsum("ij,ij->i", delta, delta)
    extremity = (index == starts[index]+1) | (index == ends[index])
    xbins = CENTERS[:len(probabilities)]
    correction = np.interp(np.sqrt(squared[extremity]), xbins, probabilities)
    weights = np.ones(len(index))
    weights[extremity] -= correction
    return squared, weights


def cdf_fit(pieces):
    squared = np.concatenate([d for d, _ in pieces])
    weights = np.concatenate([w for _, w in pieces])
    if weights.sum() <= 0:
        return {"status": "empty"}
    order = np.argsort(squared, kind="stable")
    squared = squared[order]
    cumulative = np.cumsum(weights[order])/weights.sum()
    sample = np.linspace(0, len(order)-1, min(1500, len(order)), dtype=int)
    q = squared[sample]

    def residual(parameters):
        slow, increment, fraction = parameters
        fit = 1. - fraction*np.exp(-q/slow) - (1-fraction)*np.exp(-q/(slow+increment))
        return fit-cumulative[sample]

    fitted = least_squares(residual, [.001, .01, .2],
                           bounds=([1e-7, 0, 0], [1, 4, 1]),
                           ftol=1e-10, xtol=1e-10, gtol=1e-10)
    slow, increment, fraction = fitted.x
    return dict(status="converged" if fitted.success else str(fitted.message),
                fast_app=float((slow+increment)/(4*DT)), slow_app=float(slow/(4*DT)),
                slow_amplitude=float(fraction), weights_sum=float(weights.sum()), jumps=len(weights))


def validate_kernel(film):
    candidates = adjacent_to_one_um(film)
    expected = fidl_and_izeddin(film, film.links(GATE, laptrack=True), adjacent_candidates(film))[2]
    np.testing.assert_array_equal(conservative(film, candidates, GATE), expected)
    frame = film.frame
    short = frame < 240
    xy = film.xy[short]
    frequency = np.bincount(frame[short], minlength=240)
    from twin import Film
    small = Film(xy, np.r_[0, np.cumsum(frequency)].astype(np.int32), film.identity[short],
                 film.states[short], film.side, False)
    ref = np.zeros(len(CENTERS))
    for f in range(40):
        a, b, c = small.offsets[[f, f+1, f+200]]
        vector = small.xy[a:b, None] - small.xy[None, c:]
        distances = np.linalg.norm(vector, axis=2)
        ref += np.histogram(distances, EDGES)[0] * (.5/(40-f))
    np.testing.assert_allclose(background(small), ref, atol=1e-9, rtol=1e-9)


def run_seed(seed, fields, folder="iz", root=HERE):
    output = root/folder/f"{seed}.json"

    def operation():
        records = {}
        for density in (1, 2):
            start, cpu = time.perf_counter(), time.process_time()
            short = np.zeros(len(CENTERS))
            long = np.zeros_like(short)
            data = []
            for field in fields:
                source = root/"renders"/f"{seed}_{field:02d}"
                info = json.loads(source.with_suffix(".json").read_text())
                with np.load(source.with_suffix(".npz")) as archive:
                    table = Points(archive[f"aperture{density}"], info["frames"])
                film = table.film()
                candidates = adjacent_to_one_um(film)
                short += np.histogram(candidates[-1], EDGES)[0]
                long += background(film)
                data.append((table, film, candidates))
                if seed == 2099 and density == 1:
                    validate_kernel(film)
            signal = np.cumsum(short-long)
            selected = int(np.flatnonzero(signal >= .99*signal.max())[0])
            radius = EDGES[selected+1]
            probability = np.clip(np.divide(long, short, where=short > 0,
                                            out=np.zeros_like(long)), 0, 1)
            prep_wall, prep_cpu = time.perf_counter()-start, time.process_time()-cpu
            fits = {}
            for label, gate in (("paper", radius), ("shared", GATE)):
                start, cpu = time.perf_counter(), time.process_time()
                counts, jumps, cdf = [], [], []
                for table, film, candidates in data:
                    links = conservative(film, candidates, gate)
                    row, steps, offsets = result_row(film, table.rows, links, 5)
                    counts.append(row)
                    jumps.append((steps, offsets))
                    cdf.append(weighted_steps(film, links, probability[:round(gate/BIN)]))
                edges_wall, edges_cpu = time.perf_counter()-start, time.process_time()-cpu
                estimates, status = readout(combine_hmm(jumps))
                hmm_wall = time.perf_counter()-start-edges_wall
                hmm_cpu = time.process_time()-cpu-edges_cpu
                weighted = cdf_fit(cdf)
                cdf_wall = time.perf_counter()-start-hmm_wall
                cdf_cpu = time.process_time()-cpu-hmm_cpu
                sums = {key: sum(row[key] for row in counts) for key in counts[0]}
                fits[label] = dict(gate=float(gate), native=weighted, estimate=estimates,
                                   fit_status=status, counts=sums,
                                   wall_s=prep_wall+edges_wall+hmm_wall,
                                   cpu_s=prep_cpu+edges_cpu+hmm_cpu,
                                   cdf_wall_s=prep_wall+cdf_wall, cdf_cpu_s=prep_cpu+cdf_cpu)
            start, cpu = time.perf_counter(), time.process_time()
            oracle = {}
            for gate in (.30, .40):
                pieces = [result_row(film, table.rows, oracle_links(table, film, gate), 5)
                          for table, film, _ in data]
                values, status = readout(combine_hmm([(j, o) for _, j, o in pieces]))
                oracle[f"{gate:.2f}"] = dict(estimate=values, fit_status=status,
                                             edges=sum(c["used_edges"] for c, _, _ in pieces))
            records[f"d{density}"] = dict(iz=fits, short=short.tolist(), long=long.tolist(),
                                          observed_oracle=oracle,
                                          oracle_cpu_s=time.process_time()-cpu,
                                          oracle_wall_s=time.perf_counter()-start)
        return dict(records=records, fields=len(fields))

    return measure(output, "iz_native", seed, None, operation)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    if args.pilot:
        row = run_seed(2099, range(1), "iz_pilot")
        print(json.dumps(row), flush=True)
        return int(row["status"] != "ok")
    seeds = range(2100, 2164)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_seed, seed, range(10)) for seed in seeds]
        for future in futures:
            print(json.dumps(future.result()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
