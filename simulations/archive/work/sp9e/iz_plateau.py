"""Apply the first-plateau version of Izeddin's radius rule to stored counts."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time

import numpy as np

from analysis import Points
from compare import readout, result_row
from grid import combine_hmm
from iz_native import BIN, EDGES, adjacent_to_one_um, cdf_fit, conservative, weighted_steps
from point_operations import pair_counts
from scene import RING, stack
from store import DEADLINE, HERE, measure


def find_first_plateau(signal):
    for i in range(len(signal)-4):
        if signal[i] > 0 and np.all(np.abs(signal[i+1:i+5]-signal[i]) <= .01*signal[i]):
            return i
    return None


def ring_pairs(table):
    return int(pair_counts(table.film(), RING)[0][0])


def premerge_pairs(archive, frames):
    low = Points(archive["low1"], frames)
    full_input, _ = stack(low, frames//3)
    wrap = Points(low.rows[low.rows["frame"] == 0], frames)
    both, one = archive["iso2"], archive["iso1"]
    donor = both[~np.isin(both["true_id"], np.unique(one["true_id"]))]
    return dict(full=ring_pairs(full_input)-2*ring_pairs(low)+ring_pairs(wrap),
                true=ring_pairs(Points(both, frames))-ring_pairs(Points(one, frames))
                -ring_pairs(Points(donor, frames)))


def run_seed(seed, fields, reference_folder="iz", folder="iz_plateau", root=HERE):
    def operation():
        saved = json.loads((root/reference_folder/f"{seed}.json").read_text())
        records = {}
        premerge = {"full": 0, "true": 0}
        for field in fields:
            stream = root/"renders"/f"{seed}_{field:02d}"
            frames = json.loads(stream.with_suffix(".json").read_text())["frames"]
            with np.load(stream.with_suffix(".npz")) as archive:
                counts = premerge_pairs(archive, frames)
            for key in premerge:
                premerge[key] += counts[key]
        for density in (1, 2):
            label = f"d{density}"
            start, cpu = time.perf_counter(), time.process_time()
            data = saved["records"][label]
            short, long = np.asarray(data["short"]), np.asarray(data["long"])
            signal = np.cumsum(short-long)
            index = find_first_plateau(signal)
            if index is None:
                records[label] = dict(fit_status={"status": "no_plateau"})
                continue
            gate = EDGES[index+1]
            probability = np.clip(np.divide(long, short, where=short > 0,
                                            out=np.zeros_like(long)), 0, 1)
            counts, jumps, cdf = [], [], []
            for field in fields:
                stream = root/"renders"/f"{seed}_{field:02d}"
                frames = json.loads(stream.with_suffix(".json").read_text())["frames"]
                with np.load(stream.with_suffix(".npz")) as archive:
                    table = Points(archive[f"aperture{density}"], frames)
                film = table.film()
                links = conservative(film, adjacent_to_one_um(film), gate)
                row, steps, offsets = result_row(film, table.rows, links, 5)
                counts.append(row)
                jumps.append((steps, offsets))
                cdf.append(weighted_steps(film, links, probability[:round(gate/BIN)]))
            before_fit_wall, before_fit_cpu = time.perf_counter(), time.process_time()
            estimates, status = readout(combine_hmm(jumps))
            hmm_wall = time.perf_counter()-before_fit_wall
            hmm_cpu = time.process_time()-before_fit_cpu
            weighted = cdf_fit(cdf)
            cdf_wall = time.perf_counter()-before_fit_wall-hmm_wall
            cdf_cpu = time.process_time()-before_fit_cpu-hmm_cpu
            sums = {key: sum(row[key] for row in counts) for key in counts[0]}
            records[label] = dict(gate=float(gate), native=weighted, estimate=estimates,
                                  fit_status=status, counts=sums,
                                  wall_s=before_fit_wall-start+hmm_wall,
                                  cpu_s=before_fit_cpu-cpu+hmm_cpu,
                                  cdf_wall_s=before_fit_wall-start+cdf_wall,
                                  cdf_cpu_s=before_fit_cpu-cpu+cdf_cpu)
        return dict(records=records, fields=len(fields), premerge_pairs=premerge)

    return measure(root/folder/f"{seed}.json", "iz_plateau", seed, None, operation)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    if args.pilot:
        row = run_seed(2099, range(1), "iz_pilot", "iz_plateau_pilot")
        print(json.dumps(row), flush=True)
        return int(row["status"] != "ok")
    pending = [seed for seed in range(2100, 2164)
               if (HERE/"iz"/f"{seed}.json").exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_seed, seed, range(10)) for seed in pending
                   if time.time() <= DEADLINE-600]
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
