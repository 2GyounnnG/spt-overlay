"""ExTrack 1.6.3 film likelihoods combined in an independent optimizer."""
from reproduction_paths import archive as _archive, scratch as _scratch
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.metadata
import json
import os
from pathlib import Path
import time

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
# ExTrack's fixed-memory integrator uses the NumPy 1 alias for np.prod.
if not hasattr(np, "product"):
    np.product = np.prod
from extrack.tracking import P_Cs_inter_bound_stats

HERE = Path(__file__).resolve().parent
ROOT = Path(_scratch('sp11a/S'))
SET_NAMES = ("film", "copy", "alone")
MODES = (*SET_NAMES, "signed_raw", "signed_normalized")
FRAME_LEN = 4
SETS, REF, COUNTS = {}, {}, {}


def load():
    global REF, C
    REF = json.loads((ROOT / "truth.json").read_text())
    for name in SET_NAMES:
        grouped = {}
        points, pairs = 0, 0
        for field in range(6):
            with np.load(ROOT / f"f{field:03}.npz") as data:
                xy, of = data[name+"_xy"], data[name+"_off"]
                disk, _, n = data[name+"_n"]
                points += int(n)
                pairs += int(disk)
                length = np.diff(of)
                for k in np.unique(length):
                    if k >= 2:
                        starts = of[:-1][length == k]
                        coords = xy[starts[:, None]+np.arange(k)]
                        grouped.setdefault(int(k), []).append(
                            (coords-coords[:, :1]).astype(np.float64))
        matrices = {k: np.concatenate(chunks) for k, chunks in sorted(grouped.items())}
        SETS[name] = [a[i:i+4096] for a in matrices.values() for i in range(0, len(a), 4096)]
        COUNTS[name] = dict(points=points, pairs=pairs, tracks=sum(map(len, matrices.values())),
                            longest=max(matrices), density=pairs/points)
    n1, n2 = (COUNTS[name]["density"] for name in ("film", "copy"))
    C = n1/(n2-n1)


def decode(x):
    return (*np.exp(x[:3]), expit(x[3]))


def film_score(x, film):
    off, on, diffusion, initial = decode(x)
    frac = on/(off+on)
    change = -np.expm1(-(off+on)*REF["dt"])
    p_off, p_on = change*(1-frac), change*frac
    transitions = np.array([[1-p_off, p_off], [p_on, 1-p_on]])
    ds = np.sqrt(2*np.array([REF["db"], diffusion])*(REF["dt"]-REF["pulse_ms"]/3000))
    error = np.array([[[REF["noise"]]]])
    fractions = np.array([initial, 1-initial])
    total = 0.
    for tracks in SETS[film]:
        logs, _, _ = P_Cs_inter_bound_stats(
            tracks, error, ds, fractions, transitions, pBL=0, isBL=0, cell_dims=[],
            nb_substeps=1, frame_len=FRAME_LEN, do_preds=0, min_len=2
        )
        total += logsumexp(logs, axis=1).sum()
    return total


def objective(p, mode):
    if mode in SET_NAMES:
        return film_score(p, mode)/COUNTS[mode]["points"]
    base, copy = film_score(p, "film"), film_score(p, "copy")
    base_n, copy_n = (COUNTS[k]["points"] for k in ("film", "copy"))
    divisor = base_n if mode == "signed_raw" else copy_n
    return (1+C)*base/base_n-C*copy/divisor


def fit(mode):
    start = time.process_time()
    bounds = [(-4.6, 4.38), (-4.6, 4.38), (-6.9, 1.1), (-6.9, 6.9)]
    attempts = []
    for values in [(8., 1.8, .13, 1.7), (3., 3., .24, .5)]:
        x0 = np.r_[np.log(values[:3]), values[3]]
        fit = minimize(lambda x: -objective(x, mode), x0, method="L-BFGS-B",
                       bounds=bounds, options=dict(gtol=1e-6, ftol=1e-10, eps=1e-5, maxiter=140))
        boundary = [j for j, (p, (lo, hi)) in enumerate(zip(fit.x, bounds))
                    if min(abs(p-lo), abs(p-hi)) < 1e-4]
        off, on, diffusion, initial = decode(fit.x)
        attempts.append(dict(values=dict(k_off=off, k_on=on, D_free=diffusion,
                                         F_bound=on/(on+off), F_initial=initial),
                             objective=-float(fit.fun), boundary=boundary, nfev=int(fit.nfev),
                             success=bool(fit.success), message=str(fit.message)))
        print(json.dumps(dict(mode=mode, attempt=attempts[-1], cpu=time.process_time()-start)),
              flush=True)
    result = dict(mode=mode, c=C, counts=COUNTS, generated=REF,
                  attempts=attempts, best=max(attempts, key=lambda a: a["objective"]),
                  cpu=time.process_time()-start)
    (HERE / f"extrack_{mode}.json").write_text(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("workers", type=int)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    assert importlib.metadata.version("extrack") == "1.6.3"
    load()
    print(json.dumps(dict(c=C, counts=COUNTS, generated=REF)), flush=True)
    if args.pilot:
        for mode in SET_NAMES:
            t = time.process_time()
            value = objective(np.r_[np.log([8., 1.8, .13]), 1.7], mode)
            print(json.dumps(dict(mode=mode, objective=float(value), cpu=time.process_time()-t)),
                  flush=True)
    elif args.workers == 1:
        for mode in args.modes:
            fit(mode)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(fit, args.modes))


if __name__ == "__main__":
    main()
