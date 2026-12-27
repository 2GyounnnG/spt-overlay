"""Readouts for contiguous, unwrapped paths from the synthetic films."""
from collections import defaultdict
from contextlib import redirect_stdout
import io
import sys

import numpy as np
from spot_pdf import two_state_pdf
from twin import LIB, ROOT, ptr

sys.path.insert(0, str(ROOT.parent / "packages"))
sys.path.insert(0, str(ROOT.parent / "packages/fastspt"))
ZCORR = np.loadtxt(ROOT / "zcorr.csv", delimiter=",", skiprows=1)


def threshold_value(scene):
    means = 4 * (np.array([scene.db, scene.df]) * (scene.dt - scene.pulse / 3) + scene.noise**2)
    return np.log(means[1] / means[0]) / (1 / means[0] - 1 / means[1])


def threshold_counts(paths, scene):
    xy, offsets, lengths = paths
    displacement = np.diff(xy, axis=0)
    squared = np.einsum("ij,ij->i", displacement, displacement)
    is_step = np.ones(len(xy), dtype=bool)
    is_step[offsets[:-1]] = False
    labels = squared > threshold_value(scene)
    valid = is_step[1:]
    adjacent = valid[:-1] & valid[1:]
    n_bound = np.count_nonzero(~labels & valid)
    n_free = np.count_nonzero(labels & valid)
    off = np.count_nonzero(~labels[:-1] & labels[1:] & adjacent)
    on = np.count_nonzero(labels[:-1] & ~labels[1:] & adjacent)
    return np.asarray([n_bound, n_free, off, on])


def threshold_fit(counts, dt):
    bound, free, off, on = counts
    return np.divide([bound, off, on], [bound + free, dt * bound, dt * free],
                     out=np.full(3, np.nan), where=np.array([bound + free, bound, free]) > 0)


def hmm_data(paths):
    xy, offsets, lengths = paths
    starts = offsets[:-1][lengths >= 5]
    laps = lengths[lengths >= 5]
    last = int(np.sum(laps - 1))
    if last == 0:
        return np.empty(0), np.array([0], np.uint32)
    final = np.r_[0, np.cumsum(laps - 1, dtype=np.uint32)].astype(np.uint32)
    origins = np.repeat(starts - final[:-1], laps - 1) + np.arange(last)
    delta = xy[origins + 1] - xy[origins]
    squared = np.einsum("ij,ij->i", delta, delta)
    return squared, final


def hmm_fit(data, scene, fixed_free=None):
    squared, offsets = data
    if len(offsets) == 1:
        return np.full(5, np.nan), {"status": "no_tracks", "steps": 0}
    sigma2 = scene.noise**2
    variance = np.maximum(np.quantile(squared, [.25, .75]) / 2, 2 * sigma2 + 1e-6)
    transition = np.array([[.97, .03], [.03, .97]])
    cap = 1000
    backend = LIB.baseline
    if fixed_free is not None:
        if not np.isfinite(fixed_free) or 2*scene.dt*fixed_free <= 1.1e-8:
            return np.full(5, np.nan), {"status": "invalid_fixed_diffusion", "steps": len(squared)}
        variance[1] = 2*(scene.dt*fixed_free + sigma2)
        variance[0] = min(variance[0], variance[1]-1e-9)
        backend = LIB.baseline_fixed_free
        backend.argtypes = LIB.baseline.argtypes
        backend.restype = LIB.baseline.restype
    iterations = backend(ptr(offsets), ptr(squared), len(offsets) - 1,
                              ptr(variance), ptr(transition), 2*sigma2 + 1e-8, cap)
    order = np.argsort(variance)
    pbf, pfb = transition[order, order[::-1]]
    total = pbf + pfb
    status = "converged" if 0 < iterations <= cap else "iteration_limit"
    if not (np.isfinite(total) and 0 < total < 1 and iterations >= 0):
        return np.full(5, np.nan), {"status": "invalid_transition", "steps": len(squared)}
    rate = -np.log1p(-total) / scene.dt
    return np.r_[(variance[order] - 2*sigma2) / (2*scene.dt), pfb/total,
                 rate*pbf/total, rate*pfb/total], {"status": status, "steps": len(squared),
                                                     "iterations": min(iterations, cap)}


def jump_counts(paths, take=4, gaps=1, maximum=1.25):
    # A/B/C in P9 and the twin all contain adjacent-frame tracks. In fastSPT
    # GapsAllowed only extends storage for elapsed frames. Lags reported stay 1–7.
    if gaps < 0:
        raise ValueError("GapsAllowed must be nonnegative")
    xy, offsets, lengths = paths
    bins = np.arange(0., maximum + .01, .01)
    counts = np.zeros((7, len(bins)), dtype=np.int64)
    totals = np.zeros(7, dtype=np.int64)
    for lag in range(1, 8):
        eligible = np.maximum(lengths - lag, 0)
        if take is not None:
            eligible = np.minimum(eligible, take)
        ends = np.r_[0, np.cumsum(eligible)]
        origins = np.repeat(offsets[:-1] - ends[:-1], eligible) + np.arange(ends[-1])
        delta = xy[origins + lag] - xy[origins]
        radius = np.sqrt(np.einsum("ij,ij->i", delta, delta))
        totals[lag-1] = len(radius)
        counts[lag-1] = np.histogram(radius, np.r_[bins, bins[-1]])[0]
    return counts, totals


def spot_fit(data, scene, maximum=1.25, vectorized=True):
    import fastspt
    counts, totals = data
    if not np.all(totals):
        return np.full(2, np.nan), {"status": "empty_lag", "jumps": int(totals.sum())}
    row = ZCORR[np.argmin(((ZCORR[:, 0] - scene.dt)*1000)**2 + (ZCORR[:, 1] - .7)**2)]
    bins = np.arange(0, maximum + .01, .01)
    fine = np.arange(0, maximum + .001, .001)
    np.random.seed(20261219)
    backend = fastspt.fit_jump_length_distribution.__globals__
    original = backend["simulate_jump_length_distribution"]
    if vectorized:
        backend["simulate_jump_length_distribution"] = two_state_pdf
    try:
        with redirect_stdout(io.StringIO()):
            fitted = fastspt.fit_jump_length_distribution(
                counts / totals[:, None], None, bins, fine, LB=np.array([.15, .0005, 0]),
                UB=np.array([25, .08, 1]), LocError=scene.noise, iterations=3, dT=scene.dt,
                dZ=.7, ModelFit=1, a=row[2], b=row[3], verbose=False)
    finally:
        backend["simulate_jump_length_distribution"] = original
    return np.asarray([fitted.params[p].value for p in ("D_free", "F_bound")]), {
        "status": "ok" if fitted.success else str(fitted.message), "jumps": int(totals.sum()),
        "a": row[2], "b": row[3], "nfev": fitted.nfev}


def ex_data(paths):
    xy, offsets, lengths = paths
    clipped = np.minimum(lengths, 50)
    result = {}
    for length in np.unique(clipped[clipped >= 3]):
        start = offsets[:-1][clipped == length]
        result[str(length)] = xy[start[:, None] + np.arange(length)]
    return result


def ex_fit(data, scene, accelerated=False, solver=None):
    from extrack import tracking
    from ex_fusion import fitting_fusion
    tracks = sum(map(len, data.values()))
    if not tracks:
        return np.full(5, np.nan), {"status": "no_tracks", "tracks": 0}
    params = tracking.generate_params(
        nb_states=2, estimated_Ds=[scene.db, scene.df], D_max=25.,
        estimated_LocErr=[scene.noise], estimated_Fs=[scene.fraction],
        estimated_transition_rates=[scene.dt, scene.dt])
    notes = io.StringIO()
    original = tracking.fuse_tracks_th

    def fuse(m_arr, s2_arr, LP, cur_Bs, cur_Bs_cat, nb_Tracks, nb_states=2, nb_dims=2,
             do_preds=1, threshold=.2, frame_len=6):
        if do_preds:
            return original(m_arr, s2_arr, LP, cur_Bs, cur_Bs_cat, nb_Tracks, nb_states,
                            nb_dims, do_preds, threshold, frame_len)
        return fitting_fusion(m_arr, s2_arr, LP, cur_Bs, cur_Bs_cat, frame_len, threshold)

    if accelerated:
        tracking.fuse_tracks_th = fuse
    try:
        with redirect_stdout(notes):
            if solver is None:
                fit = tracking.param_fitting(data, scene.dt, params=params, nb_states=2,
                                            frame_len=4, nb_substeps=1, workers=1, verbose=0,
                                            cell_dims=[scene.depth])
            else:
                from lmfit import minimize
                ordered = [data[str(length)] for length in sorted(map(int, data)) if len(data[str(length)])]
                fit = minimize(tracking.cum_Proba_Cs, params,
                               args=(ordered, scene.dt, [scene.depth], None, 2, 1,
                                     4, 0, 1, 1, .2, 120),
                               method="bfgs", nan_policy="propagate", max_nfev=solver["max_nfev"],
                               options=solver["options"])
    finally:
        tracking.fuse_tracks_th = original
    estimates = [fit.params[p].value for p in ("D0", "D1", "F0", "p01", "p10")]
    estimates[3] /= scene.dt
    estimates[4] /= scene.dt
    return np.asarray(estimates), {"status": str(fit.message), "success": bool(fit.success),
                                   "tracks": tracks, "nfev": fit.nfev, "LocErr": fit.params["LocErr"].value,
                                   "pBL": fit.params["pBL"].value,
                                   "negative_log_likelihood": float(np.ravel(fit.residual)[0])}


def merge_ex(pieces):
    lengths = defaultdict(list)
    for piece in pieces:
        for length, tracks in piece.items():
            lengths[length].append(tracks)
    return {length: np.concatenate(tracks) for length, tracks in lengths.items()}
