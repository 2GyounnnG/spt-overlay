"""Synthetic films, adjacent-frame tracking, and the two endpoint targets."""
import csv
import ctypes as ct
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
LIB = ct.CDLL(str(ROOT / "twin_sp4c.dylib"))
P = ct.c_void_p
I = ct.c_int
D = ct.c_double
LIB.make_movie.argtypes = [P, I, I, ct.c_uint64]
LIB.make_movie.restype = P
LIB.make_landscape_movie.argtypes = [P, I, I, ct.c_uint64, D]
LIB.make_landscape_movie.restype = P
LIB.movie_size.argtypes = [P]
LIB.movie_size.restype = I
LIB.take_movie.argtypes = [P] * 5
LIB.link_movie.argtypes = [P, P, I, D, D, ct.c_bool, P]
LIB.track_order.argtypes = [P, P, I, P, P]
LIB.take_movie.restype = None
LIB.link_movie.restype = None
LIB.track_order.restype = None
LIB.baseline.argtypes = [P, P, ct.c_uint32, P, P, D, I]
LIB.baseline.restype = I


def ptr(array):
    assert array.flags.c_contiguous
    return array.ctypes.data


@dataclass(frozen=True)
class Scene:
    name: str
    dt: float
    pulse: float
    db: float
    df: float
    noise: float
    fraction: float
    koff: float
    side: float
    density: float
    detections: int
    f95: float
    endpoint: float
    lag2: float
    bleach: float = .15
    blink: float = .15
    tail: float = 0.
    recover: float = 1.
    tail4: float = 0.
    tail9: float = 0.
    height: float = 5.
    depth: float = .7
    dark_bleach: float = 1.

    @property
    def kon(self):
        return self.koff * self.fraction / (1 - self.fraction)

    @property
    def mean_count(self):
        return self.side**2 * self.density


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def scenes():
    parent = ROOT.parent.parent / "sp3a"
    rows = read_rows(parent / "parameters.csv")
    control = sorted((r for r in rows if r["dataset"] == "spot"),
                     key=lambda r: int(r["detections"]))[7]
    p1 = read_rows(parent / "phase2/pairs.csv")
    for row in [r for r in rows if "C59" in r["condition"]] + [control]:
        pairs = next(r for r in p1 if r["condition"] == row["condition"]
                     and r["gate"] == "g1.00" and r["lag_frames"] == "2"
                     and float(r["radius_um"]) == .35)
        names = ("dt_s", "pulse_s", "D_bound_um2_s", "D_free_um2_s", "s_um", "F_bound")
        for k in (.1, .3, 1., 3.) if row is not control else (1.,):
            yield Scene(row["condition"], *(float(row[n]) for n in names), k,
                        np.sqrt(float(row["area_um2"])), float(row["density_um2"]),
                        int(row["detections"]), float(row["F95_um"]),
                        float(row["lap_g1.00_ends_interior_rate"]),
                        float(pairs["reciprocal_unique_end_fraction"]))


def p9_scenes():
    for hz, dt, n in [(50, .019947, 10740703), (134, .007447, 186315238)]:
        density = .00376816
        yield Scene(f"P9_{hz}Hz", dt, .001, .0268615, 3.0756553, .0374704,
                    .669145, .1, np.sqrt(128 / density), density, n,
                    np.nan, np.nan, np.nan, .29895615223208516, 0.)


@dataclass
class Film:
    xy: np.ndarray
    offsets: np.ndarray
    identity: np.ndarray
    states: np.ndarray
    side: float
    periodic_space: bool = True

    def delta(self, difference):
        return periodic(difference, self.side) if self.periodic_space else difference

    @property
    def n_frames(self):
        return len(self.offsets) - 1

    @property
    def frame(self):
        return np.repeat(np.arange(self.n_frames, dtype=np.int32), np.diff(self.offsets))

    def thin(self, retain, seed):
        if retain == 1:
            return self
        keep = np.random.default_rng(seed).random(len(self.xy)) < retain
        prefix = np.r_[0, np.cumsum(keep, dtype=np.int32)]
        return Film(self.xy[keep], prefix[self.offsets], self.identity[keep],
                    self.states[keep], self.side, self.periodic_space)

    def links(self, gate, laptrack=False):
        result = np.full(len(self.xy), -1, np.int32)
        LIB.link_movie(ptr(self.xy), ptr(self.offsets), self.n_frames,
                       self.side if self.periodic_space else -self.side, gate, laptrack, ptr(result))
        return result

    def truth(self, gate=None):
        order = np.lexsort((self.frame, self.identity)).astype(np.int32)
        source, target = order[:-1], order[1:]
        frames = self.frame
        eligible = ((self.identity[source] == self.identity[target])
                     & (self.identity[source] != np.iinfo(np.uint64).max)
                     & (frames[target] - frames[source] == 1))
        if gate is not None:
            delta = self.delta(self.xy[target] - self.xy[source])
            eligible &= np.einsum("ij,ij->i", delta, delta) <= gate**2
        result = np.full(len(self.xy), -1, np.int32)
        result[source[eligible]] = target[eligible]
        return result

    def paths(self, links):
        if len(links) == 0:
            return self.xy, np.zeros(1, np.int32), np.empty(0, np.int32)
        starts = np.ones(len(self.xy), dtype=bool)
        starts[links[links >= 0]] = False
        starts = np.flatnonzero(starts).astype(np.int32)
        ordered = np.empty(len(self.xy), dtype=np.int32)
        offsets = np.zeros(len(starts) + 1, dtype=np.int32)
        LIB.track_order(ptr(links), ptr(starts), len(starts), ptr(ordered), ptr(offsets))
        assert offsets[-1] == len(ordered)
        lengths = np.diff(offsets)
        xy = self.xy[ordered]
        jumps = self.delta(np.diff(xy, axis=0, prepend=xy[:1]))
        jumps[offsets[:-1]] = 0
        unwrapped = np.cumsum(jumps, axis=0)
        unwrapped -= np.repeat(unwrapped[offsets[:-1]], lengths, axis=0)
        return unwrapped, offsets, lengths


def periodic(delta, side):
    return delta - side * np.rint(delta / side)


def simulate(scene, frames, seed, burn=100, region_side=None):
    physical = np.asarray([scene.dt, scene.pulse, scene.db, scene.df, scene.noise,
                           scene.fraction, scene.koff, scene.side, scene.density,
                           scene.bleach, scene.blink, scene.tail, scene.recover,
                           scene.tail4, scene.tail9, scene.height, scene.depth,
                           scene.dark_bleach], dtype=np.float64)
    movie = (LIB.make_movie(ptr(physical), frames, burn, seed) if region_side is None
             else LIB.make_landscape_movie(ptr(physical), frames, burn, seed, region_side))
    n = LIB.movie_size(movie)
    xy = np.empty((n, 2), np.float64)
    offsets = np.empty(frames + 1, np.int32)
    ids = np.empty(n, np.uint64)
    states = np.empty(n, np.uint8)
    LIB.take_movie(movie, ptr(xy), ptr(offsets), ptr(ids), ptr(states))
    return Film(xy, offsets, ids, states, scene.side)


def overlay(films, seed):
    if len(films) == 1:
        return films[0]
    side = films[0].side
    rng = np.random.default_rng(seed)
    points, identities = [], []
    for index, film in enumerate(films):
        rotation = int(rng.integers(4))
        xy = film.xy[:, ::-1] if rotation % 2 else film.xy
        sign = [(1, 1), (-1, 1), (-1, -1), (1, -1)][rotation]
        points.append((xy * sign + rng.uniform(0, side, 2)) % side)
        identities.append(film.identity + (index << 48))
    frame = np.concatenate([f.frame for f in films])
    order = np.argsort(frame, kind="stable")
    offsets = np.sum([f.offsets for f in films], axis=0, dtype=np.int32)
    return Film(np.concatenate(points)[order], offsets, np.concatenate(identities)[order],
                np.concatenate([f.states for f in films])[order], side)


def axial_visibility(diffusion, dt, depth=.7):
    from scipy.special import erf
    x = depth / np.sqrt(4 * diffusion * dt)
    return erf(x) + np.expm1(-x*x) / (x * np.sqrt(np.pi))


def endpoint_stats(film, scene, lags=(2, 3, 5, 10), reference_gate=1.,
                   periodic_time=True):
    links = film.links(reference_gate)
    frames = film.frame
    starts = np.ones(len(links), dtype=bool)
    starts[links[links >= 0]] = False
    ends = (links < 0) & (frames < film.n_frames - 1)
    starts &= frames > 0
    start_indices = np.flatnonzero(starts)
    query = np.column_stack((film.xy[ends], frames[ends])).astype(np.float64)
    catalog = np.column_stack((film.xy[starts], frames[starts])).astype(np.float64)
    time_side = film.n_frames if periodic_time else film.n_frames + 2*max(lags) + 1
    box = [film.side, film.side, time_side]
    tree = cKDTree(catalog, boxsize=box)
    pairs = {}
    for lag in lags:
        query[:, 2] = (frames[ends] + lag) % time_side
        edges = cKDTree(query, boxsize=box).sparse_distance_matrix(tree, .35, output_type="coo_matrix")
        left = np.bincount(edges.row, minlength=len(query))
        right = np.bincount(edges.col, minlength=len(catalog))
        pairs[str(lag)] = [int(edges.nnz), int(np.sum((left[edges.row] == 1) & (right[edges.col] == 1)))]
    first = start_indices[links[start_indices] >= 0]
    delta = periodic(film.xy[links[first]] - film.xy[first], scene.side)
    squared = np.einsum("ij,ij->i", delta, delta)
    means = 4 * (np.array([scene.db, scene.df]) * (scene.dt - scene.pulse / 3) + scene.noise**2)
    weights = [scene.fraction, (1 - scene.fraction) * axial_visibility(scene.df, scene.dt)]
    pdf = np.asarray(weights) / means * np.exp(-squared[:, None] / means)
    posterior = pdf[:, 0] / pdf.sum(axis=1)
    return dict(pairs=pairs, ends=int(ends.sum()), opportunities=int(film.offsets[-2]),
                first_steps=len(first), first_posterior=float(posterior.sum()),
                first_true=int(np.sum(film.states[first] == 0)), detections=len(links))


def fit_calibration(scene, detections, seed):
    from scipy.optimize import least_squares
    frames = max(1000, round(detections / scene.mean_count))
    target = np.array([scene.endpoint, scene.lag2])
    history = []

    def residual(parameters):
        test = replace(scene, bleach=float(parameters[0]), blink=float(parameters[1]))
        stats = endpoint_stats(simulate(test, frames, seed), test, lags=(2,))
        result = np.array([stats["ends"] / stats["opportunities"],
                           stats["pairs"]["2"][1] / stats["ends"]])
        history.append([*parameters, *result, stats["detections"]])
        return result - target

    # Analytic first estimate for an ideal well-mixed, always-visible sample.
    blink = np.clip(target[0] * target[1] / .75, .01, .35)
    bleach = np.clip((target[0] - blink - .09) / (1 - blink), .015, .70)
    # At this finite film size, microscopic parameter differences are smaller
    # than stochastic changes in the track graph. Use centered absolute steps.
    lower, upper = np.array([.005, .0]), np.array([.85, .55])

    def jacobian(x):
        columns = []
        for i in range(2):
            left, right = x.copy(), x.copy()
            left[i] = max(lower[i], x[i] - .019)
            right[i] = min(upper[i], x[i] + .019)
            columns.append((residual(right) - residual(left)) / (right[i] - left[i]))
        return np.column_stack(columns)

    fit = least_squares(residual, [bleach, blink], jac=jacobian,
                        bounds=(lower, upper), max_nfev=12, xtol=.004, gtol=1e-5)
    calibrated = replace(scene, bleach=float(fit.x[0]), blink=float(fit.x[1]))
    return calibrated, history
