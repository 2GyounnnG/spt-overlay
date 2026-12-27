"""Weighted fits of the project's two-state radial step likelihood."""

from dataclasses import dataclass
import ctypes
from functools import lru_cache
import os

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import t

from .weights import prediction_weights, three_term_weights, two_term_weights


@dataclass(frozen=True)
class FitStatus:
    converged: bool
    is_maximum: bool
    at_boundary: bool
    message: str

    @property
    def usable(self):
        return self.converged and self.is_maximum and not self.at_boundary


@dataclass(frozen=True)
class Fit:
    parameters: np.ndarray
    estimates: np.ndarray
    status: FitStatus


@lru_cache(maxsize=1)
def _native(path):
    library = ctypes.CDLL(path)
    step = library.estep
    step.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
                     ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    step.restype = None
    return step


class Steps:
    """A collection of individual tracks represented by squared jump lengths."""

    def __init__(self, tracks):
        arrays = [np.array(track, dtype=np.float32, copy=True) for track in tracks]
        if any(y.ndim != 1 or not np.isfinite(y).all() or np.any(y < 0) for y in arrays):
            raise ValueError("Each track must contain finite, nonnegative squared jumps.")
        self.tracks = tuple(y for y in arrays if len(y))
        self.values = np.concatenate(self.tracks) if self.tracks else np.empty(0, np.float32)
        self.offsets = np.r_[0, np.cumsum([len(y) for y in self.tracks])].astype(np.uint32)
        lengths = np.diff(self.offsets)
        self.groups = tuple(np.stack([y for y in self.tracks if len(y) == size])
                            for size in np.unique(lengths))

    def score(self, theta):
        variance = np.exp(theta[:2])
        p, q = expit(theta[2:])
        transition = np.array([[1 - p, p], [q, 1 - q]])
        sums = np.zeros(9)
        if path := os.environ.get("SPT_OVERLAY_KERNEL"):
            _native(path)(self.offsets.ctypes.data, self.values.ctypes.data, len(self.tracks),
                          variance.ctypes.data, transition.ctypes.data, sums.ctypes.data)
        else:
            for group in self.groups:
                sums += _forward_backward(group, variance, transition)
        g = [sums[6] / variance[0] - sums[4], sums[7] / variance[1] - sums[5],
             sums[1] - p * (sums[0] + sums[1]), sums[2] - q * (sums[2] + sums[3])]
        return sums[8], np.asarray(g)


def _forward_backward(group, variance, transition):
    """NumPy implementation of the C++ forward/backward sufficient statistics."""
    energy = group[:, :, None] * (0.5 / variance)
    emissions = np.exp(-energy) * (0.5 / variance)
    forward = np.empty_like(emissions)
    scale = np.empty(emissions.shape[:2])
    probability = np.full((len(group), 2), 0.5)
    for index in range(group.shape[1]):
        probability = probability * emissions[:, index]
        scale[:, index] = probability.sum(axis=1)
        forward[:, index] = probability / scale[:, index, None]
        probability = forward[:, index] @ transition

    backwards = np.ones_like(probability)
    transitions = np.zeros((2, 2))
    occupations = np.zeros(2)
    squared = np.zeros(2)
    for index in range(group.shape[1] - 1, -1, -1):
        posterior = forward[:, index] * backwards
        occupations += posterior.sum(axis=0)
        squared += (posterior * (0.5 * group[:, index, None])).sum(axis=0)
        if index:
            factor = emissions[:, index] * backwards / scale[:, index, None]
            transitions += transition * (forward[:, index - 1].T @ factor)
            backwards = factor @ transition.T
    return np.r_[transitions.ravel(), occupations, squared, np.log(scale).sum()]


def fit_weighted(arms, weights, *, dt, localisation_error, start=None, maxiter=200):
    """Fit a sum of per-track log likelihoods; return fit diagnostics.

    ``is_maximum`` checks local curvature, not global optimality. The states
    are ordered by variance on output. Rates are continuous-time equivalents
    of the fitted transition matrix. This model does not correct motion blur.
    """
    arms = tuple(arms)
    weights = np.asarray(weights, dtype=float)
    if len(arms) != len(weights) or not arms or not np.isfinite(weights).all():
        raise ValueError("Supply one finite weight per arm.")
    if dt <= 0 or localisation_error < 0 or not np.isfinite([dt, localisation_error]).all():
        raise ValueError("Invalid frame time or localisation error.")
    nonzero = [(arm, w) for arm, w in zip(arms, weights) if w]
    if not nonzero or any(not len(arm.values) for arm, _ in nonzero):
        raise ValueError("Every nonzero arm needs observed jumps.")
    positive = [arm.values for arm, w in nonzero if w > 0]
    if not positive:
        raise ValueError("The fit needs at least one positive arm.")
    floor = 2 * localisation_error**2 + 1e-8
    values = np.concatenate(positive)
    upper = max(10 * float(np.max(values)), 100 * floor)
    bounds = np.array([[np.log(floor), np.log(upper)]] * 2 + [[-12., -1e-5]] * 2)
    normalizer = sum(abs(w) * len(arm.values) for arm, w in nonzero)
    if start is None:
        variances = np.maximum(np.quantile(values, [.25, .75]) / 2, floor + 1e-6)
        start = np.r_[np.log(variances), -3.5, -3.5]

    def objective(theta):
        scores = [arm.score(theta) for arm, _ in nonzero]
        value = sum(w * score[0] for (_, w), score in zip(nonzero, scores))
        gradient = sum(w * score[1] for (_, w), score in zip(nonzero, scores))
        return -value / normalizer, -gradient / normalizer

    result = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": maxiter, "gtol": 1e-8, "ftol": 1e-13})
    theta = result.x
    near_bound = np.any(np.abs(theta[:, None] - bounds) <= 1e-6, axis=1)
    increments = 1e-4 * np.eye(4)
    hessian = np.column_stack([(objective(theta + h)[1] - objective(theta - h)[1])
                               / 2e-4 for h in increments])
    free = ~near_bound
    curvature = ((hessian + hessian.T) / 2)[np.ix_(free, free)]
    is_maximum = bool(curvature.size and np.isfinite(curvature).all()
                      and min(np.linalg.eigvalsh(curvature)) > 0)
    if theta[0] > theta[1]:
        theta = theta[[1, 0, 3, 2]]
    variance = np.exp(theta[:2])
    p, q = expit(theta[2:])
    rate = -np.log1p(-p - q) / dt
    estimates = np.array([rate * p / (p + q), rate * q / (p + q),
                          (variance[1] - 2 * localisation_error**2) / (2 * dt),
                          q / (p + q)])
    status = FitStatus(bool(result.success and np.isfinite(result.fun)),
                       is_maximum, bool(near_bound.any()), str(result.message))
    return Fit(theta, estimates, status)


def fit_two_terms(movie, overlay, counts, **options):
    """Fit equation (2) with the movie and overlay spot counts."""
    return fit_weighted((movie, overlay), two_term_weights(*counts), **options)


def fit_three_terms(recorded, padded, overlay, counts, **options):
    """Fit equation (3) with the recorded, padded and overlay spot counts."""
    return fit_weighted((recorded, padded, overlay), three_term_weights(*counts), **options)


def predict(movie, overlay, counts, target_neighbours, **options):
    """Fit at a requested density; the weights warn if it is extrapolation."""
    return fit_weighted((movie, overlay), prediction_weights(*counts, target_neighbours), **options)


def fraction_within_quarter(original, corrected, status):
    """Return the success fraction; an unusable fit fails for every reading."""
    original, corrected = np.asarray(original), np.asarray(corrected)
    if original.shape != corrected.shape or len(original) != len(status) or not original.size:
        raise ValueError("Need matching estimate arrays and one status per fit.")
    success = np.isfinite(corrected) & (np.abs(corrected) <= 0.25 * np.abs(original))
    return np.mean([row & fit_status.usable for row, fit_status in zip(success, status)])


def leave_one_error(blocks, estimate):
    """95% jackknife half-width; ``estimate`` must recompute counts and fit.

    Each block contains aligned data for the arms. The callback receives the
    retained blocks, and returns estimates on the scale used for inference.
    """
    blocks = tuple(blocks)
    n = len(blocks)
    if n < 2:
        raise ValueError("At least two blocks are needed for a jackknife.")
    replicates = np.array([estimate(blocks[:i] + blocks[i + 1:]) for i in range(n)])
    if not np.isfinite(replicates).all():
        raise ValueError("A leave-one-block estimate was not finite.")
    return t.ppf(.975, n - 1) * np.sqrt((n - 1) * np.var(replicates, axis=0))
