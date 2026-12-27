"""Vectorize fastSPT 16.1's two-state PDF model, keeping its quadrature."""
from functools import lru_cache
import numpy as np
from scipy.special import erfc


@lru_cache(maxsize=16)
def grid(bins, fine, lags, dt):
    fine = np.asarray(fine)
    bins = np.asarray(bins)
    radius = fine + fine[1] / 2
    centers = bins + bins[1] / 2
    starts = np.asarray([np.argmin(np.abs(radius - center)) for center in centers])
    denominator = np.diff(np.r_[starts, len(radius)])
    if not np.all(denominator > 0):
        raise ValueError("fastSPT bin has no fine-grid samples")
    return radius[None, :], radius[None, :]**2, starts, denominator, np.arange(1, lags + 1)[:, None]*dt


def axial_integral(dt, diffusion, depth):
    half = depth / 2
    z = np.linspace(-half, half, 200)
    scale = np.sqrt(4 * diffusion * dt)
    accumulated = np.ones((len(dt), len(z)))
    active = np.ones(accumulated.shape, dtype=bool)
    order = 0
    while active.any():
        extent = (2*order+1)*half
        value = (-1)**order * (erfc((extent-z)/scale) + erfc((extent+z)/scale))
        accumulated -= np.where(active, value, 0.)
        active &= np.abs(value) > 1e-10
        order += 1
    return np.sum(accumulated * (depth/200), axis=1, keepdims=True) / depth


def two_state_pdf(guess, jump_prob, fine, bins, dt, depth, noise, model, a, b,
                  fit2states=True, useZcorr=True, verbose=False):
    if model != 1 or not fit2states or verbose:
        raise ValueError("Vectorized fastSPT routine requires the two-state PDF")
    df, db, bound = guess
    radius, squared, starts, widths, time = grid(tuple(bins), tuple(fine), len(jump_prob), dt)
    free_var = df*time + noise**2
    bound_var = db*time + noise**2
    axial = axial_integral(time, df, depth + a*df**.5 + b) if useZcorr else 1.
    value = (axial*(1-bound)*radius/(2*free_var)*np.exp(-squared/(4*free_var))
             + bound*radius/(2*bound_var)*np.exp(-squared/(4*bound_var)))
    result = np.add.reduceat(value, starts, axis=1) / widths
    return result / np.sum(result, axis=1, keepdims=True)
