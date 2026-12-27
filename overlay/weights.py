"""Signed likelihood coefficients and their normalisation per detected spot."""

import warnings

import numpy as np


def extrapolation_step(neighbours, padded_neighbours, overlay_neighbours):
    """Return n_target / (n_overlay - n_padded), for equation (1) or (3)."""
    means = np.asarray([neighbours, padded_neighbours, overlay_neighbours])
    if not np.isfinite(means).all() or np.any(means < 0) or means[2] <= means[1]:
        raise ValueError("Overlay must strictly increase finite, nonnegative neighbour counts.")
    return float(means[0] / (means[2] - means[1]))


def two_term_weights(movie, overlay):
    """Equation (2), in movie, overlay order."""
    c = extrapolation_step(movie.mean, movie.mean, overlay.mean)
    return (1 + c) / movie.spots, -c / overlay.spots


def three_term_weights(recorded, padded, overlay):
    """Equation (3), in recorded, padded, overlay order."""
    c = extrapolation_step(recorded.mean, padded.mean, overlay.mean)
    return 1 / recorded.spots, c / padded.spots, -c / overlay.spots


def prediction_weights(movie, overlay, target_neighbours):
    """Coefficients for prediction at the requested neighbours per spot."""
    extrapolation_step(movie.mean, movie.mean, overlay.mean)
    if not np.isfinite(target_neighbours) or target_neighbours < 0:
        raise ValueError("The target count must be finite and nonnegative.")
    fraction = (target_neighbours - movie.mean) / (overlay.mean - movie.mean)
    if not 0 <= fraction <= 1:
        warnings.warn(f"Prediction is an extrapolation (lambda={fraction:.3g}).",
                      RuntimeWarning, stacklevel=2)
    return (1 - fraction) / movie.spots, fraction / overlay.spots
