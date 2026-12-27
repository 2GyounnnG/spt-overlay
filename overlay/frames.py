"""Operations on movie frames and their detected spots."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


def overlay_movie(movie, shift, *, background=0.0):
    """Return F[t] + F[t + shift] minus one copy of the background."""
    frames = np.asarray(movie, dtype=float)
    if frames.ndim != 3 or not 0 < shift < len(frames):
        raise ValueError("Use a (time, height, width) movie and 0 < shift < length.")
    return frames + np.roll(frames, -shift, axis=0) - background


def pad_noise(movie, extra_variance, *, rng):
    """Add independent Gaussian noise with the specified scalar or pixel variance."""
    movie = np.asarray(movie, dtype=float)
    variance = np.asarray(extra_variance, dtype=float)
    if not np.isfinite(variance).all() or (variance < 0).any():
        raise ValueError("Additional variance must be finite and nonnegative.")
    return movie + rng.standard_normal(movie.shape) * np.sqrt(variance)


def cut_seam(links, offsets, shift, *, cut_following=False):
    """Cut outgoing links across the cyclic seam, leaving detected spots intact.

    The positive shift follows the notation of :func:`overlay_movie`. Some
    archived membrane experiments also cut the next transition. Pass
    ``cut_following=True`` to reproduce that convention.
    """
    links = np.asarray(links).copy()
    offsets = np.asarray(offsets)
    frames = len(offsets) - 1
    if not 0 < shift < frames or offsets[0] != 0 or offsets[-1] != len(links):
        raise ValueError("Invalid shift or frame offsets.")
    seam = frames - shift
    last = seam + int(cut_following)
    links[offsets[seam - 1]:offsets[last]] = -1
    return links


@dataclass(frozen=True)
class SpotCounts:
    spots: int
    neighbours: int

    @property
    def mean(self):
        if self.spots <= 0:
            raise ValueError("Cannot compute neighbours per spot for an empty arm.")
        return self.neighbours / self.spots


def count_neighbours(frames, radius, *, inner=0.0, inclusive=False):
    """Count each unordered pair twice, with no periodic spatial boundary.

    The default half-open annulus matches the archived C++ count. For the
    archived nuclear padded count, use ``inclusive=True``.
    """
    if not np.isfinite([inner, radius]).all() or not 0 <= inner < radius:
        raise ValueError("Require finite radii with 0 <= inner < radius.")
    spots = pairs = 0
    for frame in frames:
        xy = np.asarray(frame, dtype=float).reshape(-1, 2)
        spots += len(xy)
        indices = cKDTree(xy).query_pairs(radius, output_type="ndarray")
        delta = xy[indices[:, 0]] - xy[indices[:, 1]]
        distance_squared = np.einsum("ij,ij->i", delta, delta)
        outer = distance_squared <= radius**2 if inclusive else distance_squared < radius**2
        pairs += int(np.count_nonzero(outer & (distance_squared >= inner**2)))
    return SpotCounts(spots, 2 * pairs)
