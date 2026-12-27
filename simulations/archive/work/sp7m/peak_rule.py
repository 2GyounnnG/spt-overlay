"""LoG peak relocation for cross-layer detections."""
import json
from functools import lru_cache

import numpy as np

from analysis import Points, LIB, ptr
from imaging import PIXEL, ROOT, camera_for

CONFIG = json.loads((ROOT / "camera.json").read_text())
SIG2 = CONFIG["sigma"]**2 + PIXEL**2/12
S2 = (.25/np.sqrt(2))**2 + SIG2
QUALITY_MIN = 15.
SEARCH = np.linspace(-.1, .9, 501)
PAIR_RADIUS = np.array([0., .8])
PAIR_ALL = np.array([0., 0.])


def kernel(distance2):
    u = distance2/(2*S2)
    return (1-u)*np.exp(-u)


@lru_cache(maxsize=1)
def quality_scale():
    """Measure response and aperture-flux conversion without camera noise."""
    cfg = dict(CONFIG, noise=1e-6, gain_adu=0.)
    rng = np.random.default_rng(1)
    quality, brightness = [], []
    with camera_for(31, 31, cfg) as camera:
        image = camera.image()
        for frame in range(400):
            xy = (15+rng.random(2))*PIXEL
            camera.render(np.repeat(xy[None, None], 5, 1), np.array([1000.]), 1, frame, image)
            hits = camera.detect(image)
            hit = hits[np.argmax(hits[:, 3])]
            quality.append(hit[3]/1000)
            brightness.append(hit[2]/1000)
    return np.mean(quality), np.mean(brightness)


def peak_positions(distance, ratio):
    """Pick the response maxima closest to each source on the 2 nm grid."""
    first, second, second_height = (np.empty(len(distance)) for _ in range(3))
    kernel_left = kernel(SEARCH**2)
    for start in range(0, len(distance), 4096):
        sl = slice(start, start+4096)
        response = kernel_left + ratio[sl, None]*kernel((SEARCH-distance[sl, None])**2)
        peaks = (response[:, 1:-1] > response[:, :-2]) & (response[:, 1:-1] >= response[:, 2:])
        candidates = SEARCH[1:-1]
        index = np.arange(len(response))
        primary = np.argmin(np.where(peaks, np.abs(candidates), np.inf), axis=1)
        if not np.all(peaks[index, primary]):
            raise ArithmeticError("LoG pair has no local maximum in the peak search window")
        first[sl] = candidates[primary]
        peaks[index, primary] = False
        secondary = np.argmin(np.where(peaks, np.abs(candidates-distance[sl, None]), np.inf), axis=1)
        has_secondary = peaks[index, secondary]
        second[sl] = np.where(has_secondary, candidates[secondary], np.nan)
        second_height[sl] = np.where(has_secondary, response[index, secondary+1], 0.)
    return first, second, second_height


def merge(stacked, layers, curve, rule, seed, intensity=None):
    if rule == "none":
        return stacked
    rows, film = stacked.rows, stacked.film()
    if intensity is None:
        intensity = rows["bright"]
    radius, survival = curve if rule in ("old", "winshift", "random") else (PAIR_RADIUS, PAIR_ALL)
    partner = np.full(len(rows), -1, np.int32)
    LIB.merge_partners(ptr(film.xy), ptr(film.offsets), film.n_frames, ptr(layers), True,
                       ptr(radius), ptr(survival), len(radius), seed, ptr(partner))
    a = np.flatnonzero(partner > np.arange(len(rows)))
    b = partner[a]
    brighter = intensity[a] >= intensity[b]
    winner, loser = np.where(brighter, a, b), np.where(brighter, b, a)
    delta = film.xy[loser]-film.xy[winner]
    distance = np.sqrt((delta**2).sum(axis=1))
    # Old and random-winner rules both use observed flux for legacy identity
    # annotation. For simulated fluxes, both the peaks and labels use that flux.
    light = rows["bright"] if rule == "random" else intensity
    ratio = light[loser]/np.maximum(light[winner], 1e-9)
    keep = np.ones(len(rows), bool)
    result = rows.copy()
    two = np.zeros(len(winner), bool)
    if rule in ("peak", "winshift", "jitter"):
        t1, t2, q2 = peak_positions(distance, ratio)
        if rule == "winshift":
            t1 = np.where(np.isfinite(t2), 0., t1)
        else:
            qper, bfrac = quality_scale()
            two = np.isfinite(t2) & (q2*(light[winner]/bfrac*qper) >= QUALITY_MIN)
        unit = delta/np.maximum(distance, 1.e-9)[:, None]
        for axis, key in enumerate(("x_um", "y_um")):
            result[key][winner] = film.xy[winner, axis]+t1*unit[:, axis]
            result[key][loser[two]] = film.xy[winner[two], axis]+t2[two]*unit[two, axis]
    keep[loser[~two]] = False
    secondary = (~two & (ratio*np.exp(-distance**2/(2*SIG2)) >= .1)
                 & (rows["true_id2"][winner] < 0))
    result["true_id2"][winner[secondary]] = rows["true_id"][loser[secondary]]
    return Points(result[keep], stacked.frames)
