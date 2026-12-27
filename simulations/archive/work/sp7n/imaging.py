"""Drive the independent C++ optical simulation and MTT detector."""
import ctypes as ct
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "lib"))
from twin import D, I, LIB, P, Film, Scene, ptr

OPTICS = ct.CDLL(str(ROOT / "optics.dylib"))
OPTICS.render_reference.argtypes = [P, I, D, D, D, P, I]
OPTICS.render_reference.restype = None
OPTICS.image_movie.argtypes = [I, I, P, P, ct.c_uint64, P, P, P, P, P,
                               I, I, P, P, P, I, P, P]
OPTICS.image_movie.restype = I
LIB.make_optical_movie.argtypes = [P, I, I, ct.c_uint64, D, D, I]
LIB.make_optical_movie.restype = P
LIB.make_condition_movie.argtypes = [P, I, I, ct.c_uint64, D, D, I, D, D, D]
LIB.make_condition_movie.restype = P
LIB.take_optical_movie.argtypes = [P, P, P, P, P]
LIB.take_optical_movie.restype = None

PIXEL = .16
SIGMA = 1.35 * .55 * .664 / (1.49 * 1.17 * 2)
WINDOW = 9
BACKGROUND = 4.
READ_NOISE = 1.
THRESHOLD = chi2.isf(10**-6.25, 1)
CONFIG = np.array([SIGMA/PIXEL, BACKGROUND, READ_NOISE, WINDOW, SIGMA/PIXEL, THRESHOLD])
QUANTILES = ndtri((np.arange(65536)+.5)/65536).astype(np.float32)
SCENE = Scene(**json.loads((ROOT / "ctcf_scene.json").read_text()))
SCENE = replace(SCENE, density=3*SCENE.density)
# Pad the physical field by a full GLRT margin so the analysed area retains
# the original side length and no boundary detection windows are truncated.
SIDE = int(np.ceil(SCENE.side/PIXEL)) + WINDOW + 2
MARGIN = (SIDE*PIXEL-SCENE.side)/2
VAR_LOG = np.log1p(.3**2)
NONE = np.iinfo(np.uint64).max
LAYER_STEP = np.uint64(1 << 52)


@dataclass
class Emitters:
    pulse: np.ndarray
    offsets: np.ndarray
    ids: np.ndarray
    state: np.ndarray
    photons: np.ndarray

    @property
    def n_frames(self):
        return len(self.offsets)-1

    @property
    def frame(self):
        return np.repeat(np.arange(self.n_frames, dtype=np.int32), np.diff(self.offsets))

    def select(self, mask):
        prefix = np.r_[0, np.cumsum(mask, dtype=np.int32)].astype(np.int32)
        return Emitters(self.pulse[mask], prefix[self.offsets], self.ids[mask],
                        self.state[mask], self.photons[mask])


@dataclass
class Spots:
    film: Film
    other_id: np.ndarray
    bright: np.ndarray
    layer: np.ndarray

    def select(self, mask):
        f = self.film
        prefix = np.r_[0, np.cumsum(mask, dtype=np.int32)].astype(np.int32)
        return Spots(Film(f.xy[mask], prefix[f.offsets], f.identity[mask], f.states[mask],
                          f.side, False), self.other_id[mask], self.bright[mask], self.layer[mask])

    def save(self, path, field):
        f = self.film
        assert f.identity.dtype == self.other_id.dtype == np.uint64
        with path.open("wb") as stream:
            np.savez(stream, field=np.full(len(f.xy), field, dtype=np.int32), frame=f.frame,
                     x_um=f.xy[:, 0], y_um=f.xy[:, 1], bright=self.bright,
                     true_id=f.identity.view(np.int64), true_id2=self.other_id.view(np.int64),
                     state=f.states.view(np.int8), layer=self.layer, n_frames=f.n_frames)

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            n = int(z["n_frames"])
            offsets = np.r_[0, np.cumsum(np.bincount(z["frame"], minlength=n))].astype(np.int32)
            f = Film(np.column_stack([z["x_um"], z["y_um"]]), offsets,
                     z["true_id"].view(np.uint64), z["state"].view(np.uint8), SCENE.side, False)
            return cls(f, z["true_id2"].view(np.uint64), z["bright"], z["layer"])


def lognormal(rng, n):
    return rng.lognormal(-VAR_LOG/2, np.sqrt(VAR_LOG), n)


def emitters(n_frames, seed, group, photons, patch, density=1, scenario="patch", condition=None):
    region = SCENE.side if patch is not None or scenario == "transient" else 0.
    side = SCENE.side + 4
    adjustment = ((1+2*4*1.75**2/side**2)/(1+2*4*1.75**2/SCENE.side**2)
                  if patch is not None else 1.)
    s = SCENE
    free_brightness = {"dark15": .85, "dark30": .70, "bright30": 1.30}.get(scenario)
    pulse_time = 0. if free_brightness is not None else s.pulse
    if condition is not None:
        s = replace(s, df=condition["D_free"], koff=condition["k_off"],
                    fraction=condition["k_on"]/(condition["k_on"]+condition["k_off"]))
        pulse_time = condition["pulse_ms"]/1000
        free_brightness = condition["free_brightness"]
        region = SCENE.side
    param = np.array([s.dt, pulse_time, s.db, s.df, s.noise, s.fraction, s.koff, side,
                      s.density*density*adjustment, s.bleach, s.blink, s.tail, s.recover,
                      s.tail4, s.tail9, s.height, s.depth, s.dark_bleach])
    mode = {"decay": 3, "transient": 7}.get(scenario, 0)
    if condition is None:
        movie = LIB.make_optical_movie(ptr(param), n_frames, 100, seed, region, patch or 0, mode)
    else:
        movie = LIB.make_condition_movie(ptr(param), n_frames, 100, seed, region, patch or 0,
                                         int(condition["patches"]), condition["decay_to"],
                                         condition["burst_share"], condition["burst_sd_um"])
    n = LIB.movie_size(movie)
    pulse = np.empty((n, 5, 2))
    offsets = np.empty(n_frames+1, np.int32)
    ids = np.empty(n, np.uint64)
    state = np.empty(n, np.uint8)
    LIB.take_optical_movie(movie, ptr(pulse), ptr(offsets), ptr(ids), ptr(state))
    rng = np.random.default_rng([seed, 49])
    track_brightness = lognormal(rng, int(ids.max())+1 if n else 0)[ids]
    sigma2 = np.log1p(.6**2) if scenario == "flicker" else VAR_LOG
    if condition is not None:
        sigma2 = np.log1p(condition["flicker_cv"]**2)
    brightness = photons*track_brightness*rng.lognormal(-sigma2/2, np.sqrt(sigma2), n)
    if free_brightness is not None:
        brightness[state == 1] *= free_brightness
    pair_fraction = .10 if scenario == "pairs" else 0.
    if condition is not None:
        pair_fraction = condition["hidden_pair_share"]
    if pair_fraction:
        # Replace half of the paired share with co-moving companions of the
        # other half, at 0.08 µm separation.
        count = int(ids.max())+1 if n else 0
        draw = rng.random(count)[ids]
        targets = (draw >= pair_fraction/2) & (draw < pair_fraction)
        direction = rng.uniform(0., 2*np.pi, count)[ids[targets]]
        delta = .08*np.column_stack([np.cos(direction), np.sin(direction)])
        donor_bright = photons*lognormal(rng, count)[ids[targets]]*lognormal(rng, targets.sum())
        keep = draw >= pair_fraction/2
        frames = np.repeat(np.arange(n_frames), np.diff(offsets))
        frames = np.r_[frames[keep], frames[targets]]
        order = np.argsort(frames, kind="stable")
        offsets = np.r_[0, np.cumsum(np.bincount(frames, minlength=n_frames))].astype(np.int32)
        pulse = np.concatenate([pulse[keep], pulse[targets]+delta[:, None, :]])[order]
        ids = np.r_[ids[keep], ids[targets]+np.uint64(count)][order]
        state = np.r_[state[keep], state[targets]][order]
        brightness = np.r_[brightness[keep], donor_bright][order]
    pulse -= (side-SCENE.side)/2
    # Keep emitters in the optical padding so light and neighbors leaking
    # across the analysis boundary are represented.
    xy = pulse.mean(axis=1)
    keep = np.all((xy >= -MARGIN-5*SIGMA) & (xy < SCENE.side+MARGIN+5*SIGMA), axis=1)
    ids += np.uint64(group << 36)
    return Emitters(pulse, offsets, ids, state, brightness).select(keep)


def combine(parts):
    frames = np.concatenate([e.frame for e in parts])
    order = np.argsort(frames, kind="stable")
    return Emitters(np.concatenate([e.pulse for e in parts])[order],
                    np.sum([e.offsets for e in parts], axis=0, dtype=np.int32),
                    np.concatenate([e.ids for e in parts])[order],
                    np.concatenate([e.state for e in parts])[order],
                    np.concatenate([e.photons for e in parts])[order])


def synthetic(pulse, photons, n_frames=None):
    pulse = np.ascontiguousarray(pulse, dtype=float)
    frames, n = pulse.shape[:2]
    if n_frames is not None and n_frames != frames:
        raise ValueError("Frame count differs")
    return Emitters(pulse.reshape(-1, 5, 2), np.arange(frames+1, dtype=np.int32)*n,
                    np.tile(np.arange(n, dtype=np.uint64), frames),
                    np.zeros(n*frames, np.uint8), np.broadcast_to(photons, (frames, n)).copy().ravel())


def detect(source, seed, mode=0, shift=0, base=None, side=SIDE, margin=MARGIN, crop=True):
    pulses = (source.pulse+margin)/PIXEL
    base_det = None
    if base is not None:
        base_det = np.column_stack([(base.film.xy+margin)/PIXEL, base.bright])
    offsets = np.empty(source.n_frames+1, np.int32)
    capacity = max(500, (mode+2)*len(pulses)+source.n_frames//15)
    times = np.zeros(3)
    started = time.process_time()
    while True:
        out = np.empty((capacity, 3))
        first = np.empty(capacity, np.int32)
        second = np.empty(capacity, np.int32)
        n = OPTICS.image_movie(source.n_frames, side, ptr(CONFIG), ptr(QUANTILES), seed,
                               ptr(pulses), ptr(source.photons), ptr(source.offsets),
                               ptr(base.film.offsets) if base is not None else None,
                               ptr(base_det) if base is not None else None, shift, mode,
                               ptr(out), ptr(first), ptr(second), capacity, ptr(offsets), ptr(times))
        if n >= 0:
            break
        capacity *= 2
    first, second = first[:n], second[:n]
    identity = np.full(n, NONE, np.uint64)
    other_id = identity.copy()
    state = np.full(n, 255, np.uint8)
    valid = first >= 0
    identity[valid] = source.ids[first[valid]//2] + LAYER_STEP*(first[valid] % 2).astype(np.uint64)
    state[valid] = source.state[first[valid]//2]
    valid = second >= 0
    other_id[valid] = source.ids[second[valid]//2] + LAYER_STEP*(second[valid] % 2).astype(np.uint64)
    xy = out[:n, :2].copy()*PIXEL-margin
    film = Film(xy, offsets, identity, state, SCENE.side, False)
    spots = Spots(film, other_id, out[:n, 2].copy(), np.zeros(n, np.uint8))
    if crop:
        spots = spots.select(np.all((xy >= 0) & (xy < SCENE.side), axis=1))
    return spots, dict(render=times[0], detect=times[1], assign=times[2],
                       total=time.process_time()-started)


def isolated(source, seed):
    xy = source.pulse.mean(axis=1)
    indices = np.flatnonzero(np.all((xy >= 0) & (xy < SCENE.side), axis=1))
    # Preserve true subpixel phase when putting each image on its own tile.
    center = (np.floor((xy[indices]+MARGIN)/PIXEL) - 7)*PIXEL-MARGIN
    pulse = source.pulse[indices]-center[:, None, :]
    stacked = Emitters(pulse, np.arange(len(indices)+1, dtype=np.int32), source.ids[indices],
                       source.state[indices], source.photons[indices])
    found, times = detect(stacked, seed, side=15, margin=0., crop=False)
    valid = found.film.identity != NONE
    tiles = found.film.frame[valid]
    frame = source.frame[indices[tiles]]
    offsets = np.r_[0, np.cumsum(np.bincount(frame, minlength=source.n_frames))].astype(np.int32)
    f = Film(found.film.xy[valid]+center[tiles], offsets, found.film.identity[valid],
             found.film.states[valid], SCENE.side, False)
    return Spots(f, found.other_id[valid], found.bright[valid], found.layer[valid]), times


def render_check():
    fixture = np.loadtxt(ROOT / "render_test.csv", delimiter=",", skiprows=1)
    image = np.empty((32, 32))
    OPTICS.render_reference(ptr(image), 32, .1295, .13, 10., ptr(fixture), len(fixture))
    np.savez(ROOT / "render_test.npz", image=image)
    edges = np.arange(33)*.1295
    reference = np.full((32, 32), 10.)
    for x, y, n in fixture:
        reference += n*np.outer(np.diff(ndtr((edges-y)/.13)),
                                np.diff(ndtr((edges-x)/.13)))
    return np.max(np.abs(image/reference-1))
