"""Matched padded scene 2 camera, isolated reference and two overlay methods."""
from datetime import datetime, timezone
import json
import time

import numpy as np

from generate import annotate, brightness, expand_parts, point_rows
from imaging import ROOT, PIXEL, camera_for
from main_fields import PAD, SIDE, WIDTH, field_seed, latent_fields
from analysis import Points, add_layers, ptr
from peak_rule import LIB, SIG2, kernel, merge, peak_positions

CAMERA = json.loads((ROOT / "camera.json").read_text())
WORK = 15
RING = np.array([.8, 2.])
DEADLINE = datetime(2026, 12, 27, 5, tzinfo=timezone.utc).timestamp()


def camera_tables(repeat, field):
    seed = field_seed("2", repeat, field)
    offsets, paths, identities, states, levels = latent_fields("2", seed)
    flux = brightness(seed + 141, identities, CAMERA["flux"])
    frames = len(offsets) - 1
    width, margin = WIDTH + 2 * PAD, PAD * PIXEL
    branches = {f"{name}{density}": [] for density in (1, 2)
                for name in ("low", "aperture", "iso")}
    sentinel = repeat == 2099 and field == 0
    with camera_for(width, width, CAMERA) as camera, camera_for(15, 15, CAMERA) as isolated:
        image, small = camera.image(), isolated.image()
        for frame in range(frames):
            if frame % 50 == 0 and time.time() >= DEADLINE:
                raise TimeoutError("Deadline")
            group = slice(offsets[frame], offsets[frame + 1])
            p, b, ids, s = paths[group], flux[group], identities[group], states[group]
            near = ((p.mean(axis=1) >= -PIXEL) & (p.mean(axis=1) < SIDE + PIXEL)).all(axis=1)
            near &= levels[ids] < 2 / 3
            iso, selected = isolated.isolated(p[near], b[near], ids[near], seed+302, frame, small)
            inside = ((iso[:, :2] >= 0) & (iso[:, :2] < SIDE)).all(axis=1)
            solo_ids, solo_states = ids[near][selected][inside], s[near][selected][inside]
            solo = point_rows(iso[inside], frame, solo_ids, -1, solo_states)
            for density in (1, 2):
                cut = density / 3
                keep = levels[ids] < cut
                translated = p[keep] + margin
                camera.render(translated, b[keep], seed+201, frame, image)
                hits = camera.detect(image, 9)
                if sentinel and frame % 100 == 0:
                    np.testing.assert_array_equal(camera.detect(image), hits[hits[:, 3] >= WORK])
                xy = hits[:, :2] - margin
                hits = hits[((xy >= 0) & (xy < SIDE)).all(axis=1)]
                rows = annotate(hits, frame, translated, b[keep], ids[keep], s[keep], CAMERA["sigma"])
                rows["x_um"] -= margin
                rows["y_um"] -= margin
                work = hits[:, 3] >= WORK
                branches[f"aperture{density}"].append(rows[work])
                rows["bright"] = hits[:, 3]
                branches[f"low{density}"].append(rows)
                branches[f"iso{density}"].append(solo[levels[solo_ids] < cut])
    return {key: Points(expand_parts(pieces), frames) for key, pieces in branches.items()}


def stack(table, shift):
    stacked, layers, _ = add_layers([table, table], (0, shift))
    focal = table.rows[table.rows["frame"] == shift]
    order = np.argsort(np.r_[stacked.rows["frame"], focal["frame"]], kind="stable")
    return (Points(np.r_[stacked.rows, focal][order], table.frames),
            np.r_[layers, np.zeros(len(focal), np.uint8)][order])


def combine_peaks(stacked, layers):
    """SP8j's new LoG rule with its observed detector response, in µm."""
    rows, film = stacked.rows, stacked.film()
    radius, survival = np.array([0., .8]), np.zeros(2)
    partner = np.full(len(rows), -1, np.int32)
    LIB.merge_partners(ptr(film.xy), ptr(film.offsets), film.n_frames, ptr(layers),
                       True, ptr(radius), ptr(survival), 2, 1793, ptr(partner))
    source = np.flatnonzero(partner > np.arange(len(partner)))
    other = partner[source]
    q = rows["bright"]
    brighter = q[source] >= q[other]
    a, b = np.where(brighter, source, other), np.where(brighter, other, source)
    delta = film.xy[b] - film.xy[a]
    distance = np.linalg.norm(delta, axis=1)
    ratio = q[b] / q[a]
    t1, t2, h2 = peak_positions(distance, ratio)
    h1 = q[a] * (kernel(t1*t1) + ratio*kernel((t1-distance)**2))
    h2 *= q[a]
    kept = q >= WORK
    kept[a], kept[b] = h1 >= WORK, np.isfinite(t2) & (h2 >= WORK)
    result = rows.copy()
    result["bright"][a], result["bright"][b] = h1, h2
    unit = delta / np.maximum(distance, 1.e-12)[:, None]
    p1, p2 = film.xy[a] + t1[:, None]*unit, film.xy[a] + t2[:, None]*unit
    for axis, label in enumerate(("x_um", "y_um")):
        result[label][a], result[label][b] = p1[:, axis], p2[:, axis]
    for target, t, competitor in ((a, t1, b), (b, t2, a)):
        w1 = q[a] * np.exp(-t*t/(2*SIG2))
        w2 = q[b] * np.exp(-(t-distance)**2/(2*SIG2))
        main = np.where(w1 >= w2, a, b)
        alternate = np.where(w1 >= w2, b, a)
        result["true_id"][target] = rows["true_id"][main]
        result["state"][target] = rows["state"][main]
        unresolved = ~kept[competitor] & (np.minimum(w1, w2) >= .1*np.maximum(w1, w2))
        known = rows["true_id2"][main]
        result["true_id2"][target] = np.where(unresolved & (known < 0),
                                              rows["true_id"][alternate], known)
    return Points(result[kept], stacked.frames)


def overlay(table, use_old):
    shift = table.frames // 3
    if use_old:
        stacked, layers, _ = add_layers([table, table], (0, shift))
        return merge(stacked, layers, None, "peak", 0)
    return combine_peaks(*stack(table, shift))
