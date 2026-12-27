"""Generate resumable image and matched isolated detections for SP5M."""
import json
import os
import time

import numpy as np

from generate import (FIELDS, FRAMES, SCENE, SEED, SIDE, WIDTH, ROOT,
                      annotate, brightness, geometry, point_rows, simulate, write_fields)
from imaging import PIXEL, camera_for, power_check, write_json

PAD = 8
DENSITY_MULTIPLIER = 2.8
CENTER = np.array([[-.29, -.22], [.19, -.26], [-.13, .23], [.32, .16]])
SCENES = {"2": 24, **dict.fromkeys(("1", "2b", "3", "4d15", "4d30", "4b30",
                                    "5", "7", "8", "10"), 5)}
BRIGHTNESS = {"4d15": .85, "4d30": .70, "4b30": 1.30}


def cell_dir(scene, repeat):
    return ROOT / "checkpoints" / f"s{scene}_{repeat:02d}"


def crop(rows, shift=0.):
    rows["x_um"] -= shift
    rows["y_um"] -= shift
    return rows[(rows["x_um"] >= 0) & (rows["x_um"] < SIDE)
                & (rows["y_um"] >= 0) & (rows["y_um"] < SIDE)]


def latent_fields(scene, seed):
    patch = None if scene == "1" else .15
    # Paired descendants count toward the density, rather than adding density
    # to the other scenes. 1/19 of parents yields one tenth in pairs.
    pairing = 19/20 if scene == "10" else 1.
    density = SCENE.density * 3 * DENSITY_MULTIPLIER * pairing
    offsets, paths, ids, states = simulate(FRAMES, seed, density, patch, scene in BRIGHTNESS)
    frames = np.repeat(np.arange(FRAMES), np.diff(offsets))
    n = int(ids.max()) + 1
    rng = np.random.default_rng(seed + 139)
    level = rng.random(n)
    scenario_rng = np.random.default_rng(seed + 499)
    first = np.full(n, FRAMES, dtype=int)
    np.minimum.at(first, ids, frames)
    if scene == "3":
        retain = scenario_rng.random(n) < 1 - (2/3)*first/(FRAMES-1)
        keep = retain[ids]
        paths, ids, states, frames = paths[keep], ids[keep], states[keep], frames[keep]
    if scene == "7":
        existing, first_row = np.unique(ids, return_index=True)
        # As in the earlier point simulator, shift complete trajectories
        # born in a burst to one transient center, preserving their jumps.
        centers = scenario_rng.uniform(.15, .85, (1 + FRAMES//16, 2))*SIDE
        target = centers[first[existing]//16] + scenario_rng.normal(0, .75, (len(existing), 2))
        selected = scenario_rng.random(len(existing)) < .15
        displacement = np.zeros((n, 2))
        displacement[existing[selected]] = target[selected] - paths[first_row[selected], 0]
        paths += displacement[ids, None, :]
    if scene == "10":
        keep = scenario_rng.random(n)[ids] < 1/19
        angle = scenario_rng.uniform(0, 2*np.pi, n)
        delta = .06*np.column_stack((np.cos(angle), np.sin(angle)))
        paths = np.concatenate((paths, paths[keep] + delta[ids[keep], None, :]))
        level = np.r_[level, level]
        ids, states, frames = np.r_[ids, ids[keep] + n], np.r_[states, states[keep]], np.r_[frames, frames[keep]]
        order = np.argsort(frames, kind="stable")
        paths, ids, states, frames = paths[order], ids[order], states[order], frames[order]
    offsets = np.r_[0, np.cumsum(np.bincount(frames, minlength=FRAMES))]
    return offsets, paths, ids, states, level


def field_seed(scene, repeat, field):
    scode = 2 if scene in ("2", "2b") else list(SCENES).index(scene) + 100
    return SEED + 10_000_019*repeat + 100003*field + 310_000_031*scode


def render_tables(seed, offsets, paths, ids, states, level, flux, config, cuts):
    tables = {key: [] for key in (*cuts, *("t"+key for key in cuts))}
    max_cut = max(cuts.values())
    quality = []
    valid = geometry(paths)
    base = (level[ids] < 1/3) & valid
    expected = {key: int(np.count_nonzero(valid & (level[ids] < cut)))
                for key, cut in cuts.items()}
    frame_no = np.repeat(np.arange(FRAMES), np.diff(offsets))[base]
    first = np.full(len(level), FRAMES)
    last = np.full(len(level), -1)
    np.minimum.at(first, ids[base], frame_no)
    np.maximum.at(last, ids[base], frame_no)
    max_span = int(np.max(last-first+1))
    if max_span >= int(.28*FRAMES):
        raise ValueError(f"Visible span {max_span} is too long for the scheduled shifts")
    width = WIDTH + 2*PAD
    shift = PAD*PIXEL
    frame_cpu = time.process_time()
    with camera_for(width, width, config) as camera, camera_for(15, 15, config) as isolated:
        image, small = camera.image(), isolated.image()
        for frame in range(FRAMES):
            if frame % 250 == 0:
                power_check()
            sl = slice(offsets[frame], offsets[frame+1])
            p, b, u, s = paths[sl], flux[sl], ids[sl], states[sl]
            middle = p.mean(axis=1)
            inside = ((middle >= -PIXEL) & (middle < SIDE+PIXEL)).all(axis=1)
            inside &= level[u] < max_cut
            iso_ids, iso_states = u[inside], s[inside]
            iso_hits, selected = isolated.isolated(p[inside], b[inside], iso_ids, seed+302, frame, small)
            theta = crop(point_rows(iso_hits, frame, iso_ids[selected], -1, iso_states[selected]))
            for key, cut in cuts.items():
                take = level[u] < cut
                translated = p[take] + shift
                camera.render(translated, b[take], seed+201, frame, image)
                hits = camera.detect(image)
                if key == "D1":
                    xy = hits[:, :2] - shift
                    quality.extend(hits[((xy >= 0) & (xy < SIDE)).all(axis=1), 3])
                rows = annotate(hits, frame, translated, b[take], u[take], s[take], config["sigma"])
                tables[key].append(crop(rows, shift))
                tables["t"+key].append(theta[level[theta["true_id"]] < cut])
        render_cpu = camera.render_cpu + isolated.render_cpu
        detect_cpu = camera.detect_cpu + isolated.detect_cpu
    # Keep scalar data sufficient for the median with each field checkpoint.
    tables["quality_D1"] = [np.asarray(quality)]
    xy = paths[base].mean(axis=1)
    inside = np.any((np.abs(xy[:, None, :] - SIDE*(CENTER+.5)) < .875).all(axis=2), axis=1)
    bound = states[base] == 0
    info = dict(seed=seed, frames=FRAMES, render_cpu_s=render_cpu, detect_cpu_s=detect_cpu,
                isolated_cpu_s=isolated.isolated_cpu, frame_cpu_s=time.process_time()-frame_cpu,
                max_span=max_span, expected=expected, points=len(quality), patch_n=int(inside.sum()),
                patch_bound=int((inside & bound).sum()), outside_n=int((~inside).sum()),
                outside_bound=int((~inside & bound).sum()))
    return tables, info


def field_job(job):
    scene, repeat, field = job
    folder = cell_dir(scene, repeat)
    folder.mkdir(parents=True, exist_ok=True)
    points_path = folder / f"field_{field:02d}.npz"
    info_path = points_path.with_suffix(".json")
    if points_path.exists() and info_path.exists():
        return json.loads(info_path.read_text())
    power_check()
    wall, cpu = time.perf_counter(), time.process_time()
    config = json.loads((ROOT / "camera.json").read_text())
    seed = field_seed(scene, repeat, field)
    offsets, paths, ids, states, level = latent_fields(scene, seed)
    flux = brightness(seed+141, ids, 490. if scene == "2b" else config["flux"])
    if scene in BRIGHTNESS:
        flux[states == 1] *= BRIGHTNESS[scene]
    if scene == "5":
        var = np.log1p(.6**2) - np.log1p(.3**2)
        flux *= np.random.default_rng(seed+599).lognormal(-var/2, np.sqrt(var), len(ids))
    multipliers = (("D05", 1/6), ("D1", 1/3), ("D2", 2/3), ("D3", 1.))
    cuts = dict(multipliers if scene in ("2", "2b") else multipliers[1:])
    tables, info = render_tables(seed, offsets, paths, ids, states, level, flux, config, cuts)
    write_fields(points_path, tables)
    elapsed, active = time.perf_counter()-wall, time.process_time()-cpu
    info.update(scene=scene, repeat=repeat, field=field, pid=os.getpid(),
                wall_s=elapsed, cpu_s=active, cpu_pct=100*active/elapsed)
    write_json(info_path, info)
    print(json.dumps(info), flush=True)
    return info
