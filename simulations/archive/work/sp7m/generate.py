"""Simulate and detect one independent PBP1b field at a time."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
from dataclasses import replace
import json
import multiprocessing as mp
import os
import resource
import sys
import time

import numpy as np

from imaging import ROOT, PIXEL, camera_for, power_check, write_json, write_npz

sys.path.insert(0, str(ROOT / "lib"))
from bacteria import definitions
from twin import LIB, P, I, D, ptr

SEED = 621082793
SCENE = next(definitions())
FIELDS = 10
WIDTH = round(SCENE.side/PIXEL/np.sqrt(FIELDS))
SIDE = WIDTH*PIXEL
NO_ID = -1
FRAMES = 6300
POINT_DTYPE = np.dtype([("frame", "i4"), ("x_um", "f8"), ("y_um", "f8"), ("bright", "f8"),
                        ("true_id", "i8"), ("true_id2", "i8"), ("state", "i1")])
LIB.make_image_movie.argtypes = [P, I, ct.c_uint64, D, ct.c_bool, D]
LIB.make_image_movie.restype = P
LIB.take_image_paths.argtypes = [P, P]
LIB.take_image_paths.restype = None


def simulate(frames, seed, density, patch_delta, instantaneous=False, scene=SCENE, cohorts=None):
    landscape = patch_delta is not None
    source_side = SIDE+4
    if landscape:
        patch_area = 4*1.75**2
        density *= (1+2*patch_area/source_side**2)/(1+2*patch_area/SIDE**2)
    p = replace(scene, side=source_side, density=density, noise=0)
    parameters = np.asarray([p.dt,0. if instantaneous else p.pulse,p.db,p.df,p.noise,p.fraction,p.koff,p.side,p.density,
                             p.bleach,p.blink,p.tail,p.recover,p.tail4,p.tail9,p.height,p.depth,p.dark_bleach])
    args = (ptr(parameters), frames, seed, SIDE, landscape, patch_delta or 0.)
    if cohorts is None:
        movie = LIB.make_image_movie(*args)
    else:
        make_condition = LIB.make_image_condition
        make_condition.argtypes = [P, I, ct.c_uint64, D, ct.c_bool, D, D, D, D]
        make_condition.restype = P
        movie = make_condition(*args, *cohorts)
    n = LIB.movie_size(movie)
    xy, paths = np.empty((n, 2)), np.empty((n, 5, 2))
    offsets, ids, states = np.empty(frames+1,np.int32), np.empty(n,np.int64), np.empty(n,np.uint8)
    LIB.take_image_paths(movie, ptr(paths))
    LIB.take_movie(movie, ptr(xy), ptr(offsets), ptr(ids), ptr(states))
    # The simulation has a margin around the camera. Unwrap exposure segments
    # relative to their first sample before translating into camera coordinates.
    paths[:, 1:] -= source_side*np.rint((paths[:, 1:]-paths[:, :1])/source_side)
    paths -= 2
    return offsets, paths, ids, states


def brightness(seed, ids, flux, flicker_cv=.3):
    var = np.log1p(.3**2)
    flicker_var = np.log1p(flicker_cv**2)
    rg = np.random.default_rng(seed)
    return (flux * rg.lognormal(-var/2, np.sqrt(var), int(ids.max()+1))[ids]
            * rg.lognormal(-flicker_var/2, np.sqrt(flicker_var), len(ids)))


def point_rows(hits, frame, primary, secondary, states):
    rows = np.empty(len(hits), POINT_DTYPE)
    rows["frame"] = frame
    rows["x_um"], rows["y_um"], rows["bright"] = hits[:, :3].T
    rows["true_id"], rows["true_id2"], rows["state"] = primary, secondary, states
    return rows


def annotate(hits, frame, paths, flux, ids, states, sigma):
    primary = np.full(len(hits), NO_ID, np.int64)
    second = primary.copy()
    status = np.full(len(hits), -1, np.int8)
    if len(hits) and len(paths):
        squared = np.sum((hits[:, None, None, :2]-paths[None])**2, axis=-1)
        contribution = np.exp(-squared/(2*(sigma**2+PIXEL**2/12))).mean(axis=2)*flux
        contribution[squared.min(axis=2) > .30**2] = 0.
        nearest = np.argmax(contribution, axis=1)
        matched = contribution[np.arange(len(hits)), nearest] > 0
        primary[matched], status[matched] = ids[nearest[matched]], states[nearest[matched]]
        # A separately resolved emitter keeps its own label. Assign the
        # strongest unresolved contributor if it reaches 10% of the peak.
        top = contribution[np.arange(len(hits)), nearest].copy()
        contribution[:, np.unique(nearest[matched])] = 0.
        for i in np.flatnonzero(matched):
            j = int(np.argmax(contribution[i]))
            if contribution[i,j] >= .1*top[i]:
                second[i] = ids[j]
    return point_rows(hits, frame, primary, second, status)


def isolated_rows(camera, image, paths, flux, ids, states, seed, frame):
    rows = []
    for path, photons, ident, state in zip(paths, flux, ids, states):
        center = path.mean(axis=0)
        translated = path-center+image.shape[0]*PIXEL/2
        # Preserve the source's subpixel phase.
        shift = np.rint((translated[0]-path[0])/PIXEL)*PIXEL
        camera.render((path+shift)[None], np.array([photons]), seed+int(ident), frame, image)
        hits = camera.detect(image)
        hits[:, :2] -= shift
        if len(hits):
            d2 = np.sum((hits[:, :2]-center)**2, axis=1)
            nearest = int(np.argmin(d2))
            if d2[nearest] <= (2*PIXEL)**2:
                rows.extend(point_rows(hits[nearest:nearest+1], frame, ident, NO_ID, state))
    return np.array(rows, dtype=POINT_DTYPE)


def expand_parts(parts):
    return np.concatenate(parts) if parts else np.empty(0, POINT_DTYPE)


def geometry(paths):
    center = paths.mean(axis=1)
    return np.all((center >= 0) & (center < SIDE), axis=1)


def write_fields(path, fields):
    write_npz(path, **{key: expand_parts(rows) for key, rows in fields.items()})


def field_job(job):
    kind, num, frames, destination = job
    folder = ROOT / destination
    folder.mkdir(exist_ok=True)
    path = folder / f"{kind}_{num:02d}.npz"
    profile = path.with_suffix(".json")
    if path.exists() and profile.exists():
        return json.loads(profile.read_text())
    power_check()
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    config = json.loads((ROOT / "camera.json").read_text())
    seed = SEED+100003*num+{"uniform":51721,"donor":3175521}.get(kind,0)
    delta = None if kind == "uniform" else (0. if kind == "flat" else .15)
    density = SCENE.density*(1 if kind == "uniform" else 3)
    offsets, paths, ids, states = simulate(frames, seed, density, delta)
    n_ids = int(ids.max()+1)
    rng = np.random.default_rng(seed+139)
    levels = rng.random(n_ids)[ids]
    flux = brightness(seed+141, ids, config["flux"])
    latent_cpu = time.process_time()-start_cpu
    shifts = [frames//3, 2*frames//3]
    base_visible = (levels < 1/3) & geometry(paths)
    if np.any(base_visible):
        frame_no = np.repeat(np.arange(frames),np.diff(offsets))[base_visible]
        f0, fn = np.full(n_ids, frames), np.full(n_ids, -1)
        np.minimum.at(f0, ids[base_visible], frame_no)
        np.maximum.at(fn, ids[base_visible], frame_no)
        max_span = int(np.max(fn-f0+1))
        if kind != "uniform" and min(shifts[0], shifts[1]-shifts[0], frames-shifts[1]) <= max_span:
            raise ValueError(f"Time shifts {shifts} must exceed maximum visible span {max_span}")
    else:
        max_span = 0
    densities = {"D1": 1.} if kind == "uniform" else {"D05": 1/6, "D1": 1/3, "D2": 2/3, "D3": 1., "D01": 1/30}
    if kind == "flat":
        densities = {k: densities[k] for k in ("D1","D2")}
    if kind == "donor":
        densities = {"D1": densities["D1"]}
    if kind == "dilute":
        densities = {"D01": densities["D01"]}
    tables = {key: [] for key in densities}
    if kind == "main":
        tables.update(theta=[], theta01=[], image_add=[], image_paste=[])
    if kind == "dilute":
        tables["theta01"] = []
    image_shift = shifts[0]
    with camera_for(WIDTH, WIDTH, config) as cam, camera_for(15, 15, config) as iso:
        image, past, added, pasted = (cam.image() for _ in range(4))
        patch_image = iso.image()
        donors = []
        if kind == "main":
            # Only small detection-centered rectangles are used by the paste
            # branch. Regenerate the donor frame and select its rectangles.
            for frame in range(frames):
                if frame % 250 == 0:
                    power_check()
                sl = slice(offsets[frame], offsets[frame+1])
                selected = levels[sl] < 1/3
                cam.render(paths[sl][selected], flux[sl][selected], seed+201, frame, image)
                donors.append(cam.detect(image))
        matched_before = matched_add = matched_paste = potential_overlay = 0
        for frame in range(frames):
            if frame % 250 == 0:
                power_check()
            sl = slice(offsets[frame], offsets[frame+1])
            p, b, identity, state = paths[sl], flux[sl], ids[sl], states[sl]
            for label, level in densities.items():
                keep = levels[sl] < level
                cam.render(p[keep], b[keep], seed+201, frame, image)
                hits = cam.detect(image)
                tables[label].append(annotate(hits, frame, p[keep], b[keep], identity[keep], state[keep], config["sigma"]))
                if kind == "dilute":
                    inside = keep & geometry(p)
                    tables["theta01"].append(isolated_rows(iso, patch_image, p[inside], b[inside],
                                                            identity[inside], state[inside], seed+302, frame))
                if kind == "main" and label == "D1":
                    inside = keep & geometry(p)
                    theta = isolated_rows(iso, patch_image, p[inside], b[inside],
                                          identity[inside], state[inside], seed+302, frame)
                    tables["theta"].append(theta)
                    tables["theta01"].append(theta[np.isin(theta["true_id"], identity[inside & (levels[sl] < 1/30)])])
                    if frame == image_shift:
                        continue
                    source = (frame-image_shift) % frames
                    donor_slice = slice(offsets[source], offsets[source+1])
                    mask = levels[donor_slice] < 1/3
                    dp, db = paths[donor_slice][mask], flux[donor_slice][mask]
                    di, ds = ids[donor_slice][mask]+(1 << 40), states[donor_slice][mask]
                    cam.render(dp, db, seed+201, source, past)
                    residual = past-config["background"]
                    np.add(image, residual, out=added)
                    pasted[:] = image
                    union = np.zeros(cam.shape, bool)
                    for x,y in (donors[source][:, :2]/PIXEL).astype(int):
                        union[max(0,y-3):y+4,max(0,x-3):x+4] = True
                    pasted[union] += residual[union]
                    combined = np.concatenate((p[keep], dp))
                    combined_b = np.r_[b[keep], db]
                    combined_i = np.r_[identity[keep], di]
                    combined_s = np.r_[state[keep], ds]
                    rows_add = annotate(cam.detect(added), frame, combined, combined_b, combined_i, combined_s, config["sigma"])
                    rows_paste = annotate(cam.detect(pasted), frame, combined, combined_b, combined_i, combined_s, config["sigma"])
                    tables["image_add"].append(rows_add)
                    tables["image_paste"].append(rows_paste)
                    in_view = combined_i[geometry(combined)]
                    potential_overlay += len(in_view)
                    matched_before += np.count_nonzero(np.isin(in_view, np.r_[tables["D1"][-1]["true_id"],
                        annotate(donors[source], frame, dp, db, di, ds, config["sigma"])["true_id"]]))
                    matched_add += np.count_nonzero(np.isin(in_view, rows_add["true_id"]))
                    matched_paste += np.count_nonzero(np.isin(in_view, rows_paste["true_id"]))
        render_cpu, detect_cpu = cam.render_cpu+iso.render_cpu, cam.detect_cpu+iso.detect_cpu
    write_fields(path,tables)
    now = time.perf_counter()
    cpu = time.process_time()-start_cpu
    xy = paths.mean(axis=1)[base_visible]
    inside_patch = np.zeros(len(xy), dtype=bool)
    for center in ((-.29,-.22),(.19,-.26),(-.13,.23),(.32,.16)):
        inside_patch |= np.all(np.abs(xy-SIDE*(np.array(center)+.5)) < .875, axis=1)
    bound = states[base_visible] == 0
    patch_stats = dict(inside=int(inside_patch.sum()), outside=int((~inside_patch).sum()),
                       bound_inside=int((inside_patch & bound).sum()),
                       bound_outside=int((~inside_patch & bound).sum()))
    result = dict(kind=kind, field=num, seed=seed, pid=os.getpid(),
                  frames=frames, wall_s=now-start_wall, cpu_s=cpu, cpu_pct=100*cpu/(now-start_wall),
                  peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  render_cpu_s=render_cpu, detect_cpu_s=detect_cpu, latent_cpu_s=latent_cpu,
                  counts={key: sum(map(len, value)) for key,value in tables.items()},
                  max_visible_span_frames=max_span, potential_overlay=potential_overlay,
                  matched_before=matched_before, matched_add=matched_add, matched_paste=matched_paste,
                  patch_stats=patch_stats)
    write_json(profile,result)
    print(json.dumps(result),flush=True)
    return result


def fields_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("main","uniform","flat","dilute","donor"))
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=FIELDS)
    parser.add_argument("--workers", type=int, choices=(1,2,3), default=1)
    parser.add_argument("--out", default="fields")
    return parser.parse_args()


if __name__ == "__main__":
    args = fields_args()
    started = time.perf_counter()
    jobs = [(args.kind,i,args.frames,args.out) for i in range(args.start,args.start+args.count)]
    if args.workers == 1 or len(jobs) < 2:
        results = list(map(field_job,jobs))
    else:
        # The caller evaluates one lane so the process count includes it.
        with ProcessPoolExecutor(max_workers=args.workers-1, mp_context=mp.get_context("fork")) as pool:
            local = jobs[::args.workers]
            queued = [pool.submit(field_job, job) for job in jobs if job not in local]
            results = list(map(field_job,local))+[task.result() for task in queued]
    print(json.dumps(dict(wall_s=time.perf_counter()-started, fields=len(results), workers=args.workers)),flush=True)
