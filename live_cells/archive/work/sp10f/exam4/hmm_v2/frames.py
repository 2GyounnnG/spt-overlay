from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import fft, ndimage
import tables

from common import BLOCK, GATES, LENGTH, OUT, PIXEL, SEED, SHM, STARTS, measured, name_for, path_for, save_json


SHAPE = (511, 134)
GRID = tuple(fft.next_fast_len(x + 24) for x in SHAPE)
LAG = np.arange(-8, 9)
CHUNK = 25
MODEL_VERSION = "v2"
def frame_pairs():
    # Partition unique frame pairs throughout the movie, rather than reusing
    # a single phase of a fixed-period sample for validation.
    available = np.ones(LENGTH, dtype=bool)
    chosen = []
    rng = np.random.default_rng([SEED, 173])
    for position in rng.permutation(LENGTH-17):
        if available[position] and available[position+17]:
            available[[position,position+17]] = False
            chosen.append(position)
        if len(chosen)==2000:
            break
    return np.sort(chosen[:1000]),np.sort(chosen[1000:])

CAL_FIT, CAL_CHECK = frame_pairs()
cv2.setNumThreads(1)


def dog(frames):
    output = np.empty_like(frames)
    for i, image in enumerate(frames):
        output[i] = (cv2.GaussianBlur(image, (9, 9), 1, borderType=cv2.BORDER_REFLECT)
                     - cv2.GaussianBlur(image, (25, 25), 3, borderType=cv2.BORDER_REFLECT))
    return output


def movie(film):
    path = path_for(film)
    with tables.open_file(path, mode="r") as handle:
        node = handle.root.ImageData
        count = int(node.shape[0])
        metadata = {k: str(node.attrs[k]) for k in node.attrs._f_list()}
        for k in handle.root._v_attrs._f_list():
            metadata[f"file:{k}"] = str(handle.root._v_attrs[k])
        camera = handle.root.MetaData.Camera._v_attrs
        pixels = handle.root.MetaData.voxelsize._v_attrs
        dt, exposure = float(camera.CycleTime), float(camera.IntegrationTime)
        stored_pixels = [float(pixels.x), float(pixels.y)]
        metadata.update(cycle_s=dt, exposure_s=exposure, stored_xy=stored_pixels,
                        stored_xy_unit=str(pixels.units))
        record = dict(film=film, path=str(path), frames=count, frame_shape=[int(n) for n in node.shape[1:]],
                      dtype=str(node.dtype), metadata=metadata)
        checks = [count >= 20000, tuple(node.shape[1:]) == SHAPE, node.dtype == np.uint16,
                  np.isclose(dt,.005542,atol=1e-8), np.isclose(exposure,.005067,atol=1e-8),
                  stored_pixels in ([PIXEL,PIXEL],[106.,106.]) and str(pixels.units)=="um"]
        record["valid"] = bool(all(checks))
        record["why"] = "; ".join(reason for flag, reason in zip(
            checks, ("under 20000 frames", "unexpected image shape", "unexpected dtype",
                     "unexpected cycle time", "unexpected exposure", "different pixel metadata")) if not flag)
        return record


def model_arrays(node, start):
    mean = np.mean([node[start+i] for i in range(0, LENGTH, 59)], axis=0)
    smoothed = ndimage.gaussian_filter(mean, 3)
    mask = ndimage.minimum_filter(smoothed < np.quantile(smoothed, .30), size=15)
    mask[:12] = mask[-12:] = False
    mask[:, :12] = mask[:, -12:] = False
    if mask.sum() < 500:
        raise ValueError(f"Only {mask.sum()} cell-free calibration pixels")
    # Far-background support and interior illumination are estimated separately.
    cell = smoothed > np.quantile(smoothed, .50)
    delta = dog(np.stack([(node[start+i+17].astype(np.float32)-node[start+i]) / np.float32(np.sqrt(2))
                          for i in CAL_FIT]))
    delta -= delta.mean(axis=0)
    raw_variance = delta.var(axis=0, dtype=np.float64, ddof=1)
    med = np.median(delta, axis=0)
    robust = ((1.4826 * np.median(abs(delta-med), axis=0))**2).astype(np.float64)
    background = ndimage.gaussian_filter(np.where(mask, raw_variance, 0), 8)
    background /= np.maximum(ndimage.gaussian_filter(mask.astype(float), 8), 1e-18)
    background = np.where(background > 0, background, raw_variance[mask].mean())
    interior = ndimage.gaussian_filter(np.where(cell, robust, 0), 8)
    interior /= np.maximum(ndimage.gaussian_filter(cell.astype(float), 8), 1e-18)
    select = ndimage.gaussian_filter(cell.astype(np.float32), 3)
    select[mask] = 0
    sigma = np.sqrt((1-select)*background + select*interior).astype(np.float32)
    normalized = delta * mask / np.maximum(sigma, 1e-6)
    selector = np.ix_(LAG % GRID[0], LAG % GRID[1])
    valid = fft.irfft2(abs(fft.rfft2(mask.astype(np.float32), s=GRID))**2, s=GRID)[selector]
    if valid.min() < 100:
        raise ValueError(f"Only {valid.min()} pixel pairs for a correlation lag")
    power = sum(np.sum(abs(fft.rfft2(chunk, s=GRID, axes=(-2,-1)))**2, axis=0, dtype=np.float64)
                for chunk in np.array_split(normalized, 24))
    correlation = fft.irfft2(power, s=GRID)[selector] / (len(delta)*valid)
    correlation = (correlation+correlation[::-1,::-1])/2
    taper = np.cos(np.pi * LAG / 18)**2
    spatial = np.zeros(GRID)
    spatial[selector] = correlation * np.outer(taper, taper)
    spectrum = np.maximum(fft.rfft2(spatial).real, 0)
    spectrum /= fft.irfft2(spectrum, s=GRID)[0,0]
    return mask, sigma, np.sqrt(spectrum).astype(np.float32), correlation


def prepare_segment(film, segment):
    key = name_for(((film,segment),))
    target = SHM / f"{key}.npy"
    model = SHM / f"{key}_model_{MODEL_VERSION}.npz"
    if target.is_file() and model.is_file() and (OUT / f"model_{key}_{MODEL_VERSION}.json").is_file():
        return
    with measured("noise_model", key):
        with tables.open_file(path_for(film), mode="r") as h:
            node = h.root.ImageData
            start = STARTS[segment]
            mask, sigma, root, correlation = model_arrays(node, start)
            validation = dog(np.stack([
                (node[start+i+17].astype(np.float32)-node[start+i])/np.float32(np.sqrt(2))
                for i in CAL_CHECK]))
            validation -= validation.mean(axis=0)
            validation *= np.float32(np.sqrt(len(validation)/(len(validation)-1)))
            if not target.exists():
                raw = np.lib.format.open_memmap(target.with_suffix(".writing"), mode="w+",
                                               dtype=np.float32, shape=(LENGTH,*SHAPE))
                for offset in range(0,LENGTH,BLOCK):
                    chunk = node[start+offset:start+offset+BLOCK].astype(np.float32)
                    chunk -= np.median(chunk, axis=0)
                    raw[offset:offset+BLOCK] = dog(chunk)
                raw.flush()
                target.with_suffix(".writing").replace(target)
        keyfile = model.with_suffix(".writing")
        with keyfile.open("wb") as stream:
            np.savez(stream, mask=mask, sigma=sigma, root=root, validation=validation)
        keyfile.replace(model)
        save_json(OUT / f"model_{key}_{MODEL_VERSION}.json", dict(key=key, background_pixels=int(mask.sum()),
            off_cell_rms=float(np.sqrt(np.mean(sigma[mask]**2))),
            in_cell_rms=float(np.sqrt(np.mean(sigma[~mask]**2))),
            calibration_pairs=len(CAL_FIT), validation_pairs=len(CAL_CHECK),
            correlation=correlation.tolist()))


@lru_cache(maxsize=2)
def get_model(unit, include_qc=False):
    key = name_for((unit,))
    with np.load(SHM / f"{key}_model_{MODEL_VERSION}.npz") as data:
        return {k:data[k] for k in (("mask","sigma","root","validation") if include_qc
                                   else ("mask","sigma","root"))}


def noise_images(model, rng, count):
    white = rng.standard_normal((count,*GRID), dtype=np.float32)
    frequencies = fft.rfft2(white, axes=(-2,-1), overwrite_x=True)
    frequencies *= model["root"]
    value = fft.irfft2(frequencies, s=GRID, axes=(-2,-1), overwrite_x=True)
    return value[:, :SHAPE[0],:SHAPE[1]] * model["sigma"]


def recipes(pair):
    if len(pair)==1:
        return ((0,), (1,), (0,1))
    return ((0,), (1,), (0,1), (2,), (3,), (2,3), (0,2), (1,3), (0,1,2,3))


def augmented(real, padding, present):
    return np.add.reduce([real[i] if i in present else padding[i] for i in range(len(real))])


def qc(pair, task_seed):
    key = name_for(pair)
    path = OUT / f"qc_{key}_{MODEL_VERSION}.json"
    if path.is_file():
        return json.loads(path.read_text())
    with measured("noise_qc", key):
        models = [get_model(unit, True) for unit in pair]
        mask = np.logical_and.reduce([m["mask"] for m in models])
        if mask.sum() < 200:
            raise ValueError(f"Insufficient shared cell-free pixels: {mask.sum()}")
        rng = np.random.default_rng([SEED,task_seed,907])
        count = len(CAL_CHECK)
        specs = recipes(pair)
        moments = np.zeros(len(specs))
        size = mask.sum()
        # Held-out differences; paired shifts distinct from the original frames.
        for rep in range(4):
            lag = count*(rep+1)//5
            for j in range(0,count,CHUNK):
                indices = np.arange(j,min(j+CHUNK,count))
                real = [m["validation"][(indices+offset)%count][:,mask]
                        for offset in (0,lag) for m in models]
                synth = [noise_images(m,rng,len(indices))[:,mask] for m in models*2]
                for index, spec in enumerate(specs):
                    x = augmented(real,synth,spec)
                    moments[index] += np.einsum("ij,ij->",x,x,dtype=np.float64)
        widths = np.sqrt(moments/(4*count*size))
        spread = widths.max()/widths.min()-1
        record = dict(key=key, widths=widths.tolist(), spread=float(spread),
                      support=int(size), passed=bool(spread<=.01))
        save_json(path,record)
        return record
