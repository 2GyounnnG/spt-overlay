import argparse
from functools import lru_cache
import itertools
import json
import os
from pathlib import Path

import numpy as np
from scipy import fft, ndimage

from prepare import HERE, N_FRAMES, SCRATCH, SEED, choices, measured, save_json
from analyze import CENTROID_OFFSETS, MAXIMUM_OFFSETS


OUT = HERE / "out"
SHIFTS = np.arange(1, 9) * (N_FRAMES // 9)
OFFSETS = np.array([-3, -2, -1, 2, 3, 4])
DISK = np.indices((15, 15)).reshape(2, -1).T - 7
SUPPORT = np.indices((17, 17)).reshape(2, -1).T - 8
SUPPORT = SUPPORT[np.sum(SUPPORT**2, axis=1) <= 64]
SHAPE = (256, 256)
FFT_SHAPE = (264, 264)
NAMES = ("A", "B", "C", "Ax", "Bx", "Cx", "A_image", "B_image", "C_image")
LAYERS = ((0,), (1,), (0, 1), (2,), (3,), (2, 3), (0, 2), (1, 3), (0, 1, 2, 3))


def dog(frame):
    return ndimage.gaussian_filter(frame, 1) - ndimage.gaussian_filter(frame, 3)


def peaks(response, center, threshold):
    selected = np.argwhere(response[3:-3, 3:-3] > center + threshold) + 3
    neighborhood = selected[:, None, :] + MAXIMUM_OFFSETS
    maximum = response[neighborhood[..., 0], neighborhood[..., 1]].max(axis=1)
    selected = selected[response[tuple(selected.T)] == maximum]
    indices = selected[:, None, :] + CENTROID_OFFSETS
    weights = np.maximum(response[indices[..., 0], indices[..., 1]] - center, 0)
    return selected + (weights @ CENTROID_OFFSETS) / weights.sum(axis=1, keepdims=True)


class Background:
    def __init__(self, frames):
        self.frames = frames
        self.frame_mask = lru_cache(maxsize=192)(self._frame_mask)

    def _frame_mask(self, frame):
        response = dog(self.frames[frame].astype(np.float32))
        center = np.median(response)
        threshold = 5 * 1.4826 * np.median(np.abs(response - center))
        coords = peaks(response, center, threshold)
        near = np.rint(coords).astype(int)[:, None, :] + DISK
        keep = np.sum((near - coords[:, None, :]) ** 2, axis=2) <= 36
        keep &= np.all((near >= 0) & (near < SHAPE[0]), axis=2)
        mask = np.ones(SHAPE, dtype=bool)
        mask[tuple(near[keep].T)] = False
        return mask

    def sample(self, frame):
        frame %= N_FRAMES
        if not 3 <= frame < N_FRAMES - 4:
            return None
        mask = np.logical_and.reduce([self.frame_mask(frame + offset) for offset in OFFSETS])
        mask[:3] = mask[-3:] = False
        mask[:, :3] = mask[:, -3:] = False
        difference = (self.frames[frame + 1].astype(np.float32) - self.frames[frame]) / np.float32(np.sqrt(2))
        return difference, mask


def autocorrelation(data):
    spectrum = fft.rfft2(data, s=FFT_SHAPE)
    return fft.irfft2(spectrum.real**2 + spectrum.imag**2, s=FFT_SHAPE)


def spectrum(lags):
    correlation = np.zeros(SHAPE)
    correlation[tuple(SUPPORT.T)] = lags
    raw = fft.rfft2(correlation).real
    clipped = np.maximum(raw, 0)
    return np.sqrt(clipped).astype(np.float32), {
        "min_eigenvalue": raw.min(),
        "max_eigenvalue": raw.max(),
        "negative_eigenvalue_fraction": np.mean(raw < 0),
        "negative_mass_fraction": (-np.minimum(raw, 0).sum()) / clipped.sum(),
    }


def fit(cell, part, bench, source_dir=None):
    unit = f"{cell}_{part}"
    stage = "noise_bench" if bench else "noise_fit"
    with measured(stage, unit):
        frames = np.load((source_dir or SCRATCH) / f"{unit}.npy", mmap_mode="r")
        background = Background(frames)
        moments = np.zeros((2, len(SUPPORT)), dtype=np.float64)
        indices = range(3, 643 if bench else N_FRAMES - 4, 20)
        total = np.zeros(SHAPE, dtype=np.float64)
        squares = np.zeros_like(total)
        samples = np.zeros(SHAPE, dtype=np.int64)
        batch_differences = np.empty((len(indices), *SHAPE), dtype=np.float32)
        batch_masks = np.empty((len(indices), *SHAPE), dtype=np.bool_)
        for i, frame in enumerate(indices):
            difference, mask = background.sample(frame)
            centered = np.where(mask, difference - np.mean(difference[mask], dtype=np.float64), 0)
            batch_differences[i] = centered
            batch_masks[i] = mask
            total += centered
            squares += centered.astype(np.float64)**2
            samples += mask
        supported = samples >= 2
        mean = np.divide(total, samples, where=supported, out=np.zeros_like(total))
        variance = np.divide(squares - total * mean, samples - 1, where=supported,
                             out=np.zeros_like(total))
        variance = ndimage.gaussian_filter(variance, 8) / ndimage.gaussian_filter(
            supported.astype(np.float64), 8)
        if not np.isfinite(variance).all() or np.any(variance <= 0):
            raise ValueError(f"Invalid smoothed pixel variance: {unit}")
        sigma = np.sqrt(variance).astype(np.float32)
        for centered, mask in zip(batch_differences, batch_masks):
            centered = np.where(mask, (centered - mean) / sigma, 0).astype(np.float32)
            moments[0] += autocorrelation(centered)[tuple(SUPPORT.T)]
            moments[1] += autocorrelation(mask.astype(np.float32))[tuple(SUPPORT.T)]
        lags = moments[0] / moments[1]
        lags = (lags + lags[::-1]) / 2
        zero = len(lags) // 2
        root, strength = spectrum(lags / lags[zero])
        old_sum = np.zeros(SHAPE, dtype=np.float64)
        stop = 641 if bench else N_FRAMES
        for start in range(1, stop, 128):
            end = min(start + 128, stop)
            diff = frames[start:end].astype(np.float32) - frames[start-1:end-1]
            old_sum += np.einsum("tyx,tyx->yx", diff, diff, dtype=np.float64)
        old = (old_sum / (2 * (stop - 1))).astype(np.float32)
        target = OUT / f"{stage}_{unit}.npz"
        temporary = target.with_suffix(".writing")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, root=root, old=old, offsets=SUPPORT,
                                covariance=lags / lags[zero], moments=moments, sigma=sigma,
                                samples=samples, mean_variance=variance[3:-3, 3:-3].mean())
        os.replace(temporary, target)
        save_json(target.with_suffix(".json"), dict(
            cell=cell, part=part, sampled_differences=len(indices),
            retained_pixels=moments[1, zero], sigma_pixel=np.sqrt(variance[3:-3, 3:-3].mean()),
            sigma_min=float(sigma.min()), sigma_max=float(sigma.max()),
            masked_sample_min=int(samples[3:-3, 3:-3].min()),
            normalized_variance=float(lags[zero]),
            old_mean_pixel_variance=old.mean(), covariance_at_unit_lags={
                str(tuple(offset.tolist())): cov for offset, cov in zip(SUPPORT, lags / lags[zero])
                if np.sum(offset**2) == 1}, **strength))


def calibration(cells, part):
    fits = []
    for cell in cells:
        with np.load(OUT / f"noise_fit_{cell}_{part}.npz") as data:
            fits.append((data["root"], data["old"], float(data["mean_variance"]), data["sigma"]))
    roots, old, variances, sigma = zip(*fits)
    fixed = HERE / "thresholds.json"
    if fixed.exists():
        threshold = json.loads(fixed.read_text())["-".join(cells)][part]
    else:
        threshold = 1.49 * np.sqrt(2 * sum(variances))
    return np.stack(roots * 2), np.stack(old * 2), threshold, np.stack(sigma * 2)


def colored(white, roots):
    return fft.irfft2(fft.rfft2(white, axes=(-2, -1)) * roots, s=SHAPE, axes=(-2, -1))


def validation(cells, part, index):
    pair = "-".join(cells)
    tag = f"{pair}_{part}_{index + 1}"
    with measured("noise_validation", tag, SEED):
        frames = [np.load(SCRATCH / f"{cell}_{part}.npy", mmap_mode="r") for cell in cells]
        bg = [Background(stack) for stack in frames]
        roots, olds, threshold, sigma = calibration(cells, part)
        rng = np.random.default_rng([SEED, 1, part, index])
        # Shared analysis support, real four-layer reference, and both padding schemes.
        rows = np.zeros((3, len(LAYERS), 3))
        layer_rows = np.zeros((4, 3))
        missing = [tuple(k for k in range(4) if k not in present) for present in LAYERS]
        old_sigmas = [np.sqrt(np.sum(olds[list(ix)], axis=0)) for ix in missing[:-1]]
        used = 0
        for t in range(13, N_FRAMES - 4, 40):
            shift = int(SHIFTS[index])
            samples = [b.sample(frame) for frame, b in itertools.product((t, t + shift), bg)]
            if any(sample is None for sample in samples):
                continue
            diff, masks = zip(*samples)
            mask = np.logical_and.reduce(masks)
            size = mask.sum()
            if not size:
                continue
            used += 1
            actual = np.stack([dog(d)[mask] for d in diff])
            white = rng.standard_normal((4, *SHAPE), dtype=np.float32)
            synthetic = np.stack([dog(d)[mask] for d in colored(white, roots) * sigma])
            old = np.stack([dog(old_sigmas[j] * white[0])[mask] for j in range(len(old_sigmas))])
            layer_rows += np.stack((np.full(4, size), actual.sum(axis=1, dtype=np.float64),
                                    np.einsum("yx,yx->y", actual, actual, dtype=np.float64)), axis=1)
            rows[:, :, 0] += size
            for j, present in enumerate(LAYERS):
                observed = actual[list(present)].sum(axis=0)
                corrected = observed + synthetic[list(missing[j])].sum(axis=0)
                old_corrected = observed + old[j] if missing[j] else observed
                for m, values in enumerate((observed, corrected, old_corrected)):
                    rows[m, j, 1] += values.sum(dtype=np.float64)
                    rows[m, j, 2] += np.dot(values.astype(np.float64), values)
        save_json(OUT / f"validation_{tag}.json", dict(
            pair=pair, part=part, offset_frames=int(SHIFTS[index]), sampled_differences=used,
            threshold_counts=threshold, sums=rows.tolist(), layer_sums=layer_rows.tolist()))


def widths(sums):
    n, mean, square = np.moveaxis(sums, -1, 0)
    return np.sqrt(square / n - (mean / n) ** 2)


def summarize(cells):
    pair = "-".join(cells)
    results = []
    for part in (0, 1):
        rows = [OUT / f"validation_{pair}_{part}_{j + 1}.json" for j in range(8)]
        samples = [json.loads(path.read_text()) for path in rows]
        sums = np.array([sample["sums"] for sample in samples])
        pooled = widths(sums.sum(axis=0))
        per_offset = widths(sums)
        error = pooled / pooled[0, -1] - 1
        per_offset_error = per_offset / per_offset[:, 0, -1, None, None] - 1
        results.append(dict(
            part=part, branch_names=NAMES, real_sd=pooled[0], new_sd=pooled[1],
            old_sd=pooled[2], new_fractional_error=error[1], old_fractional_error=error[2],
            per_offset_new_fractional_error=per_offset_error[:, 1],
            per_offset_old_fractional_error=per_offset_error[:, 2],
            layer_sd=widths(np.sum([sample["layer_sums"] for sample in samples], axis=0)),
            n_pixels=sums.sum(axis=0)[0, 0, 0], threshold_counts=samples[0]["threshold_counts"],
            passed=bool(np.max(abs(error[1])) <= 0.005)))
    for result in results:
        for key, value in result.items():
            if isinstance(value, np.ndarray):
                result[key] = value.tolist()
    save_json(OUT / f"noise_summary_{pair}.json", results)
    print(f"{pair} noise validation passed: {all(r['passed'] for r in results)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("bench", "fit", "validate", "summary"))
    parser.add_argument("cells", nargs="+")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--part", type=int, choices=(0, 1), default=0)
    parser.add_argument("--offset", type=int, choices=range(1, 9), default=1)
    opts = parser.parse_args()
    expected = 1 if opts.stage in ("bench", "fit") else 2
    if len(set(opts.cells)) != expected or any(cell not in choices(opts.manifest) for cell in opts.cells):
        parser.error(f"Pass {expected} distinct cells from the selected manifest")
    if opts.stage in ("bench", "fit"):
        fit(opts.cells[0], opts.part, opts.stage == "bench")
    elif opts.stage == "validate":
        validation(tuple(opts.cells), opts.part, opts.offset - 1)
    else:
        with measured("noise_summary", "-".join(opts.cells)):
            summarize(tuple(opts.cells))
