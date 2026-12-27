"""Paired-seed density optimisation used for the imaging-time result."""

import math

import numpy as np
from scipy.stats import t

DENSITIES = (.125, .25, .5, 1., 1.5, 2., 3.)
METRICS = ("k_off", "k_on", "D_free", "F_bound")


def paired_rmse_difference(left, right):
    n = len(left)
    if n < 4:
        return math.nan, math.nan, math.nan
    left, right = left**2, right**2
    difference = np.sqrt(left.mean()) - np.sqrt(right.mean())
    replicates = np.sqrt((left.sum() - left) / (n - 1)) - np.sqrt((right.sum() - right) / (n - 1))
    radius = t.ppf(.975, n - 1) * np.sqrt((n - 1) / n * np.square(replicates - replicates.mean()).sum())
    return difference, difference - radius, difference + radius


def select_optimals(errors, system, t0):
    # Shapes are seed x density x method x readout.
    bias = errors.mean(axis=0)
    mse = (errors**2).mean(axis=0)
    complete = np.isfinite(errors).all(axis=0)
    seed_draws = np.random.default_rng(912790).integers(len(errors), size=(10000, len(errors)))
    weights = np.eye(len(errors))[seed_draws].sum(axis=1)/len(errors)
    draws = np.einsum("bs,sdmr->bdmr", weights, np.nan_to_num(errors))
    draws_mse = np.einsum("bs,sdmr->bdmr", weights, np.nan_to_num(errors)**2)
    point_sq_bias, draw_sq_bias = bias**2, draws**2
    rows = []
    for k, label in enumerate((*METRICS, "joint")):
        criterion = (mse, draws_mse, point_sq_bias, draw_sq_bias)
        if label == "joint":
            point_mse, boot_mse, point_b2, boot_b2 = [a.mean(axis=-1) for a in criterion]
            allowed = complete.all(axis=-1)
        else:
            point_mse, boot_mse, point_b2, boot_b2 = [a[..., k] for a in criterion]
            allowed = complete[..., k]
        if not allowed.any(axis=0).all():
            continue
        best_raw, best_corr = np.argmin(np.where(allowed, point_mse, np.inf), axis=0)
        boot_raw, boot_corr = np.argmin(np.where(allowed, boot_mse, np.inf), axis=1).T
        draw = np.arange(len(weights))
        rm0, cm0 = point_mse[best_raw, 0], point_mse[best_corr, 1]
        rb0, cb0 = point_b2[best_raw, 0], point_b2[best_corr, 1]
        rm, cm = boot_mse[draw, boot_raw, 0], boot_mse[draw, boot_corr, 1]
        rb, cb = boot_b2[draw, boot_raw, 0], boot_b2[draw, boot_corr, 1]
        forward = np.divide(np.maximum(0, rm-cb), cm-cb, out=np.zeros_like(cm), where=cm>cb)
        reverse = np.divide(rm-rb, cm-rb, out=np.full_like(rm, np.inf), where=cm>rb)
        forward_point = (rm0-cb0)/(cm0-cb0) if rm0>cb0 and cm0>cb0 else 0.
        reverse_point = (rm0-rb0)/(cm0-rb0) if cm0>rb0 else np.inf
        forward_l, forward_h = np.quantile(forward, [.025, .975], method="inverted_cdf")
        reverse_l, reverse_h = np.quantile(reverse, [.025, .975], method="inverted_cdf")
        acceptable = []
        for d, d_value in enumerate(DENSITIES):
            if not allowed[d, 0]:
                continue
            if label == "joint":
                a = np.sqrt((errors[:, d, 0]**2).mean(axis=-1))
                b = np.sqrt((errors[:, best_raw, 0]**2).mean(axis=-1))
            else:
                a, b = errors[:, d, 0, k], errors[:, best_raw, 0, k]
            _, low, high = paired_rmse_difference(a, b)
            if low <= 0 <= high:
                acceptable.append(d_value)
        rows.append(dict(system=system, readout=label, n_seeds=len(errors),
                         raw_best_density=DENSITIES[best_raw],
                         raw_highest_indistinguishable_density=max(acceptable, default=math.nan),
                         corrected_best_density=DENSITIES[best_corr],
                         raw_best_rmse=np.sqrt(rm0), corrected_best_rmse=np.sqrt(cm0),
                         raw_abs_bias=np.sqrt(rb0), corrected_abs_bias=np.sqrt(cb0),
                         time0_s=t0, corrected_s_at_raw_target=t0/forward_point if forward_point else np.inf,
                         first_ratio=forward_point, first_lo=forward_l, first_hi=forward_h,
                         first_unreachable_fraction=(forward == 0).mean(),
                         reverse_ratio=reverse_point, reverse_lo=reverse_l, reverse_hi=reverse_h,
                         reverse_unreachable_fraction=np.isinf(reverse).mean(),
                         raw_optimal_bootstrap_frequency=(boot_raw == best_raw).mean(),
                         corrected_optimal_bootstrap_frequency=(boot_corr == best_corr).mean()))
    return rows
