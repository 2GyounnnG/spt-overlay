import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import optimize, special, stats


EFFECTIVE_DT = 0.02174 - 0.020 / 3
SLOW_SCALE = 4 * 0.015**2
D_BOUNDS = (0.005, 5.0)
F_BOUNDS = (1e-7, 1 - 1e-7)
READOUTS = ("D", "mobile")


def component(edges, scale):
    lo, hi = edges[:-1] / scale, edges[1:] / scale
    mass = np.exp(-lo) * -np.expm1(lo - hi)
    derivative = (lo * np.exp(-lo) - hi * np.exp(-hi)) / scale
    return mass, derivative


def fit(histogram, gate, fixed_d=None):
    edges = np.linspace(0, gate**2, len(histogram) + 1)
    slow, _ = component(edges, SLOW_SCALE)
    counts = histogram.sum(axis=-1)
    if np.any(counts < 200):
        raise ValueError(f"Fewer than 200 links in {counts}")
    normalized = histogram / counts[..., None]

    def loss(params):
        if fixed_d is None:
            diffusion, fraction = np.exp(params[0]), params[1]
        else:
            diffusion, fraction = fixed_d, params[0]
        scale = SLOW_SCALE + 4 * EFFECTIVE_DT * diffusion
        fast, fast_dscale = component(edges, scale)
        mixture = slow + fraction * (fast - slow)
        mass = mixture.sum()
        derivative_fraction = fast - slow

        def gradient(derivative):
            return derivative.sum() / mass - np.dot(normalized, derivative / mixture)

        value = np.log(mass) - np.dot(normalized, np.log(mixture))
        df = gradient(derivative_fraction)
        if fixed_d is not None:
            return value, np.array([df])
        return value, np.array([gradient(fraction * fast_dscale * 4 * EFFECTIVE_DT * diffusion), df])

    bounds = [tuple(np.log(D_BOUNDS)), F_BOUNDS] if fixed_d is None else [F_BOUNDS]
    initial = [np.log(0.30), 0.75] if fixed_d is None else [0.75]
    result = optimize.minimize(loss, initial, jac=True, method="L-BFGS-B", bounds=bounds,
                               options={"ftol": 1e-13, "gtol": 1e-9})
    if not result.success and np.max(abs(result.jac)) > 1e-5:
        raise ValueError(f"Mixture fit failed: {result.message}")
    if fixed_d is None:
        return np.array([np.exp(result.x[0]), result.x[1]])
    return result.x[0]


def extrapolate(original, added, x, x_added):
    if not np.isfinite(x + x_added) or x_added <= x:
        raise ValueError(f"Density increment is nonpositive: {x} to {x_added}")
    return original - x * (added - original) / (x_added - x)


def estimate(hist, counts, gate, method):
    raw = [hist[0] + hist[1], hist[2]]
    ix = 3 if method == "image" else 6
    added = [hist[ix] + hist[ix + 1], hist[ix + 2]]
    by_mode = [
        counts[0] + counts[1], counts[2], counts[ix] + counts[ix + 1], counts[ix + 2],
    ]
    if any(n == 0 for n, _ in by_mode):
        raise ValueError("A density has no detected points")
    x = [neighbors / n for n, neighbors in by_mode]
    original = np.asarray([fit(h, gate) for h in raw])
    dense = np.asarray([fit(h, gate) for h in added])
    corrected = []
    for k, (original_hist, added_hist) in enumerate(zip(raw, added, strict=True)):
        d_zero = np.exp(extrapolate(np.log(original[k, 0]), np.log(dense[k, 0]), x[k], x[k + 2]))
        first, second = (fit(h, gate, fixed_d=d_zero) for h in (original_hist, added_hist))
        p_zero = special.expit(extrapolate(special.logit(first), special.logit(second), x[k], x[k + 2]))
        corrected.append((d_zero, p_zero))
    corrected = np.asarray(corrected)
    difference_before = original[1] - original[0]
    difference_after = corrected[1] - corrected[0]
    return difference_before, difference_after, original, corrected, x


def combine_blocks(hist, counts, group_size):
    chunks = [slice(i, min(i + group_size, len(hist))) for i in range(0, len(hist), group_size)]
    if len(chunks) > 1 and chunks[-1].stop - chunks[-1].start < group_size / 2:
        chunks[-2:] = [slice(chunks[-2].start, chunks[-1].stop)]
    return [(hist[chunk].sum(axis=0), counts[chunk].sum(axis=0)) for chunk in chunks]


def confidence(total, loo, index):
    denominator, numerator = (item[index] for item in total[:2])
    pairs = np.array([[a[index], b[index]] for a, b, *_ in loo])
    n = len(pairs)
    covariance = (n - 1)**2 / n * np.cov(pairs.T, ddof=1)
    critical = stats.t.ppf(0.975, n - 1)
    scale = critical**2
    var_den, var_num, cov = covariance[0, 0], covariance[1, 1], covariance[0, 1]
    margin = critical * np.sqrt(var_den)
    a = denominator**2 - scale * var_den
    b = -2 * (denominator * numerator - scale * cov)
    c = numerator**2 - scale * var_num
    discriminant = b**2 - 4 * a * c
    fieller = None
    if a > 0 and discriminant >= 0:
        fieller = sorted([(-b + sign * np.sqrt(discriminant)) / (2 * a) for sign in (-1, 1)])
    ratio = numerator / denominator if denominator else None
    jack_se = None
    if ratio is not None and np.all(pairs[:, 0] != 0):
        jack_se = np.sqrt((n - 1) * np.var(pairs[:, 1] / pairs[:, 0]))
    return {
        "blocks": n, "delta_before": denominator, "delta_after": numerator,
        "delta_before_95ci": [denominator - margin, denominator + margin],
        "residual_ratio": ratio, "jackknife_se": jack_se, "fieller95": fieller,
        "verdict": "indeterminate" if fieller is None else (
            "within" if fieller[0] >= -0.25 and fieller[1] <= 0.25 else (
                "outside" if fieller[0] > 0.25 or fieller[1] < -0.25 else "indeterminate"
            )
        ),
    }


def analyze(path):
    with np.load(path) as data:
        hist, counts = data["hist"], data["counts"]
        gates, modes, blocks = data["gates"].tolist(), data["names"].tolist(), data["blocks"]
    totals_row = [{
        "mode": mode, "frames": int(np.diff(blocks, axis=1).sum()),
        "points": int(count[0]), "neighbor_pairs_ordered": int(count[1]),
        "edges_small": int(h[0].sum()), "edges_large": int(h[1].sum()),
    } for mode, count, h in zip(modes, counts.sum(axis=0), hist.sum(axis=0), strict=True)]
    result = []
    for i, gate in enumerate(gates):
        hist_gate = hist[:, :, i]
        full_hist, full_counts = hist_gate.sum(axis=0), counts.sum(axis=0)
        for method in ("image", "points"):
            full = estimate(full_hist, full_counts, gate, method)
            original, corrected, neighbor = full[2:]
            for name, group_size in (("500_frames", 1), ("4000_frames", 8)):
                loo = [
                    estimate(full_hist - h, full_counts - n, gate, method)
                    for h, n in combine_blocks(hist_gate, counts, group_size)
                ]
                for k, readout in enumerate(READOUTS):
                    result.append({
                        "pair": path.stem, "gate_um": gate, "method": method, "grouping": name,
                        "readout": readout, "original_sep": original[0, k], "original_dense": original[1, k],
                        "corrected_sep": corrected[0, k], "corrected_dense": corrected[1, k],
                        "neighbors_sep": neighbor[0], "neighbors_dense": neighbor[1],
                        "neighbors_sep_added": neighbor[2], "neighbors_dense_added": neighbor[3],
                        **confidence(full, loo, k),
                    })
    return {"results": result, "totals": totals_row}


def self_test():
    gate = 0.42
    edges = np.linspace(0, gate**2, 101)
    d, f = 0.31, 0.73
    slow, _ = component(edges, SLOW_SCALE)
    fast, _ = component(edges, SLOW_SCALE + 4 * EFFECTIVE_DT * d)
    mix = (1 - f) * slow + f * fast
    counts = np.round(10**7 * mix / mix.sum()).astype(int)
    np.testing.assert_allclose(fit(counts, gate), [d, f], atol=1e-5)
    np.testing.assert_allclose(fit(counts, gate, fixed_d=d), f, atol=1e-6)
    assert np.isclose(extrapolate(1.2, 1.4, 1, 2), 1)
    loo = [(np.array([1 + x]), np.array([0.1 + 0.1*x])) for x in np.linspace(-0.01, 0.01, 8)]
    stable = confidence((np.array([1]), np.array([0.1])), loo, 0)
    assert np.allclose(stable["fieller95"], [0.1, 0.1], atol=1e-8), stable
    print("PASS: truncated mixture, two-point scaling and paired Fieller interval")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        results = {}
        for path in args.paths:
            results[path.stem] = analyze(path)
        with Path("results.json").open("x") as stream:
            json.dump(results, stream, indent=2, allow_nan=False)
            stream.write("\n")
        with Path("results.csv").open("x", newline="") as stream:
            rows = [row for item in results.values() for row in item["results"]]
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
