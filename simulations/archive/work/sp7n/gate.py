"""Run and record the scenario-2 acceptance checks required by SP5M §3."""
import argparse
import json
import time

import numpy as np

from cell import FIELDS, GATE, METRICS, ROOT, SCENE, curve_fit, field_path, real_curve
from imaging import Spots
from overlay_check import compare
from selfcheck import ready
from summarize import analyze, div, half, line, read_scene, scaled, write_csv


RULES = ("B2", "Cold2", "C2", "Cjitter2")


def identity_error(seed_values):
    residual = []
    for method in RULES:
        for metric in METRICS:
            for scale in ("log", "raw"):
                def average(branch):
                    return float(np.mean([scaled(v[branch][metric], metric, scale) for v in seed_values]))

                def x(branch):
                    return float(np.mean([v[branch]["x_2"] for v in seed_values]))

                bias = average("D1")-average("theta_D1")
                bias2 = average("D2")-average("theta_D2")
                h0, real_slope = line(bias, bias2, (x("D1"), x("D2")))
                r0, overlay_slope = line(average("D1"), average(method), (x("D1"), x(method)))
                m = 1-div(overlay_slope, real_slope)
                h = div(h0, bias)
                r = div(r0-average("theta_D1"), bias)
                residual.append(abs(r-h-m*(1-h)))
    return float(max(residual)) if np.isfinite(residual).all() else float("inf")


def gate(seed_count, geometry_only=False):
    ready()
    outer_area = SCENE.side**2-(SCENE.side-.2)**2
    inner_area = (SCENE.side-.2)**2-(SCENE.side-1.)**2
    edges, real = real_curve()
    real50 = .860
    all_fields, rows, fits = [], [], []
    for index in range(seed_count):
        root = ROOT/"runs"/f"seed_{index:02d}"
        paths = [field_path(root, "patch", j) for j in range(FIELDS)]
        acquired = [json.loads((p/"acquired.json").read_text()) for p in paths]
        for path, row in zip(paths, acquired):
            with np.load(path/"D1.npz") as spots:
                x, y = spots["x_um"], spots["y_um"]
            border = np.minimum(np.minimum(x, SCENE.side-x), np.minimum(y, SCENE.side-y))
            row["outer_edge"] = int((border < .1).sum())
            row["inner_edge"] = int(((border >= .1) & (border < .5)).sum())
        all_fields.extend(acquired)
        rows.extend(check_geometry(acquired, edges, real50, outer_area, inner_area, index))
        if not geometry_only:
            if index == 0:
                curve, _ = curve_fit([a["stats"] for a in acquired], edges)
                compare(Spots.load(paths[0]/"D1.npz"), curve, acquired[0]["shifts"][1], 5892)
            _, measures, data = read_scene(root, "patch", FIELDS)
            values, _ = analyze(measures, data, list(range(FIELDS)))
            fits.append(values)
            maximum = identity_error([values])
            rows.append(dict(seed=index, check="MHR_identity", value=maximum,
                             lower=0., upper=1e-10, passed=maximum <= 1e-10))
    rows.extend(check_geometry(all_fields, edges, real50, outer_area, inner_area, "pooled"))
    if fits:
        maximum = identity_error(fits)
        rows.append(dict(seed="pooled", check="MHR_identity", value=maximum,
                         lower=0., upper=1e-10, passed=maximum <= 1e-10))
    write_csv(ROOT/("gate_geometry.csv" if geometry_only else "gate_checks.csv"), rows)
    if not geometry_only:
        centers = (edges[1:]+edges[:-1])/2
        smooth, raw = curve_fit([a["stats"] for a in all_fields], edges)
        write_csv(ROOT/"blind_curve.csv", [dict(lo_um=a, hi_um=b, C59_133=c, simulated=d, smooth=e)
                                          for a, b, c, d, e in zip(
                                              edges, edges[1:], real, raw, np.interp(centers, *smooth))])
    print(json.dumps(rows, indent=2), flush=True)
    return rows


def check_geometry(acquired, edges, real50, outer_area, inner_area, seed):
    points = sum(r["points"] for r in acquired)
    stats = [r["stats"] for r in acquired]
    outer_points = sum(r["outer_edge"] for r in acquired)
    inner_points = sum(r["inner_edge"] for r in acquired)
    observed = (
        ("outer_neighbors", sum(r["neighbors"] for r in acquired)/points, .045, .065),
        ("blind_C50_um", half(*curve_fit(stats, edges)[0]), .9*real50, 1.1*real50),
        ("edge_density_ratio", (outer_points/outer_area)/(inner_points/inner_area), .9, 1.1),
    )
    rows = [dict(seed=seed, check=name, value=value, lower=lower, upper=upper, passed=lower <= value <= upper)
            for name, value, lower, upper in observed]
    rows[-1].update(outer_points=outer_points, inner_points=inner_points,
                    outer_area_um2=outer_area, inner_area_um2=inner_area)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", type=int)
    parser.add_argument("--geometry-only", action="store_true")
    args = parser.parse_args()
    start, cpu = time.perf_counter(), time.process_time()
    rows = gate(args.seeds, args.geometry_only)
    print(f"gate wall {time.perf_counter()-start:.4f}s, CPU {time.process_time()-cpu:.4f}s")
    if not all(row["passed"] for row in rows if row["seed"] == "pooled"):
        raise SystemExit(2)
