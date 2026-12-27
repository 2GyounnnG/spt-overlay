"""Pool the ten fields, compute paired jackknife errors, and export results."""
import argparse
import ast
import csv
import ctypes as ct
import json
import os
import resource
import time

import numpy as np
from scipy.special import expit, logit

from cell import (GATE, LIB, LIMIT, METRICS, OUTERS, ROOT, SCENE, SEED, alternatives,
                  curve_fit, field_path, field_seed, measure, real_curve, zero_measure)
from imaging import Spots
from readouts import hmm_fit
from selfcheck import ready
from twin import D, P, ptr

LIB.baseline_nll.argtypes = [P, P, ct.c_uint32, D, D, D, D]
LIB.baseline_nll.restype = D
METHODS = {"A": "A2", "B": "B2", "C": "C2", "Cjitter": "Cjitter2",
           "Cfixed": "Cfixed2", "Crandom": "Crandom2", "C_alt": "C_alt2",
           "image_add": "image_add2", "image_paste": "image_paste2", "D": "D2"}


def div(a, b):
    return a/b if b else np.nan


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_scene(root, scene, count):
    paths = [field_path(root, scene, i) for i in range(count)]
    acquisitions = [json.loads((p/"acquired.json").read_text()) for p in paths]
    measures = [json.loads((p/"measured.json").read_text()) for p in paths]
    data = []
    for p in paths if measures else []:
        with np.load(p/"hmm.npz") as archive:
            data.append(dict(archive.items()))
    return acquisitions, measures, data


def make_piece(data, name, selected):
    squared = np.concatenate([data[i][f"{name}_squared"] for i in selected])
    lengths = np.concatenate([np.diff(data[i][f"{name}_offsets"]) for i in selected])
    offsets = np.r_[0, np.cumsum(lengths, dtype=np.uint32)].astype(np.uint32)
    return squared, offsets


def analyze(measures, data, selected, repeat=False, fixed_free=None, names=None):
    if names is None:
        names = measures[selected[0]]["summaries"]
    result, pieces = {}, {}
    for name in names:
        rows = [measures[i]["summaries"][name] for i in selected]
        points = sum(r["points"] for r in rows)
        links = sum(r["links"] for r in rows)
        piece = pieces[name] = make_piece(data, name, selected)
        started = time.process_time()
        fit, status = hmm_fit(piece, SCENE, fixed_free)
        cpu = time.process_time()-started
        if repeat:
            again, next_status = hmm_fit(piece, SCENE)
            assert fit.tobytes() == again.tobytes() and status == next_status, name
        result[name] = dict(zip(("D_bound", "D_free", "F_bound", "k_off", "k_on"), fit))
        result[name].update(points=points, links=links,
                             wrong=sum(r["wrong"] for r in rows),
                             wrong_overlap=sum(r["wrong_overlap"] for r in rows),
                            cross=sum(r["cross"] for r in rows),
                            false=sum(r["false"] for r in rows),
                            blended=sum(r["blended"] for r in rows),
                            fit_tracks=len(piece[1])-1, fit_cpu_s=cpu, **status)
        for j, outer in enumerate(OUTERS):
            result[name][f"x_{outer:g}"] = div(sum(r["neighbors"][j] for r in rows), points)
        for wrong in ("wrong", "wrong_overlap"):
            result[name][f"{wrong}_rate"] = div(result[name][wrong], links)
    return result, pieces


def se(repetitions):
    ar = np.asarray(repetitions)
    if not np.isfinite(ar).all() or len(ar) < 2:
        return np.nan
    return float(np.sqrt((len(ar)-1)/len(ar)*np.sum((ar-ar.mean())**2)))


def scaled(value, key, scale, inverse=False):
    if scale == "raw":
        return value
    if inverse:
        return expit(value) if key == "F_bound" else np.exp(value)
    if key == "F_bound":
        return logit(value) if 0 < value < 1 else np.nan
    return np.log(value) if value > 0 else np.nan


def line(a, b, x):
    slope = div(b-a, x[1]-x[0])
    value = a-x[0]*slope
    return value, slope


def decompose(values, member, key, scale, outer):
    t, t2, one, double, overlay = [scaled(values[n][key], key, scale)
                                   for n in ("theta_D1", "theta_D2", "D1", "D2", member)]
    tag = f"x_{outer:g}"
    x1, xd, xo = [values[n][tag] for n in ("D1", "D2", member)]
    d0, true_slope = line(one-t, double-t2, (x1, xd))
    c0, overlay_slope = line(one, overlay, (x1, xo))
    H, R = div(d0, one-t), div(c0-t, one-t)
    M = 1-div(overlay_slope, true_slope)
    method3 = {"B2": "B3", "Cold2": "Cold3", "C2": "C3", "Cjitter2": "Cjitter3"}.get(member)
    quadratic = np.nan
    if method3:
        x3 = values[method3][tag]
        y3 = scaled(values[method3][key], key, scale)
        if len({x1, xo, x3}) == 3:
            quadratic = np.polyfit([x1, xo, x3], [one, overlay, y3], 2)[-1]
    return dict(M=M, H=H, R=R, bias=one-t, true_slope=true_slope,
                overlay_slope=overlay_slope, intercept=scaled(c0, key, scale, True),
                quadratic_intercept=scaled(quadratic, key, scale, True),
                curvature_share=div(quadratic-c0, one-c0), identity_error=R-H-M*(1-H))


def mhr_rows(full, jackknife):
    rows = []
    for method, member in METHODS.items():
        for key in METRICS:
            for scale in ("log", "raw"):
                current = decompose(full, member, key, scale, 2.)
                trials = [decompose(r, member, key, scale, 2.) for r in jackknife]
                errors = {f"{k}_se": se([r[k] for r in trials])
                          for k in ("M", "H", "R", "bias", "intercept")}
                if method == "Cjitter":
                    current["M_minus_C"] = current["M"]-decompose(full, "C2", key, scale, 2.)["M"]
                    errors["M_minus_C_se"] = se([
                        trial["M"]-decompose(r, "C2", key, scale, 2.)["M"]
                        for trial, r in zip(trials, jackknife)])
                status = ("estimated" if np.isfinite(errors["bias_se"])
                          and abs(current["bias"]) >= 2*errors["bias_se"] else "undetermined")
                rows.append(dict(method=method, metric=key, scale=scale, status=status,
                                 **current, **errors))
    return rows


def slope_rows(scene, full, jackknife):
    rows = []
    for rule in ("C2", "Cfixed2", "Crandom2", "B2", "Cjitter2"):
        if rule not in full:
            continue
        for outer in OUTERS:
            for scale in ("raw", "log"):
                for metric in ("wrong_rate", *METRICS):
                    if metric == "wrong_rate" and scale == "log":
                        continue
                    def slopes(values):
                        tag = f"x_{outer:g}"
                        x1, x2, xo = [values[n][tag] for n in ("D1", "D2", rule)]
                        y1, y2, yo = [scaled(values[n][metric], metric, scale)
                                      for n in ("D1", "D2", rule)]
                        _, true = line(y1, y2, (x1, x2))
                        _, overlay = line(y1, yo, (x1, xo))
                        return true, overlay, div(overlay, true)
                    true, over, ratio = slopes(full)
                    rows.append(dict(scene=scene, method=rule, outer_um=outer, metric=metric,
                                     scale=scale, true_slope=true, overlay_slope=over, ratio=ratio,
                                     M=1-ratio, M_se=se([slopes(r)[2] for r in jackknife])))
    return rows


def refit_subset(acquisitions, measures, data, movies, selected, seed_index, gate):
    edges, _ = real_curve()
    curve, _ = curve_fit([acquisitions[i]["stats"] for i in selected], edges)
    subsets = [{} for _ in data]
    inputs = [{} for _ in data]
    dependent = ("C2", "C3", "Cjitter2", "Cjitter3", "Cold2", "Cold3",
                 "Crandom2", "C_alt2", "C15")
    link_time = 0.
    for i in selected:
        settings = acquisitions[i]
        alternatives_i = alternatives(movies[i], curve, settings["shifts"], settings["alternate"],
                                      field_seed(seed_index, i)+537, gate)
        summaries = measures[i]["summaries"].copy()
        zero = measures[i]["zero"].copy()
        steps = data[i].copy()
        for name in dependent:
            summaries[name], (squared, offsets) = measure(alternatives_i[name], gate=gate)
            link_time += summaries[name]["link_cpu_s"]
            steps[f"{name}_squared"], steps[f"{name}_offsets"] = squared, offsets
        for name in zero:
            if name.startswith(("zero_C", "zero_drop")):
                zero[name] = zero_measure(alternatives_i[name], gate)
        subsets[i] = dict(summaries=summaries, zero=zero)
        inputs[i] = steps
    readout, _ = analyze(subsets, inputs, selected)
    return readout, subsets, link_time, inputs


def zero_rows(measures, jackknife):
    def pooled(selected_measures, fields, name):
        rows = [selected_measures[i]["zero"][name] for i in fields]
        links = sum(r["links"] for r in rows)
        wrong = sum(r["wrong"] for r in rows)
        x = div(sum(r["neighbors"] for r in rows), sum(r["points"] for r in rows))
        return x, div(wrong, links), wrong, links

    def calculate(inputs, fields, name):
        x1, y1, _, _ = pooled(inputs, fields, "D1")
        x, y, wrong, links = pooled(inputs, fields, name)
        return dict(x=x, rate=y, wrong=wrong, links=links,
                    L=1-div(x1*(y-y1), (x-x1)*y1) if name != "D1" else np.nan)

    fields = list(range(len(measures)))
    exclusions = [[i for i in fields if i != j] for j in fields]
    out = []
    for name in measures[0]["zero"]:
        d = calculate(measures, fields, name)
        d["L_se"] = se([calculate(m, f, name)["L"] for m, f in zip(jackknife, exclusions)])
        out.append(dict(method=name, **d))
    for method in ("B", "C", "Cjitter", "drop"):
        def average(inputs, selected):
            return np.mean([calculate(inputs, selected, f"zero_{method}{i}")["L"] for i in (1, 2)])
        out.append(dict(method=method, L=average(measures, fields),
                        L_se=se([average(m, f) for m, f in zip(jackknife, exclusions)])))
    return out


def amplification(values, pieces, method="C2"):
    def encode(readout):
        a, b = readout["k_off"], readout["k_on"]
        p = -np.expm1(-SCENE.dt*(a+b))
        variance = [2*(SCENE.dt*readout[k]+SCENE.noise**2) for k in ("D_bound", "D_free")]
        return np.r_[np.log(variance), logit(np.array([a, b])*p/(a+b))]

    def nll(arr, name):
        return LIB.baseline_nll(ptr(pieces[name][1]), ptr(pieces[name][0]),
                                len(pieces[name][1])-1, *np.exp(arr[:2]), *expit(arr[2:]))

    def decoded(t):
        p = expit(t[2:])
        total = p.sum()
        if not 0 < total < 1:
            return np.full(4, np.nan)
        rates = (-np.log1p(-total)/(SCENE.dt*total))*p
        return np.r_[rates, (np.exp(t[1])/2-SCENE.noise**2)/SCENE.dt, p[1]/total]

    t = encode(values["D1"])
    active = np.flatnonzero([values["D1"]["D_bound"] > 1e-5, True, True, True])
    h = .001
    e = h*np.eye(4)[active]
    H = np.array([[(nll(t+a+b, "D1")-nll(t+a-b, "D1")
                    -nll(t-a+b, "D1")+nll(t-a-b, "D1"))/(4*h*h)
                   for b in e] for a in e])
    g = {name: np.array([(nll(t+a, name)-nll(t-a, name))/(2*h) for a in e])
         for name in ("D1", method)}
    delta = np.zeros(4)
    delta[active] = -np.linalg.solve(2*H, g[method]-2*g["D1"])
    predicted = decoded(t+delta)-decoded(t)
    observed = np.array([values[method][key]-values["D1"][key] for key in METRICS])
    wrong_delta = values[method]["wrong_rate"]-values["D1"]["wrong_rate"]
    return [dict(method=method, metric=key, predicted_delta=p, observed_delta=a,
                 ratio=div(p, a), right_sign=int(np.sign(p) == np.sign(a)),
                 predicted_amplification=div(p, wrong_delta*values["D1"][key]),
                 observed_amplification=div(a, wrong_delta*values["D1"][key]),
                 wrong_rate_delta=wrong_delta, hessian_condition=np.linalg.cond(H))
            for key, p, a in zip(METRICS, predicted, observed)]


def half(radius, curve):
    keep = np.isfinite(curve)
    return float(np.interp(.5, curve[keep], radius[keep])) if np.any(keep) else np.nan


def bounds(v, sd):
    return v-1.96*sd, v+1.96*sd


def totals_performance(acquisitions, measures, results, elapsed, cpu):
    stages = ("render", "detect", "assign")
    optical = {stage: sum(sum(s[stage] for s in f["stages"].values()) for f in acquisitions)
               for stage in stages}
    linked = sum(sum(r["link_cpu_s"] for r in f["summaries"].values()) for f in measures)
    fitted = sum(v["fit_cpu_s"] for r in results for v in r.values())
    total = sum(r["cpu_s"] for r in [*acquisitions, *measures])+cpu
    return dict(**optical, link=linked, hmm=fitted, patch_cpu_s=total,
                acquisitions_cpu_s=sum(f["cpu_s"] for f in acquisitions),
                analysis_cpu_s=sum(r["cpu_s"] for r in measures)+cpu,
                rss_bytes=max(r["rss_bytes"] for r in [*acquisitions, *measures]),
                summarize_wall_s=elapsed, summarize_cpu_s=cpu)


def save_export(root):
    for name in ("D1", "D2", "C2"):
        parts = []
        for i in range(10):
            with np.load(field_path(root, "patch", i)/f"{name}.npz") as z:
                parts.append(dict(z.items()))
        values = {key: np.concatenate([part[key] for part in parts])
                  for key in parts[0] if key != "n_frames"}
        for key in ("true_id", "true_id2"):
            values[key] = np.where(values[key] >= 0, values[key]+(values["field"].astype(np.int64)<<56), -1)
        assert np.array_equal(values["state"] == -1, values["true_id"] == -1)
        assert np.all(values["true_id2"][values["true_id"] == -1] == -1)
        np.savez_compressed(ROOT/f"{name}.npz", **values,
                            n_frames=np.array([p["n_frames"] for p in parts]))


def benchmark_results():
    base = ROOT/"benchmark"
    if not (base/"3"/"measure_wall_s.txt").exists():
        return None
    rows = []
    fit_bytes = None
    compared = 0
    for count in (1, 2, 3):
        run = base/str(count)
        start, cpu = time.perf_counter(), time.process_time()
        acquisitions, measures, data = read_scene(run, "patch", 3)
        core_s = {"acquire": sum(r["cpu_s"] for r in acquisitions),
                  "measure": sum(r["cpu_s"] for r in measures)}
        fit, _ = analyze(measures, data, [0, 1, 2])
        values = np.array([[info[k] for k in ("D_bound", *METRICS)] for info in fit.values()])
        if fit_bytes is None:
            fit_bytes = values.tobytes()
        else:
            assert values.tobytes() == fit_bytes
            compared += len(values)
        rows.append(dict(workers=count, stage="pooled_fit", wall_s=time.perf_counter()-start,
                         cpu_s=time.process_time()-cpu))
        for stage, core in core_s.items():
            wall = float((run/f"{stage}_wall_s.txt").read_text())
            row = dict(workers=count, stage=stage, wall_s=wall, cpu_s=core)
            baseline = next((r["wall_s"] for r in rows if r["stage"] == stage), wall)
            row["speedup"] = baseline/wall
            rows.append(row)
            for worker in range(1, count+1):
                stats = ast.literal_eval((run/f"{stage}_{worker}.log").read_text().splitlines()[-1])
                rows.append(dict(workers=count, stage=stage+"_worker", **stats))
        if count == 1:
            continue
        for i in range(3):
            for name in ("D1", "D2", "C2", "hmm"):
                first = field_path(base/"1", "patch", i)/f"{name}.npz"
                again = field_path(run, "patch", i)/f"{name}.npz"
                with np.load(first) as a, np.load(again) as b:
                    assert a.files == b.files
                    for key in a.files:
                        assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape
                        assert a[key].tobytes() == b[key].tobytes(), (count, i, name, key)
    write_csv(ROOT/"benchmark.csv", rows)
    return dict(check="worker_count_identical", value=compared,
                unit="pooled fits bitwise identical; all D1/D2/C2/step arrays equal")


def blind_curve(root, count, save=True):
    uniform, _, _ = read_scene(root, "uniform", count)
    edges, reality = real_curve()
    centers = (edges[1:]+edges[:-1])/2
    fit, raw = curve_fit([r["stats"] for r in uniform], edges)
    sim = half(*fit)
    # Outside the 0.5 crossing, the measured C59 curve can fluctuate.
    real50 = half(centers, np.maximum.accumulate(reality))
    uncertainty = se([half(*curve_fit([a["stats"] for i, a in enumerate(uniform) if i != j], edges)[0])
                      for j in range(count)])
    if save:
        smooth = np.interp(centers, *fit)
        write_csv(ROOT/"blind_curve.csv", [dict(lo_um=a, hi_um=b, C59_133=c, simulated=d, smooth=e)
                                           for a, b, c, d, e in zip(edges, edges[1:], reality, raw, smooth)])
    raw_half = half(centers, np.maximum.accumulate(np.where(np.isfinite(raw), raw, 0.)))
    print("uniform C50", sim, uncertainty, "C59_133", real50, "sim raw", raw_half, flush=True)
    return dict(check="C50_sim_vs_C59", value=sim, unit="µm", se=uncertainty,
                reference=real50, relative_difference=sim/real50-1, details=f"raw r50 {raw_half} µm")


def alarm_rows(full, jackknife, acquisitions, zero, data):
    rows = [dict(alarm=1, metric="zero_residual_L", value=r["L"], se=r["L_se"], method=r["method"])
            for r in zero if r["method"] in ("B", "C", "Cjitter", "drop")]
    edges, _ = real_curve()
    ring = (edges[:-1] >= LIMIT) & (edges[1:] <= 2)
    same, delayed = [], []
    for a in acquisitions:
        s = a["stats"]
        same.append((np.asarray(s["same_mass"])[ring].sum(), s["same_windows"]))
        delayed.append((np.asarray(s["lag_mass"])[ring].sum(), s["lag_windows"]))
    def ring_ratio(i):
        s = np.sum(np.asarray(same)[i], axis=0)
        d = np.sum(np.asarray(delayed)[i], axis=0)
        return (s[0]/s[1])/(d[0]/d[1])
    fields = np.arange(len(acquisitions))
    rows.append(dict(alarm=2, metric="same_over_lag_ring", value=ring_ratio(fields),
                     se=se([ring_ratio(fields[fields != j]) for j in fields])))
    def displacements(selected, shift):
        values = np.concatenate([data[i][f"displacements_{shift}"] for i in selected])
        return np.corrcoef(values.T)[0, 1], len(values)
    exclusions = [fields[fields != j] for j in fields]
    for shift in ("same", "lag"):
        correlation, count = displacements(fields, shift)
        rows.append(dict(alarm=3, metric=f"r_squared_displacements_{shift}",
                         value=correlation, count=count,
                         se=se([displacements(part, shift)[0] for part in exclusions])))
    def alarm_set(values, key):
        log = decompose(values, "C2", key, "log", 2.)
        raw = decompose(values, "C2", key, "raw", 2.)
        alt = decompose(values, "C_alt2", key, "log", 2.)
        rand = decompose(values, "Crandom2", key, "log", 2.)
        y = values["D1"][key]
        return (log["curvature_share"], div(alt["intercept"]-log["intercept"], y),
                div(rand["intercept"]-log["intercept"], y),
                div(raw["intercept"]-log["intercept"], y), int(raw["intercept"] < 0))
    for key in METRICS:
        values = alarm_set(full, key)
        trials = np.array([alarm_set(r, key) for r in jackknife])
        for i in range(4):
            row = dict(alarm=4+i, metric=key, value=values[i], se=se(trials[:, i]))
            if i == 0:
                row["negative_raw_intercept"] = values[4]
            rows.append(row)
        rows.append(dict(alarm=8, metric=key, value=np.nan,
                         details="F95 truncates ~5% of isolated free steps by design"))
    return rows


def summarize():
    ready()
    start, cpu = time.perf_counter(), time.process_time()
    root = ROOT/"runs"
    datasets = ["patch", "flat_bound"]
    fulls, checks, results, slope = {}, [], [], []
    for scene in datasets:
        ready()
        scene_start, scene_cpu = time.perf_counter(), time.process_time()
        acquisitions, measures, data = read_scene(root, scene, 10)
        fields = list(range(10))
        full, pieces = analyze(measures, data, fields, repeat=True)
        movies = [(Spots.load(field_path(root, scene, i)/"D1.npz"),
                   Spots.load(field_path(root, scene, i)/"independent.npz")) for i in fields]
        jackknife, leave_one_measures, relink = [], [], 0.
        for j in fields:
            ready()
            selected = [i for i in fields if i != j]
            values, subset, link_time = refit_subset(scene, acquisitions, measures, data, movies, selected)
            jackknife.append(values)
            leave_one_measures.append([{"zero": field["zero"]} if field else {} for field in subset])
            relink += link_time
        results.extend([full, *jackknife])
        fulls[scene] = full
        slope += slope_rows(scene, full, jackknife)
        if scene == "patch":
            checks += json.loads((ROOT/"calibration.json").read_text())["checks"]
            checks.append(blind_curve(root, 10))
            checks.append(dict(check="repeat_identical", value=len(full),
                               unit="fits with bitwise identical values and status"))
            rows = mhr_rows(full, jackknife)
            max_closure = max(abs(row["identity_error"]) for row in rows)
            assert max_closure < 1e-10
            checks.append(dict(check="MHR_identity", value=max_closure, unit="maximum absolute residual"))
            for target in ("theta", "theta01"):
                for metric in METRICS:
                    test = full["D01"][metric]-full[target][metric]
                    error = se([r["D01"][metric]-r[target][metric] for r in jackknife])
                    low, high = bounds(test, error)
                    checks.append(dict(check=f"dilute_D01_minus_{target}_{metric}", value=test, se=error,
                                       low95=low, high95=high, reference=full[target][metric]))
            zero = zero_rows(measures, leave_one_measures)
            write_csv(ROOT/"zero.csv", zero)
            write_csv(ROOT/"alarms.csv", alarm_rows(full, jackknife, acquisitions, zero, data))
            write_csv(ROOT/"amplification.csv", amplification(full, pieces))
            write_csv(ROOT/"mhr.csv", rows)
            patch_acquisitions, patch_measures = acquisitions, measures
            image_recovery = {}
            for kind in ("D1", "image_add2", "image_paste2"):
                count = sum(a["raw_base" if kind == "D1" else "raw_overlay"] for a in acquisitions)
                detected = full[kind]["points"]-full[kind]["false"]
                image_recovery[kind] = detected/count
                checks.append(dict(check=f"image_recovery_{kind}", value=image_recovery[kind],
                                   reference=image_recovery["D1"],
                                   unit="localized peaks with truth / eligible emitters",
                                   details=f"{detected}/{count}; "
                                           f"blended {full[kind]['blended']}"))
            for name in ("C2", "Cjitter2"):
                x1, x2 = full["D1"]["x_2"], full[name]["x_2"]
                cross = full[name]["cross"]/full[name]["links"]
                checks.append(dict(check=f"cross_layer_wrong_estimate_{name}", value=cross*x1/(x2-x1),
                                   reference=full["D1"]["wrong_rate"], unit="fraction",
                                   details=f"cross-layer edge fraction {cross}; "
                                           f"x ratio {(x2-x1)/x1}"))
                counted = (full[name]["wrong"]/2-full["D1"]["wrong"])*x1/(x2-x1)
                checks.append(dict(check=f"truth_wrong_increment_{name}",
                                   value=counted/full["D1"]["links"],
                                   reference=full["D1"]["wrong_rate"], unit="fraction",
                                   details="truth-labeled oracle: half the double-density wrong count "
                                           "minus the original count, rescaled by the ring increment"))
            patch_summary_timing = (time.perf_counter()-scene_start, time.process_time()-scene_cpu)
            patch_relink = relink
    write_csv(ROOT/"one_cell.csv", [dict(dataset=scene, method=n, **row)
                                   for scene, values in fulls.items() for n, row in values.items()])
    write_csv(ROOT/"slope_gap.csv", slope)
    benchmark = benchmark_results()
    if benchmark:
        checks.append(benchmark)
    write_csv(ROOT/"checks.csv", checks)
    save_export(root)
    elapsed, consumed = time.perf_counter()-start, time.process_time()-cpu
    stages = totals_performance(patch_acquisitions, patch_measures, results[:11], *patch_summary_timing)
    stages.update(link=stages["link"]+patch_relink, jackknife_relink=patch_relink,
                  total_summary_wall_s=elapsed, total_summary_cpu_s=consumed)
    stages["summarize_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (ROOT/"performance.json").write_text(json.dumps(stages, indent=2)+"\n")
    print(json.dumps(stages), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--blind-count", type=int)
    args = cli.parse_args()
    if args.blind_count:
        blind_curve(ROOT/"runs", args.blind_count, save=False)
    else:
        summarize()
