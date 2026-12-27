"""Paired, seed-level comparison tables. Run on the server CPU or from copied metadata."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import logit
from scipy.stats import t

HERE = Path(__file__).resolve().parent
METRICS = ("k_off", "k_on", "D_free", "F_bound")
RAW = "lap_0.30_5"
LOOSE = "lap_0.40_5"
GATES = (.20, .25, .30, .40)
LENGTHS = (5, 10, 20)
METHODS = [f"lap_{g:.2f}_{n}" for g in GATES for n in LENGTHS] + [
    "sparse", "fidl_notebook", "fidl_cut", "izeddin", "izeddin_plateau", "izeddin_boundary",
    "old_0.30", "full_0.30", "old_0.40", "full_0.40",
    "izeddin_cdf_shared", "izeddin_cdf_plateau", "izeddin_cdf_boundary", "tardis",
    "sp8h_trained_linker", "sp8h_sptnet",
]
TRUTH = np.array([8.8, 1.5, .073**2/.05, 1.5/(8.8+1.5)])


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write(path, records):
    if not records:
        return
    fields = list(dict.fromkeys(k for row in records for k in row))
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fields)
        writer.writeheader()
        writer.writerows(records)


def safe(function, array):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.asarray(function(array), dtype=float)


def intervals(values, function):
    """Each row is one independent seed. function operates along axis 0."""
    a = np.asarray(values, float)
    n = len(a)
    if n == 0:
        return dict(n=0)
    result = float(safe(function, a))
    if not math.isfinite(result):
        return dict(n=n)
    if n == 1:
        return dict(n=1, estimate=result)
    deleted = np.array([safe(function, np.delete(a, i, axis=0)) for i in range(n)])
    if not np.isfinite(deleted).all():
        return dict(n=n, estimate=result)
    width = float(np.sqrt((n-1)/n*np.sum((deleted-deleted.mean())**2)))
    quantile = t.ppf(.975, n-1)
    return dict(n=n, estimate=result, se=width, low=result-quantile*width, high=result+quantile*width)


def fraction_transform(value, metric):
    if metric == "F_bound":
        return logit(value)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(value)


def known(values):
    return np.array(values, dtype=float)


def equilibrium(estimates):
    a = known(estimates).copy()
    denominator = a[0]+a[1]
    a[3] = a[1]/denominator if denominator > 0 else np.nan
    return a


def aggregate_tracks(tracks):
    return {key: {stat: sum(track["records"][key][stat] for track in tracks)
                  for stat in tracks[0]["records"][key]}
            for key in tracks[0]["records"]}


def load_group(name, start, count, fields, root):
    runs = []
    absent = Counter()
    for seed in range(start, start+count):
        fit = read(root/"fits"/f"{seed}.json")
        if fit.get("status") != "ok":
            absent["fit:"+fit.get("status", "missing")] += 1
            continue
        tracks = [read(root/"tracks"/f"{seed}_{field:02d}.json") for field in range(fields)]
        if any(track.get("status") != "ok" for track in tracks):
            absent["fields:failed_or_missing"] += 1
            continue
        runs.append(dict(condition=name, seed=seed, tracks=aggregate_tracks(tracks), fit=fit,
                         iz=read(root/"iz"/f"{seed}.json"),
                         plateau=read(root/"iz_plateau"/f"{seed}.json"),
                         tardis=read(root/"tardis"/f"{seed}.json")))
    return runs, dict(absent)


def track_result(run, density, method):
    tag = f"d{density}:"
    fit, tracks = run["fit"], run["tracks"]
    score = dict()
    datum = [None]*4
    transformed = datum
    status = ""
    timing = {}
    if method in ("sp8h_trained_linker", "sp8h_sptnet"):
        return datum, transformed, score, timing, "awaiting sp8h"
    if method == "tardis":
        row = run["tardis"].get("tardis", {}).get(f"d{density}", {})
        if row:
            datum = [None, None, row["diffusion"][-1], None]
            status = "converged" if row["success"] else row["message"]
            score = {key: row[key] for key in ("points", "short_pairs", "background_pairs")}
            timing = {key: row[key] for key in ("fit_wall_s", "fit_cpu_s")}
        return datum, datum, score, timing, status
    if method in ("izeddin_plateau", "izeddin_boundary") or method.startswith("izeddin_cdf"):
        label = f"d{density}"
        if method.endswith("plateau"):
            row = run["plateau"].get("records", {}).get(label, {})
        else:
            branch = "shared" if method.endswith("shared") else "paper"
            row = run["iz"].get("records", {}).get(label, {}).get("iz", {}).get(branch, {})
        if "fit_status" in row:
            status = row["fit_status"]["status"]
        if "counts" in row:
            score = row["counts"].copy()
            score["gate"] = row["gate"]
            timing = {"fit_wall_s": row["wall_s"], "fit_cpu_s": row["cpu_s"]}
            if method.startswith("izeddin_cdf"):
                datum = [None, None, row["native"].get("fast_app"), None]
                status = row["native"]["status"]
                timing = {"fit_wall_s": row["cdf_wall_s"], "fit_cpu_s": row["cdf_cpu_s"]}
                score.update(used_edges=score["edges"], used_wrong=score["wrong"],
                             weighted_edges=row["native"].get("weights_sum"))
            else:
                datum = row["estimate"]
        return datum, datum, score, timing, status
    if method.startswith(("old_", "full_")):
        raw = RAW if method.endswith(".30") else LOOSE
        score = tracks[tag+raw]
        info = fit["corrections"].get(tag+method, {})
        if info:
            datum = equilibrium(info["estimate"]).tolist()
            transformed = info["estimate"]
            timing = {k: info[k] + fit["timings"][tag+raw][k] + fit["timings"][tag+method][k]
                      for k in ("fit_wall_s", "fit_cpu_s")}
            timing.update({k: score[k] + tracks[tag+method][k]
                           for k in ("track_wall_s", "track_cpu_s")})
            status = ",".join(d["status"] for d in (
                fit["estimates"][tag+raw][1], fit["estimates"][tag+method][1], *info["fit_status"]))
        return datum, transformed, score, timing, status
    datum, diagnostic = fit["estimates"][tag+method]
    score = tracks[tag+method]
    timing = dict(fit["timings"][tag+method])
    timing.update({k: score[k] for k in ("track_wall_s", "track_cpu_s")})
    return datum, datum, score, timing, diagnostic["status"]


def seed_rows(runs):
    rows = []
    for run in runs:
        for density in (1, 2):
            tag = f"d{density}:"
            oracle = run["fit"]["estimates"][tag+"oracle"][0]
            observed_oracle = run["iz"].get("records", {}).get(f"d{density}", {}).get("observed_oracle", {})
            raw = run["fit"]["estimates"][tag+RAW][0]
            for method in METHODS:
                datum, transformed, counts, timing, status = track_result(run, density, method)
                loose = (method.endswith(".40") or method.startswith(("lap_0.40", "fidl_"))
                         or method in ("izeddin", "izeddin_cdf_shared"))
                reference = observed_oracle.get("0.40" if loose else "0.30", {})
                observed = reference.get("estimate", [None]*4)
                result = dict(condition=run["condition"], seed=run["seed"], density=density,
                              method=method, fit_status=status,
                              base_edges=run["tracks"][tag+RAW]["edges"], **counts)
                if timing:
                    result.update(cpu_s=sum(timing.get(k, 0) for k in ("track_cpu_s", "fit_cpu_s")),
                                  wall_s=sum(timing.get(k, 0) for k in ("track_wall_s", "fit_wall_s")))
                for metric, point, val, theta, observed_theta, before in zip(
                    METRICS, datum, transformed, oracle, observed, raw):
                    result[metric] = point
                    result[metric+"_reference"] = theta
                    result[metric+"_observed_oracle"] = observed_theta
                    result[metric+"_raw"] = before
                    result[metric+"_rscale"] = val
                rows.append(result)
    return rows


def readout_tables(rows, methods):
    output, ranked = [], []
    for condition in sorted(set(row["condition"] for row in rows)):
        for density in (1, 2):
            scoped = [row for row in rows if row["condition"] == condition and row["density"] == density]
            for method in methods:
                scope = [row for row in scoped if row["method"] == method]
                status = Counter(row["fit_status"] or "missing" for row in scope)
                for metric, true in zip(METRICS, TRUTH):
                    names = [metric, metric+"_reference", metric+"_observed_oracle"]
                    values = known([[row.get(key) for key in names] for row in scope])
                    a = values[np.isfinite(values[:, :2]).all(axis=1), :2]
                    o = values[np.isfinite(values).all(axis=1)]
                    group = dict(condition=condition, density=density, method=method, readout=metric,
                                 fit_status=json.dumps(status, sort_keys=True))
                    output.append(dict(**group, endpoint="estimate", **intervals(a, lambda p:p[:,0].mean())))
                    for endpoint, test in (
                        ("bias", lambda p: (p[:,0]-p[:,1]).mean()),
                        ("relative_bias_pct", lambda p: 100*np.mean(p[:,0]/p[:,1]-1)),
                        ("rmse", lambda p: np.sqrt(np.mean((p[:,0]-p[:,1])**2))),
                        ("relative_rmse_pct", lambda p: 100*np.sqrt(np.mean((p[:,0]/p[:,1]-1)**2))),
                        ("generating_bias", lambda p: (p[:,0]-true).mean()),
                        ("generating_rmse", lambda p: np.sqrt(np.mean((p[:,0]-true)**2))),
                        ("matched_detection_bias", lambda p: (p[:,0]-p[:,2]).mean()),
                    ):
                        val = intervals(o if endpoint == "matched_detection_bias" else a, test)
                        output.append(dict(**group, endpoint=endpoint, **val))
                    ref = {row["seed"]: row.get(metric) for row in scoped if row["method"] == "full_0.30"}
                    arr = known([[row.get(metric), row.get(metric+"_reference"), ref[row["seed"]]]
                                 for row in scope])
                    arr = arr[np.isfinite(arr).all(axis=1)]
                    def rmse_difference(a):
                        return np.sqrt(np.mean((a[:,0]-a[:,1])**2))-np.sqrt(np.mean((a[:,2]-a[:,1])**2))
                    ranked.append(dict(**group, endpoint="rmse_minus_full", **intervals(arr, rmse_difference)))
    return output, ranked


def connection_methods(rows):
    result = []
    endpoints = {
        "link_error_pct": (("wrong", "edges"), lambda a:100*a[:,0].sum()/a[:,1].sum()),
        "used_link_error_pct": (("used_wrong", "used_edges"), lambda a:100*a[:,0].sum()/a[:,1].sum()),
        "shared_link_error_pct": (("shared_wrong", "edges"), lambda a:100*a[:,0].sum()/a[:,1].sum()),
        "retained_edges_pct": (("used_edges", "base_edges"), lambda a:100*a[:,0].sum()/a[:,1].sum()),
    }
    for key in ("edges", "wrong", "used_edges", "used_wrong", "used_points", "weighted_edges",
                "points", "gate", "cpu_s", "wall_s", "background_pairs"):
        endpoints[key] = ((key,), np.mean)
    keys = dict.fromkeys((r["condition"], r["density"], r["method"]) for r in rows)
    for condition, density, method in keys:
        group = [r for r in rows if (r["condition"], r["density"], r["method"]) ==
                 (condition, density, method)]
        for endpoint, (names, estimator) in endpoints.items():
            data = known([[row.get(k) for k in names] for row in group])
            data = data[np.isfinite(data).all(axis=1)]
            result.append(dict(condition=condition, density=density, method=method, endpoint=endpoint,
                               **intervals(data, estimator)))
    return result


def raw_stats(records, tag, typ):
    if typ == "base":
        a, b, x = records[tag+RAW], records[tag+LOOSE], records[tag+"neighbors"]
    else:
        a, b, x = (records[tag+typ+"_0.30"], records[tag+typ+"_0.40"], records[tag+typ+"_neighbors"])
    return [a["edges"], b["edges"], a["wrong"], b["wrong"],
            a["shared_wrong"], b["shared_wrong"], x["points"], x["pairs"]]


def slope_tables(runs):
    results = []
    endpoints = {
        "extra_links_pct": lambda a: 100*(a[1]-a[0])/a[0],
        "extra_wrong_pct": lambda a: 100*(a[3]-a[2])/a[0],
        "extra_wrong_shared_pct": lambda a: 100*(a[5]-a[4])/a[0],
        "wrong_030_pct": lambda a: 100*a[2]/a[0],
        "wrong_040_pct": lambda a: 100*a[3]/a[1],
    }
    for condition in sorted(set(run["condition"] for run in runs)):
        selected = [run for run in runs if run["condition"] == condition]
        subset = [run["tracks"] for run in selected]
        x = lambda a: 2*a[-1]/a[-2]
        for route in ("true", "old", "full"):
            counts = np.array([[raw_stats(tr, "d1:", "base"), raw_stats(tr, "d2:", "base"),
                                raw_stats(tr, "d2:" if route == "true" else "d1:",
                                          "base" if route == "true" else route)] for tr in subset])
            for endpoint, measure in endpoints.items():
                def slope(f, a, b):
                    return (f(b)-f(a))/(x(b)-x(a))

                def compare(arr, versus):
                    a, b, c = arr.sum(axis=0)
                    reference = slope(measure, a, b)
                    value = slope(measure, a, c)
                    return value-reference if versus else value

                for contrast in ("slope", "minus_true"):
                    results.append(dict(condition=condition, route=route, endpoint=endpoint,
                                        contrast=contrast,
                                        **intervals(counts, lambda t:compare(t, contrast=="minus_true"))))
            if route == "old":
                pairs = [tr["d1:neighbors"]["cross_pairs"] for tr in subset]
            else:
                pairs = [run["plateau"].get("premerge_pairs", {}).get(route) for run in selected]
            cross_matrix = known(np.column_stack([counts[:,0,2:6], counts[:,2,2:6], pairs]))
            cross_matrix = cross_matrix[np.isfinite(cross_matrix).all(axis=1)]
            for ep, left, right in (("wrong_at_030", 0, 4), ("wrong_at_040", 1, 5),
                                    ("shared_wrong_at_030", 2, 6), ("shared_wrong_at_040", 3, 7),
                                    ("wrong_gate_increase", None, None)):
                def cross_slope(a):
                    totals = a.sum(axis=0)
                    if left is None:
                        doubles = (totals[5]-totals[4])-2*(totals[1]-totals[0])
                    else:
                        doubles = totals[right]-2*totals[left]
                    return doubles/totals[-1]
                results.append(dict(condition=condition, route=route, endpoint=ep,
                                    contrast="net_wrong_per_cross_ring_pair",
                                    **intervals(cross_matrix, cross_slope)))
        for method in METHODS:
            array = []
            for run in runs:
                if run["condition"] != condition:
                    continue
                feature = []
                for density in (1, 2):
                    _, _, score, _, _ = track_result(run, density, method)
                    rings = run["tracks"][f"d{density}:neighbors"]
                    feature.append([score.get("used_wrong"), score.get("used_edges"),
                                    rings["points"], rings["pairs"]])
                array.append(feature)
            counts = known(array)
            counts = counts[np.isfinite(counts).all(axis=(1, 2))]
            def density_slope(arr):
                a, b = arr.sum(axis=0)
                return 100*(b[0]/b[1]-a[0]/a[1])/(x(b)-x(a))
            results.append(dict(condition=condition, route=method, endpoint="used_wrong_pct",
                                contrast="true_density_slope", **intervals(counts, density_slope)))
    return results


def residual_table(rows):
    output = []
    for condition in sorted(set(row["condition"] for row in rows)):
        for density in (1, 2):
            scoped = [r for r in rows if r["condition"] == condition and r["density"] == density]
            raw = {r["seed"]: r for r in scoped if r["method"] == RAW}
            loose = {r["seed"]: r for r in scoped if r["method"] == LOOSE}
            for method in METHODS:
                for metric in METRICS:
                    if (method == "tardis" or method.startswith("izeddin_cdf")) and metric != "D_free":
                        continue
                    by_method = [r for r in scoped if r["method"] == method]
                    options = [("0.30", raw, metric+"_rscale", "SP8"),
                               ("0.40", loose, metric+"_rscale", "SP8")]
                    if metric == "F_bound" and method.startswith(("old_", "full_")):
                        options += [("0.30", raw, metric, "rate_derived"),
                                    ("0.40", loose, metric, "rate_derived")]
                    for gate, denom, numerator, scale in options:
                        matrix = known([[r.get(numerator), r.get(metric+"_reference"),
                                         denom[r["seed"]][metric]] for r in by_method])
                        trans = fraction_transform(matrix, metric)
                        trans = trans[np.isfinite(trans).all(axis=1)]

                        def ratio(p):
                            return (p[:,0]-p[:,1]).mean()/(p[:,2]-p[:,1]).mean()

                        interval = intervals(trans, ratio)
                        bias = intervals(trans, lambda p:(p[:,2]-p[:,1]).mean())
                        resolved = abs(bias.get("estimate", 0.)) > 2*bias.get("se", np.inf)
                        if not resolved or "low" not in interval:
                            status = "unresolved"
                        elif interval["low"] >= -.25 and interval["high"] <= .25:
                            status = "pass"
                        elif interval["high"] < -.25 or interval["low"] > .25:
                            status = "fail"
                        else:
                            status = "unresolved"
                        output.append(dict(condition=condition, density=density, method=method,
                                           readout=metric, denominator_gate=gate, verdict=status,
                                           estimator=scale,
                                           raw_bias=bias.get("estimate"), raw_bias_se=bias.get("se"), **interval))
    return output


def identity_decomposition(rows):
    result = []
    for names in dict.fromkeys((r["condition"], r["density"]) for r in rows):
        condition, density = names
        for gate, method in (("0.30", RAW), ("0.40", LOOSE)):
            scope = [r for r in rows if (r["condition"], r["density"], r["method"]) ==
                     (condition, density, method)]
            for metric in METRICS:
                data = known([[row[metric], row[metric+"_observed_oracle"],
                               row[metric+"_reference"]] for row in scope])
                data = data[np.isfinite(data).all(axis=1)]
                for name, numerator, denominator in (
                    ("total_bias", 0, 2), ("assignment_component", 0, 1),
                    ("observation_component", 1, 2),
                ):
                    result.append(dict(condition=condition, density=density, gate=gate,
                                       readout=metric, endpoint=name,
                                       **intervals(data, lambda a:(a[:,numerator]-a[:,denominator]).mean())))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    opts = parser.parse_args()
    groups = [("scene2", 2100, 64, 10, HERE)]
    flashes = read(HERE/"FLASH_SETTINGS.json")
    for condition, info in flashes.items():
        groups.append((condition, info["start"], info["count"], info["fields"], HERE/condition))
    runs, audit = [], {}
    for name, start, count, fields, root in groups:
        completed, missing = load_group(name, start, count, fields, root)
        runs.extend(completed)
        audit[name] = dict(target_seeds=count, used_seeds=len(completed),
                           absent=missing, fields_per_seed=fields,
                           iz_seeds=sum(run["iz"].get("status")=="ok" for run in completed),
                           plateau_seeds=sum(run["plateau"].get("status")=="ok" for run in completed),
                           tardis_seeds=sum(run["tardis"].get("status")=="ok" for run in completed))
    out = HERE/("preview" if opts.preview else "final_results")
    out.mkdir(exist_ok=True)
    (out/"COVERAGE.json").write_text(json.dumps(audit, indent=2)+"\n")
    if not runs:
        return
    rows = seed_rows(runs)
    write(out/"SEEDS.csv", rows)
    readouts, differences = readout_tables(rows, METHODS)
    write(out/"READOUTS.csv", readouts)
    write(out/"RMSE_DIFFERENCES.csv", differences)
    write(out/"CONNECTIONS.csv", connection_methods(rows))
    write(out/"SLOPES.csv", slope_tables(runs))
    write(out/"RESIDUALS.csv", residual_table(rows))
    write(out/"IDENTITY_DECOMPOSITION.csv", identity_decomposition(rows))


if __name__ == "__main__":
    main()
