"""Per-condition two-state likelihood and paired field influence errors."""
from reproduction_paths import archive as _archive, scratch as _scratch
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
import ctypes as ct
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
TMP = Path(_scratch('sp11a'))
RESULT = HERE / "results"
INPUT = HERE.parents[1] / "external/claude_checks_20261223/round1_checks"
LIB = ct.CDLL(str(HERE / "kernels.so"))
P, I, D = ct.c_void_p, ct.c_int, ct.c_double
LIB.forward.argtypes = [P, P, I, P, P, D, D, D, P]
LIB.forward.restype = None
FORWARD = LIB.forward
SETS = ("base", "one", "iso1", "true")
METRICS = ("k_off", "k_on", "D_free", "F_bound")
EPS = 2e-4


def jacobian(f, x, h=EPS):
    increments = np.eye(len(x))*h
    return np.stack([(f(x+d)-f(x-d))/(2*h) for d in increments], axis=-1)


def readouts(log_params):
    off, on, diffusion = np.exp(log_params)
    return np.array((off, on, diffusion, on/(on+off)))


def spread(influence):
    centered = influence-influence.mean(axis=0)
    return np.sqrt((centered**2).sum(axis=0)*len(centered)/(len(centered)-1))


class Sample:
    def __init__(self, chunks, counts, optics, gate, pulse):
        self.data = np.concatenate(chunks)
        self.ends = np.cumsum([len(chunk) for chunk in chunks], dtype=np.int64)
        self.counts = counts.astype(float)
        self.total = self.counts.sum()
        self.dt = optics["dt"]
        self.noise = optics["noise"]
        self.db = optics["db"]
        self.interval = self.dt-pulse/3
        self.gate = gate
        self.q = (np.arange(65535)+.5)*(gate**2/65535)
        self.bound_emit = self.emission(self.db)

    def emission(self, diffusion):
        scale = 4*(self.noise**2 + diffusion*self.interval)
        return np.exp(-self.q/scale)/(scale * (-np.expm1(-self.gate**2/scale)))

    def field_logl(self, p):
        rates = np.exp(p)
        off, on, diffusion = rates
        fraction = on/(on+off)
        change = -np.expm1(-(on+off)*self.dt)
        free_emit = self.emission(diffusion)
        result = np.empty(len(self.ends), dtype=float)
        FORWARD(self.data.ctypes.data, self.ends.ctypes.data, len(self.ends),
                self.bound_emit.ctypes.data, free_emit.ctypes.data,
                fraction, change*(1-fraction), change*fraction, result.ctypes.data)
        return result

    def score(self, p):
        return self.field_logl(p).sum()/self.total

    def influence(self, p):
        per_field = jacobian(self.field_logl, p)
        full = per_field.sum(axis=0)/self.total
        return (per_field-self.counts[:, None]*full)/self.total, full


def enable_deferred():
    global FORWARD
    library = HERE / "kernels_deferred.so"
    subprocess.run(["g++", "-O3", "-fPIC", "-shared", str(HERE / "kernels.cpp"),
                    "-o", str(library)], check=True)
    deferred = ct.CDLL(str(library)).forward_deferred
    deferred.argtypes = LIB.forward.argtypes
    deferred.restype = None
    checks = 0
    timings = np.zeros(2)
    for lab, pulse in (("A004", .015), ("A008", .015), ("B004", .001)):
        with np.load(TMP / lab[0] / lab / "s0_f00.npz") as f:
            optics = json.loads(str(f["meta"]))
            for gi, gate in enumerate(optics["gates"]):
                for name in ("base", "one", "iso1"):
                    sample = Sample([f[f"g{gi}_{name}"]], f[name+"_counts"][2:], optics, gate, pulse)
                    for p in (np.log([4, 2, .2]), np.log([.3, 1.5, 4]), np.log([30, 30, .03])):
                        values = []
                        for j, forward in enumerate((LIB.forward, deferred)):
                            FORWARD = forward
                            before = time.process_time()
                            values.append(sample.field_logl(p))
                            timings[j] += time.process_time()-before
                        np.testing.assert_allclose(*values, rtol=1e-11, atol=1e-8)
                        checks += 1
    print(json.dumps(dict(deferred_agreement=checks, baseline_cpu=timings[0],
                          deferred_cpu=timings[1])), flush=True)
    FORWARD = deferred


def solve(score, starts, bounds):
    fits = []
    for start in starts:
        f = minimize(lambda p: -score(p), start, method="L-BFGS-B",
                     jac="3-point", bounds=bounds, options=dict(ftol=2e-11, gtol=2e-7))
        fits.append(f)
    best = min(fits, key=lambda f: f.fun if np.isfinite(f.fun) else np.inf)
    on_bound = any(min(abs(v-lo), abs(v-hi)) < 2e-4
                   for v, (lo, hi) in zip(best.x, bounds))
    record = dict(values=readouts(best.x).tolist(), opt=bool(best.success), boundary=on_bound,
                  objective=float(-best.fun),
                  attempts=[dict(objective=float(-f.fun), opt=bool(f.success), values=readouts(f.x).tolist(),
                                 message=str(f.message), nfev=int(f.nfev)) for f in fits])
    return best.x, record


def transform(p, score, influence, record):
    hessian = jacobian(lambda q: jacobian(score, q), p)
    hessian = (hessian+hessian.T)/2
    eigen = np.linalg.eigvalsh(-hessian)
    record["information_eigen"] = eigen.tolist()
    if record["boundary"] or not record["opt"] or eigen[0] <= 1e-9:
        return np.full((len(influence), 4), np.nan)
    change = np.linalg.solve(-hessian, influence.T)
    return (jacobian(readouts, p) @ change).T


def per_exposure(pairs, points):
    density = pairs.sum()/points.sum()
    return density, (pairs-density*points)/points.sum()


def scalar_ratio(a, b):
    return a/b if b != 0 else float("nan")


def field_paths(row):
    lab = row["id"]
    root = TMP / lab[0] / lab
    return [root / f"s{rep}_f{fi:02}.npz" for rep in range(int(row["seeds"]))
            for fi in range(int(row["fields"]))]


def condition(row):
    start = time.process_time()
    lab = row["id"]
    paths = field_paths(row)
    if not all(path.exists() for path in paths):
        return
    stacks = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["meta"]))
            for key in f.files:
                if key != "meta":
                    stacks.setdefault(key, []).append(f[key])
    counts = {name: np.stack(stacks[name+"_counts"]) for name in (*SETS, "two", "iso2")}
    rolled = np.stack(stacks["rolled"])
    late = np.stack(stacks["lags"])
    frames = np.asarray(stacks["frames"])
    n1, dn1 = per_exposure(counts["base"][:, 0], counts["base"][:, 2])
    n2, dn2 = per_exposure(counts["one"][:, 0], counts["one"][:, 2])
    c = scalar_ratio(n1, n2-n1)
    dc = (n2*dn1-n1*dn2)/(n2-n1)**2
    same, dsame = per_exposure(counts["base"][:, 1], counts["base"][:, 2])
    cross, dcross = per_exposure(rolled[:, 1], rolled[:, 2])
    alarm = scalar_ratio(same, cross)
    alarm_se = spread((dsame-alarm*dcross)/cross)
    lags = (3000, 5000, 7000) if lab.startswith("B") else (127, 193, 257, 331)
    late_frames = (frames[:, None]-np.array(lags)).sum()
    late_ratio = same/(late[:, :, 1].sum()/late_frames*frames.mean()*len(frames)
                       /counts["base"][:, 2].sum())
    summary = dict(id=lab, fields=len(paths), n1=n1, n2=n2, c=c,
                   c_se=float(spread(dc)), same=same, cross=cross, alarm_ratio=alarm,
                   alarm_se=float(alarm_se), alarm=bool(alarm > 1.05), long_lag_ratio=late_ratio,
                   generated=dict(k_off=float(row["k_off"]), k_on=float(row["k_on"]),
                                  D_free=float(row["D_free"]), burst_share=float(row["burst_share"])),
                   count_totals={name: value.sum(axis=0).tolist() for name, value in counts.items()})
    checkpoint = RESULT / f"{lab}.counts.json"
    checkpoint.write_text(json.dumps(summary, indent=2))

    results = []
    for gi, gate in enumerate(meta["gates"]):
        samples = {name: Sample(stacks[f"g{gi}_{name}"], counts[name][:, 2], meta, gate,
                                float(row["pulse_ms"])/1000) for name in SETS}
        primary = [7., 2., .15] if lab.startswith("A") else [1., 2.5, 3.]
        alternate = [2., 4., .30] if lab.startswith("A") else [.3, 1., 1.5]
        bounds = list(zip(np.log([.0002/meta["dt"], .0002/meta["dt"], meta["db"]+.0005]),
                          np.log([2/meta["dt"], 2/meta["dt"], max(2, 3*gate*gate/meta["dt"])])))
        starts = [np.log(primary), np.log(alternate)]
        params, records, effects = {}, {}, {}
        for name, sample in samples.items():
            if sample.total <= 0 or len(sample.data) == 0:
                raise ValueError(f"{lab} g{gi} {name}: empty sample")
            params[name], records[name] = solve(sample.score, starts, bounds)
            influence, _ = sample.influence(params[name])
            effects[name] = transform(params[name], sample.score, influence, records[name])
        base, copy = samples["base"], samples["one"]
        theta_base, theta_one, truth = [readouts(params[name]) for name in ("base", "one", "iso1")]
        old = (1+c)*theta_base-c*theta_one
        effects["old"] = (1+c)*effects["base"]-c*effects["one"]+dc[:, None]*(theta_base-theta_one)
        if np.isfinite(c) and n2 > n1:
            def signed(p):
                return (1+c)*base.score(p)-c*copy.score(p)

            params["new"], records["new"] = solve(signed, [params["base"], params["one"]], bounds)
            bfield, bscore = base.influence(params["new"])
            ofield, oscore = copy.influence(params["new"])
            signed_effect = (1+c)*bfield-c*ofield+dc[:, None]*(bscore-oscore)
            effects["new"] = transform(params["new"], signed, signed_effect, records["new"])
            new = readouts(params["new"])
        else:
            records["new"] = dict(opt=False, message="non-increasing neighbor counts")
            new = np.full(4, np.nan)
            effects["new"] = np.full_like(effects["base"], np.nan)
        denom = theta_base-truth
        e_denom = effects["base"]-effects["iso1"]
        denom_se = spread(e_denom)
        k_off, k_on, diffusion = (summary["generated"][k] for k in METRICS[:3])
        generated = [k_off, k_on, diffusion, k_on/(k_off+k_on)]
        for i, metric in enumerate(METRICS):
            result = dict(id=lab, gate_id=gi+1, gate_um=gate, metric=metric, c=c,
                          alarm_ratio=alarm, base=theta_base[i], copy=theta_one[i], truth=truth[i],
                          true_double=records["true"]["values"][i], generated=generated[i],
                          base_delta=denom[i], base_delta_se=denom_se[i],
                          base_relative=scalar_ratio(denom[i], truth[i]),
                          distinguishable=bool(abs(denom[i]) > 1.959964*denom_se[i]))
            for method, theta in (("old", old), ("new", new)):
                residual = theta[i]-truth[i]
                fraction = scalar_ratio(residual, denom[i])
                e_residual = effects[method][:, i]-effects["iso1"][:, i]
                fraction_se = spread((e_residual-fraction*e_denom[:, i])/denom[i])
                result.update({method: theta[i], method+"_delta": residual,
                               method+"_relative": scalar_ratio(residual, truth[i]),
                               method+"_delta_se": spread(e_residual), method+"_remaining": fraction,
                               method+"_remaining_se": fraction_se})
            result["base_boundary"] = records["base"]["boundary"]
            result["truth_boundary"] = records["iso1"]["boundary"]
            result["new_boundary"] = records["new"].get("boundary")
            result["new_opt"] = records["new"]["opt"]
            results.append(result)
        summary[f"g{gi+1}_optimizer"] = records
    summary["measurements"] = results
    summary["fit_cpu"] = time.process_time()-start
    path = RESULT / f"{lab}.json"
    temp = TMP / f"{lab}.json.partial"
    temp.write_text(json.dumps(summary, indent=2, default=float))
    # Keep a complete JSON on the durable volume; mark readiness after closing.
    path.write_bytes(temp.read_bytes())
    (RESULT / f"{lab}.ready").touch()
    return lab, summary["fit_cpu"]


def run(row):
    try:
        result = condition(row)
        if result is not None:
            print(json.dumps(dict(fit=result)), flush=True)
        return result is not None
    except Exception:
        print(json.dumps(dict(id=row["id"], error=traceback.format_exc())), flush=True)
        return True


def watch(rows, workers):
    in_progress = set()
    with ProcessPoolExecutor(workers) as pool:
        while rows or in_progress:
            for row in list(rows):
                if len(in_progress) == workers:
                    break
                lab = row["id"]
                if (RESULT / f"{lab}.ready").exists():
                    rows.remove(row)
                elif all(path.exists() for path in field_paths(row)):
                    in_progress.add(pool.submit(run, row))
                    rows.remove(row)
                else:
                    acquisition = TMP / f"full_{lab[0]}.log"
                    if acquisition.exists() and '"total_wall"' in acquisition.read_text():
                        print(json.dumps(dict(id=lab, missing=[
                            path.name for path in field_paths(row) if not path.exists()
                        ])), flush=True)
                        rows.remove(row)
            if in_progress:
                done, in_progress = wait(in_progress, timeout=8, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
            elif rows:
                time.sleep(8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("workers", type=int)
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    RESULT.mkdir(exist_ok=True)
    rows = []
    for family in ("A", "B"):
        with (INPUT / f"round2_conditions_{family}.csv").open() as stream:
            rows.extend(row for row in csv.DictReader(stream)
                        if int(row["id"][1:]) % 4 == 0 and
                        (not args.ids or row["id"] in args.ids) and
                        not (RESULT / f'{row["id"]}.ready').exists())
    if args.watch and args.workers > 1:
        try:
            enable_deferred()
        except Exception:
            global FORWARD
            FORWARD = LIB.forward
            print(json.dumps(dict(deferred_error=traceback.format_exc())), flush=True)
        watch(rows, args.workers)
    elif args.workers == 1:
        while rows:
            rows = [row for row in rows if not run(row)]
            if not args.watch:
                break
            if rows:
                time.sleep(15)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(run, rows))


if __name__ == "__main__":
    main()
