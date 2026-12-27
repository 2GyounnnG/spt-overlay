"""Paired readouts, leave-one-field-out errors, and overlay diagnostics."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import json
import multiprocessing as mp
import os
import resource
import time

import numpy as np
from scipy.special import expit, logit
from scipy.spatial import cKDTree
from scipy.optimize import isotonic_regression

from generate import FIELDS, POINT_DTYPE, ROOT, SCENE, SEED, SIDE
from imaging import power_check, write_json, write_npz
from grid import combine_hmm
from point_operations import Spots, pair_counts, smooth_curve, track_labels, zero_measure
from readouts import hmm_data, hmm_fit
from twin import D, I, P, Film, LIB, ptr

METRICS = ("k_off","k_on","D_free","F_bound")
GATES = (.30,.40)
OUTER = (1.4,2.,3.)
HERE = ROOT/"fields"
ARCHIVE = ROOT.parents[1]/"external/claude_checks_20261222/pair_curves.csv"
SEPARATOR = 1 << 44
CURVE_METHODS = ("C2","C3","Cjitter2","Cjitter3","Cfixed2","Crandom2","Calt2")
LIB.radial_nll.argtypes = [P,P,I,P,P]
LIB.radial_nll.restype = D


@dataclass
class Points:
    rows: np.ndarray
    frames: int

    def film(self):
        xy = np.column_stack([self.rows["x_um"],self.rows["y_um"]])
        offsets = np.r_[0,np.cumsum(np.bincount(self.rows["frame"],minlength=self.frames))].astype(np.int32)
        return Film(xy,offsets,self.rows["true_id"].astype(np.uint64),
                    self.rows["state"].astype(np.uint8),SIDE,False)


def rows_from(path):
    frame_count = json.loads(path.with_suffix(".json").read_text())["frames"]
    with np.load(path) as archive:
        return {name: Points(archive[name],frame_count) for name in archive.files}


def csv_rows(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def reference_curve():
    with ARCHIVE.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["condition"] == "PBP1b_G0"]
    edges = np.array([float(rows[0]["r_lo_um"]),*[float(r["r_hi_um"]) for r in rows]])
    values = np.array([float(r["same_over_long"]) for r in rows])
    return edges,values


def curve_stats(tables, edges, lags):
    sums = np.zeros((2,len(edges)-1),np.float64)
    counts = np.zeros_like(sums)
    windows = np.zeros(2)
    for table in tables:
        film = table.film()
        for lag in (0,*lags):
            count,mass,n = pair_counts(film,edges,lag)
            index = int(lag>0)
            sums[index] += mass
            counts[index] += count
            windows[index] += n
    same,distant = sums/np.maximum(windows[:,None],1)
    values = np.divide(same,distant,out=np.full_like(same,np.nan),where=distant>0)
    return values,counts,np.stack((same,distant))


def add_layers(layers, shifts):
    rows, labels = [], []
    frames = layers[0].frames
    for i,(table,shift) in enumerate(zip(layers,shifts)):
        copy = table.rows.copy()
        copy["frame"] = (copy["frame"]+shift)%frames
        for key in ("true_id","true_id2"):
            values = copy[key]
            values[values >= 0] += SEPARATOR*i
        rows.append(copy)
        labels.append(np.full(len(copy),i,np.uint8))
    merged = np.concatenate(rows)
    use = np.flatnonzero(~np.isin(merged["frame"],[s for s in shifts if s]))
    order = use[np.argsort(merged["frame"][use],kind="stable")]
    return Points(merged[order],frames),np.concatenate(labels)[order],order


def collapse(table, layers, curve, seed, intensity):
    film = table.film()
    radius, survival = curve
    partner = np.full(len(table.rows),-1,np.int32)
    LIB.merge_partners(ptr(film.xy),ptr(film.offsets),film.n_frames,ptr(layers),True,
                       ptr(radius),ptr(survival),len(radius),seed,ptr(partner))
    left = np.flatnonzero(partner > np.arange(len(partner)))
    right = partner[left]
    keep = np.ones(len(partner),bool)
    keep[np.where(intensity[left] >= intensity[right],right,left)] = False
    # A suppressed cross-layer point has no contribution to the retained
    # synthetic detection. Its identity is not added to that detection.
    return Points(table.rows[keep],table.frames)


def overlay_donor(table, rng):
    copy = table.rows.copy()
    xy = table.film().xy-SIDE/2
    phi = rng.uniform(0,2*np.pi)
    rot = np.array([[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]])
    xy = xy@rot.T+SIDE/2+rng.uniform(-1.25,1.25,2)
    copy["x_um"],copy["y_um"] = xy.T
    return Points(copy,table.frames)


def point_variants(base, donor, gate, curve, field, include_all):
    rng = np.random.default_rng([SEED,field,489])
    film = base.film()
    labels,ntracks = track_labels(film,film.links(gate,laptrack=True))
    shifts = (0,base.frames//3,2*base.frames//3)
    fitted_brightness = rng.normal(0,.29,(3,ntracks))
    rows = {}
    for n,times,label in ((2,shifts[:2],"2"),(3,shifts,"3"),
                          (2,(0,int(.29*base.frames)),"alt2")):
        if not include_all and label != "2":
            continue
        stacked,layers,order = add_layers([base]*n,times)
        fixed = fitted_brightness[:n,labels].ravel()[order]
        flicker = fixed+rng.normal(0,.29,len(order))
        random = rng.random(len(order))
        seed = int(rng.integers(2**62))
        intensity = stacked.rows["bright"]
        options = {"C":intensity}
        if label != "alt2":
            options["Cjitter"] = flicker
        if label == "2":
            options.update(Cfixed=fixed,Crandom=random)
            rows["B2"] = stacked
        for name,light in options.items():
            rows[name+label] = collapse(stacked,layers,curve,seed,light)
    if include_all and donor is not None:
        rows["A2"] = add_layers([base,overlay_donor(donor,rng)],[0,0])[0]
    return rows


def linked_measure(table, gate, oracle=False):
    start = time.process_time()
    film = table.film()
    links = film.truth(gate) if oracle else film.links(gate,laptrack=True)
    a = np.flatnonzero(links >= 0)
    b = links[a]
    ids,second = table.rows["true_id"],table.rows["true_id2"]
    same = ((ids[a]>=0) & ((ids[a]==ids[b]) | (ids[a]==second[b])))
    same |= (second[a]>=0) & ((second[a]==ids[b]) | (second[a]==second[b]))
    pieces = hmm_data(film.paths(links))
    cpu = time.process_time()-start
    pairs = [2*int(pair_counts(film,np.array([.8,outer]))[0][0]) for outer in OUTER]
    return dict(points=len(table.rows),neighbors=pairs,wrong=int((~same).sum()),
                links=len(a),false_points=int(np.count_nonzero(ids<0)),merged_truth=int(np.count_nonzero(second>=0)),
                connect_cpu_s=cpu),pieces


def fit_readout(pieces):
    data = combine_hmm(pieces)
    estimates,details = hmm_fit(data,SCENE)
    return estimates[[3,4,1,2]],details,data,estimates


def per_variant(records, replicate=False):
    pieces = [piece for _,piece in records]
    full,detail,_,_ = fit_readout(pieces)
    leave = [fit_readout(pieces[:i]+pieces[i+1:])[0] for i in range(len(pieces))] if len(pieces)>1 else []
    values = np.array([full,*leave])
    additive = np.array([[stats["points"],*stats["neighbors"],stats["wrong"],stats["links"],
                          stats["false_points"],stats["merged_truth"]] for stats,_ in records])
    total = additive.sum(axis=0)
    counts = np.r_[total[None],total-additive] if leave else total[None]
    repeated_ok = (full.tobytes()==fit_readout(pieces)[0].tobytes()) if replicate else None
    return dict(values=values,counts=counts,fit=detail,repeat_bitwise=repeated_ok)


def jackknife(values):
    leave = np.asarray(values)[1:]
    if len(leave)<2:
        return np.full(np.asarray(values).shape[1:],np.nan)
    return np.sqrt((len(leave)-1)/len(leave)*np.sum((leave-leave.mean(axis=0))**2,axis=0))


def zero_for(base, gate, curve, field):
    rng = np.random.default_rng([SEED,field,53])
    choices = np.arange(int(.28*base.frames/2),int(.38*base.frames/2))
    results = {}
    for label,shift in zip(("overlay1","overlay2"),2*rng.choice(choices,2,replace=False)):
        stacked,layers,_ = add_layers([base,base],[0,int(shift)])
        points = collapse(stacked,layers,curve,int(rng.integers(2**62)),stacked.rows["bright"])
        spots = Spots(points.film(),np.empty((0,0)),np.empty(0))
        results[label] = dict(shift_frames=int(shift),**zero_measure(spots,"PBP1b",SCENE,gate,.8))
    results["base"] = zero_measure(Spots(base.film(),np.empty((0,0)),np.empty(0)),"PBP1b",SCENE,gate,.8)
    return results


def movement(table, gate, *, film=None, links=None):
    if film is None:
        film = table.film()
    if links is None:
        links = film.links(gate,laptrack=True)
    a = np.flatnonzero(links>=0)
    r2 = np.sum((film.xy[links[a]]-film.xy[a])**2,axis=1)
    xy = film.xy[a]
    frame = table.rows["frame"][a]
    left = np.column_stack((xy,3.*frame))
    tree = cKDTree(left)
    pairs = tree.query_pairs(2.,output_type="ndarray")
    controls = []
    for lag in (300,400,500):
        shifted = left.copy()
        shifted[:,2] -= 3.*lag
        pairs_lag = tree.sparse_distance_matrix(cKDTree(shifted),2.,output_type="coo_matrix")
        r2dist = pairs_lag.data
        use = r2dist >= .8
        controls.append(np.column_stack([pairs_lag.row[use],pairs_lag.col[use]]))
    keep = np.linalg.norm(xy[pairs[:,0]]-xy[pairs[:,1]],axis=1) >= .8

    def moments(pairs):
        x,y = r2[pairs].T
        return np.array([len(x),x.sum(),y.sum(),x@x,y@y,x@y])
    return np.array([moments(pairs[keep]),moments(np.concatenate(controls))])


def correlation(m):
    n,a,b,aa,bb,ab = m
    norm = np.sqrt(max(0.,(n*aa-a*a)*(n*bb-b*b)))
    return (n*ab-a*b)/norm if norm else np.nan


def prepare(args):
    gate,index,name,curve,zero_curve = args
    power_check()
    start = time.process_time()
    tables = rows_from(HERE/f"{name}_{index:02d}.npz")
    if name in ("main","flat"):
        donor = rows_from(HERE/f"donor_{index:02d}.npz")["D1"] if name=="main" else None
        tables.update(point_variants(tables["D1"],donor,gate,curve,index,name=="main"))
    stats = {method: linked_measure(table,gate,oracle=method.startswith("theta"))
             for method,table in tables.items() if name!="main" or method not in ("D01","theta01")}
    zero = zero_for(tables["D1"],gate,zero_curve,index) if name=="main" else {}
    moves = movement(tables["D1"],gate) if name=="main" else []
    return stats,zero,moves,dict(field=index,pid=os.getpid(),cpu_s=time.process_time()-start,
                                 peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def transform(values, scale):
    if scale == "linear":
        return values
    out = np.full_like(values,np.nan)
    np.log(values[:,:3],where=values[:,:3]>0,out=out[:,:3])
    valid = (values[:,3]>0)&(values[:,3]<1)
    out[valid,3] = logit(values[valid,3])
    return out


def inv(values,scale):
    return np.c_[np.exp(values[:,:3]),expit(values[:,3])] if scale=="log" else values


def x_at(table, ring):
    return table["counts"][:,ring+1]/np.maximum(table["counts"][:,0],1)


def intercept(x,y):
    return y[0]-x[0][:,None]*(y[1]-y[0])/(x[1]-x[0])[:,None]


def quadratic_intercept(x,y):
    out = np.zeros_like(y[0])
    for i in range(3):
        j,k = [n for n in range(3) if i != n]
        out += y[i]*(x[j]*x[k]/((x[i]-x[j])*(x[i]-x[k])))[:,None]
    return out


def mhr_results(tables, gate, ring=1):
    base,true,theta = [tables[key] for key in ("D1","D2","theta")]
    x1,xt = x_at(base,ring),x_at(true,ring)
    results, details = [],{}
    for scale in ("log","linear"):
        orig,dense,ref = [transform(d["values"],scale) for d in (base,true,theta)]
        reference_bias = orig-ref
        true_slope = (dense-orig)/(xt-x1)[:,None]
        true_int = intercept([x1,xt],[orig,dense])
        with np.errstate(divide="ignore", invalid="ignore"):
            high = (true_int-ref)/reference_bias
        for name,items in tables.items():
            if name in ("D05","D1","D3","C3","Cjitter3","theta","D01","theta01"):
                continue
            x = x_at(items,ring)
            values = transform(items["values"],scale)
            slope = (values-orig)/(x-x1)[:,None]
            corrected = intercept([x1,x],[orig,values])
            with np.errstate(divide="ignore", invalid="ignore"):
                miss = 1-slope/true_slope
                remain = (corrected-ref)/reference_bias
            discrepancy = remain-(high+miss*(1-high))
            check = np.abs(discrepancy[np.isfinite(discrepancy)])
            if len(check) and check.max() > 1.e-10:
                raise ArithmeticError(f"MHR identity failed for {name}, gate {gate}, {scale}: {check.max()}")
            original_units = inv(corrected,scale)
            details[(name,scale)] = original_units
            third_name = {"C2":"C3","D2":"D3","Cjitter2":"Cjitter3"}.get(name)
            if third_name in tables:
                third = tables[third_name]
                x3,y3 = x_at(third,ring),transform(third["values"],scale)
                quad = quadratic_intercept([x1,x,x3],[orig,values,y3])
                fit_x = np.stack((x1,x,x3))
                fit_y = np.stack((orig,values,y3))
                centered = fit_x-fit_x.mean(axis=0)
                line3 = fit_y.mean(axis=0)-fit_x.mean(axis=0)[:,None]*(
                    (centered[:,:,None]*fit_y).sum(axis=0)/(centered**2).sum(axis=0)[:,None])
                with np.errstate(divide="ignore",invalid="ignore"):
                    bend = (quad-corrected)/(orig-corrected)
            else:
                quad = line3 = bend = np.full_like(corrected,np.nan)
            for j,metric in enumerate(METRICS):
                bias_se = jackknife(reference_bias[:,j])
                results.append(dict(gate=gate,outer_um=OUTER[ring],method=name,scale=scale,metric=metric,
                    M=miss[0,j],M_se=jackknife(miss[:,j]),H=high[0,j],H_se=jackknife(high[:,j]),
                    R=remain[0,j],R_se=jackknife(remain[:,j]),identity_difference=discrepancy[0,j],
                    baseline_bias=reference_bias[0,j],baseline_bias_se=bias_se,
                    status="resolved" if np.isfinite(reference_bias[0,j]) and abs(reference_bias[0,j])>=2*bias_se else '\u672a\u5224\u5b9a',
                    true_slope=true_slope[0,j],overlay_slope=slope[0,j],
                    estimate=original_units[0,j],estimate_se=jackknife(original_units[:,j]),
                    three_density_line=inv(line3,scale)[0,j],quadratic=inv(quad,scale)[0,j],
                    bend_fraction=bend[0,j],negative_intercept=bool(original_units[0,j]<0)))
    return results,details


def zero_summary(records, gate, folds=None):
    totals = {}
    rows = [r for r in records]
    for name in ("base","overlay1","overlay2"):
        vector = np.array([[r[name]["points"],r[name]["points"]*r[name]["x"],r[name]["wrong"],r[name]["links"]]
                           for r in rows])
        sums = vector.sum(axis=0)
        totals[name] = np.r_[sums[None],sums-vector]
        if folds is not None:
            totals[name][1:] = [np.sum([[r[name]["points"],r[name]["points"]*r[name]["x"],
                              r[name]["wrong"],r[name]["links"]] for r in group],axis=0) for group in folds]
    base = totals["base"]
    x1,y1 = base[:,1]/base[:,0],base[:,2]/base[:,3]
    values = []
    for method,v in totals.items():
        if method=="base":
            continue
        x2,y2 = v[:,1]/v[:,0],v[:,2]/v[:,3]
        with np.errstate(divide="ignore",invalid="ignore"):
            remaining = 1-x1*(y2-y1)/((x2-x1)*y1)
        values.append(remaining)
    mean = np.mean(values,axis=0)
    info = dict(gate=gate,L=mean[0],L_se=jackknife(mean),zero_Y1=y1[0],zero_Y1_wrong=int(base[0,2]),
                zero_Y1_links=int(base[0,3]),zero_x1=x1[0],L_shift1=values[0][0],L_shift2=values[1][0])
    for name in ("overlay1","overlay2"):
        v=totals[name][0]
        info.update({f"{name}_wrong":int(v[2]),f"{name}_links":int(v[3]),
                     f"{name}_x":v[1]/v[0]})
    return info


def first_crossing(r, values, weights):
    mask = np.isfinite(values) & (weights>0) & (r<=1.2)
    fit = isotonic_regression(values[mask],weights=weights[mask]).x
    radius = r[mask]
    crossing = np.flatnonzero(fit >= .5)
    if not len(crossing):
        return float("nan")
    i = crossing[0]
    return float(np.interp(.5,fit[i-1:i+1],radius[i-1:i+1])) if i else float(radius[i])


def curve_state():
    edges,real = reference_curve()
    tabs = [rows_from(HERE/f"main_{i:02d}.npz")["D1"] for i in range(FIELDS)]
    curve,counts,mass = curve_stats(tabs,edges,(127,193,257,331))
    zero,zero_counts,_ = curve_stats(tabs,edges,(300,400,500))
    return (edges,real,curve,counts,mass,smooth_curve(edges,curve,counts[1],.8),
            smooth_curve(edges,zero,zero_counts[1],.8))


def fold_job(job):
    gate,kind,omitted,folder = job
    path = folder/f"leave_{omitted:02d}.json"
    if path.exists():
        return json.loads(path.read_text())
    power_check()
    wall, cpu = time.perf_counter(),time.process_time()
    fields = [i for i in range(FIELDS) if i != omitted]
    tabs = {i:rows_from(HERE/f"{kind}_{i:02d}.npz")["D1"] for i in fields}
    edges,_ = reference_curve()
    raw,counts,_ = curve_stats(tabs.values(),edges,(127,193,257,331))
    curve = smooth_curve(edges,raw,counts[1],.8)
    # The flat control uses an independent estimate from its own D1 just as
    # the scene with state contrast does.
    methods = defaultdict(list)
    zeroes = []
    if kind=="main":
        raw,counts,_ = curve_stats(tabs.values(),edges,(300,400,500))
        zero_curve = smooth_curve(edges,raw,counts[1],.8)
    for i,table in tabs.items():
        variants = point_variants(table,None,gate,curve,i,kind=="main")
        for method,value in variants.items():
            if method in CURVE_METHODS:
                methods[method].append(linked_measure(value,gate))
        if kind=="main":
            zeroes.append(zero_for(table,gate,zero_curve,i))
    fit_start = time.process_time()
    results = {}
    for method,parts in methods.items():
        values,detail,_,_ = fit_readout([data for _,data in parts])
        totals = np.sum([[s["points"],*s["neighbors"],s["wrong"],s["links"],
                          s["false_points"],s["merged_truth"]] for s,_ in parts],axis=0)
        results[method] = dict(values=values.tolist(),counts=totals.tolist(),status=detail["status"])
    profile = dict(wall_s=time.perf_counter()-wall,cpu_s=time.process_time()-cpu,
                   fit_cpu_s=time.process_time()-fit_start,
                   connect_cpu_s=sum(s["connect_cpu_s"] for group in methods.values() for s,_ in group),
                   peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   pid=os.getpid())
    data = dict(variants=results,zero=zeroes,profile=profile)
    write_json(path,data)
    return data


def gap_rows(tables, gate, kind):
    rows = []
    base,truth = tables["D1"],tables["D2"]
    for i,outer in enumerate(OUTER):
        for name in ("Cfixed2","C2","Crandom2","B2"):
            over = tables[name]
            wrong = lambda d: d["counts"][:,4]/d["counts"][:,5]
            truth_slope = (wrong(truth)-wrong(base))/(x_at(truth,i)-x_at(base,i))
            overlay_slope = (wrong(over)-wrong(base))/(x_at(over,i)-x_at(base,i))
            ratio = overlay_slope/truth_slope
            rows.append(dict(gate=gate,scenario=kind,outer_um=outer,method=name,
                             true_slope=truth_slope[0],overlay_slope=overlay_slope[0],
                             ratio=ratio[0],ratio_se=jackknife(ratio),M=1-ratio[0]))
    return rows


def dilution_rows(tables,gate):
    delta = tables["D01"]["values"]-tables["theta01"]["values"]
    estimate = tables["theta01"]["values"][0]
    return [dict(gate=gate,metric=q,theta=estimate[i],delta=delta[0,i],
                 delta_se=jackknife(delta[:,i]),difference_ratio=delta[0,i]/estimate[i])
            for i,q in enumerate(METRICS)]


def canonical_payload(pieces):
    squared,offsets = combine_hmm(pieces)
    n = len(offsets)-1
    return lambda var,tr: LIB.radial_nll(ptr(offsets),ptr(squared),n,ptr(var),ptr(tr))


def amplification(base, overlay, gate):
    _,detail,_,est = fit_readout(base)
    _,_,_,doubled = fit_readout(overlay)
    db,df,_,off,on = est
    sigma2=SCENE.noise**2
    origin = np.log([2*sigma2+2*SCENE.dt*db,2*sigma2+2*SCENE.dt*df,off,on])
    f1,f2 = canonical_payload(base),canonical_payload(overlay)
    step = np.eye(4)*.001

    def likelihood(f,t):
        var = np.exp(t[:2])
        rate = np.exp(t[2:])
        transition = -np.expm1(-rate.sum()*SCENE.dt)*rate/rate.sum()
        p,q = transition
        return f(var,np.array([1-p,p,q,1-q]))

    gradient = lambda f: np.array([(likelihood(f,origin+d)-likelihood(f,origin-d))/.002 for d in step])
    hessian = np.array([[(likelihood(f1,origin+d+e)-likelihood(f1,origin+d-e)
                          -likelihood(f1,origin-d+e)+likelihood(f1,origin-d-e))/.000004
                         for e in step] for d in step])
    active = [1,2,3] if est[0]<1.e-5 else list(range(4))
    g1,g2 = gradient(f1),gradient(f2)
    active_hessian = hessian[np.ix_(active,active)]
    change = np.zeros(4)
    eigen = np.linalg.eigvalsh(active_hessian)
    if eigen[0]>0:
        change[active] = -np.linalg.solve(2*active_hessian,(g2-2*g1)[active])
    else:
        change[:] = np.nan

    def readout(t):
        _,vf,koff,kon = np.exp(t)
        return np.array([koff,kon,(vf-2*sigma2)/(2*SCENE.dt),kon/(koff+kon)])

    expected = readout(origin+change)-readout(origin)
    observed = doubled[[3,4,1,2]]-est[[3,4,1,2]]
    return [dict(gate=gate,metric=q,forecast=expected[i],observed=observed[i],
                 predicted_to_observed=expected[i]/observed[i],
                 direction_correct=bool(np.sign(expected[i])==np.sign(observed[i])),
                 minimum_eigenvalue=eigen[0],condition_number=np.linalg.cond(active_hessian),
                 baseline_fit_status=detail["status"],fixed_bound_variance=0 not in active,
                 gradient_at_fit=np.linalg.norm(g1[active])) for i,q in enumerate(METRICS)]


def write_export(name, tables):
    rows = np.concatenate([table.rows for table in tables])
    ids = rows["true_id"].copy()
    ids2 = rows["true_id2"].copy()
    fields = np.repeat(np.arange(len(tables),dtype=np.int32),[len(t.rows) for t in tables])
    for labels in (ids,ids2):
        valid = labels>=0
        labels[valid] += fields[valid].astype(np.int64)*(1<<49)
    write_npz(ROOT/f"{name}.npz",field=fields,frame=rows["frame"],x_um=rows["x_um"],
              y_um=rows["y_um"],bright=rows["bright"],true_id=ids,true_id2=ids2,state=rows["state"])


def prepare_job(job):
    gate,index,kind,curve,zero_curve,out = job
    path = out/f"{kind}_{index:02d}.npz"
    side = path.with_suffix(".json")
    if path.exists() and side.exists():
        metadata = json.loads(side.read_text())
        with np.load(path) as cached:
            pieces = {name:(stats,(cached[name+"_jump"],cached[name+"_offset"]))
                      for name,stats in metadata["methods"].items()}
        return pieces,metadata["zero"],np.asarray(metadata["moves"]),metadata["timing"]
    stats,zero,moves,info = prepare((gate,index,kind,curve,zero_curve))
    arrays = {}
    for name,(_,piece) in stats.items():
        arrays[name+"_jump"],arrays[name+"_offset"] = piece
    write_npz(path,**arrays)
    write_json(side,dict(methods={name:v for name,(v,_) in stats.items()},zero=zero,
                         moves=np.asarray(moves).tolist(),timing=info))
    return stats,zero,moves,info


def fit_job(job):
    name,records,out,repeat = job
    side = out/f"fit_{name}.json"
    if side.exists():
        stored=json.loads(side.read_text())
        return name,{**stored,"counts":np.asarray(stored["counts"]),"values":np.asarray(stored["values"])}
    power_check()
    start,cpu=time.perf_counter(),time.process_time()
    result=per_variant(records,repeat)
    active=time.process_time()-cpu
    result.update(hmm_cpu_s=active,wall_s=time.perf_counter()-start,pid=os.getpid(),
                  peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write_json(side,dict(result,counts=result["counts"].tolist(),values=result["values"].tolist()))
    print(name,result["hmm_cpu_s"],result["fit"]["status"],flush=True)
    return name,result


def map_jobs(function,jobs,workers):
    if workers == 1:
        return list(map(function,jobs))
    with ProcessPoolExecutor(max_workers=workers-1,mp_context=mp.get_context("fork")) as pool:
        pending = {i:pool.submit(function,job) for i,job in enumerate(jobs) if i%workers != 0}
        local = {i:function(job) for i,job in enumerate(jobs) if i%workers == 0}
        return [local[i] if i in local else pending[i].result() for i in range(len(jobs))]


def analysis(gate, workers, stage, trial):
    power_check()
    wall=time.perf_counter()
    edges,_,_,_,mass,curve,zcurve = curve_state()
    root = ROOT/("analysis_pilot" if trial else "analysis")
    root.mkdir(exist_ok=True)
    folder = root/f"g{gate:.2f}"
    folder.mkdir(exist_ok=True)
    groups = ("main",) if trial else ("main","flat","dilute")
    for kind in groups:
        directory = folder/kind
        directory.mkdir(exist_ok=True)
        selected_curve = curve
        if kind=="flat":
            raw,counts,_=curve_stats([rows_from(HERE/f"flat_{i:02d}.npz")["D1"] for i in range(FIELDS)],
                                     edges,(127,193,257,331))
            selected_curve=smooth_curve(edges,raw,counts[1],.8)
        prepared = map_jobs(prepare_job,[(gate,i,kind,selected_curve,zcurve,directory)
                                        for i in range(2 if trial else FIELDS)],workers)
        collected = {key:[point[0][key] for point in prepared] for key in prepared[0][0]}
        if stage == "prepare":
            continue
        keys = list(collected)
        if trial:
            keys = ["theta","D1","D2","C2","D3"]
        results = dict(map_jobs(fit_job,[(key,collected[key],directory,key=="D1") for key in keys],workers))
        folds = None
        if not trial and kind in ("main","flat"):
            folds = map_jobs(fold_job,[(gate,kind,i,directory) for i in range(FIELDS)],workers)
            for i,fold in enumerate(folds):
                for method,row in fold["variants"].items():
                    results[method]["values"][i+1] = row["values"]
                    results[method]["counts"][i+1] = row["counts"]
        if kind=="main" and not trial:
            zeroes = zero_summary([p[1] for p in prepared],gate,[f["zero"] for f in folds])
            moments = sum(p[2] for p in prepared)
            records,estimates = mhr_results(results,gate)
            alarms = []
            d1 = results["D1"]
            for i,q in enumerate(METRICS):
                c = next(r for r in records if r["method"]=="C2" and r["scale"]=="log" and r["metric"]==q)
                c_est = estimates[("C2","log")][:,i]
                y = d1["values"][:,i]
                alarm = dict(metric=q,**zeroes,
                    ring_same_over_lag=(mass[0,(edges[:-1]>=.8)&(edges[1:]<=2)].sum() /
                                        mass[1,(edges[:-1]>=.8)&(edges[1:]<=2)].sum()),
                    motion_corr_same=correlation(moments[0]),motion_corr_shifted=correlation(moments[1]),
                    bend_fraction=c["bend_fraction"],linear_negative=bool(estimates[("C2","linear")][0,i]<0),
                    delta_shift_fraction_of_original=(estimates[("Calt2","log")][0,i]-c_est[0])/y[0],
                    delta_random_fraction_of_original=(estimates[("Crandom2","log")][0,i]-c_est[0])/y[0],
                    delta_scales_fraction_of_original=(estimates[("C2","linear")][0,i]-c_est[0])/y[0],
                    corrected=c_est[0])
                alarms.append(alarm)
            slope = gap_rows(results,gate,kind)
            amp = amplification(
                [p[1] for p in collected["D1"]],[p[1] for p in collected["C2"]],gate)
            wrong = lambda d:d["counts"][:,4]/d["counts"][:,5]
            actual=wrong(results["D1"])
            corrected_wrong=intercept([x_at(results["D1"],1),x_at(results["C2"],1)],
                                      [actual[:,None],wrong(results["C2"])[:,None]])[:,0]
            write_json(folder/"main_diagnostics.json",dict(alarms=alarms,amplification=amp,records=records,
                                                          slopes=slope,wrong_true=actual[0],wrong_true_se=jackknife(actual),
                                                          wrong_intercept=corrected_wrong[0],
                                                          wrong_intercept_se=jackknife(corrected_wrong)))
            if gate==GATES[0]:
                raw_fields = [rows_from(HERE/f"main_{i:02d}.npz") for i in range(FIELDS)]
                for key in ("D1","D2","C2"):
                    tabs = [data[key] if key!="C2" else point_variants(data["D1"],data["D1"],gate,curve,i,False)[key]
                            for i,data in enumerate(raw_fields)]
                    write_export(key,tabs)
        if kind=="flat":
            write_json(folder/"flat_diagnostics.json",gap_rows(results,gate,kind))
        if kind=="dilute":
            write_json(folder/"dilute_diagnostics.json",dilution_rows(results,gate))
        measurements = {name:dict(counts=record["counts"].tolist(),values=record["values"].tolist(),
                                  fit=record["fit"],repeat_bitwise=record["repeat_bitwise"])
                        for name,record in results.items()}
        write_json(directory/"summary.json",measurements)
    print(json.dumps(dict(gate=gate,workers=workers,wall_s=time.perf_counter()-wall,stage=stage,trial=trial)))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gate",type=float,choices=GATES)
    parser.add_argument("--workers",type=int,choices=(1,2,3),default=1)
    parser.add_argument("--stage",choices=("prepare","fit"),default="fit")
    parser.add_argument("--trial",action="store_true")
    args=parser.parse_args()
    analysis(args.gate,args.workers,args.stage,args.trial)
