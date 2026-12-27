from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import json
import time

import numpy as np
from scipy import stats

from common import GATES, OUT, SEED, SHM, measured, repeat_ids, save_json
from hmm_likelihood import INITIAL, PARAMETERS, fit, pack, self_test
from track import COUNTS, track_path


ARMS = {"same":(0,1,2,3,4), "cross":(0,1,2,4), "natural":(0,2)}
SEEN_DOUBLE = tuple(COUNTS.index(name) for name in ("seen_070","seen_080"))
SHIFTED_DOUBLE = tuple(COUNTS.index(name) for name in ("shifted_070","shifted_080"))
PACKED = {}
FIT_INPUTS = {}


def interval(raw,corrected,deleted,unavailable):
    result=dict(raw_difference=float(raw),corrected_difference=float(corrected),
                remaining=float(corrected/raw) if raw!=0 else None,blocks=len(deleted),
                failed_resamples=unavailable,raw_ci=None,ci=None)
    if len(deleted)<3 or unavailable:
        return result
    covariance=(len(deleted)-1)**2/len(deleted)*np.cov(deleted.T,ddof=1)
    critical=stats.t.ppf(.975,len(deleted)-1)
    lo,hi,finite=fieller_limits(raw,corrected,covariance,critical)
    if finite:
        result["ci"]=[float(lo),float(hi)]
    return result


def pack_pair(task):
    item,repeats,phase=task
    key,kind=item["key"],item["kind"]
    numeric=OUT/f"blocks_{phase}_{repeats}_{key}.npz"
    target=SHM/"links"/f"pack_{repeats}_{key}.npz"
    if numeric.is_file() and target.is_file():
        return str(target)
    with measured("hmm_pack", key):
        counts=np.zeros((12,6,len(COUNTS)),dtype=np.int64)
        neighbors=np.zeros((12,2),dtype=np.int64)
        short=np.zeros((12,2,6,100),dtype=np.int64)
        double=np.zeros((12,2,6,100,100),dtype=np.int64)
        steps=np.zeros((12,2,6),dtype=np.int64)
        longer={}
        for block in range(12):
            pieces={(gate,mode):[] for gate,mode in product(range(2),ARMS[kind])}
            for repeat in repeat_ids(repeats):
                with np.load(track_path(key,repeat,block)) as archive:
                    counts[block]+=archive["counts"]
                    neighbors[block]+=archive["q1_neighbor"]
                    totals=archive["single"].sum(axis=-1)
                    for gate,mode in pieces:
                        sequence=archive[f"seq_{mode}_{gate}"]
                        n=int(np.count_nonzero(sequence!=255))
                        if n!=totals[mode,gate]:
                            raise ValueError(f"{key} repeat {repeat} block {block}: HMM path and histogram disagree")
                        steps[block,gate,mode]+=n
                        path=pack(sequence,short[block,gate,mode],double[block,gate,mode])
                        if path.size:
                            pieces[gate,mode].append(path)
            for (gate,mode),paths in pieces.items():
                longer[f"long_{block}_{gate}_{mode}"]=np.concatenate(paths) if paths else np.empty(0,dtype=np.uint8)
        check=dict(counts=counts,q1_neighbor=neighbors,steps=steps,short=short,double=double)
        for path,compress,data in ((target,np.savez,dict(**check,**longer)),
                                   (numeric,np.savez_compressed,check)):
            draft=path.with_suffix(".writing")
            with draft.open("wb") as stream:
                compress(stream,**data)
            draft.replace(path)
    return str(target)


def load_inputs(label,gate,kind,keys):
    datasets=[PACKED[key] for key in keys]
    counts=sum(data["counts"] for data in datasets)
    neighbors=sum(data["q1_neighbor"] for data in datasets)
    short=sum(data["short"][:,gate] for data in datasets)
    double=sum(data["double"][:,gate] for data in datasets)
    steps=sum(data["steps"][:,gate] for data in datasets)
    sequences={(block,mode):tuple(data[f"long_{block}_{gate}_{mode}"] for data in datasets
                                  if data[f"long_{block}_{gate}_{mode}"].size)
               for block,mode in product(range(12),ARMS[kind])}
    parts=(counts,neighbors,short,double,steps)
    return parts,tuple(x.sum(axis=0) for x in parts),sequences


def fit_main(source,gate,kind,omitted,starting):
    by_block,total,paths=source
    counts,neighbors,short,double,steps=total if omitted<0 else tuple(
        pooled-parts[omitted] for pooled,parts in zip(total,by_block))
    points=counts[:,0].astype(float)
    curves={i:(short[i],double[i],tuple(path for block in range(12) if block!=omitted
                                      for path in paths[block,i]),int(steps[i]))
            for i in ARMS[kind]}
    details={}
    prior={} if starting is None else starting.get("hmm",{})

    def estimate(label,weighted,normalization,fallback=INITIAL):
        guesses=[np.asarray(prior[label]["x"])] if label in prior else [np.asarray(fallback)]
        if omitted<0 and not np.array_equal(guesses[0],INITIAL):
            guesses.append(INITIAL)
        result=fit(weighted,gate,normalization,guesses)
        details[label]=result
        return np.log(result["values"])

    raw=[]
    for i in range(1 if kind=="natural" else 2):
        if steps[i]<200:
            raise ValueError(f"HMM arm {i} has only {steps[i]} steps")
        raw.append(estimate(f"raw_{i}",[(curves[i],1.)],steps[i]))
    raw=np.stack(raw)
    projection_errors={}

    def projection(label,first,added,scale):
        if points[first]<=0 or points[added]<=0:
            projection_errors[label]="Empty image branch"
            return None
        weights=((1-scale)/points[first],scale/points[added])
        weighted=list(zip((curves[first],curves[added]),weights))
        try:
            value=estimate(label,weighted,steps[first]/points[first],details[f"raw_{first}"]["x"])
        except ValueError as error:
            projection_errors[label]=str(error)
            return None
        details[label]["weights"]=list(weights)
        details[label]["signed_steps_per_point"]=float(sum(w*curve[3] for curve,w in weighted))
        return value

    output=dict(raw=raw.tolist(),hmm=details,projection_errors=projection_errors,steps=steps.tolist())
    near=counts[:,SEEN_DOUBLE[gate]]/np.maximum(points,1)
    if kind=="natural":
        increment=near[2]-near[0]
        output.update(x=counts[0,SHIFTED_DOUBLE[gate]]/points[0],visible_neighbors=near[[0,2]].tolist())
        if increment>0:
            c=near[0]/increment
            output["c"]=c
            value=projection("zero",0,2,-c)
            if value is not None:
                output["corrected"]=value.tolist()
        else:
            projection_errors["zero"]="Natural self-copy did not increase visible neighbors"
        value=projection("double",0,2,-1)
        if value is not None:
            output["control"]=value.tolist()
        return output
    n0=counts[0,3]/points[0]
    ntrue=neighbors[0]/points[0]
    ncopy=neighbors[1]/points[4]
    output["q1_raw"]=(raw[1]-raw[0]).tolist()
    if ncopy>n0:
        fraction=(ntrue-n0)/(ncopy-n0)
        output["match"]=dict(n0=n0, ntrue=ntrue, ncopy=ncopy, fraction=fraction)
        for method, label, arm in (("image","match",2),("points","unmerged",4)):
            value=projection(label,0,arm,fraction)
            if value is not None:
                output[f"q1_{method}"]=(value-raw[0]).tolist()
    else:
        projection_errors["match"]="Self-copy did not increase separately detected neighbors"
    if kind=="same":
        output.update(q2_raw=(raw[1]-raw[0]).tolist(),visible_neighbors=near[:4].tolist())
        increments=near[2:4]-near[:2]
        controls=[("double","q2_den_double","q2_double",[1,1])]
        if np.all(increments>0):
            cs=(near[:2]/increments).tolist()
            controls.append(("zero","q2_den","q2_image",cs))
            output["c"]=cs
        else:
            projection_errors["zero"]="Visible neighbors failed to increase"
        for name, den, num, multipliers in controls:
            z=[projection(f"{name}_{n}",n,n+2,-multipliers[n]) for n in range(2)]
            if all(value is not None for value in z):
                output.update({den:(raw[0]-z[0]).tolist(),num:(z[1]-z[0]).tolist(),
                               name:np.stack(z).tolist()})
    return output


def fit_unit(task):
    label,gate,kind,omitted,starting=task
    cpu=time.process_time()
    with measured("fit_hmm",f"{kind}/{label}/{GATES[gate]}/{omitted}"):
        try:
            estimate=fit_main(FIT_INPUTS[label,gate,kind],gate,kind,omitted,starting)
            error=None
        except (ValueError,FloatingPointError) as exc:
            estimate=None
            error=str(exc)
    return ((label,gate,kind),omitted,estimate,error,time.process_time()-cpu)


def result_row(label, gate, question, method, estimate, den, num, raw, k):
    raw_samples=estimate
    estimate=[row if row is not None and den in row and num in row else None for row in raw_samples]
    raw_full=raw_samples[0]
    original=raw_full[raw][k] if raw_full is not None and raw in raw_full else None
    original_leave=np.array([row[raw][k] for row in raw_samples[1:] if row is not None and raw in row])
    original_ci=None
    original_se=None
    if original is not None and len(original_leave)==len(estimate)-1:
        original_se=float(np.sqrt((len(original_leave)-1)*original_leave.var()))
        margin=stats.t.ppf(.975,len(original_leave)-1)*original_se
        original_ci=[original-margin,original+margin]
    full=estimate[0]
    if full is None:
        return dict(group=label,gate_um=gate,question=question,method=method,readout=PARAMETERS[k],
                    raw_difference=original,raw_ci=original_ci,remaining=None,ci=None,
                    failed_resamples=sum(row is None for row in estimate))
    d,n=full[den][k],full[num][k]
    leave=np.asarray([[row[den][k],row[num][k]] for row in estimate[1:] if row is not None])
    main=interval(d,n,leave,len(estimate)-1-len(leave))
    main["raw_difference"]=original
    main["raw_ci"]=original_ci
    main["raw_se"]=original_se
    if len(leave)==len(estimate)-1:
        main["joint_cov"]=((len(leave)-1)**2/len(leave)*np.cov(leave.T,ddof=1)).tolist()
        if label=="all" and len(original_leave)==len(leave):
            main["leave_for_power"]=np.column_stack((original_leave,leave)).tolist()
    if question.startswith("Q1") and main["remaining"] is not None:
        main["remaining"]=1-main["remaining"]
        if main["ci"] is not None:
            main["ci"]=[1-x for x in reversed(main["ci"])]
    main.update(group=label,gate_um=gate,question=question,method=method,readout=PARAMETERS[k],
                denominator=d,numerator=n)
    return main


def natural_slopes(rows):
    estimates=[]
    for column in zip(*(x["fits"] for x in rows)):
        if any(row is None or "x" not in row for row in column):
            estimates.append(None)
            continue
        x=np.array([r["x"] for r in column])
        x-=x.mean()
        square=x@x
        if square<=0:
            estimates.append(None)
            continue
        raw=np.array([r["raw"][0] for r in column])
        slopes=dict(q3_raw=(x@raw/square).tolist())
        for field, method in (("corrected","image"),("control","double")):
            if all(field in row for row in column):
                values=np.array([row[field] for row in column])
                slopes[f"q3_{method}"]=(x@values/square).tolist()
        estimates.append(slopes)
    return estimates


def summarize(results):
    rows=[]
    for result in results:
        label,gate,kind,estimate=(result[key] for key in ("label","gate_um","kind","fits"))
        if kind=="natural":
            continue
        cases=[("Q1_same" if kind=="same" else "Q1_cross","image","q1_raw","q1_image","q1_raw"),
               ("Q1_same" if kind=="same" else "Q1_cross","points","q1_raw","q1_points","q1_raw")]
        if kind=="same":
            cases += [("Q2","image","q2_den","q2_image","q2_raw"),
                      ("Q2","double","q2_den_double","q2_double","q2_raw")]
        rows.extend(result_row(label,gate,q,m,estimate,d,n,r,k)
                    for (q,m,d,n,r),k in product(cases,range(4)))
    for gate in GATES:
        natural=[r for r in results if r["kind"]=="natural" and r["gate_um"]==gate]
        if not natural:
            continue
        by_film={}
        for unit in natural:
            by_film.setdefault(unit["label"].split("s")[0],[]).append(unit)
        for label, group in [("all",natural),*sorted(by_film.items())]:
            slopes=natural_slopes(group)
            for method in ("image","double"):
                rows.extend(result_row(label,gate,"Q3",method,slopes,"q3_raw",f"q3_{method}",
                                       "q3_raw",k) for k in range(4))
    return rows


def judgments(rows, usable):
    verdicts={}
    for question in ("Q1_same","Q1_cross","Q2","Q3"):
        tested=[r for r in rows if r["group"]=="all" and r["question"]==question]
        keyed={(r["gate_um"],r["readout"],r["method"]):r for r in tested}
        native=question=="Q3"
        threshold=.5 if native else .25
        control="points" if question.startswith("Q1") else "double"
        gates=[]
        for gate,readout in product(GATES,("off",) if native else ("off","on")):
            row=keyed.get((gate,readout,"image"),{})
            raw=row.get("raw_ci")
            ci=row.get("ci")
            ctrl=keyed.get((gate,readout,control),{}).get("ci")
            gates.append(dict(gate_um=gate,readout=readout,
                alpha=bool(raw is not None and raw[0]>0),
                beta=(None if native else bool(ctrl is not None and ctrl[0]>.25)),
                gamma=bool(ci is not None and ci[0]>=-threshold and ci[1]<=threshold),
                outside=bool(ci is not None and (ci[0]>threshold or ci[1]<-threshold))))
        baseline=all(cell["alpha"] and cell["beta"] is not False for cell in gates)
        verdict='undecided'
        if usable[question] and baseline:
            if all(cell["gamma"] for cell in gates):
                verdict='pass'
            elif any(cell["outside"] for cell in gates):
                verdict='fail'
        verdicts[question]=dict(verdict=verdict,noise_pass=usable[question],criteria=gates)
    return verdicts


def fieller_limits(x, y, covariance, critical):
    a=x*x-critical**2*covariance[0,0]
    b=-2*(x*y-critical**2*covariance[0,1])
    c=y*y-critical**2*covariance[1,1]
    discriminant=b*b-4*a*c
    root=np.sqrt(np.maximum(discriminant,0))
    denominator=2*np.where(a>0,a,1)
    return (-b-root)/denominator,(-b+root)/denominator,(a>0)&(discriminant>=0)


def power(rows):
    """Predict passage after doubling information with perfect correction."""
    simulation=np.random.default_rng([SEED,881])
    result={}
    draws=30000
    critical=stats.t.ppf(.975,11)
    for q in ("Q1_same","Q1_cross","Q2","Q3"):
        keyed={(r["gate_um"],r["readout"],r["method"]):r for r in rows
               if r["group"]=="all" and r["question"]==q}
        selected=[]
        for gate,readout in product(GATES,("off",) if q=="Q3" else ("off","on")):
            image=keyed.get((gate,readout,"image"),{})
            method="points" if q.startswith("Q1") else "double"
            control=keyed.get((gate,readout,method),{}) if q!="Q3" else None
            selected.append((image,control))
        if any("leave_for_power" not in cell for pair in selected for cell in pair if cell is not None):
            result[q]=dict(correction_only=0.0,joint=0.0,reason="measurement unavailable")
            continue
        columns, centers, conditions=[],[],[]
        for image,control in selected:
            start=len(centers)
            conditions.append(start)
            d=image["denominator"]
            centers.extend((image["raw_difference"],d,d if q.startswith("Q1") else 0))
            columns.append(np.asarray(image["leave_for_power"]))
            if control is not None:
                centers.extend((control["denominator"],control["numerator"]))
                columns.append(np.asarray(control["leave_for_power"])[:,1:])
        leave=np.column_stack(columns)
        n=len(leave)
        covariance=(n-1)**2/(2*n)*np.cov(leave.T,ddof=1)
        sim=simulation.multivariate_normal(centers,covariance,size=draws).T
        correct=np.ones(draws,dtype=bool)
        joint=correct.copy()
        probabilities=[]
        for start in conditions:
            cut=.5 if q=="Q3" else .25
            middle=1 if q.startswith("Q1") else 0
            band=slice(start+1,start+3)
            lo,hi,finite=fieller_limits(*sim[band],covariance[band,band],critical)
            passed=finite&(lo>=middle-cut)&(hi<=middle+cut)
            probabilities.append(float(passed.mean()))
            alpha=sim[start]>critical*np.sqrt(covariance[start,start])
            correct &= passed
            joint &= passed&alpha
            if q!="Q3":
                band=slice(start+3,start+5)
                lo,hi,finite=fieller_limits(*sim[band],covariance[band,band],critical)
                joint &= finite&((hi<.75) if q.startswith("Q1") else (lo>.25))
        result[q]=dict(correction_only=float(correct.mean()),joint=float(joint.mean()),
                       cells=probabilities, simulations=draws)
    return result


def score(name,repeats,details,workers):
    started=time.monotonic()
    accepted=[row for row in details if row["passed"]]
    with ProcessPoolExecutor(max_workers=min(workers,max(1,len(accepted)))) as pool:
        prepared=list(pool.map(pack_pair,[(row,repeats,name) for row in accepted],chunksize=1))
    pack_elapsed=time.monotonic()-started
    for row,path in zip(accepted,prepared):
        with np.load(path) as archive:
            PACKED[row["key"]]={field:archive[field] for field in archive.files}
    catalogue=[]
    usable={}
    recording={}
    for kind in ("same","cross","natural"):
        subset=[row for row in details if row["kind"]==kind]
        complete=bool(subset) and all(row["passed"] for row in subset)
        usable[{"same":"Q1_same","cross":"Q1_cross","natural":"Q3"}[kind]]=complete
        if kind=="same":
            usable["Q2"]=complete
        pairs=[]
        by_film={}
        for item in subset:
            if not item["passed"]:
                continue
            key=item["key"]
            pairs.append(key)
            for film in {film for film,_ in item["pair"]}:
                by_film.setdefault(film,[]).append(key)
            catalogue.extend((key,gate,kind,[key]) for gate in range(2))
        if pairs and kind!="natural" and name!="bench":
            catalogue.extend(("all",gate,kind,pairs) for gate in range(2))
            for film, group in sorted(by_film.items()):
                catalogue.extend((film,gate,kind,group) for gate in range(2))
        recording[kind]=len(pairs)
    for label,gate,kind,keys in catalogue:
        FIT_INPUTS[label,gate,kind]=load_inputs(label,gate,kind,keys)
    load_elapsed=time.monotonic()-started-pack_elapsed
    omitted=(0,6,11) if name=="bench" else range(12)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        full=list(pool.map(fit_unit,[(*key,-1,None) for key in FIT_INPUTS],chunksize=1))
        tasks=[(*key,b,estimate) for key,_,estimate,_,_ in full for b in omitted]
        leave=list(pool.map(fit_unit,tasks,chunksize=1))
    if name=="bench":
        timings={kind:[(omit,cpu) for (_,_,k),omit,_,_,cpu in full+leave if k==kind]
                 for kind in ARMS}
        if any(not times for times in timings.values()):
            raise ValueError("HMM benchmark did not cover every comparison kind")
        projected={}
        for kind,times in timings.items():
            start=max(cpu for omit,cpu in times if omit<0)
            block=max(cpu for omit,cpu in times if omit>=0)
            projected[kind]=dict(full_fit_cpu_s=start,delete_fit_cpu_s=block,
                                 per_pair_both_gates_cpu_s=2*(start+12*block))
        # Every pair is fitted by itself, in the pooled fit, and in each
        # applicable movie-level fit. A single pooled draw can span all pairs.
        multiplicities={"same":15*3,"cross":12*4,"natural":15}
        counts={"same":15,"cross":12,"natural":15}
        cpu_total=sum(multiplicities[k]*r["per_pair_both_gates_cpu_s"] for k,r in projected.items())
        pooled_tail=max(counts[k]*(r["full_fit_cpu_s"]+r["delete_fit_cpu_s"])
                        for k,r in projected.items())
        target_workers=min(workers,48)
        projected_wall=cpu_total/target_workers+pooled_tail+(pack_elapsed+load_elapsed)*42/len(accepted)
        raw_check=[]
        for (label,gate,kind),_,estimate,_,_ in full:
            if kind=="natural" and estimate is not None:
                original=estimate["hmm"]["raw_0"]
                raw_check.append(dict(segment=label,gate_um=GATES[gate],
                                      off_per_s=original["values"][1],on_per_s=original["values"][2],
                                      sigma_um=original["sigma_um"],limits=original["boundaries"]))
        save_json(OUT/"hmm_benchmark.json",dict(repeats=repeats,workers=workers,
            analytic_gradient_errors=self_test(),comparisons=recording,fit_timings=projected,
            projected_cpu_s=cpu_total,projected_fit_wall_s=projected_wall,
            pack_wall_s=pack_elapsed,load_wall_s=load_elapsed,measured_wall_s=time.monotonic()-started,
            raw_check=raw_check,
            fit_errors=[dict(label=key, omit=b, error=error) for key,b,_,error,_ in full+leave if error]))
        return
    results={}
    for (label,gate,kind),omit,estimate,error,_ in full+leave:
        unit=results.setdefault((label,gate,kind),
            dict(label=label,gate_um=GATES[gate],kind=kind,fits=[None]*13,errors=[]))
        unit["fits"][omit+1]=estimate
        if error is not None:
            unit["errors"].append(dict(omit=omit,error=error))
    results=list(results.values())
    rows=summarize(results)
    suffix=f"{name}_{repeats}"
    save_json(OUT/f"{suffix}.json",dict(rows=rows,verdicts=judgments(rows,usable),
                                      power=power(rows) if name=="rehearsal" else None,
                                      recording=recording, repeats=repeats))
    save_json(OUT/f"{suffix}_fits.json",results)
    if rows:
        fields=list(dict.fromkeys(key for r in rows for key in r))
        with (OUT/f"{suffix}.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    with measured("hmm_fit_benchmark","rep1"):
        qc=json.loads((OUT/"bench_qc.json").read_text())
        score("bench",8,qc["details"],60)
