"""sp10f's second version as it stands (its own code, its own links, its own likelihood, optimiser, leave-one-out and verdict), with the sums of the likelihood spread over many processes and only the fits the verdict needs: the pooled ones and the single film-stretches of question 3. Nothing is written into its folder. Purpose: be done before the machine goes at 17:00; checked against its own rehearsal file.
usage: fast_v2.py rehearsal|exam repeats procs out_dir. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import os,sys,json,time,threading
for k in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
sys.dont_write_bytecode=True; SRC=_archive('external/claude_checks_20261225/two_programs_truth/v2'); sys.path[:0]=[SRC,_archive('work/sp10f/mukb/deps')]
import numpy as np, multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from itertools import product
from scipy import optimize,special
import common, track, hmm_likelihood as H, score
NAME,REP,NP,ME=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]); (ME/"out").mkdir(parents=True,exist_ok=True); T=_scratch('claude_fast_truth'); (Path(T)/"links").mkdir(parents=True,exist_ok=True)
common.HERE=ME; score.OUT=ME/"out"; score.SHM=Path(T); ARR=[]; IDX={}; t0=time.time(); NEV=[0]
def part(a): # one share of the long tracks
    ii,b,f,fd,bs,fs,off,on=a; r=np.zeros(5); L=H.library()
    for i in ii: s=ARR[i]; L.forward_width(s,len(s),b,f,fd,bs,fs,off,on,r)
    return r
def shares(paths): # about equal shares
    ii=[IDX[id(p)] for p in paths]; ii.sort(key=lambda i:-len(ARR[i])); n=max(1,min(len(ii),NSH)); B=[[0,[]] for _ in range(n)]
    for i in ii: m=min(B,key=lambda x:x[0]); m[0]+=len(ARR[i]); m[1].append(i)
    return [x[1] for x in B]
def objective(params,weighted,sh,edges,normalization): # H.objective, sums spread
    d=np.exp(params[0]); off,on=special.expit(params[1:3]); sg=np.exp(params[3]); b,_,bs=H.emission(edges,0,sg); f,fd,fs=H.emission(edges,d,sg); total=np.zeros(5); J=[]
    for ((one,two,_,_),w),ss in zip(weighted,sh):
        if w==0: continue
        arm=np.zeros(5); H.library().score_short_width(one,two,b,f,fd,bs,fs,off,on,arm); J.append((w,arm,[EX.submit(part,(s,b,f,fd,bs,fs,float(off),float(on))) for s in ss]))
    for w,arm,q in J: total+=w*(arm+sum(x.result() for x in q))
    NEV[0]+=1; return -total[0]/normalization,-(total[1:]*(d,off*(1-off),on*(1-on),sg))/normalization
def fit(weighted,gate,normalization,starting): # H.fit with the objective above
    edges=H.HMM_EDGES[gate]; sh=[shares(c[2]) for c,_ in weighted]; cand=[]
    for start in starting:
        r=optimize.minimize(objective,start,args=(weighted,sh,edges,normalization),jac=True,method="L-BFGS-B",bounds=H.CAPS,options={"ftol":1e-11,"gtol":1e-7})
        if np.isfinite(r.fun) and (r.success or np.linalg.norm(r.jac,ord=np.inf)<=1e-5): cand.append(r)
    if not cand: raise ValueError("Two-state HMM optimizer failed: %s"%r.message)
    c=min(cand,key=lambda z:z.fun); off,on=special.expit(c.x[1:3]); return dict(values=[np.exp(c.x[0]),off/H.DT,on/H.DT,on/(off+on)],x=c.x.tolist(),calls=sum(z.nfev for z in cand),loss=float(c.fun),boundaries=[n for n,v,(lo,hi) in zip(("D","off","on","sigma"),c.x,H.CAPS) if min(v-lo,hi-v)<1e-5],sigma_um=float(np.exp(c.x[3])))
score.fit=fit; NSH=8
det=json.load(open(SRC+"/out/%s_qc.json"%NAME))["details"]; ok=[r for r in det if r["passed"]]
with ProcessPoolExecutor(min(NP,len(ok))) as ex: P=list(ex.map(score.pack_pair,[(r,REP,NAME) for r in ok]))
for r,p in zip(ok,P):
    with np.load(p) as z: score.PACKED[r["key"]]={k:z[k] for k in z.files}
cat=[("stretch %d"%q,g,"natural",["m_%ss%d"%(f,q) for f in "ABC"]) for q in range(3) for g in range(2)]+[("all three",g,"natural",["m_%ss%d"%(f,q) for f in "ABC" for q in range(3)]) for g in range(2)]+[("alone",g,"natural",["i_%ss%d"%(f,q) for f in "ABC" for q in range(3)]) for g in range(2)]
for l,g,k,keys in cat: score.FIT_INPUTS[l,g,k]=score.load_inputs(l,g,k,keys)
for inp in score.FIT_INPUTS.values():
    for paths in inp[2].values():
        for p in paths:
            if id(p) not in IDX: IDX[id(p)]=len(ARR); ARR.append(p)
print("%s: %d comparisons, %d fits, %.2f G steps on long tracks, loaded %.0f s"%(NAME,len(ok),13*len(cat),sum(map(len,ARR))/1e9,time.time()-t0),flush=True); EX=ProcessPoolExecutor(NP,mp_context=mp.get_context("fork")); list(EX.map(part,[([],np.zeros(100),np.zeros(100),np.zeros(100),np.zeros(100),np.zeros(100),.1,.1)]*NP*2))
def one(a):
    key,om,start=a
    try: return key,om,score.fit_main(score.FIT_INPUTS[key],key[1],key[2],om,start),None
    except (ValueError,FloatingPointError) as e: return key,om,None,str(e)
with ThreadPoolExecutor(34) as th:
    full=list(th.map(one,[(k,-1,None) for k in sorted(score.FIT_INPUTS,key=lambda k:k[2]=="natural")])); print("full fits %.0f s, %d evaluations"%(time.time()-t0,NEV[0]),flush=True)
    leave=list(th.map(one,[(k,b,e) for k,_,e,_ in full for b in range(12)]))
R={}
for (l,g,k),om,e,err in full+leave: R.setdefault((l,g),[None]*13)[om+1]=e
from scipy.stats import t as TT
json.dump([dict(label=l,gate=common.GATES[g],fits=v) for (l,g),v in R.items()],open(ME/"out"/"truth_fits.json","w")); er=lambda v:TT.ppf(.975,11)*np.sqrt(11/12*((v[1:]-v[1:].mean(0))**2).sum(0))
for g in range(2):
    T=np.array([f["raw"][0] for f in R["alone",g]]); print("gate %.2f molecules alone: koff %.2f kon %.2f D %.2f sigma %.0f nm"%(common.GATES[g],*np.exp(T[0][[1,2,0]]),1000*np.exp(R["alone",g][0]["hmm"]["raw_0"]["x"][3])))
    for l in("stretch 0","stretch 1","stretch 2","all three"):
        f=R[l,g]; Y=np.array([x["raw"][0] for x in f]); ok=all("corrected" in x for x in f); Z=np.array([x["corrected"] for x in f]) if ok else None; c1=np.array([x["control"] for x in f]) if all("control" in x for x in f) else None; a=Y-T; print("  %-9s neighbours %.2f c %.2f | film off koff %+.0f%%±%.0f kon %+.0f%%±%.0f D %+.0f%%"%(l,f[0]["x"],f[0].get("c",np.nan),100*(np.exp(a[0][1])-1),100*er(a)[1],100*(np.exp(a[0][2])-1),100*er(a)[2],100*(np.exp(a[0][0])-1)),end="")
        if ok: b=Z-T; print(" | at zero koff %.2f off %+.0f%%±%.0f kon %.2f off %+.0f%%±%.0f D %+.0f%%"%(np.exp(Z[0][1]),100*(np.exp(b[0][1])-1),100*er(b)[1],np.exp(Z[0][2]),100*(np.exp(b[0][2])-1),100*er(b)[2],100*(np.exp(b[0][0])-1)),end="")
        if c1 is not None: b=c1-T; print(" | with c=1 koff %+.0f%% kon %+.0f%% D %+.0f%%"%tuple(100*(np.exp(b[0][[1,2,0]])-1)),end="")
        print()
print("done %.0f s, %d evaluations"%(time.time()-t0,NEV[0])); EX.shutdown()
