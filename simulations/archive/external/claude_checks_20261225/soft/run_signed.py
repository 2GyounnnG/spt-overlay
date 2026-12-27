"""ExTrack with the line drawn in the data: its own likelihood, not a line of the program changed, called on the film and on the film with its own copy and added with weights (1 + c) and -c per spot, c = n1/(n2 - n1); then its own minimiser once. Starts from its own fit of the film.
usage: run_signed.py procs fields. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys
A=sys.argv[:]; exec(open(_archive('external/claude_checks_20261225/soft/run.py')).read().split('if __name__=="__main__":')[0]); O2=_archive('external/claude_checks_20261225/soft/fits_1_signed/')
def sort_tracks(T):
    D={}
    for xy,_ in T:
        if len(xy)>=3: D.setdefault(min(len(xy),20),[]).append(xy[:20])
    return [np.array(D[k],float) for k in sorted(D)]
def one(b):
    p=O2+"extrack_signed_%d.json"%b
    if os.path.exists(p): return p
    from extrack import tracking; from lmfit import minimize; t=time.time(); f,n1=tracks("film",b,1); c,n2=tracks("copy",b,1); r0=json.load(open(OUT%1+"extrack_film_%d.json"%b))["raw"]; x1,x2=n1[1]/n1[0],n2[1]/n2[0]; k=x1/(x2-x1); w1,w2=1+k,-k*n1[0]/n2[0]; F,C=sort_tracks(f),sort_tracks(c)
    q=tracking.generate_params(nb_states=2,LocErr_type=1,nb_dims=2,LocErr_bounds=[.005,.1],D_max=1.,Fractions_bounds=[.001,.99],estimated_LocErr=[.03],estimated_Ds=[1e-4,.1],estimated_Fs=[.3,.7],estimated_transition_rates=.1)
    for a in q:
        if a in r0 and q[a].vary and not q[a].expr: q[a].value=min(max(r0[a],q[a].min+1e-9),q[a].max-1e-9)
    def g(p,T): return float(tracking.cum_Proba_Cs(p,T,DT,[1000],None,2,1,6,0,1,1,.2,120))
    def f2(p): a=g(p,F); return np.inf if not np.isfinite(a) else (lambda d: np.inf if not np.isfinite(d) else w1*a+w2*d)(g(p,C))
    try: r=minimize(f2,q,method="bfgs",nan_policy="propagate"); v={a:float(x.value) for a,x in r.params.items()}; o=dict(koff=v["p01"]/DT,kon=v["p10"]/DT,D=v["D1"],bound=v["F0"],raw=v,calls=int(r.nfev),c=k,s=time.time()-t)
    except Exception as e: o=dict(error=repr(e)[:300])
    json.dump(o,open(p,"w")); return p
if __name__=="__main__":
    os.makedirs(O2,exist_ok=True)
    with ProcessPoolExecutor(int(A[1])) as ex:
        for p in ex.map(one,range(int(A[2]))): print(os.path.basename(p),open(p).read()[:160],flush=True)
