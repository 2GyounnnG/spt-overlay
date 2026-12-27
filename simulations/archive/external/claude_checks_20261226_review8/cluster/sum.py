"""What PLAN.md asked. Claude, 2026-12-26."""
import csv,numpy as np
F=float; X=lambda v:100*(np.exp(np.minimum(np.abs(v),9))-1); rng=np.random.default_rng(8); AX=("g1","g1.5","g2","r.5","r.8","r1.2","r2")
R=[r for t in "AB" for r in csv.DictReader(open("cluster/new_%s_read.csv"%t))]; S=[r for r in R if abs(F(r["raw"]))>F(r["raw_e"])]; print(len(R),"estimates,",len({r["id"] for r in R}),"conditions; bias resolved",len(S)); bad={k:sum(not np.isfinite(F(r[k])) for r in R) for k in AX}; print("no finite estimate:",bad)
ok=lambda r,k: np.isfinite(F(r[k])) and abs(F(r[k]))<=.25*abs(F(r["raw"]))
def boot(Q,k,k2=None):
    ids=sorted({r["id"] for r in Q}); z=np.array([[sum(ok(r,k)-(ok(r,k2) if k2 else 0) for r in Q if r["id"]==i),sum(r["id"]==i for r in Q)] for i in ids],float); d=rng.integers(0,len(ids),(10000,len(ids))); s=z[d].sum(1); v=100*s[:,0]/s[:,1]; return 100*z[:,0].sum()/z[:,1].sum(),*np.quantile(v,(.025,.975))
for n,Q in (("all",S),("membrane-like",[r for r in S if r["id"][0]=="A"]),("nuclear-like",[r for r in S if r["id"][0]=="B"])):
    print("\n%s: %d estimates in %d conditions; movie off by median %.1f%%, 90%% %.0f; c with two distances %.2f, with .8 µm %.2f (medians)"%(n,len(Q),len({r["id"] for r in Q}),np.median(X(np.array([F(r["raw"]) for r in Q]))),np.quantile(X(np.array([F(r["raw"]) for r in Q])),.9),np.median([F(r["c_g2"]) for r in Q]),np.median([F(r["c_r.8"]) for r in Q])))
    for k in AX: v=X(np.array([F(r[k]) if np.isfinite(F(r[k])) else 9 for r in Q])); print("   counted within %-5s lost three quarters of the bias %5.1f%% (%.0f–%.0f); off by median %.1f%%, 90%% %.0f"%(k,*boot(Q,k),np.median(v),np.quantile(v,.9)))
    print("   .8 µm minus two linking distances: %+.1f points (%+.0f to %+.0f)"%boot(Q,"r.8","g2"))
