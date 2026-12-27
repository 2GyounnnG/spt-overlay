"""Summary of the runs with the noise built as in a real movie (padA.csv, padB.csv of sp12a). rule = two linking distances or .8 µm, whichever is smaller. A fit with a warning counts as failed in all its estimates, as the largest deviation. usage: sumA.py file.csv [radius]. Claude, 2026-12-27."""
import csv,sys,numpy as np
F=float; W=sys.argv[2] if len(sys.argv)>2 else "rule"; A=[r for r in csv.DictReader(open(sys.argv[1])) if r["radius"]==W]
for r in A:
    for k in("two","three"):
        if r["warn_"+k] or not np.isfinite(F(r[k])): r[k]="9"; r["own"]="9" if k=="two" else r["own"]
X=lambda v:100*(np.exp(np.minimum(np.abs(v),9))-1); g=lambda Q,k:np.array([F(r[k]) for r in Q]); rng=np.random.default_rng(8); fmt=lambda v:("%.1f"%v if v<9.95 else "%.0f"%v)
ok=lambda r,k:abs(F(r[k]))<=.25*abs(F(r["rec"]) if k!="own" else F(r["pad"])-F(r["alone2"]))
def ci(Q,k):
    ids=sorted({r["id"] for r in Q}); z=np.array([[sum(ok(r,k) for r in Q if r["id"]==i),sum(r["id"]==i for r in Q)] for i in ids],float); s=z[rng.integers(0,len(ids),(10000,len(ids)))].sum(1); return np.quantile(100*s[:,0]/s[:,1],(.025,.975))
S=[r for r in A if abs(F(r["rec"]))>F(r["rec_e"])]; print(sys.argv[1],W,len({r["id"] for r in A}),"conditions,",len(A),"estimates,",len(S),"biased; fits with a warning: two",len({(r["id"],r["gi"]) for r in A if r["warn_two"]}),"three",len({(r["id"],r["gi"]) for r in A if r["warn_three"]}),{r["id"] for r in A if r["warn_three"]},"gain %.1f-%.1f%% kept %.1f-%.1f%%"%(*[100*f(g(A,k)) for k in("gain","kept") for f in(np.min,np.max)],))
def line(n,Q):
    if Q: d=lambda k:fmt(np.median(X(g(Q,k))))+" / "+fmt(np.quantile(X(g(Q,k)),.9)); sh=lambda k:"%.1f"%(100*np.mean([ok(r,k) for r in Q])); print("%-22s %4d | %s | %s | own %s | %s share %s | %s share %s (%.0f-%.0f) | half-width three %.1f"%(n,len(Q),d("rec"),d("alone2"),sh("own"),d("two"),sh("two"),d("three"),sh("three"),*ci(Q,"three"),np.median(100*g(Q,"three_e"))))
line("all, no selection",A); line("All",S); [line(k,[r for r in S if r["reading"]==k]) for k in("koff","kon","D","F")]; q=np.quantile(g(S,"kept"),[0,1/3,2/3,1]); [line("hidden %.0f-%.0f%%"%(100-100*z,100-100*a),[r for r in S if a<=F(r["kept"])<=z]) for a,z in list(zip(q[:-1],q[1:]))[::-1]]
