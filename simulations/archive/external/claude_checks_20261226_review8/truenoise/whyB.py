"""Why equation (3) with one shift brings only half of the nuclear-factor-like estimates to a quarter: random error or bias? The same 50 conditions at equal noise (axis/axis3.csv) for comparison. Claude, 2026-12-27."""
import csv,os,numpy as np
F=float; H=os.environ["SPT_ROOT"]+"/external/"; rng=np.random.default_rng(8)
B=[r for r in csv.DictReader(open(H+"claude_checks_20261226_review8/truenoise/gnu/padB.csv")) if r["radius"]=="rule"]; Q={(r["id"],r["gi"],r["reading"]):r for r in csv.DictReader(open(H+"claude_checks_20261225/axis/axis3.csv"))}
def show(n,L): # (id, bias of the movie, its half-width, left, its half-width)
    L=[l for l in L if abs(l[1])>l[2]]; b,a,e=[np.array([l[i] for l in L]) for i in(1,3,4)]; ok=abs(a)<=.25*abs(b); m=np.isfinite(e); ids=sorted({l[0] for l in L}); z=np.array([[sum(o for o,l in zip(ok,L) if l[0]==i),sum(l[0]==i for l in L)] for i in ids],float); s=z[rng.integers(0,len(ids),(10000,len(ids)))].sum(1); q=np.quantile(100*s[:,0]/s[:,1],(.025,.975)); X=100*(np.exp(np.minimum(abs(a),9))-1)
    print("%-34s n %d share %.1f%% (%.0f-%.0f) off by median %.1f 90%% %.0f | half-width/bias median %.2f; intervals holding zero %.0f%%; left, signed median %+.3f; half-width median %.1f%%"%(n,len(L),100*ok.mean(),*q,np.median(X),np.quantile(X,.9),np.median(e[m]/abs(b[m])),100*np.mean(abs(a[m])<=e[m]),np.median(a/b),100*np.median(e[m])))
def eq(r): q=Q[r["id"],r["gi"],r["reading"]]; k="g2" if 2*F(r["gate"])<=.8 else "r.8"; return (r["id"],F(q["raw"]),F(q["raw_e"]),F(q[k]),F(q[k+"_e"]))
show("equal noise, eq. (2)",[eq(r) for r in B]); show("padded, eq. (3), one shift",[(r["id"],F(r["rec"]),F(r["rec_e"]),9. if r["warn_three"] else F(r["three"]),F(r["three_e"])) for r in B])
A=[r for r in csv.DictReader(open(H+"claude_checks_20261226_review8/truenoise/gnu/padA.csv")) if r["radius"]=="rule"]; show("membrane: equal noise, eq. (2)",[eq(r) for r in A]); show("membrane: padded, eq. (3)",[(r["id"],F(r["rec"]),F(r["rec_e"]),9. if r["warn_three"] else F(r["three"]),F(r["three_e"])) for r in A])
C=[r for r in B if r["reading"]=="koff"]; print("neighbour counts per condition, recorded movie (pairs, both ways): median n_rec %.4f"%np.median([F(r["n_rec"]) for r in C]))
for r in B:
    if F(r["three_e"])<=.125*abs(F(r["rec"])) and abs(F(r["rec"]))>F(r["rec_e"]): print("well measured but off:",r["id"],r["reading"],"rec %.3f±%.3f three %.3f±%.3f c3 %s"%(F(r["rec"]),F(r["rec_e"]),F(r["three"]),F(r["three_e"]),r["c3"][:5]))
