"""How far back was asked (c) against how far off the answer ended, all 150 conditions, final procedure. Claude, 2026-12-26."""
import csv,numpy as np
F=float; R=[r for r in csv.DictReader(open("../claude_checks_20261225/axis/axis3.csv")) if r["reading"]!="F"]; X=lambda v:100*(np.exp(np.abs(v))-1)
c=np.array([F(r["c_g2"]) for r in R]); raw=np.array([F(r["raw"]) for r in R]); new=np.array([F(r["g2"]) for r in R]); e=np.array([F(r["g2_e"]) for r in R]); fam=np.array([r["id"][0] for r in R]); rd=np.array([r["reading"] for r in R])
print("c over all: median %.2f, 90%% %.2f, max %.2f; n %d"%(np.median(c),np.quantile(c,.9),c.max(),len(c)))
for f in ("A","B","AB"):
    print({"A":"membrane-like","B":"nuclear-factor-like","AB":"all"}[f])
    for lo,hi in((0,.9),(.9,1.1),(1.1,1.3),(1.3,1.6),(1.6,2),(2,3),(3,99)):
        m=(c>=lo)&(c<hi)&np.isin(fam,list(f))
        if m.sum(): print("  c %4.1f–%4.1f: %4d readings, film off by median %5.1f%% (90%% %6.1f), after median %4.1f%% (90%% %5.1f), more than 25%% off after: %3d; own error median ±%.1f%%"%(lo,hi,m.sum(),np.median(X(raw[m])),np.quantile(X(raw[m]),.9),np.median(X(new[m])),np.quantile(X(new[m]),.9),(X(new[m])>25).sum(),100*np.median(e[m])))
for r in R:
    if F(r["c_g2"])>1.6: print(r["id"],r["gate"],r["reading"],"c %.2f raw %+.2f after %+.3f ±%.3f"%(F(r["c_g2"]),F(r["raw"]),F(r["g2"]),F(r["g2_e"])))
