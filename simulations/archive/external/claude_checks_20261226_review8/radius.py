"""Which neighbours to count when molecules cluster and the linking distance is wide: two linking distances (what the paper does), .8 µm, or the smaller of the two. Final fits of axis3.csv; looked at after the fact. Claude, 2026-12-26."""
import csv,numpy as np
CK="../claude_checks_20261225/"; F=float; AR={}
for t in "AB":
    for r in csv.DictReader(open(CK+"conditions/%s.csv"%t)):
        if not r.get("error"): AR[r["id"],r["gi"],r["reading"]]=r
R=[r for r in csv.DictReader(open(CK+"axis/axis3.csv")) if (r["id"],r["gi"],r["reading"]) in AR]
S=[r for r in R if abs(F(AR[r["id"],r["gi"],r["reading"]]["raw"]))>F(AR[r["id"],r["gi"],r["reading"]]["raw_e"])]
on=lambda r:2*F(AR[r["id"],r["gi"],r["reading"]]["same_late"])>1.05
for r in S: r["min"]=r["g2"] if 2*F(r["gate"])<=.8 else r["r.8"]
X=lambda v:100*(np.exp(np.minimum(np.abs(v),9))-1)
print(len(S),"readings; within a quarter, %, and median/90th percentile of the distance from the truth, %")
for n,f in (("all",lambda r:1),("not clustered",lambda r:not on(r)),("clustered",on),("clustered, 2 gates > .8 µm, A",lambda r:on(r) and 2*F(r["gate"])>.8 and r["id"][0]=="A"),("clustered, 2 gates > .8 µm, B",lambda r:on(r) and 2*F(r["gate"])>.8 and r["id"][0]=="B"),("clustered, 2 gates <= .8 µm",lambda r:on(r) and 2*F(r["gate"])<=.8),("not clustered, 2 gates > .8 µm",lambda r:not on(r) and 2*F(r["gate"])>.8)):
    Q=[r for r in S if f(r)]; print("  %-32s n %4d (%d conditions) | "%(n,len(Q),len({r["id"] for r in Q}))+"  ".join("%s %.0f, %.1f/%.0f"%(k,100*np.mean([abs(F(r[k])/F(r["raw"]))<=.25 for r in Q]),np.median(X(np.array([F(r[k]) for r in Q]))),np.quantile(X(np.array([F(r[k]) for r in Q])),.9)) for k in("g2","r.8","min","ring")))
