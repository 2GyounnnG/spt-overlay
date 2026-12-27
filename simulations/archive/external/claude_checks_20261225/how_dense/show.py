"""How dense: prints S.csv. Claude, 2026-12-26."""
import csv,sys,numpy as np
R=[{k:(v if k in("id","reading") else float(v) if v not in("",None) else np.nan) for k,v in r.items()} for r in csv.DictReader(open(sys.argv[1])) if not r.get("error")]
for g in sorted({r["gate"] for r in R}):
    for q in("koff","kon","D","F"):
        print("\ngate %.2f %s   (left over of the film's error; off the truth in %%)"%(g,q))
        for r in sorted((r for r in R if r["gate"]==g and r["reading"]==q),key=lambda r:r["n1"]): print("   %s  neighbours %.2f, with copy %.2f | film off %+7.1f%% | "%(r["id"],r["n1"],r["n2"],100*(np.exp(r["raw"])-1))+"  ".join("%s %+.2f±%.2f (%+.1f%%)"%(w,r["R_"+w],r["R_"+w+"_e"],100*(np.exp(r[w])-1)) for w in("old","new","bend","far","mix","newS"))+"  | ratio %.3f"%(2*r["same_late"]))
