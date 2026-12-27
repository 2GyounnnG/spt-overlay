"""New random conditions with clusters and a wide linking distance, drawn as on 23 December with new seeds (PLAN.md). Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import os,sys,csv,importlib.util
R0=_archive(""); H=os.path.dirname(os.path.abspath(__file__))
s=importlib.util.spec_from_file_location("rc",R0+"external/claude_checks_20261223/round1_checks/round2_conditions.py"); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
for t,n,seed in(("A",2000,2026122619),("B",1000,2026122620)):
    L=[r for r in m.draw(t,n,seed) if r["burst_share"]>0 and 2*r["gate_um"]>.8][:20]
    for i,r in enumerate(L): r["id"]="%s%03d"%(t,801+i)
    with open(H+"/new_%s.csv"%t,"w",newline="") as f: w=csv.DictWriter(f,L[0]); w.writeheader(); w.writerows({k:(f"{v:.5g}" if isinstance(v,float) else v) for k,v in r.items()} for r in L)
    print(t,len(L),"conditions, fields",sum(r["fields"]*r["seeds"] for r in L),"linking distance %.2f–%.2f"%(min(r["gate_um"] for r in L),max(r["gate_um"] for r in L)),"cluster share %.2f–%.2f"%(min(r["burst_share"] for r in L),max(r["burst_share"] for r in L)))
