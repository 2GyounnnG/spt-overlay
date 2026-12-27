"""Counts for the random conditions, as PLAN.md says; written before any reading was looked at (server clock 15:06 UTC 12-25). usage: eval_cond.py A.csv [B.csv]
A cell = condition x gate x reading. Counted: raw bias resolved (95% interval without zero). Main number: share with |left over| <= .25. Added to the plan: shares that are certainly inside / certainly outside given the error of R. Claude."""
import csv,sys,os
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); W=("old","new","mix","far","bend","H","newS","bendS"); RD=("koff","kon","D","F")
def load(p):
    o=[]
    for r in csv.DictReader(open(p)):
        if r.get("error"): print("failed:",r["id"],r["gate"],r["error"]); continue
        o.append({k:(v if k in("id","reading") else float(v) if v not in("",None) else np.nan) for k,v in r.items()})
    return o
def table(rows,title):
    seen=[r for r in rows if abs(r["raw"])>r["raw_e"]]; print("\n== %s: %d cells, raw bias resolved in %d"%(title,len(rows),len(seen)))
    if not seen: return seen
    A=lambda k: np.array([r[k] for r in seen])
    print("   raw bias |log|: median %.3f, 90%% %.3f, largest %.3f | neighbours median %.2f, 90%% %.2f"%(*np.quantile(abs(A("raw")),(.5,.9,1)),*np.quantile(A("n1"),(.5,.9))))
    for w in W:
        R,e,b=A("R_"+w),A("R_"+w+"_e"),A(w); ok=np.isfinite(R); R,e,b=R[ok],e[ok],b[ok]; print("   %-5s |R|<=.25: %3d/%3d = %.0f%%  certainly inside %.0f%%  certainly outside %.0f%% | |R| median %.2f 90%% %.2f | still off by median %.3f 90%% %.3f"%(w,(abs(R)<=.25).sum(),len(R),100*(abs(R)<=.25).mean(),100*(abs(R)+e<=.25).mean(),100*(abs(R)-e>.25).mean(),*np.quantile(abs(R),(.5,.9)),*np.quantile(abs(b),(.5,.9))))
    return seen
def groups(seen,key,edges,title):
    v=np.array([key(r) for r in seen]); print("   by %s:"%title)
    for a,b in zip(edges[:-1],edges[1:]):
        s=[r for r,x in zip(seen,v) if a<=x<b]
        if s: print("     %6.3g-%-6.3g %3d cells  "%(a,b,len(s))+"  ".join("%s %3.0f%%"%(w,100*np.mean([abs(r["R_"+w])<=.25 for r in s if np.isfinite(r["R_"+w])])) for w in W))
def share(s,w): z=[abs(r["R_"+w])<=.25 for r in s if np.isfinite(r["R_"+w])]; return (100*np.mean(z) if z else np.nan,len(z))
if __name__=="__main__":
    S=[load(p) for p in sys.argv[1:]]; rows=[r for s in S for r in s]; cond={}
    for t in("A","B"):
        for r in csv.DictReader(open(HERE+"/round2_conditions_%s.csv"%t)): cond[r["id"]]={k:float(v) if k!="id" else v for k,v in r.items()}
    seen=table(rows,"all conditions")
    for s,t in zip(S,("table A (PBP1b-like)","table B (CTCF-like)")): table(s,t)
    for q in RD: table([r for r in rows if r["reading"]==q],"reading "+q)
    print("\n== groups, all resolved cells"); st=lambda r:abs(r["step"]); groups(seen,st,(0,.01,.02,.05,.1,.2,.5,9),"how much one copy moves the reading (|log|)"); groups(seen,lambda r:r["n1"],(0,.1,.2,.3,.5,.8,1.2,9),"neighbours per spot"); groups(seen,lambda r:abs(r["raw"]),(0,.02,.05,.1,.2,.4,9),"raw bias")
    C=lambda r:cond[r["id"]]; kinds={"hidden pairs":lambda r:C(r).get("hidden_pair_share",0)>0,"bursts":lambda r:C(r).get("burst_share",0)>0,"density decays":lambda r:C(r).get("decay_to",1)<1,"patches":lambda r:C(r).get("patches",0)>0,"none of hidden pairs, bursts":lambda r:C(r).get("hidden_pair_share",0)==0 and C(r).get("burst_share",0)==0}
    print("   by kind of scene:")
    for k,f in kinds.items(): s=[r for r in seen if f(r)]; print("     %-30s %3d cells  "%(k,len(s))+"  ".join("%s %3.0f%%"%(w,share(s,w)[0]) for w in W))
    print("\n== own copy brought to the neighbours of the truly doubled film: foretold / true change (1 = right), cells whose true change is resolved")
    ch=[r for r in rows if abs(r["gap"])>r["gap_e"]]
    for w,n in(("mo","line in readings"),("mn","line in data")): v=np.array([1-r[w] for r in ch]); v=v[np.isfinite(v)]; print("   %-17s %d cells, within .75-1.25: %.0f%%, median %.2f, 10-90%% %.2f-%.2f"%(n,len(v),100*np.mean(abs(v-1)<=.25),np.median(v),*np.quantile(v,(.1,.9))))
    # alarm: zero from one copy against zero from two copies; the line is picked on A001-A050 and tested on the rest
    pick=[r for r in seen if r["id"][0]=="A" and int(r["id"][1:])<=50]; test=[r for r in seen if not(r["id"][0]=="A" and int(r["id"][1:])<=50)]; print("\n== alarm |zero from two copies - zero from one| (log), against 'new' being off by more than a quarter")
    def score(s,x): z=[(abs(r["dz"])>x,abs(r["R_new"])>.25) for r in s if np.isfinite(r["dz"]) and np.isfinite(r["R_new"])]; a=np.array(z).reshape(-1,2); q=a[~a[:,0]]; return 100*a[:,0].mean(),100*a[a[:,1],0].mean() if a[:,1].any() else np.nan,100*q[:,1].mean() if len(q) else np.nan,len(a)
    if not pick or not test: print('   needs both halves'); raise SystemExit
    best=None
    for x in(.005,.01,.02,.03,.05,.08,.12,.2): v=score(pick,x); print("   A001-A050, line %.3f: rings %.0f%%, of the bad ones it catches %.0f%%, bad among the silent %.0f%% (%d cells)"%(x,*v)); best=x if v[2]<=10 else best
    if best: print("   line picked: the largest with at most 10%% bad among the silent: %.3f -> on the rest: rings %.0f%%, catches %.0f%%, bad among the silent %.0f%% (%d cells)"%(best,*score(test,best)))
    else: print("   no line leaves at most 10% bad among the silent"); [print("   rest, line %.3f: rings %.0f%%, catches %.0f%%, bad among the silent %.0f%% (%d)"%(x,*score(test,x))) for x in(.01,.02,.05)]
