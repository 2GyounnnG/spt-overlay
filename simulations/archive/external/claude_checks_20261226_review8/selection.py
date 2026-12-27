"""Review 8b, statistics point 1: how the 986 readings were chosen, and what changes without choosing. Data: axis/axis3.csv (new seeds, 150 conditions), conditions/A.csv B.csv (raw bias and its interval), work/sp7m and work/sp7n/conditions_result.csv (the same conditions run earlier with other seeds: which raw biases were resolved there). Claude, 2026-12-26."""
import csv,math,numpy as np
CK="../claude_checks_20261225/"; W="../../work/"; F=float
R=list(csv.DictReader(open(CK+"axis/axis3.csv"))); AR={}
for t in "AB":
    for r in csv.DictReader(open(CK+"conditions/%s.csv"%t)):
        if not r.get("error"): AR[r["id"],r["gi"],r["reading"]]=r
for r in R: a=AR.get((r["id"],r["gi"],r["reading"])); r["arch"]=a; r["seen"]=bool(a) and abs(F(a["raw"]))>F(a["raw_e"]); r["on"]=bool(a) and 2*F(a["same_late"])>1.05
B=lambda x:str(x).strip().lower() in("true","1","1.0"); OLD={}; m=dict(koff="k_off",kon="k_on",D="D_free",F="F_bound")
for r in csv.DictReader(open(W+"sp7m/conditions_result.csv")):
    for k,v in m.items(): OLD[r["id"],k]=(B(r["two_step_raw_resolved_"+v]),r["two_step_raw_resolved_"+v])
for r in csv.DictReader(open(W+"sp7n/conditions_result.csv")):
    for k,v in m.items(): OLD[r["scenario"] if "scenario" in r else r["id"],k]=(B(r["two_step_%s_resolved"%v]),r["two_step_%s_resolved"%v])
off=lambda r,k:100*(math.exp(min(abs(F(r[k])),9))-1); q=lambda v,p:float(np.quantile(v,p)); K=(("raw","film"),("old_ring","fit first, ring"),("old_g2","fit first, near"),("ring","tracks first, ring"),("g2","tracks first, near"))
print("rows",len(R),"conditions",len({r["id"] for r in R}),"with archive",sum(bool(r["arch"]) for r in R),"nan in g2",sum(not np.isfinite(F(r["g2"])) for r in R),"seen",sum(r["seen"] for r in R),"conditions with a seen reading",len({r["id"] for r in R if r["seen"]}))
print("distances per condition:",{n:sum(1 for c in {r["id"] for r in R} if len({r["gi"] for r in R if r["id"]==c})==n) for n in(1,2)})
def show(Q,t):
    print("\n== %s: %d readings, %d conditions"%(t,len(Q),len({r["id"] for r in Q})))
    for k,n in K: v=[off(r,k) for r in Q]; print("   %-20s off by median %.2f%%, 75%% %.1f, 90%% %.1f, 95%% %.1f%s"%(n,q(v,.5),q(v,.75),q(v,.9),q(v,.95),"" if k=="raw" else " | within a quarter %.1f%%"%(100*np.mean([abs(F(r[k])/F(r["raw"]))<=.25 for r in Q]))))
    b=[off(r,"g2")<off(r,"raw") for r in Q]; print("   closer to the truth than the film: %.1f%%"%(100*np.mean(b)))
ALL=[r for r in R if r["arch"]]; show(ALL,"all readings, nothing left out"); show([r for r in ALL if r["seen"]],"raw bias resolved (as in the paper)"); un=[r for r in ALL if not r["seen"]]; show(un,"raw bias not resolved"); w=[r for r in un if abs(F(r["g2"]))>F(r["g2_e"])]; print("   of these, after the correction the deviation is outside its own 95%% interval in %d of %d"%(len(w),len(un)))
# chosen by an earlier run with other seeds, main linking distance only
M=[r for r in ALL if r["gi"]=="0"]; o=[r for r in M if OLD.get((r["id"],r["reading"]),(None,))[0]]; print("\nearlier run knows",sum((r["id"],r["reading"]) in OLD for r in M),"of",len(M),"main-distance readings; resolved there",len(o)); show(o,"main distance, chosen by the earlier run with other seeds"); show([r for r in M if r["seen"]],"main distance, chosen by the same run")
# conditions as the unit
rng=np.random.default_rng(8); S=[r for r in ALL if r["seen"]]; ids=sorted({r["id"] for r in S}); by={i:[r for r in S if r["id"]==i] for i in ids}
def boot(k,sub=None):
    I=[i for i in ids if sub is None or sub(i)]; z=np.array([[sum(abs(F(r[k])/F(r["raw"]))<=.25 for r in by[i]),len(by[i])] for i in I],float); d=rng.integers(0,len(I),(10000,len(I))); s=z[d].sum(1); v=s[:,0]/s[:,1]; e=(z[:,0]/z[:,1]).mean(); return 100*z[:,0].sum()/z[:,1].sum(),100*np.quantile(v,.025),100*np.quantile(v,.975),100*e,len(I)
new=lambda i:int(i[1:])%4!=0
for t,s in(("all",None),("113 not used to learn the distance",new)):
    print("\n== conditions drawn again with replacement, %s"%t)
    for k,n in K[1:]: print("   %-20s %.1f%% (%.1f to %.1f), every condition counted once %.1f%%, %d conditions"%(n,*boot(k,s)))
def diff(a,b,sub=None):
    I=[i for i in ids if sub is None or sub(i)]; z=np.array([[sum(abs(F(r[a])/F(r["raw"]))<=.25 for r in by[i])-sum(abs(F(r[b])/F(r["raw"]))<=.25 for r in by[i]),len(by[i])] for i in I],float); d=rng.integers(0,len(I),(10000,len(I))); s=z[d].sum(1); v=s[:,0]/s[:,1]; return 100*z[:,0].sum()/z[:,1].sum(),100*np.quantile(v,.025),100*np.quantile(v,.975)
for t,s in(("all",None),("113",new)): print("\ngain in points, %s: order at ring %+.1f (%.1f to %.1f); order at near %+.1f (%.1f to %.1f); near at fit first %+.1f (%.1f to %.1f); near at tracks first %+.1f (%.1f to %.1f)"%(t,*diff("ring","old_ring",s),*diff("g2","old_g2",s),*diff("old_g2","old_ring",s),*diff("g2","ring",s)))
