"""Figure 5c, d: 95% interval of the rise that the copy predicts, itself. The figure had turned the interval of the missed share r into one, with the measured rise held fixed (found by sp12b, 2026-12-27).
First program: exam 4 kept r for every group left out (match.json, reps) but not the measured rise, so that is refitted here from the one-byte step tables (tables_small/README.md; they return the exam's fits to a few hundredths of a per cent). Predicted rise = measured rise x (1-r), group by group; then the exam's own formula for the interval.
Second program: its archive holds the predicted rise for every block left out (leave_for_power, third column).
usage: direct.py small_exam4_dir. Claude, 2026-12-27."""
import sys,os,json,glob,time,numpy as np
from concurrent.futures import ProcessPoolExecutor
import fastfit as FF
from scipy.stats import t as TT
H=os.path.dirname(os.path.abspath(__file__))+"/"; CK=H+"../../claude_checks_20261225/"; D=sys.argv[1]+"/"; MA=json.load(open(CK+"exam4/main/match.json")); ST=(0,7000,14000); NB=12; F5={"2":(0,1),"3":(0,1,2)}; t0=time.time() # film 2 of replicate 2 lacks a frame and was left out by the rules
class SC: dt,noise=.005542,.03
def shard(f,ks,g):
    z=np.load(f); Y=[];O=[]
    for k in ks:
        s=z["%.2f_%s"%(g,k)]; p=0
        for n,m in z["%.2f_%s_spots_len"%(g,k)]: q=s[p:p+m]; p+=m; new=np.flatnonzero(q==255); Y.append((((q[q!=255].astype(np.float32)+.5)/255*g)**2).astype(np.float32)); O.append(np.r_[new-np.arange(len(new)),len(Y[-1])].astype(np.uint32))
    return FF.merge(list(zip(Y,O)))
def one(a):
    kind,g=a; J=[("time",r,i,i,x,y) for r in F5 for i in F5[r] for n,x in enumerate(ST) for y in ST[n+1:]] if kind=="time" else [("field",r,i,j,s,s) for r in F5 for i in F5[r] for j in F5[r] if j>i for s in ST]; FF.DATA.clear(); K={"apart":[],"dense":[]}; G={"apart":[],"dense":[]}
    for q in J:
        for b in range(NB):
            f=D+"%s_%s_%d%d_%05d_%05d"%q+"_%02d.npz"%b; gr=(q[1],q[2] if kind=="time" else q[4],b)
            for n,ks in(("apart","AB"),("dense","S")): FF.DATA[n,q,b]=shard(f,ks,g); K[n].append((n,q,b)); G[n].append(gr)
    U=sorted(set(G["apart"])); NG=len(U); ex=type("O",(),{"map":lambda s,f,it,chunksize=1:map(f,it)})(); sol=FF.Fits(ex).solve([(K[n],None) for n in K],SC.noise**2); Y={}
    for n,s in zip(K,sol): Y[n]=np.array([FF.read(s[0],SC)]+[FF.read(FF.drop(s,np.array([x==u for x in G[n]])),SC) for u in U])
    gap=Y["dense"]-Y["apart"]; err=lambda v: TT.ppf(.975,NG-1)*np.sqrt((NG-1)/NG*((v[1:]-v[1:].mean(0))**2).sum(0)); X=[x for x in MA if x["kind"]==kind and x["gate"]==g and x["label"]==""]; old=next(x for x in X if x["what"]=="gap"); cp=next(x for x in X if x["what"]=="copy"); m=np.array([cp["value"]]+cp["reps"]); assert len(m)==NG+1; pr=gap*(1-m)
    chk=err(m); mm=1-pr/gap; return dict(kind=kind,gate=g,groups=NG,gap=gap[0].tolist(),gap_err=err(gap).tolist(),gap_exam=old["value"],gap_err_exam=old["err"],left_err_from_reps=chk.tolist(),left_err_exam=cp["err"],predicted=(np.array(old["value"])*(1-m[0])).tolist(),predicted_err=err(pr).tolist())
if __name__=="__main__":
    R=[one((k,g)) for k in("time","field") for g in(.35,.40)] if len(sys.argv)<3 else [one((sys.argv[2],float(sys.argv[3])))]
    for r in R:
        print("%s %.2f: %d groups, %.0f s"%(r["kind"],r["gate"],r["groups"],time.time()-t0),"measured now",np.round(r["gap"][:3],4),"exam",np.round(r["gap_exam"][:3],4),"err now",np.round(r["gap_err"][:3],4),"exam",np.round(r["gap_err_exam"][:3],4)); p=lambda v:100*(np.exp(v)-1)
        for j,n in enumerate(("koff","kon")): v,e=r["predicted"][j],r["predicted_err"][j]; print("   %-4s predicted %+.2f (%.2f to %.2f)"%(n,p(v),p(v-e),p(v+e)))
        q=H+"first.json"; A=json.load(open(q)) if os.path.exists(q) else []; A=[a for a in A if (a["kind"],a["gate"])!=(r["kind"],r["gate"])]+[r]; json.dump(A,open(q,"w"),indent=1)
