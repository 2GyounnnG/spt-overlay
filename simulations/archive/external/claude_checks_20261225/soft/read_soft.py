"""Zero neighbours for programs that take no weights: film, film + own copy, both pooled half and half, ordinary runs only. Mean over fields (or batches) of the log readings; 95% from the spread between fields. R = (zero - truth)/(film - truth), errors by leaving fields out. usage: read_soft.py fits_folder [program]. Claude, 2026-12-26."""
import json,glob,sys,os
import numpy as np
from math import sqrt
def tq(n): # two-sided 95% Student t, without scipy
    try:
        from scipy.stats import t; return float(t.ppf(.975,n-1))
    except ImportError: return {2:12.706,3:4.303,4:3.182,5:2.776,6:2.571,7:2.447,8:2.365,9:2.306,10:2.262,12:2.201,15:2.145,18:2.110,20:2.093,22:2.080,23:2.074,24:2.069}.get(n,2.0)
lag=lambda x,at: np.array([np.prod([(at-x[j])/(x[i]-x[j]) for j in range(3) if j!=i]) for i in range(3)])
R={}
for p in glob.glob(sys.argv[1]+"/*.json"):
    sw,st,b=os.path.basename(p)[:-5].split("_"); r=json.load(open(p))
    if "error" in r: print("failed",p,r["error"][:80]); continue
    R[sw,st,int(b)]=r
rec={}
for sw in sorted({k[0] for k in R}):
    if len(sys.argv)>2 and sw!=sys.argv[2]: continue
    B=sorted(b for b in {k[2] for k in R if k[0]==sw} if all((sw,s,b) in R for s in("film","copy","pool","alone"))); n=len(B)
    if n<2: print(sw,"only",n,"complete fields"); continue
    q=[k for k in("koff","kon","D","bound") if k in R[sw,"film",B[0]]]; f=lambda r,k: np.log(r[k]/(1-r[k])) if k=="bound" else np.log(r[k]); Y={s:np.array([[f(R[sw,s,b],k) for k in q] for b in B]) for s in("film","copy","pool","alone")}; n1=np.array([R[sw,"film",b]["n"] for b in B]); n2=np.array([R[sw,"copy",b]["n"] for b in B]); lam=np.array([R[sw,"pool",b]["lam"] for b in B])
    at=-n1/(n2-n1); line=Y["film"]+at[:,None]*(Y["copy"]-Y["film"]); W=np.array([lag([0.,l,1.],a) for l,a in zip(lam,at)]); curve=W[:,[0]]*Y["film"]+W[:,[1]]*Y["pool"]+W[:,[2]]*Y["copy"]
    e=lambda v: tq(n)*v.std(0,ddof=1)/sqrt(n); D={"as it is":Y["film"]-Y["alone"],"straight line":line-Y["alone"],"parabola, half and half":curve-Y["alone"]}; print("\n== %s, %d fields or batches, neighbours %.2f -> %.2f"%(sw,n,n1.mean(),n2.mean())); print("   truth (every molecule alone): "+"  ".join("%s %.4g"%(k,np.exp(Y["alone"].mean(0)[i]) if k!="bound" else 1/(1+np.exp(-Y["alone"].mean(0)[i]))) for i,k in enumerate(q))); raw=D["as it is"]
    for w,v in D.items():
        r=v.mean(0)/raw.mean(0); J=np.array([np.delete(v,i,0).mean(0)/np.delete(raw,i,0).mean(0) for i in range(n)]); re=tq(n)*np.sqrt((n-1)/n*((J-J.mean(0))**2).sum(0)); print("   %-24s off the truth by (log) "%w+"  ".join("%s %+.3f±%.3f"%(k,v.mean(0)[i],e(v)[i]) for i,k in enumerate(q))+("" if w=="as it is" else "   | left over "+"  ".join("%s %+.2f±%.2f"%(k,r[i],re[i]) for i,k in enumerate(q)))); rec[sw+"|"+w]=dict(q=q,off=v.mean(0).tolist(),e=e(v).tolist(),R=r.tolist(),Re=re.tolist(),n=n)
json.dump(rec,open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])),"soft_%s.json"%os.path.basename(sys.argv[1].rstrip("/"))),"w"))
