"""ExTrack with the line in the data (run_signed.py) against its readings of every molecule alone, field by field. Writes soft_signed.json for the figure. Claude, 2026-12-26."""
import json,glob,os,sys
import numpy as np
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"read_soft.py")).read().split("lag=lambda")[0].split('"""',2)[2])
H=os.path.dirname(os.path.abspath(__file__))+"/"; q=["koff","kon","D","bound"]; f=lambda r,k: np.log(r[k]/(1-r[k])) if k=="bound" else np.log(r[k]); A=[];T=[];F=[]
for b in range(24):
    p=H+"fits_1_signed/extrack_signed_%d.json"%b
    if not os.path.exists(p): continue
    r=json.load(open(p))
    if "error" in r: print("failed",b,r["error"]); continue
    A.append([f(r,k) for k in q]); T.append([f(json.load(open(H+"fits_1/extrack_alone_%d.json"%b)),k) for k in q]); F.append([f(json.load(open(H+"fits_1/extrack_film_%d.json"%b)),k) for k in q])
A,T,F=map(np.array,(A,T,F)); n=len(A); v=A-T; raw=F-T; e=tq(n)*v.std(0,ddof=1)/np.sqrt(n); R=v.mean(0)/raw.mean(0); J=np.array([np.delete(v,i,0).mean(0)/np.delete(raw,i,0).mean(0) for i in range(n)]); Re=tq(n)*np.sqrt((n-1)/n*((J-J.mean(0))**2).sum(0))
print("ExTrack, line in the data, %d fields: off the truth by (log) "%n+"  ".join("%s %+.3f±%.3f"%(k,v.mean(0)[i],e[i]) for i,k in enumerate(q))+"  | left over "+"  ".join("%s %+.2f±%.2f"%(k,R[i],Re[i]) for i,k in enumerate(q)))
json.dump({"extrack|line in the data":dict(q=q,off=v.mean(0).tolist(),e=e.tolist(),R=R.tolist(),Re=Re.tolist(),n=n)},open(H+"soft_signed.json","w"))
