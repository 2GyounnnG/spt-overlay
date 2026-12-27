"""Error over the four estimates together (root mean square of the relative errors), every remedy of sp9e's scene 2 against the final procedure. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import json,csv,glob,os,numpy as np
R0=_archive(""); K=("k_off","k_on","D_free","F_bound"); A={}
for r in csv.DictReader(open(R0+"work/sp9e/final_results/SEEDS.csv")):
    if r["condition"]=="scene2": A.setdefault((int(r["density"]),r["method"]),[]).append(r)
J=[json.load(open(f)) for f in sorted(glob.glob(os.path.dirname(os.path.abspath(__file__))+"/out/*.json"))]; val=lambda v:np.r_[np.exp(v[:3]),1/(1+np.exp(-v[3]))]; ref={(int(r["seed"]),int(r["density"])):np.array([float(r[k+"_reference"]) for k in K]) for (d,m),Q in A.items() if m=="lap_0.30_5" for r in Q}
for d in(1,2):
    L=[]
    for (dd,m),Q in A.items():
        if dd!=d or m.startswith(("full","old","sp8h")): continue
        try: E=np.array([[float(r[k])/ref[int(r["seed"]),d][i]-1 for i,k in enumerate(K)] for r in Q])
        except ValueError: continue
        L.append((100*np.sqrt((E**2).mean()),m,len(Q),100*np.sqrt((E**2).mean(0))))
    L.sort(key=lambda x:x[0]); print("density",d,"best remedies:",[(round(a,2),m,n,np.round(q,1).tolist()) for a,m,n,q in L[:4]])
    for w in("two","three"):
        for g in("0.30","0.40"): E=np.array([val(np.array(j["%d_%s"%(d,g)][w]))/ref[j["seed"],d]-1 for j in J]); e=100*np.sqrt((E**2).mean()); print("   %s %s: %.2f, %.1f times lower than the best remedy"%(w,g,e,L[0][0]/e))
