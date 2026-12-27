"""Rows of the paper's table of remedies: root-mean-square relative error (%) over 64 seeds, against sp9e's own reference, as in sp9e's tables (relative error of the value itself). Checked on the archive's rows. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import json,csv,glob,os,numpy as np
R0=_archive(""); A={(int(r["seed"]),int(r["density"]),r["method"]):r for r in csv.DictReader(open(R0+"work/sp9e/final_results/SEEDS.csv")) if r["condition"]=="scene2"}; J=[json.load(open(f)) for f in sorted(glob.glob(os.path.dirname(os.path.abspath(__file__))+"/out/*.json"))]; K=("k_off","k_on","D_free","F_bound"); val=lambda v:np.r_[np.exp(v[:3]),1/(1+np.exp(-v[3]))]
ref=lambda s,d:np.array([float(A[s,d,"lap_0.30_5"][k+"_reference"]) for k in K]); lg=lambda x:np.r_[np.log(x[:3]),np.log(x[3]/(1-x[3]))]
print(len(J),"seeds")
for d in(1,2):
    print("density",d)
    for m in("lap_0.40_5","lap_0.30_5","lap_0.20_5","lap_0.30_20","full_0.30","full_0.40"):
        E=np.array([[float(A[j["seed"],d,m][k]) for k in K]/ref(j["seed"],d)-1 for j in J]); print("   archive %-12s "%m+"  ".join("%s %.1f"%(k,100*np.sqrt((E[:,i]**2).mean())) for i,k in enumerate(K)))
    worst=max(np.abs(np.array(j["%d_%s"%(d,g)]["raw"])-lg(np.array([float(A[j["seed"],d,"lap_%s_5"%g][k]) for k in K]))).max() for j in J for g in("0.30","0.40")); print("   movie as it is against the archive, largest difference in the log: %.1e"%worst)
    for w in("raw","two","three"):
        for g in("0.30","0.40"):
            V=np.array([val(np.array(j["%d_%s"%(d,g)][w]))/ref(j["seed"],d)-1 for j in J]); L=np.array([np.array(j["%d_%s"%(d,g)][w])-lg(ref(j["seed"],d)) for j in J]); print("   %-6s %s "%(w,g)+"  ".join("%s %.1f (mean %+.1f)"%(k,100*np.sqrt((V[:,i]**2).mean()),100*V[:,i].mean()) for i,k in enumerate(K))+"  | c %.2f"%np.mean([j["%d_%s"%(d,g)]["c" if w!="three" else "c3"] for j in J])+" | odds of bound rms log %.1f%%"%(100*np.sqrt((L[:,3]**2).mean())))
