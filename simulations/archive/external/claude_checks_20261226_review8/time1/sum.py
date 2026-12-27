"""Filming time saved with the final procedure (noise padded, three terms): sp9d's own select_optimals, unchanged, on the movie as it is and the corrected estimates. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import json,glob,os,sys,numpy as np
sys.dont_write_bytecode=True; R0=_archive(""); W=R0+"work/sp9d/"; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[W+"src"]; import summarize as SM
DEN=(.125,.25,.5,1.,1.5,2.,3.); J=[json.load(open(f)) for f in sorted(glob.glob(H+"/out/*.json"))]; th=np.array(json.load(open(W+"results/pbp/truth.json"))["theta"]); K=("koff","kon","D","F"); A={j["seed"]:json.load(open(W+"results/pbp/fit/s%d.json"%j["seed"]))["rows"] for j in J}
v=lambda k:np.array([[j["%g"%d][k] for d in DEN] for j in J],float)-th; raw,new=v("raw"),v("three"); arch=np.array([[r["raw"] for r in A[j["seed"]]] for j in J],float)-th; old=np.array([[r["corrected"] if r["corrected"] is not None else [np.nan]*4 for r in A[j["seed"]]] for j in J],float)-th
print(len(J),"seeds; raw against the archive, largest difference in the log %.1e; not finite %d"%(np.nanmax(np.abs(raw-arch)),(~np.isfinite(new)).sum()))
f=json.load(open(glob.glob(W+"results/pbp/fields/*.json")[0])); t0=f["frames"]*f["dt"]*10
for r in SM.select_optimals(np.stack([raw,new],2),"pbp",t0): print("%-7s movie best at %sx, rmse %.4f | corrected best at %sx, rmse %.4f | imaging time x%.2f [%.2f, %.2f]"%(r["readout"],r["raw_best_density"],r["raw_best_rmse"],r["corrected_best_density"],r["corrected_best_rmse"],r["first_ratio"],r["first_lo"],r["first_hi"]))
j=lambda z:100*np.sqrt((z**2).mean((0,2))); print("error of the four estimates together, % (log), by density:"); [print("  %-10s"%n+" ".join("%6.2f"%x for x in j(z))) for n,z in(("movie",raw),("lists, old",old),("final",new))]
print("mean error by estimate, final, %:"); [print("  %5sx "%d+" ".join("%s %+.1f"%(k,100*new[:,i,n].mean()) for n,k in enumerate(K))+"   c %.2f"%np.mean([q["%g"%d]["c3"] for q in J])) for i,d in enumerate(DEN)]
json.dump(dict(density=DEN,movie=j(raw).tolist(),final=j(new).tolist(),seeds=len(J)),open(H+"/fig3b.json","w"))
