"""Figure 3b: 64 seeds, seven densities and one, two or four time shifts."""
import json,glob,os,sys,numpy as np
sys.dont_write_bytecode=True; R0=os.environ["SPT_ROOT"]+"/"; W=R0+"work/sp9d/"; H=os.path.dirname(os.path.abspath(__file__))+"/gnu/"; sys.path[:0]=[W+"src"]; import summarize as SM
DEN=(.125,.25,.5,1.,1.5,2.,3.); th=np.array(json.load(open(W+"results/pbp/truth.json"))["theta"]); S=range(935000,935064)
if len(sys.argv) > 1:
    from pathlib import Path
    directory = Path(sys.argv[1])
    archive = {path.stem: json.loads(path.read_text()) for path in directory.glob("*.json")}
else:
    with open(H+"draws.json") as stream:
        archive = json.load(stream)
D={(s,d):archive["%d_%g"%(s,d)] for s in S for d in DEN}
v=lambda k:np.array([[D[s,d][k] for d in DEN] for s in S],float)-th; raw=v("raw"); f=json.load(open(glob.glob(W+"results/pbp/fields/*.json")[0])); t0=f["frames"]*f["dt"]*10; e=lambda z:100*np.sqrt((z**2).mean((0,2))); sc=lambda z:100*np.sqrt(z.var(0,ddof=1).mean(-1)); O=dict(density=DEN,seeds=len(S),movie=e(raw).tolist(),movie_scatter=sc(raw).tolist())
print("not finite",sum((~np.isfinite(v(k))).sum() for k in("draws1","draws2","draws4"))); print("movie  ",np.round(e(raw),2),"scatter",np.round(sc(raw),2))
for k in("draws1","draws2","draws4"):
    n=v(k); r=[r for r in SM.select_optimals(np.stack([raw,n],2),"pbp",t0) if r["readout"]=="joint"][0]; O[k]=e(n).tolist(); O[k+"_scatter"]=sc(n).tolist(); O[k+"_time"]=[float(r[q]) for q in("first_ratio","first_lo","first_hi")]; O[k+"_best"]=float(r["corrected_best_density"])
    print(k,np.round(e(n),2),"scatter",np.round(sc(n),2),"best at %sx | imaging time x%.2f [%.2f, %.2f]"%(r["corrected_best_density"],*O[k+"_time"])); print("     mean error at 1x",np.round(100*n[:,3].mean(0),1),"at 3x",np.round(100*n[:,6].mean(0),1))
with open(os.environ["SPT_TMP"]+"/fig3b.json", "w") as stream:
    json.dump(O, stream, indent=1)
