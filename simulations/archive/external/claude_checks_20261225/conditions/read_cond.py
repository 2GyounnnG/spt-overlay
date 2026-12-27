"""Readings of the random conditions. For every condition, gate and reading (koff, kon, D, bound share; logs):
 raw    film - truth (every molecule alone)
 old    line to zero neighbours drawn in the readings, film and film + own copy
 new    line drawn in the data (signed weights), one fit
 far    the same with film and film + two own copies
 mix    ordinary fits only: film, film + copy, both pooled half and half; parabola through the three readings back to zero (for software that takes no weights)
 bend   parabola in the data through film, + one, + two copies
 newS, bendS  as new, bend, but the density taken as exactly 1, 2, 3 times instead of the counted neighbours (added 23:15, before any reading)
 match  own copy brought to the neighbours of the truly doubled film: 1 - foretold/true, readings (mo) and data (mn)
Errors: 10 groups of fields left out in turn. usage: read_cond.py procs out.csv [folder]   Claude, 2026-12-25 22:31."""
from reproduction_paths import archive as _archive, scratch as _scratch
import os,sys,json,glob,csv,time
for k in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
sys.dont_write_bytecode=True; sys.path[:0]=[_archive('external/claude_checks_20261225/fix_review'),_archive('external/claude_checks_20261225/cd86_exam'),_archive('work/sp10l/upstream')]
import numpy as np, fastfit as FF
from concurrent.futures import ProcessPoolExecutor
from signed import combine,leave
class One: # runs in the calling process
    def map(self,f,it,chunksize=1): return map(f,it)
class SC: pass
GR=10; NM=("base","true","iso1","iso2","one","two"); RD=("koff","kon","D","F"); T=2.262
def lag(x,at): x=np.asarray(x,float); return np.array([np.prod([(at-x[j])/(x[i]-x[j]) for j in range(len(x)) if j!=i]) for i in range(len(x))])
def cond(lab):
    FF.DATA.clear(); fs=sorted(glob.glob(DIR+lab+"/*.npz")); ex=One(); n=len(fs); Z=[np.load(f) for f in fs]; M=[json.loads(str(z["meta"])) for z in Z]; gid=np.arange(n)%GR; sc=SC(); sc.dt=M[0].get("dt",.025); sc.noise=M[0].get("noise",.019); s2=sc.noise**2; C={k:np.array([m["counts"][k] for m in M],float) for k in NM}; out=[]
    for gi,g in enumerate(M[0]["gates"]):
        for k in NM:
            for i in range(n): FF.DATA[k,i]=(Z[i]["g%d_%s_y"%(gi,k)],Z[i]["g%d_%s_o"%(gi,k)])
        K={k:[(k,i) for i in range(n)] for k in NM}; F=FF.Fits(ex)
        try: sol=dict(zip(NM,F.solve([(K[k],None) for k in NM],s2)))
        except Exception as e: out.append(dict(id=lab,gate=g,gi=gi,error=repr(e)[:80])); continue
        keep=[np.ones(n,bool)]+[gid!=j for j in range(GR)]; R={k:np.array([FF.read(sol[k][0] if j==0 else FF.drop(sol[k],~m),sc) for j,m in enumerate(keep)]) for k in NM}; N={k:np.array([(C[k][m,0].sum(),C[k][m,1].sum()/C[k][m,0].sum()) for m in keep]) for k in NM}
        def signed(names,at,s=None): # s: use these multiples of the density (film 1, + one copy 2, + two 3) instead of the counted neighbours
            W=[np.concatenate([w*m/N[k][j,0] for k,w in zip(names,lag(s or [N[k][j,1] for k in names],at(j)))]) for j,m in enumerate(keep)]
            try: S=combine(ex,[([q],w) for q,w in zip([q for k in names for q in K[k]],W[0])],s2,sol["base"][0]); return np.array([FF.read(S[0] if j==0 else leave(S,w),sc) for j,w in enumerate(W)])
            except Exception: return np.full((GR+1,4),np.nan)
        zero=lambda j:0.; at=lambda j:N["true"][j,1]; line=lambda names,a: np.array([sum(w*R[k][j] for k,w in zip(names,lag([N[k][j,1] for k in names],a(j)))) for j in range(GR+1)])
        V=dict(raw=R["base"]-R["iso1"],old=line(("base","one"),zero)-R["iso1"],oldbend=line(("base","one","two"),zero)-R["iso1"],new=signed(("base","one"),zero)-R["iso1"],far=signed(("base","two"),zero)-R["iso1"],bend=signed(("base","one","two"),zero)-R["iso1"],step=R["one"]-R["base"]); V["H"]=signed(("base","true"),zero)-R["iso1"]; V["newS"]=signed(("base","one"),zero,[1,2])-R["iso1"]; V["bendS"]=signed(("base","one","two"),zero,[1,2,3])-R["iso1"]
        def mixed(): # nothing but ordinary fits: film, film + copy, and both pooled half and half; a parabola through the three readings, reached back to zero neighbours
            W=[np.concatenate([.5*m/N[k][j,0] for k in("base","one")]) for j,m in enumerate(keep)]
            try: S=combine(ex,[([q],w) for q,w in zip([q for k in("base","one") for q in K[k]],W[0])],s2,sol["base"][0]); h=np.array([FF.read(S[0] if j==0 else leave(S,w),sc) for j,w in enumerate(W)])
            except Exception: return np.full((GR+1,4),np.nan)
            return np.array([np.dot(lag([0,.5,1],-N["base"][j,1]/(N["one"][j,1]-N["base"][j,1])),np.stack([R["base"][j],h[j],R["one"][j]])) for j in range(GR+1)])
        V["mix"]=mixed()-R["iso1"]
        gap=(R["true"]-R["iso2"])-V["raw"]; V["gap"]=gap; V["mo"]=1-(line(("base","one"),at)-R["base"])/gap; V["mn"]=1-(signed(("base","one"),at)-R["base"])/gap; V["dz"]=V["far"]-V["new"]
        e=lambda v: T*np.sqrt((GR-1)/GR*((v[1:]-v[1:].mean(0))**2).sum(0))
        for r,name in enumerate(RD):
            o=dict(id=lab,gate=g,gi=gi,reading=name,n1=N["base"][0,1],n2=N["one"][0,1],nt=N["true"][0,1],spots=N["base"][0,0],truth=R["iso1"][0,r],same_late=C["base"][:,1].sum()/2/sum(m["late"] for m in M) if "late" in M[0] else np.nan)
            for k,v in V.items(): o[k]=v[0,r]; o[k+"_e"]=e(v)[r]
            for k in("old","new","mix","far","bend","H","oldbend","newS","bendS"): q=V[k]/V["raw"]; o["R_"+k]=q[0,r]; o["R_"+k+"_e"]=e(q)[r]
            out.append(o)
    return out
if __name__=="__main__":
    DIR=sys.argv[3] if len(sys.argv)>3 else _scratch('cond/'); L=sorted(os.listdir(DIR)); t=time.time(); rows=[]
    want=json.load(open(sys.argv[4])) if len(sys.argv)>4 else None; L=[l for l in L if want is None or len(glob.glob(DIR+l+"/*.npz"))>=want.get(l,1)]
    with ProcessPoolExecutor(int(sys.argv[1]),mp_context=FF.FK) as ex:
        for r in ex.map(cond,L): rows+=r
    ks=list(dict.fromkeys(k for r in rows for k in r)); w=csv.DictWriter(open(sys.argv[2],"w",newline=""),ks); w.writeheader(); w.writerows(rows); print(len(L),"conditions",len(rows),"rows %.0f s"%(time.time()-t))
