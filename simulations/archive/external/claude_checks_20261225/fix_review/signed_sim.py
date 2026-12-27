"""Test against a known truth: sp8j's second simulation (bacteria-like, bright and dim, 500 seeds each, 4 fields, two gates; stored tracks, read only).
iso1 = the same molecules with no wrong links, the truth. base = the film. image = film with its own copy added as images. true = really twice as many molecules.
Reading = pooled over all seeds, one fit. Left over of the raw bias: line in the readings (as in both exams) against line in the data. Claude, 2026-12-25 22:0x."""
from reproduction_paths import archive as _archive, scratch as _scratch
import os,sys,json,glob,time
for k in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
sys.dont_write_bytecode=True; sys.path[:0]=[_archive('external/claude_checks_20261225/cd86_exam'),_archive('work/sp10l/upstream')]
import numpy as np, fastfit as FF
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import compare
from generate import SCENE as SC
from signed import combine,leave
V=_archive('work/sp8j/v2/full/fields/'); NM=("base","true","iso1","iso2","image_signal"); NP=int(sys.argv[1]); t0=time.time(); print("scene dt %g noise %g"%(SC.dt,SC.noise)); GRP=50
def one(a):
    kind,s=a; Z=[np.load(V+"%s_%04d_%02d.npz"%(kind,s,f)) for f in range(4)]; J=[json.load(open(V+"%s_%04d_%02d.json"%(kind,s,f)))["counts"] for f in range(4)]; o={}
    for n in NM:
        for g in(0,1): o[n,g]=FF.merge([(z["g%d_%s_j"%(g,n)],z["g%d_%s_o"%(g,n)]) for z in Z])
    return a,o,{n:sum(np.array(j[n])[:,:2].sum(0) for j in J) for n in("base","true","image_signal")}
for kind in("bright","dim"):
    seeds=sorted({int(os.path.basename(p).split("_")[1]) for p in glob.glob(V+kind+"_*_00.npz")}); C={}; FF.DATA.clear()
    with ThreadPoolExecutor(16) as ex:
        for (k,s),o,c in ex.map(one,[(kind,s) for s in seeds]):
            for (n,g),v in o.items(): FF.DATA[g,n,s]=v
            for n in c: C[n,s]=c[n]
    print(kind,len(seeds),"seeds, loaded %.0f s"%(time.time()-t0),flush=True); gid=np.arange(len(seeds))%GRP; one50=np.arange(GRP)
    def cn(n,m): z=sum(C[n,s] for s,q in zip(seeds,m) if q); return z[0],2*z[1]/z[0]
    with ProcessPoolExecutor(NP,mp_context=FF.FK) as ex:
        for g in(0,1):
            K={n:[(g,n,s) for s in seeds] for n in NM}; F=FF.Fits(ex); sol=dict(zip(NM,F.solve([(K[n],None) for n in NM],SC.noise**2))); al=np.ones(len(seeds),bool); M=[al]+[gid!=i for i in one50]
            R={n:np.array([FF.read(sol[n][0] if i==0 else FF.drop(sol[n],~m),SC) for i,m in enumerate(M)]) for n in NM}; N={n:[cn(n,m) for m in M] for n in("base","true","image_signal")}
            def sg(n,at): # signed set of base and n, line taken to neighbours at(i)
                W=[]
                for i,m in enumerate(M): (s1,x1),(s2,x2)=N["base"][i],N[n][i]; lam=(at(i)-x1)/(x2-x1); W.append((m*(1-lam)/s1,m*lam/s2))
                S=combine(ex,[(K["base"],W[0][0][0]),(K[n],W[0][1][0])],SC.noise**2,sol["base"][0]); return np.array([FF.read(S[0] if i==0 else leave(S,np.concatenate(w)),SC) for i,w in enumerate(W)])
            zero=lambda i:0.; tru=lambda i:N["true"][i][1]
            def line(n,at): return np.array([R["base"][i]+(R[n][i]-R["base"][i])*(at(i)-N["base"][i][1])/(N[n][i][1]-N["base"][i][1]) for i in range(len(M))])
            def show(lab,v): e=2.01*np.sqrt((GRP-1)/GRP*((v[1:]-v[1:].mean(0))**2).sum(0)); print("   %-44s"%lab+"  ".join("%s %+.3f±%.3f"%(a,v[0][j],e[j]) for j,a in enumerate(("koff","kon","D","F"))),flush=True)
            b=R["base"]-R["iso1"]; gap=(R["true"]-R["iso2"])-b
            print("\n%s gate %s  neighbours base %.3f image %.3f true %.3f  (%.0f s)"%(kind,("0.30","0.40")[g],N["base"][0][1],N["image_signal"][0][1],N["true"][0][1],time.time()-t0)); show("raw bias (log)",b)
            for n,l in(("image_signal","own copy"),("true","really added")): show("LEFT, line in readings, "+l,(line(n,zero)-R["iso1"])/b); show("LEFT, line in data, "+l,(sg(n,zero)-R["iso1"])/b)
            show("same density, readings: 1-foretold/true",1-(line("image_signal",tru)-R["base"])/gap); show("same density, data: 1-foretold/true",1-(sg("image_signal",tru)-R["base"])/gap)
