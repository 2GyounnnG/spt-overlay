"""axis2.py once more with only the tracks of five spots or more, as the archive has them (conditions/fields.py, hmm_data); counts and everything else unchanged; only the ring, .8 um and two gates are fitted. Plan 2: which neighbours set how far to go back, all 150 conditions (regen.py). Fits as in conditions/read_cond.py (fastfit, signed), one count after another; nothing else changes. Main: spots within two gates in the same frame.
usage: axis2.py procs out.csv. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import os,sys,json,glob,csv,time
for k in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
sys.dont_write_bytecode=True; sys.path[:0]=[_archive('external/claude_checks_20261225/fix_review'),_archive('external/claude_checks_20261225/cd86_exam'),_archive('work/sp10l/upstream'),_archive('external/claude_checks_20261225/axis')]
import numpy as np, fastfit as FF
from concurrent.futures import ProcessPoolExecutor
from signed import combine,leave
from axis import unpack as every,One,SC,RD
def unpack(v,g): y,o=every(v,g); L=np.diff(o.astype(np.int64)); k=L>=4; return y[np.repeat(k,L)],np.r_[0,np.cumsum(L[k])].astype(np.uint32)
D=_scratch('axis150/'); GR=10; T=2.262; AX=("g1","g1.5","g2","g3","r.8","r1.2","ring")
def pick(v,gi,ng): # neighbours per spot by every way of counting; v: counts within the radii of regen.py, spots last
    v=v.astype(float); n=v[...,-1]; return np.stack([v[...,4*gi+j]/n for j in range(4)]+[v[...,4*ng]/n,v[...,4*ng+1]/n,(v[...,4*ng+2]-v[...,4*ng])/n],-1)
def cond(a):
    lab,gi=a; fs=sorted(glob.glob(D+"%s/%s/*.npz"%(lab[0],lab))); ex=One(); Z=[np.load(f) for f in fs]; M=json.loads(str(Z[0]["meta"])); G=M["gates"]
    if gi>=len(G): return []
    g=G[gi]; sc=SC(); sc.dt,sc.noise=M["dt"],M["noise"]; s2=sc.noise**2; FF.DATA.clear(); n=len(fs); NM=("base","one","iso1"); gid=np.arange(n)%GR; keep=[np.ones(n,bool)]+[gid!=j for j in range(GR)]
    for k in NM:
        for i in range(n): FF.DATA[k,i]=unpack(Z[i]["g%d_%s"%(gi,k)],g)
    K={k:[(k,i) for i in range(n)] for k in NM}; sol=dict(zip(NM,FF.Fits(ex).solve([(K[k],None) for k in NM],s2))); R={k:np.array([FF.read(sol[k][0] if j==0 else FF.drop(sol[k],~m),sc) for j,m in enumerate(keep)]) for k in NM}
    C={k:np.array([np.sum([Z[i][k+"_c"] for i in range(n) if m[i]],0) for m in keep]) for k in("base","one")}; N={k:pick(C[k],gi,len(G)) for k in C}; ro=np.sum([z["roll_c"] for z in Z],0); la=np.sum([z["late_c"] for z in Z],0); al_roll=pick(C["base"][0],gi,len(G))/pick(ro,gi,len(G)); L=pick(la,gi,len(G)); al_late=pick(C["base"][0],gi,len(G))/L.mean(0)
    err=lambda v: T*np.sqrt((GR-1)/GR*((v[1:]-v[1:].mean(0))**2).sum(0)); V=dict(raw=R["base"]-R["iso1"]); cc={}
    for x,name in enumerate(AX):
        c=N["base"][:,x]/(N["one"][:,x]-N["base"][:,x]); cc[name]=c[0]; W=[np.r_[1.*m*(1+c[j])/C["base"][j,-1],-1.*m*c[j]/C["one"][j,-1]] for j,m in enumerate(keep)]
        if name not in("g2","r.8","ring"): V[name]=np.full((GR+1,4),np.nan); V["old_"+name]=V[name]; continue
        try: S=combine(ex,[([q],v) for q,v in zip(K["base"]+K["one"],W[0])],s2,sol["base"][0]); V[name]=np.array([FF.read(S[0] if j==0 else leave(S,w),sc) for j,w in enumerate(W)])-R["iso1"]
        except Exception as e: V[name]=np.full((GR+1,4),np.nan)
        V["old_"+name]=R["base"]-c[:,None]*(R["one"]-R["base"])-R["iso1"]
    out=[]
    for r,m in enumerate(RD):
        o=dict(id=lab,gi=gi,gate=g,reading=m,fields=n,truth=R["iso1"][0,r],**{"c_"+k:v for k,v in cc.items()},**{"n1_"+k:N["base"][0,x] for x,k in enumerate(AX)},**{"roll_"+k:al_roll[x] for x,k in enumerate(AX)},**{"late_"+k:al_late[x] for x,k in enumerate(AX)})
        for k,v in V.items(): o[k]=v[0,r]; o[k+"_e"]=err(v)[r]
        out.append(o)
    return out
if __name__=="__main__":
    t=time.time(); ids=sys.argv[3:]; J=[(os.path.basename(d),gi) for f in "AB" for d in sorted(glob.glob(D+"%s/%s*"%(f,f))) for gi in(0,1) if not ids or os.path.basename(d) in ids]; rows=[]
    with ProcessPoolExecutor(int(sys.argv[1]),mp_context=FF.FK) as ex:
        for i,r in enumerate(ex.map(cond,J)):
            rows+=r
            if i%60==59: print(i+1,"of",len(J),"%.0f s"%(time.time()-t),flush=True)
    w=csv.DictWriter(open(sys.argv[2],"w",newline=""),list(rows[0])); w.writeheader(); w.writerows(rows); print(len({r["id"] for r in rows}),"conditions",len(rows),"rows %.0f s"%(time.time()-t))
