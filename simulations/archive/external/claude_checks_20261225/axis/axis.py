"""Which neighbours set how far to go back: the ring .8-2 um (used so far) or the disc close by (as sp11a counted). Tracks: the ones sp11a made again from the same seeds (packed squared steps). Fits: the usual two-state fit with signed weights (fix_review/signed.py), as in conditions/read_cond.py. Only the count changes.
usage: axis.py procs out.csv. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import os,sys,json,glob,csv,time
for k in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
sys.dont_write_bytecode=True; sys.path[:0]=[_archive('external/claude_checks_20261225/fix_review'),_archive('external/claude_checks_20261225/cd86_exam'),_archive('work/sp10l/upstream')]
import numpy as np, fastfit as FF
from concurrent.futures import ProcessPoolExecutor
from signed import combine
class One:
    def map(self,f,it,chunksize=1): return map(f,it)
class SC: pass
RD=("koff","kon","D","F")
def unpack(v,g): e=np.flatnonzero(v==65535); y=((v[v!=65535].astype(np.float64)+.5)*(g*g/65535)).astype(np.float32); return y,np.r_[0,e-np.arange(len(e))].astype(np.uint32)
def cond(a):
    lab,gi=a; fs=sorted(glob.glob(_scratch('sp11a/%s/%s/*.npz')%(lab[0],lab))); ex=One(); Z=[np.load(f) for f in fs]; M=json.loads(str(Z[0]["meta"])); G=M["gates"]
    if gi>=len(G): return []
    g=G[gi]; sc=SC(); sc.dt,sc.noise=M["dt"],M["noise"]; s2=sc.noise**2; FF.DATA.clear(); n=len(fs); NM=("base","one","iso1"); C={k:np.sum([z[k+"_counts"] for z in Z],0).astype(float) for k in NM}
    for k in NM:
        for i in range(n): FF.DATA[k,i]=unpack(Z[i]["g%d_%s"%(gi,k)],g)
    K={k:[(k,i) for i in range(n)] for k in NM}; sol=dict(zip(NM,FF.Fits(ex).solve([(K[k],None) for k in NM],s2))); R={k:FF.read(sol[k][0],sc) for k in NM}; out=[]
    V=dict(raw=R["base"]-R["iso1"]); cc={}
    for name,j in(("ring",1),("disc",0)):
        n1,n2=C["base"][j]/C["base"][2],C["one"][j]/C["one"][2]; c=n1/(n2-n1); cc[name]=c; w=np.r_[np.full(n,(1+c)/C["base"][2]),np.full(n,-c/C["one"][2])]
        try: S=combine(ex,[([q],v) for q,v in zip(K["base"]+K["one"],w)],s2,sol["base"][0]); V[name]=FF.read(S[0],sc)-R["iso1"]
        except Exception as e: V[name]=np.full(4,np.nan)
        V["old_"+name]=R["base"]-c*(R["one"]-R["base"])-R["iso1"]
    for r,m in enumerate(RD): out.append(dict(id=lab,gi=gi,gate=g,reading=m,truth=R["iso1"][r],c_ring=cc["ring"],c_disc=cc["disc"],**{k:v[r] for k,v in V.items()}))
    return out
if __name__=="__main__":
    t=time.time(); J=[(os.path.basename(d),gi) for f in "AB" for d in sorted(glob.glob(_scratch('sp11a/%s/%s*')%(f,f))) if os.path.isdir(d) for gi in(0,1)]; rows=[]
    with ProcessPoolExecutor(int(sys.argv[1]),mp_context=FF.FK) as ex:
        for r in ex.map(cond,J): rows+=r
    w=csv.DictWriter(open(sys.argv[2],"w",newline=""),list(rows[0])); w.writeheader(); w.writerows(rows); print(len({r["id"] for r in rows}),"conditions",len(rows),"rows %.0f s"%(time.time()-t))
