"""Readings of pad_fields.py. For every condition, linking distance and reading, as distance (log) from every molecule alone at one layer of noise, the film's own:
 rec    the film as recorded
 alone2 every molecule alone at two layers: what padding does to the molecules themselves
 pad    the padded film
 two    what the paper does: (1+c) x padded film - c x overlay
 three  film as recorded + c x (padded film - overlay)
 threeN the same with c taken from the neighbours seen in the film as recorded: n(recorded)/(n(overlay)-n(padded))
Neighbours within two linking distances. Fits as in conditions/read_cond.py; errors: 10 groups of fields left out in turn.
usage: pad_read.py dir out.csv [ids]. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import os,sys,json,glob,csv,time
for k in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
sys.dont_write_bytecode=True; R0=_archive('external/claude_checks_20261225/'); sys.path[:0]=[os.environ.get("FF",R0+"cd86_exam"),R0+"fix_review"]
import numpy as np, fastfit as FF
from concurrent.futures import ProcessPoolExecutor
from signed import combine,leave
class One:
    def map(self,f,it,chunksize=1): return map(f,it)
class SC: pass
GR=10; T=2.262; RD=("koff","kon","D","F"); sc=SC(); sc.dt,sc.noise=.025,.019; s2=sc.noise**2; NM=("rec","pad","over","iso_rec","iso_pad")
def err(v): return T*np.sqrt((GR-1)/GR*((v[1:]-v[1:].mean(0))**2).sum(0))
def cond(a):
    d,lab=a; fs=sorted(glob.glob(d+"/"+lab+"/s?_f??.npz")); Z=[np.load(f) for f in fs]; M=[json.loads(str(z["meta"])) for z in Z]; n=len(Z); gid=np.arange(n)%GR; keep=[np.ones(n,bool)]+[gid!=j for j in range(GR)]; out=[]; ex=One()
    for gi,g in enumerate(M[0]["gates"]):
        FF.DATA.clear()
        for k in NM:
            for i in range(n): FF.DATA[k,i]=(Z[i]["g%d_%s_y"%(gi,k)],Z[i]["g%d_%s_o"%(gi,k)])
        K={k:[(k,i) for i in range(n)] for k in NM}; sol=dict(zip(NM,FF.Fits(ex).solve([(K[k],None) for k in NM],s2))); R={k:np.array([FF.read(sol[k][0] if j==0 else FF.drop(sol[k],~m),sc) for j,m in enumerate(keep)]) for k in NM}
        C={k:np.array([m["counts"][k] for m in M],float) for k in NM}; S={k:np.array([C[k][m,0].sum() for m in keep]) for k in NM}; N={k:np.array([C[k][m,2+gi].sum() for m in keep])/S[k] for k in NM}
        def signed(parts): # (kind, weight per leave-out row)
            W=[np.concatenate([w[j]*m/S[k][j] for k,w in parts]) for j,m in enumerate(keep)]; X=combine(ex,[([q],w) for q,w in zip([q for k,_ in parts for q in K[k]],W[0])],s2,sol["rec"][0]); return np.array([FF.read(X[0] if j==0 else leave(X,w),sc) for j,w in enumerate(W)])
        c=N["pad"]/(N["over"]-N["pad"]); cr=N["rec"]/(N["over"]-N["pad"]); one=np.ones(GR+1); t0=R["iso_rec"]
        V=dict(rec=R["rec"]-t0,alone2=R["iso_pad"]-t0,pad=R["pad"]-t0,two=signed([("pad",1+c),("over",-c)])-t0,three=signed([("rec",one),("pad",c),("over",-c)])-t0,threeN=signed([("rec",one),("pad",cr),("over",-cr)])-t0); V["two_own"]=V["two"]-V["alone2"]
        for r,name in enumerate(RD):
            o=dict(id=lab,gi=gi,gate=g,reading=name,fields=n,truth=t0[0,r],spots_alone=S["iso_rec"][0],kept=S["iso_pad"][0]/S["iso_rec"][0],c=c[0],cN=cr[0],n_rec=N["rec"][0],n_pad=N["pad"][0],n_over=N["over"][0],gain=S["over"][0]/S["pad"][0]-1)
            for k,v in V.items(): o[k]=v[0,r]; o[k+"_e"]=err(v)[r]
            out.append(o)
    return out
if __name__=="__main__":
    d=sys.argv[1]; L=sys.argv[3:] or sorted(os.listdir(d)); t=time.time(); rows=[]
    with ProcessPoolExecutor(1,mp_context=FF.FK) as ex:
        for r in ex.map(cond,[(d,l) for l in L]): rows+=r
    old=list(csv.DictReader(open(sys.argv[2]))) if os.path.exists(sys.argv[2]) else []; have={r["id"] for r in rows}; rows=[r for r in old if r["id"] not in have]+rows
    w=csv.DictWriter(open(sys.argv[2],"w",newline=""),list(rows[-1])); w.writeheader(); w.writerows(rows); print(len(L),"conditions read, %.0f s; %d rows in the file"%(time.time()-t,len(rows)))
