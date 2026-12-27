"""Which spots does each program find, and which does it lose once the film's own copy is laid on it? Made-up bacteria (positions known). For the first two blocks of every stretch: spots with no molecule within .25 um (false), and the share of molecules found, by how far the nearest other molecule is.
usage: where_lost.py sp10f|mine procs. Claude, 2026-12-26 17:2x, after exam 4."""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys,os,json
WHO,NP=sys.argv[1],int(sys.argv[2]); import numpy as np; from scipy import spatial; from concurrent.futures import ProcessPoolExecutor; import multiprocessing as mp
T=_archive('external/claude_checks_20261225/two_programs_truth/'); POS=_scratch('truth/pos/'); EDG=[0,.2,.4,.6,.8,9.]
def true(film,s):
    z=np.load(POS+"f%06d.npz"%(900000+10*"ABC".index(film)+s)); return z["xy"].mean(1),z["i"],z["n"]
def score(spots,mol): # lists of arrays, one per frame
    o=dict(spots=0,mol=0,false=0,iso=np.zeros((len(EDG)-1,2)),d=[])
    for p,m in zip(spots,mol):
        o["spots"]+=len(p); o["mol"]+=len(m)
        if not len(m) or not len(p): o["false"]+=len(p); continue
        t=spatial.cKDTree(m); d,j=t.query(p); o["false"]+=int((d>.25).sum()); o["d"].append((p-m[j])[d<.1]); taken=np.zeros(len(m),bool); taken[j[d<=.25]]=True
        nn=t.query(m,k=2)[0][:,1] if len(m)>1 else np.full(len(m),8.); k=np.clip(np.searchsorted(EDG,nn,side="right")-1,0,len(EDG)-2); np.add.at(o["iso"],(k,0),1); np.add.at(o["iso"],(k[taken],1),1)
    o["d"]=np.concatenate(o["d"]) if o["d"] else np.zeros((0,2)); return o
def add(L):
    o={k:sum(x[k] for x in L) for k in("spots","mol","false","iso")}; o["d"]=np.concatenate([x["d"] for x in L]); return o
if WHO=="sp10f":
    sys.path.insert(0,T+"v2"); os.chdir(T+"v2"); from track import *; from frames import *
    def one(a):
        f,s,b=a; pair=(("m_"+f,s),); m=get_model(pair[0]); raw=np.load(SHM/f"{name_for(pair)}.npy",mmap_mode="r"); shift=round(LENGTH*3/9); src=np.arange(b*BLOCK,b*BLOCK+BLOCK); don=(src+shift)%LENGTH; th=5*np.sqrt(np.mean(2*m["sigma"][m["mask"]]**2)); rng=np.random.default_rng([5,b,s]); A=[];C=[]
        for o in range(0,BLOCK,CHUNK):
            sl=slice(o,min(o+CHUNK,BLOCK)); real=[raw[src[sl]],raw[don[sl]]]; pad=[noise_images(m,rng,len(real[0])) for _ in range(2)]; A+=locate(augmented(real,pad,(0,)),th,len(real[0])); C+=locate(augmented(real,pad,(0,1)),th,len(real[0]))
        X,I,N=true(f,s); g=lambda q:X[I[q]:I[q+1]]; return f,s,score(A,[g(q) for q in src]),score(C,[np.concatenate((g(q),g(r))) for q,r in zip(src,don)])
    J=[(f,s,b) for f in "ABC" for s in range(3) for b in(0,6)]
else:
    os.environ["DRAWS"]="4"; sys.argv=["x",T+"mine/films.json",_scratch('truth/lost')]; os.chdir(_archive('external/claude_checks_20261225/mist_jm190')); src=open(T+"mine/bact_time.py").read().split('\nif __name__=="__main__":')[0]; exec(src)
    def one(a):
        f,s,b=a; n=[i for i,j in enumerate(JOB) if j[1]=="m" and j[2]=="ABC".index(f) and (j[4]==ST[s] if s<2 else j[5]==ST[s])][-1 if s else 0]; J=JOB[n]; V,N,TH=setupj(J); k=0 if s<2 else 1; x,st=side(J)[k]; fr=np.arange(b*B,b*B+B); sh=int(round(2*L/5)); X=dogs(frames(x,st,L,fr)); Y=dogs(frames(x,st,L,fr+sh)); rng=np.random.default_rng([5,b,s]); j=rng.integers(0,40,B); O=rng.integers(0,64,(B,2)); q="AB"[k]; A=[np.asarray(peaks(X[z]+pad(V,N,q,int(j[z]),O[z]),TH))[:,:2] for z in range(B)]; C=[np.asarray(peaks(X[z]+Y[z]+pad(V,N,q+q,int(j[z]),O[z]),TH))[:,:2] for z in range(B)]
        XX,I,_=true(f,s); g=lambda q:XX[I[q]:I[q+1]]; return f,s,score(A,[g(q) for q in fr]),score(C,[np.concatenate((g(q),g((q+sh)%L))) for q in fr])
    J=[(f,s,b) for f in "ABC" for s in range(3) for b in(0,2*(3000//B)//2)]
with ProcessPoolExecutor(NP,mp_context=mp.get_context("fork")) as ex: R=list(ex.map(one,J))
print(WHO,"| molecules a frame | spots a frame, with the copy, gain | false spots a frame, with the copy | share of molecules found by distance to the nearest other molecule",EDG); D=np.concatenate([r[2]["d"] for r in R]); print("  offset of the spots",np.median(D,0).round(3))
nf=500*2*3 if WHO=="sp10f" else B*2*3
for s in range(3):
    a=add([r[2] for r in R if r[1]==s]); c=add([r[3] for r in R if r[1]==s]); print("stretch %d | %.0f | %.0f %.0f +%.0f%% | %.1f %.1f | film %s | with copy %s | share of molecules in each bin, film %s copy %s"%(s,a["mol"]/nf,a["spots"]/nf,c["spots"]/nf,100*(c["spots"]/a["spots"]-1),a["false"]/nf,c["false"]/nf,(a["iso"][:,1]/a["iso"][:,0]).round(2).tolist(),(c["iso"][:,1]/c["iso"][:,0]).round(2).tolist(),(a["iso"][:,0]/a["iso"][:,0].sum()).round(2).tolist(),(c["iso"][:,0]/c["iso"][:,0].sum()).round(2).tolist()),flush=True)
