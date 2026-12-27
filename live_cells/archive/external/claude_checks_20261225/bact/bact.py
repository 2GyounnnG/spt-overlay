"""Dense bacteria: does a film's own copy, shifted in time, foretell what really adding other molecules does to the readings? Real adding: 'time' = another stretch of the same field, 'field' = the same stretch of another field of the same replicate. Detector, noise maps, links as mist_jm190/run190.py. Neighbours within several radii, counted in the images as they are and between images detected apart.
usage: bact.py films.json outdir check|run procs      films.json: [{"rep": "1", "films": [paths]}]      fits: bact_fit.py. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys,os,json,ctypes as ct
ME=sys.argv[:]; SRC=_archive('external/claude_checks_20261225/mist_jm190/run190.py'); sys.path[:0]=[_archive('external/claude_checks_20261225/mist_jm190')]; exec(open(SRC).read().rsplit('\nif __name__=="__main__":',1)[0])
REP=json.load(open(ME[1])); OUTD=ME[2]+"/"; L=6000; ST=(0,7000,14000); GAT=(.35,.40,.50); RAD=np.array([.4,.6,.7,.8,1.0,2.0]); R=int(os.environ.get("DRAWS","8")); os.makedirs(OUTD,exist_ok=True)
LB=ct.CDLL(_archive('external/claude_checks_20261225/bact/near2.so')); LB.near2.argtypes=[ct.c_void_p]*4+[ct.c_int]*3+[ct.c_void_p]*2; LB.near2.restype=None
JOB=[("time",r["rep"],k,k,a,b) for r in REP for k in range(len(r["films"])) for i,a in enumerate(ST) for b in ST[i+1:]]+[("field",r["rep"],i,j,s,s) for r in REP for i in range(len(r["films"])) for j in range(i+1,len(r["films"])) for s in ST]
PATH={r["rep"]:r["films"] for r in REP}; side=lambda J:((PATH[J[1]][J[2]],J[4]),(PATH[J[1]][J[3]],J[5])); tag=lambda J:"%s_%s_%d%d_%05d_%05d"%J
def flat(P): return np.ascontiguousarray(np.concatenate(P)[:,:2] if sum(map(len,P)) else np.empty((0,2)),np.float64),np.r_[0,np.cumsum([len(x) for x in P])].astype(np.int32)
def near(A,B): o=np.zeros(len(RAD),np.uint64); LB.near2(A[0].ctypes.data,A[1].ctypes.data,B[0].ctypes.data,B[1].ctypes.data,len(A[1])-1,int(A is B),len(RAD),RAD.ctypes.data,o.ctypes.data); return o.astype(float)
def setupj(J): # as setup() of run190.py
    Z=[load(p,s,L) for p,s in side(J)]; V=[z[0] for z in Z]; C=(Z[0][1]+Z[1][1])/2; h,w=H+64,WD+64; K=np.zeros((h,w)); k=np.arange(-LG,LG+1); K[np.ix_(k%h,k%w)]=C; P=np.sqrt(np.clip(np.fft.fft2(K).real,0,None)); g=np.random.default_rng([779,zlib.crc32(tag(J).encode())]); N=np.stack([np.fft.ifft2(np.fft.fft2(g.standard_normal((h,w)))*P).real.astype(np.float32) for _ in range(40)]); N/=N.std(); N=dogs(N); sf=float(N.std()); tot=2*(V[0]+V[1]); return V,N,KAP*sf*float(np.sqrt(np.median(tot)))
def blockj(a):
    n,b=a; J=JOB[n]; q=OUTD+"%s_%02d.pkl"%(tag(J),b)
    if os.path.exists(q): return q
    V,N,TH=ENV[n]; p=side(J); f=np.arange(b*B,b*B+B); X=[dogs(frames(x,s,L,f)) for x,s in p]; rng=np.random.default_rng([20261226,191,zlib.crc32(tag(J).encode()),b]); out={}; cnt=[]
    for r in range(R):
        sh=int(round((r+1)*L/(R+1))); Y=[dogs(frames(x,s,L,f+sh)) for x,s in p]; K=dict(A=X[0],B=X[1],S=X[0]+X[1],AA=X[0]+Y[0],BB=X[1]+Y[1],SS=X[0]+X[1]+Y[0]+Y[1],a=Y[0],b=Y[1],s=Y[0]+Y[1]); j=rng.integers(0,40,B); O=rng.integers(0,64,(B,2)); sg=rng.choice([-1.,1.],B).astype(np.float32); P={}
        for k,im in K.items(): low=k.islower(); P[k]=[peaks(im[z]+(-sg[z] if low else sg[z])*pad(V,N,k.upper(),int(j[z])+7*low,O[z]),TH) for z in range(B)]
        F={k:flat(P[k]) for k in "ABSabs"}; c=dict(n={k:len(F[k][0]) for k in F},own=[near(F["A"],F["a"]),near(F["B"],F["b"])],cross=(near(F["A"],F["B"])+near(F["a"],F["b"])+near(F["A"],F["b"])+near(F["a"],F["B"]))/4,seen={})
        for k in "ABS": P[k+"n"]=[np.concatenate(z) for z in zip(P[k],P.pop(k.lower()))]
        for k,z in P.items():
            t=tab(z,B); fl=t.film(); seam=L-sh-b*B; q2=flat(z); c["seen"][k]=near(q2,q2)
            for g in GAT:
                l=fl.links(g,laptrack=True)
                if len(k)==2 and 0<seam<B: l=trim(fl,l,seam)
                y,o=hmm_data(fl.paths(l)); out.setdefault((g,k),[]).append(((y.astype(np.float32),o),len(t.rows)))
        cnt.append(c)
    pickle.dump((out,cnt),open(q+".tmp","wb"),4); os.replace(q+".tmp",q); return q
def checkj(a): # as checkone() of run190.py
    n,b=a; J=JOB[n]; V,N,TH=ENV[n]; p=side(J); free=free_mask(p[0][0])&free_mask(p[1][0]); rng=np.random.default_rng([34,n,b]); out={k:[] for k in LACK}; sh=int(rng.integers(L//4,3*L//4))
    for f in np.arange(b*B+5,b*B+B-5,12):
        lay=[]; ok=np.ones((H,WD),bool); ok[:8]=ok[-8:]=False; ok[:,:8]=ok[:,-8:]=False
        for x,s in p:
            for d in(0,sh): z=frames(x,s,L,np.arange(f+d-3,f+d+4)); m=dogs(z[[0,1,2,4,5,6]].mean(0)[None])[0]; q=m-np.median(m); ok&=~ndimage.binary_dilation(q>4*1.4826*np.median(np.abs(q)),iterations=5); lay.append(dogs(z[3:4])[0])
        j=int(rng.integers(40)); o=rng.integers(0,64,2); im=dict(A=lay[0],B=lay[2],S=lay[0]+lay[2],AA=lay[0]+lay[1],BB=lay[2]+lay[3],SS=sum(lay)); g=ok&free
        if g.sum()>200:
            for k,z in im.items(): r=(z+pad(V,N,k,j,o))[g]; out[k].append((1.4826*float(np.median(np.abs(r-np.median(r)))))**2)
    return n,{k:np.mean(v) if v else np.nan for k,v in out.items()}
if __name__=="__main__":
    NP=int(ME[4]); t=time.time(); FL=[p for r in REP for p in r["films"]]; [free_mask(p) for p in FL]
    with ProcessPoolExecutor(min(12,NP),mp_context=FK) as ex: ENV=dict(enumerate(ex.map(setupj,JOB)))
    print(len(JOB),"pairs, ready %.0f s"%(time.time()-t),flush=True); W=[(n,b) for b in range(L//B) for n in range(len(JOB))]
    with ProcessPoolExecutor(NP,mp_context=FK) as ex:
        if ME[3]=="check":
            O=list(ex.map(checkj,W[::5])); worst=0.
            for kind in("time","field"): r=np.array([[o[1][k]/o[1]["SS"] for k in LACK] for o in O if JOB[o[0]][0]==kind])**.5; m=np.nanmean(r,0); worst=max(worst,float(np.abs(m-1).max())); print(kind,"width against four real layers, no cells  "+"  ".join("%s %.4f±%.4f"%(k,m[i],2*np.nanstd(r[:,i],ddof=1)/len(r)**.5) for i,k in enumerate(LACK) if k!="SS"),flush=True)
            print("largest departure %.4f"%worst)
        else:
            for n,_ in enumerate(ex.map(blockj,W)):
                if n%36==35: print(n+1,"of",len(W),"blocks %.0f s"%(time.time()-t),flush=True)
    print("%.0f s"%(time.time()-t))
