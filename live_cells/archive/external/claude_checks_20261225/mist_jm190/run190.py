"""JM190 (MIST), replicate 1, films C F I: two stretches of one film are added frame by frame (truly denser), and the dense film alone is then used to take the added bias out again (itself, shifted in time, laid on). As rate_scout/blk3.py: detector (threshold five times the width of the filtered noise), gates 0.30 and 0.40, linking, eight draws, eight time shifts, "not merged" control. Changed, as PLAN.md says: the noise is mapped per stretch by noise190.py, right inside the cells too, and every image is padded with the noise of exactly the layers it lacks.
usage: run190.py check s1 s2 [L]   filtered noise widths against four real layers, away from molecules, without and inside cells; no links, no fits
       run190.py run   s1 s2 [L]   tables, one file per film and block. Claude, 2026-12-25."""
from reproduction_paths import archive as _archive, scratch as _scratch
from noise190 import *
R=8; GA=tuple(float(x) for x in os.environ.get("GATES",".3,.4").split(",")); LACK=dict(A=(1,2),B=(2,1),S=(1,1),AA=(0,2),BB=(2,0),SS=(0,0))
def setup(a): # V of the two stretches, filtered unit noise of the film's likeness, threshold
    p,s1,s2,L=a; Z=[load(p,s,L) for s in(s1,s2)]; V=[z[0] for z in Z]; C=(Z[0][1]+Z[1][1])/2; h,w=H+64,WD+64; K=np.zeros((h,w)); i=np.arange(-LG,LG+1); K[np.ix_(i%h,i%w)]=C; P=np.sqrt(np.clip(np.fft.fft2(K).real,0,None)); g=np.random.default_rng([777,zlib.crc32(os.path.basename(p).encode())]); N=np.stack([np.fft.ifft2(np.fft.fft2(g.standard_normal((h,w)))*P).real.astype(np.float32) for _ in range(40)]); N/=N.std(); N=dogs(N); sf=float(N.std()); tot=2*(V[0]+V[1]); return V,N,sf,KAP*sf*float(np.sqrt(np.median(tot))),(Z[0][5]+Z[1][5])/2
def pad(V,N,k,j,o): m=LACK[k]; v=m[0]*V[0]+m[1]*V[1]; return np.sqrt(v,dtype=np.float32)*N[j%len(N),o[0]:o[0]+H,o[1]:o[1]+WD] if sum(m) else 0.
def frames(p,s,L,f): return read(p,s+f%L)
def checkone(a):
    p,s1,s2,L,b=a; V,N,sf,TH,act=ENV[p]; cell=ndimage.gaussian_filter(act,3); cell=cell>np.quantile(cell,.6); free=free_mask(p); rng=np.random.default_rng([31,b,zlib.crc32(p.encode())]); f0=np.arange(b*B+5,b*B+B-5,12); out={k:[] for k in LACK}; sh=int(rng.integers(L//4,3*L//4)); share=[]
    for f in f0:
        lay=[]; ok=np.ones((H,WD),bool); ok[:8]=ok[-8:]=False; ok[:,:8]=ok[:,-8:]=False
        for s in(s1,s2):
            for d in(0,sh):
                z=frames(p,s,L,np.arange(f+d-3,f+d+4)); m=dogs(z[[0,1,2,4,5,6]].mean(0)[None])[0]; q=m-np.median(m); ok&=~ndimage.binary_dilation(q>4*1.4826*np.median(np.abs(q)),iterations=5); lay.append(dogs(z[3:4])[0])
        j=int(rng.integers(40)); o=rng.integers(0,64,2); im=dict(A=lay[0],B=lay[2],S=lay[0]+lay[2],AA=lay[0]+lay[1],BB=lay[2]+lay[3],SS=sum(lay)); share.append([(ok&cell).sum()/cell.sum(),(ok&free).sum()/free.sum()])
        for k,i in im.items():
            r=i+pad(V,N,k,j,o); t=[]
            for reg in(ok&free,ok&cell): x=r[reg]; x=x-np.median(x); t+=[float((x**2).mean()),(1.4826*float(np.median(np.abs(x))))**2,float(np.quantile(x,.5)-np.quantile(x,.1587))**2,len(x)]
            out[k].append(t)
    return p,b,{k:np.array(v) for k,v in out.items()},np.mean(share,0)
def block(a):
    p,s1,s2,L,b=a; q=OUTD+"%s_%02d.pkl"%(os.path.basename(p)[:-3],b)
    if os.path.exists(q): return q
    V,N,sf,TH,act=ENV[p]; f=np.arange(b*B,b*B+B); X=[dogs(frames(p,s,L,f)) for s in(s1,s2)]; rng=np.random.default_rng([20261225,zlib.crc32(os.path.basename(p).encode()),s1,s2,b]); out={}
    for r in range(R):
        sh=int(round((r+1)*L/(R+1))); Y=[dogs(frames(p,s,L,f+sh)) for s in(s1,s2)]; K=dict(A=X[0],B=X[1],S=X[0]+X[1],AA=X[0]+Y[0],BB=X[1]+Y[1],SS=X[0]+X[1]+Y[0]+Y[1],a=Y[0],b=Y[1],s=Y[0]+Y[1]); j=rng.integers(0,40,B); O=rng.integers(0,64,(B,2)); sg=rng.choice([-1.,1.],B).astype(np.float32); P={}
        for k,im in K.items(): low=k.islower(); P[k]=[peaks(im[i]+(-sg[i] if low else sg[i])*pad(V,N,k.upper(),int(j[i])+7*low,O[i]),TH) for i in range(B)]
        for k in "ABS": P[k+"n"]=[np.concatenate(z) for z in zip(P[k],P.pop(k.lower()))]
        for k,z in P.items():
            t=tab(z,B); fl=t.film(); c=2*int(pair_counts(fl,RING)[0][0]); seam=L-sh-b*B
            for g in GA:
                l=fl.links(g,laptrack=True)
                if len(k)==2 and 0<seam<B: l=trim(fl,l,seam)
                y,o=hmm_data(fl.paths(l)); out.setdefault((g,k),[]).append(((y.astype(np.float32),o),c,len(t.rows),int((l>=0).sum())))
    pickle.dump(out,open(q+".tmp","wb"),4); os.replace(q+".tmp",q); return q
if __name__=="__main__":
    mode,s1,s2=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); L=int(sys.argv[4]) if len(sys.argv)>4 else 6000; F=[p for p in F3 if os.path.exists(p)]; NP=int(os.environ.get("NP","48")); t=time.time(); OUTD=_scratch('jm190/%d_%d_%d%s/')%(s1,s2,L,os.environ.get("TAG","")); os.makedirs(OUTD,exist_ok=True)
    with ProcessPoolExecutor(3,mp_context=FK) as ex: ENV=dict(zip(F,ex.map(setup,[(p,s1,s2,L) for p in F])))
    for p in F: V,N,sf,TH,act=ENV[p]; print(os.path.basename(p),"pixel sd by stretch %.1f %.1f, filtered width of unit noise %.3f, threshold %.0f"%(np.median(V[0])**.5,np.median(V[1])**.5,sf,TH),flush=True)
    if mode=="check":
        with ProcessPoolExecutor(NP,mp_context=FK) as ex: O=list(ex.map(checkone,[(p,s1,s2,L,b) for p in F for b in range(L//B)]))
        for p in F+["all"]:
            o=[x for x in O if p in("all",x[0])]; print("\n",os.path.basename(p),"share of pixels used inside cells %.2f, without cells %.2f"%tuple(np.mean([x[3] for x in o],0)))
            for n,c in(("no cells, mean square ",0),("no cells, median      ",1),("in cells, mean square ",4),("in cells, median      ",5),("in cells, lower half   ",6)):
                r=np.array([[np.average(x[2][k][:,c],weights=x[2][k][:,3 if c<4 else 7]+1e-9)/np.average(x[2]["SS"][:,c],weights=x[2]["SS"][:,3 if c<4 else 7]+1e-9) for k in LACK] for x in o])**.5; print("   width against four real layers, "+n+"  ".join("%s %.4f±%.4f"%(k,r[:,i].mean(),2*r[:,i].std(ddof=1)/len(r)**.5) for i,k in enumerate(LACK) if k!="SS"),flush=True)
    else:
        with ProcessPoolExecutor(NP,mp_context=FK) as ex: list(ex.map(block,[(p,s1,s2,L,b) for b in range(L//B) for p in F]))
    print("%.0f s"%(time.time()-t))
