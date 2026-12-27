"""How much do the readings move if the films seen apart are padded with noise that makes them 1% wider than they should be? Same films, same random numbers, two draws. Usage: noise_sens.py films.json procs. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys,os
FJ,NPR=sys.argv[1],int(sys.argv[2]); sys.argv=["bact.py",FJ,_scratch('jm190/sens'),"run",str(NPR)]
exec(open(_archive('external/claude_checks_20261225/bact/bact.py')).read().rsplit('\nif __name__=="__main__":',1)[0])
E=.0402 # 4 layers: 2(V0+V1); +2.01% variance = +.0402 (V0+V1)
def blockn(a):
    n,b=a; J=JOB[n]; V,N,TH=ENV[n]; p=side(J); f=np.arange(b*B,b*B+B); X=[dogs(frames(x,s,L,f)) for x,s in p]; rng=np.random.default_rng([20261226,193,zlib.crc32(tag(J).encode()),b]); out={}
    for r in range(2):
        j=rng.integers(0,40,B); O=rng.integers(0,64,(B,2)); sg=rng.choice([-1.,1.],B).astype(np.float32)
        for k,im,m in(("A",X[0],(1,2)),("B",X[1],(2,1))):
            for e in(0,1):
                LACK[k]=(m[0]+E*e,m[1]+E*e); z=[peaks(im[i]+sg[i]*pad(V,N,k,int(j[i]),O[i]),TH) for i in range(B)]; LACK[k]=m; t=tab(z,B); fl=t.film()
                for g in(.35,.40): y,o=hmm_data(fl.paths(fl.links(g,laptrack=True))); out.setdefault((g,k,e),[]).append(((y.astype(np.float32),o),len(t.rows)))
    return n,b,out
if __name__=="__main__":
    t=time.time(); FL=[p for r in REP for p in r["films"]]; [free_mask(p) for p in FL]
    with ProcessPoolExecutor(12,mp_context=FK) as ex: ENV=dict(enumerate(ex.map(setupj,JOB)))
    with ProcessPoolExecutor(NPR,mp_context=FK) as ex: O=list(ex.map(blockn,[(n,b) for b in range(L//B) for n in range(len(JOB))]))
    print("tables %.0f s"%(time.time()-t),flush=True); sys.path[:0]=[_archive('external/claude_checks_20261225/fastfit'),os.environ["SPT"]+"/work/sp10l/upstream"]
    import fastfit as FF; from dataclasses import replace; from simulate import SCENE; SC=replace(SCENE,dt=.005542,pulse=.005067,noise=.03); cnt={}
    for n,b,out in O:
        for (g,k,e),z in out.items(): FF.DATA[(g,k,n,b,e)]=FF.merge([m[0] for m in z]); cnt[(g,k,n,b,e)]=sum(m[1] for m in z)
    with ProcessPoolExecutor(NPR,mp_context=FK) as ex:
        for g in(.35,.40):
            K=[[(g,k,n,b,e) for n in range(len(JOB)) for b in range(L//B) for k in "AB"] for e in(0,1)]; s=FF.Fits(ex).solve([(K[0],None),(K[1],None)],SC.noise**2); BL=np.array([q[3] for q in K[0]]); d=[]
            for i in range(L//B+1): v=[FF.read(x[0] if i==0 else FF.drop(x,BL==i-1),SC) for x in s]; d.append(v[1]-v[0])
            d=np.array(d); m=L//B; e=2.2*np.sqrt((m-1)/m*((d[1:]-d[1:].mean(0))**2).sum(0)); print("gate %.2f, 1%% wider: spots %+.2f%%  "%(g,100*(sum(cnt[q] for q in K[1])/sum(cnt[q] for q in K[0])-1))+"  ".join("%s %+.2f%%±%.2f"%(a,100*d[0][j],100*e[j]) for j,a in enumerate(("koff","kon","D"))),"  read %.2f %.2f %.3f"%tuple(np.exp(FF.read(s[0][0],SC)[:3])),flush=True)
    print("%.0f s"%(time.time()-t))
