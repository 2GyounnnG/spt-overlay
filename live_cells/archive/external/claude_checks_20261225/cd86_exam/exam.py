"""CD86 exam, Claude's program. Films of cells are added in pairs, frame by frame (truly denser); the dense film alone (itself, shifted in time, laid on its own images) is used to take the added bias out again.
Same numbers as the rehearsal on S51+S52 (cd86_multi/run2.py, fit2.py); new here: any number of cells and all their pairs, unpacking, the threshold carried over by the noise, and the fits by fastfit.py (same likelihood, same start, same solution, checked against fit2.py).
usage: exam.py cells.json unpack|noise|check|tables|fit [processes]
cells.json: {"dir": working folder in memory, "cells": [{"id","archive","members":[first TIFF, second TIFF]}, ...]}. Claude, 2026-12-25."""
import os,sys,json,time,pickle,subprocess,shutil
for k in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
sys.dont_write_bytecode=True
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[HERE,os.environ["SPT"]+"/work/sp10l/upstream"]
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from dataclasses import replace
from itertools import combinations
import multiprocessing as mp
import numpy as np
from scipy import ndimage
from compare import Points,trim,pair_counts,hmm_data
from simulate import SCENE,RING,point_rows
import analysis; analysis.SIDE=45.
CF=json.load(open(sys.argv[1])); DIR=CF["dir"]; CELL=[c["id"] for c in CF["cells"]]; PAIR=list(combinations(range(len(CELL)),2)); TIF=(1,2)
PX=.158; B=500; NB=int(os.environ.get("EXAM_NB","63")); NG=NB//3; # 63 blocks, 21 segments; EXAM_NB only for a quick run of the code
assert NB%3==0; R=8; LG=8; GATES=(.42,.50); SC=replace(SCENE,dt=.0217404,pulse=.020,noise=.015); FK=mp.get_context("fork")
TH0,SIG0=1300.,870.5384 # threshold of the rehearsal pair, and its padded pixel noise: root of the mean over pixels of twice the two variance maps, both TIFFs averaged
CO=np.indices((3,3)).reshape(2,9).T-1; MO=np.indices((5,5)).reshape(2,25).T-2
KIND=("A","B","S","AA","BB","SS"); LACK=dict(A=(1,2),B=(2,1),S=(1,1),AA=(0,2),BB=(2,0),SS=(0,0)) # layers of the first and of the second film that an image does not hold
NAME=dict(A="apart",B="apart",S="dense",AA="apart+copy",BB="apart+copy",SS="dense+copy",An="apart+points",Bn="apart+points",Sn="dense+points")
raw=lambda c,q:DIR+"raw/%s_%d.npy"%(CELL[c],q)
def unpack(a):
    c,q=a; p=raw(c,q)
    if os.path.exists(p): return p,0.
    import tifffile
    t=time.time(); m=CF["cells"][c]["members"][q-1]; fd=os.memfd_create("t")
    with os.fdopen(fd,"w+b") as f:
        with subprocess.Popen(["unrar","p","-p-","-inul","-mt4",CF["cells"][c]["archive"],m],stdout=subprocess.PIPE) as u: shutil.copyfileobj(u.stdout,f,1<<20); assert u.wait()==0,("unrar",m,u.returncode)
        f.seek(0)
        with tifffile.TiffFile(f,name=m,_multifile=False) as z:
            n=len(z.pages); o=np.lib.format.open_memmap(p+".tmp.npy",mode="w+",dtype=np.uint16,shape=(n,256,256))
            for i,g in enumerate(z.pages): o[i]=g.asarray()
            o.flush()
    os.replace(p+".tmp.npy",p); return p,time.time()-t
def dogs(a): return np.stack([ndimage.gaussian_filter(i,1)-ndimage.gaussian_filter(i,3) for i in a])
def varmap(a): # pixel variance from neighbouring frames, robust to molecules
    c,q=a; p=DIR+"noise/var_%s_%d.npy"%(CELL[c],q)
    if not os.path.exists(p): x=np.load(raw(c,q),mmap_mode="r"); i=np.linspace(0,len(x)-2,1500).astype(int); d=np.array([x[j+1].astype(np.float32)-x[j] for j in i]); np.save(p,(1.4826*np.median(np.abs(d-np.median(d,0)),0))**2/2)
    return np.load(p)
def far(z): # pixels away from molecules; z: three frames before, the two (or one) measured, three after; only the outer six are looked at
    m=dogs((z[:3].mean(0)+z[-3:].mean(0))[None]/2)[0]; m-=np.median(m); return ~ndimage.binary_dilation(m>4*1.4826*np.median(np.abs(m)),iterations=6)
def model(a): # size and pixel-to-pixel likeness of one film's noise, in units of its smoothed variance map
    c,q=a; p=DIR+"noise/model_%s_%d.npz"%(CELL[c],q)
    if not os.path.exists(p):
        F=np.load(raw(c,q),mmap_mode="r"); v=ndimage.gaussian_filter(varmap(a),8); C=np.zeros((2*LG+1,)*2); n=np.zeros_like(C); u=[]
        for t in np.linspace(20,len(F)-20,900).astype(int):
            z=np.asarray(F[t-3:t+5],np.float32); ok=far(z); ok[:6]=ok[-6:]=False; ok[:,:6]=ok[:,-6:]=False; u.append(ok.mean()); d=(z[4]-z[3])/np.sqrt(2*v); d=np.where(ok,d-d[ok].mean(),0)
            for i in range(0,LG+1):
                for k in range(-LG,LG+1): A=slice(i,256),slice(max(0,k),256+min(0,k)); O=slice(0,256-i),slice(max(0,-k),256+min(0,-k)); C[i+LG,k+LG]+=float((d[A]*d[O]).sum()); n[i+LG,k+LG]+=(ok[A]&ok[O]).sum()
        C=C/np.maximum(n,1); C[:LG]=C[LG+1:][::-1,::-1]; np.savez(p,C=C,used=np.mean(u))
    z=np.load(p); return z["C"],float(z["used"])
def bank(a): # filtered noise with that likeness, in units of the root of the smoothed variance map
    c,q=a; C=model(a)[0]; e=np.r_[C[0],C[-1],C[:,0],C[:,-1]].mean(); C=C-e; H=320; K=np.zeros((H,H)); i=np.arange(-LG,LG+1); K[np.ix_(i%H,i%H)]=C; P=np.sqrt(np.clip(np.fft.fft2(K).real,0,None)); g=np.random.default_rng([97,q,c]); N=np.stack([np.fft.ifft2(np.fft.fft2(g.standard_normal((H,H)))*P).real.astype(np.float32) for _ in range(60)]); return dogs(N*np.float32(np.sqrt(C[LG,LG])/N.std()))
def setup(ex): # noise fields, roots of the variance maps, thresholds
    global BANK,ROOT,TH
    Q=[(c,q) for q in TIF for c in range(len(CELL))]; V=dict(zip(Q,ex.map(varmap,Q))); Z=dict(zip(Q,ex.map(model,Q))); BANK=dict(zip(Q,ex.map(bank,Q))); ROOT={a:np.sqrt(ndimage.gaussian_filter(V[a],8)).astype(np.float32) for a in Q}
    TH={p:TH0/SIG0*float(np.mean([np.sqrt(np.mean(2*V[p[0],q]+2*V[p[1],q])) for q in TIF])) for p in PAIR}; return Q,V,Z
def pad(p,q,k,j,o,h=0): # j noise field, o offset, h another draw
    out=0.
    for s,m in enumerate(LACK[k]):
        if m: Z=BANK[p[s],q]; y,x=o; out=out+np.float32(m**.5)*ROOT[p[s],q]*Z[(j+7*h+13*s)%len(Z),y:y+256,x:x+256]
    return out
def widths(a): # filtered widths away from molecules, each kind of image after padding, single frames of four real layers
    p,q,f0=a; F=[np.load(raw(c,q),mmap_mode="r") for c in p]; N=min(len(x) for x in F); rng=np.random.default_rng([32,q,f0]+([PAIR.index(p)] if PAIR.index(p) else [])); w={k:[] for k in LACK}
    for f in range(f0,f0+40,2):
        g=(f+int(rng.integers(3000,28000)))%(N-8); ok=np.ones((256,256),bool); L=[]
        for x in F:
            for h in(f,g): z=np.asarray(x[h-3:h+5],np.float32); ok&=far(z); L.append(dogs(((z[4]-z[3])/2**.5)[None])[0])
        ok[:8]=ok[-8:]=False; ok[:,:8]=ok[:,-8:]=False; im=dict(A=L[0],S=L[0]+L[2],B=L[2],AA=L[0]+L[1],BB=L[2]+L[3],SS=sum(L)); j=int(rng.integers(60)); o=rng.integers(0,64,2)
        for k in LACK: r=(im[k]+pad(p,q,k,j,o))[ok]; w[k].append((r.var(),(1.4826*np.median(np.abs(r-np.median(r))))**2))
    return p,q,{k:np.mean(v,0) for k,v in w.items()}
def peaks(r,T):
    r=r-np.median(r); m=r>T; m[:3]=m[-3:]=False; m[:,:3]=m[:,-3:]=False; p=np.argwhere(m)
    if not len(p): return np.empty((0,3))
    q=p[:,None]+MO; p=p[r[tuple(p.T)]==r[q[...,0],q[...,1]].max(1)]; i=p[:,None]+CO; w=np.maximum(r[i[...,0],i[...,1]],0); return np.c_[(p+(w@CO)/w.sum(1,keepdims=True))*PX,r[tuple(p.T)]]
def tab(z): f=np.repeat(np.arange(B),[len(x) for x in z]); return Points(point_rows(np.concatenate(z),f,np.zeros(len(f),int),-1,np.zeros(len(f),int)),B)
def block(a): # all draws of one pair, one TIFF, 500 frames: detect, link at both gates, keep the squared steps
    p,q,b=a; n=PAIR.index(p); f0=DIR+"tab/%d_%d_%03d.pkl"%(n,q,b)
    if os.path.exists(f0): return f0
    F=[np.load(raw(c,q),mmap_mode="r") for c in p]; N=min(len(x) for x in F); f=np.arange(b*B,b*B+B); X=[dogs(np.asarray(x[f],np.float32)) for x in F]; rng=np.random.default_rng([20261228,q,b]+([n] if n else [])); out={}
    for r in range(R):
        sh=int(round((r+1)*N/(R+1))); g=(f+sh)%N; Y=[dogs(np.asarray(x[g],np.float32)) for x in F]; seam=N-sh-b*B; K=dict(A=X[0],B=X[1],S=X[0]+X[1],AA=X[0]+Y[0],BB=X[1]+Y[1],SS=X[0]+X[1]+Y[0]+Y[1],a=Y[0],b=Y[1],s=Y[0]+Y[1])
        j=rng.integers(0,60,B); O=rng.integers(0,64,(B,2)); sg=rng.choice([-1.,1.],B).astype(np.float32); P={}
        for k,im in K.items(): low=k.islower(); P[k]=[peaks(im[i]+(-sg[i] if low else sg[i])*pad(p,q,k.upper(),int(j[i]),O[i],int(low)),TH[p]) for i in range(B)]
        for k in "ABS": P[k+"n"]=[np.concatenate(z) for z in zip(P[k],P.pop(k.lower()))]
        for k,z in P.items():
            t=tab(z); fl=t.film(); c=2*int(pair_counts(fl,RING)[0][0]); m=len(t.rows)
            for G in GATES:
                l=fl.links(G,laptrack=True)
                if len(k)==2 and 0<seam<B: l=trim(fl,l,seam)
                y,o=hmm_data(fl.paths(l)); out.setdefault((G,k),[]).append(((y.astype(np.float32),o),c,m,int((l>=0).sum())))
    pickle.dump(out,open(f0+".tmp","wb"),4); os.replace(f0+".tmp",f0); return f0
def load(a): # one time segment (three blocks) of one pair and TIFF, each draw apart
    n,q,i=a; o={}
    for b in range(3*i,3*i+3):
        for gk,z in pickle.load(open(DIR+"tab/%d_%d_%03d.pkl"%(n,q,b),"rb")).items():
            for r,m in enumerate(z): o.setdefault((*gk,r),[]).append(m)
    return a,{gk:(FF.merge([m[0] for m in z]),(sum(m[1] for m in z),sum(m[2] for m in z),sum(m[3] for m in z))) for gk,z in o.items()}
def donor(s): # time segments that the laid-on copy of a table entry came from, with their shares
    if s[1] in("A","B","S"): return None
    N=31720; a=(s[4]*1500+int(round((s[5]+1)*N/(R+1))))%N; o={}
    for x in(a,(a+500)%N,(a+1000)%N): i=x//1500; f=(x%1500+500-1500)/500 if x%1500>1000 else 0.; o[min(i,NG-1)]=o.get(min(i,NG-1),0)+(1-f)/3; o[min(i+1,NG-1)]=o.get(min(i+1,NG-1),0)+f/3
    return [((s[3],i),f) for i,f in o.items() if f>0]
LINE=.25; JUDGE=(("D",2),("koff",0),("kon",1))
def verdict(V): # V[gate] = dict(raw=(m,e), wrong=(m,e), left=(m,e), pairs=[...]) for one reading
    a=all(v["raw"][0]-v["raw"][1]>0 for v in V.values()); b=all(v["wrong"][0]-v["wrong"][1]>LINE for v in V.values()); c=all(abs(v["left"][0])+v["left"][1]<=LINE for v in V.values()); d=all(abs(x)<=LINE for v in V.values() for x in v["pairs"]); out=any(v["left"][0]-v["left"][1]>LINE or v["left"][0]+v["left"][1]<-LINE for v in V.values())
    return dict(bias_seen=a,wrong_method_fails=b,left_within_line=c,every_pair_within_line=d,result="pass" if a and b and c and d else "fail" if a and b and out else "undecided")
if __name__=="__main__":
    mode=sys.argv[2]; NP=int(sys.argv[3]) if len(sys.argv)>3 else 48; t=time.time(); [os.makedirs(DIR+d,exist_ok=True) for d in("raw","noise","tab")]
    if mode=="unpack":
        with ThreadPoolExecutor(3) as ex:
            for p,s in ex.map(unpack,[(c,q) for c in range(len(CELL)) for q in TIF]): print(p,np.load(p,mmap_mode="r").shape,"%.0f s"%s,flush=True)
        sys.exit()
    if mode!="fit":
        with ProcessPoolExecutor(min(NP,3*len(CELL)),mp_context=FK) as ex: Q,V,Z=setup(ex)
        if mode in("noise","check"):
            for a in Q: C,u=Z[a]; c=C/C[LG,LG]; print("%s TIFF %d share of pixels used %.2f, pixel noise %.0f, size against the smoothed median way %.3f, likeness next col %.3f next row %.3f, filtered width %.4f"%(CELL[a[0]],a[1],u,np.median(V[a])**.5,C[LG,LG],c[LG,LG+1],c[LG+1,LG],BANK[a].std()))
            for p in PAIR: print("pair %s+%s threshold %.1f"%(CELL[p[0]],CELL[p[1]],TH[p]),flush=True)
        if mode=="check":
            with ProcessPoolExecutor(NP,mp_context=FK) as ex: O=list(ex.map(widths,[(p,q,f) for p in PAIR for q in TIF for f in range(500,31000,500 if NB==63 else 3000)]))
            worst=0.
            for p in PAIR:
                for q in TIF:
                    X=[o for o in O if o[0]==p and o[1]==q]
                    for n,c in(("mean-square width",0),("median width",1)):
                        r=np.array([[x[2][k][c]/x[2]["SS"][c] for k in LACK] for x in X])**.5; print("pair %s+%s TIFF %d %s against four real layers: "%(CELL[p[0]],CELL[p[1]],q,n)+"  ".join("%s %.4f±%.4f"%(k,r[:,i].mean(),2*r[:,i].std(ddof=1)/len(r)**.5) for i,k in enumerate(LACK) if k!="SS"),flush=True)
                        if c==0: worst=max(worst,float(np.abs(r.mean(0)-1).max()))
            print("largest departure of the mean-square width %.4f; line .005: %s"%(worst,"PASS" if worst<=.005 else "STOP"))
        if mode=="tables":
            with ProcessPoolExecutor(NP,mp_context=FK) as ex:
                for i,_ in enumerate(ex.map(block,[(p,q,b) for b in range(NB) for q in TIF for p in PAIR])):
                    if i%42==41: print(i+1,"blocks %.0f s"%(time.time()-t),flush=True)
        print("%.0f s"%(time.time()-t)); sys.exit()
    import fastfit as FF
    from boot import react,report
    cnt={}; lk={}
    with ThreadPoolExecutor(8) as ex:
        for (n,q,i),d in ex.map(load,[(n,q,i) for n in range(len(PAIR)) for q in TIF for i in range(NG)]):
            for (g,k,r),(yo,c) in d.items(): s=(g,k,n,q,i,r); FF.DATA[s]=yo; cnt[s]=(c[0],c[1],float(yo[0].sum(dtype=np.float64)),len(yo[0])); lk[s]=c[2]
    print("loaded %.0f s"%(time.time()-t)); T={}; rec=[]
    for n,p in enumerate(PAIR): print("pair %s+%s spots per frame"%(CELL[p[0]],CELL[p[1]]),{k:round(sum(cnt[GATES[0],k,n,q,i,r][1] for q in TIF for i in range(NG) for r in range(R))/(NB*B*2*R),1) for k in NAME},"found again",{(g,k):round(sum(lk[g,k,n,q,i,r] for q in TIF for i in range(NG) for r in range(R))/sum(cnt[g,k,n,q,i,r][1] for q in TIF for i in range(NG) for r in range(R)),3) for g in GATES for k in "ABS"},flush=True)
    with ProcessPoolExecutor(NP,mp_context=FK) as ex:
        for g in GATES:
            for who in ["all"]+(list(range(len(PAIR))) if len(PAIR)>1 else []):
                ns=range(len(PAIR)) if who=="all" else [who]; sets={}
                for k,m in NAME.items(): sets.setdefault(m,[]).extend([(g,k,n,q,i,r) for n in ns for q in TIF for i in range(NG) for r in range(R)])
                res,bad,_=FF.leftover(ex,sets,cnt,SC,[lambda s,i=i:s[4]==i for i in range(NG)]); lab="gate %.2f, %s, "%(g,"all pairs" if who=="all" else "pair %s+%s"%tuple(CELL[c] for c in PAIR[who]))
                if bad: print("NOT CONVERGED",bad)
                for h,(rows,base) in res.items(): m,e=FF.show(h,rows,base,range(1,NG+1),lab); T[g,who,h]=(m,e); rec.append(dict(gate=g,pairs=str(who),how=h,value=m.tolist(),err=e.tolist(),neighbours=[float(v) for v in base[2]],apart_raw=base[0].tolist(),apart_corrected=base[1].tolist()))
                mt=report(react(FF.LAST["sol"],cnt,sets,lambda s:(s[3],s[4]),donor,[(q,i) for q in TIF for i in range(NG)],SC),label=lab+"(report only) "); rec.append(dict(gate=g,pairs=str(who),how="left after matching density, report only",**{h:[v[0].tolist(),v[1].tolist()] for h,v in mt.items()}))
                print("   %.0f s"%(time.time()-t),flush=True)
    W=list(range(len(PAIR))) if len(PAIR)>1 else ["all"]; J={r:verdict({g:dict(raw=(T[g,"all","image copy"][0][i],T[g,"all","image copy"][1][i]),wrong=(T[g,"all","not merged"][0][10+i],T[g,"all","not merged"][1][10+i]),left=(T[g,"all","image copy"][0][10+i],T[g,"all","image copy"][1][10+i]),pairs=[T[g,w,"image copy"][0][10+i] for w in W]) for g in GATES}) for r,i in JUDGE}
    print("\nRULES section 3, this program:"); [print("  ",r,j) for r,j in J.items()]; json.dump(dict(cells=CELL,results=rec,verdict=J),open(DIR+"result.json","w"),default=lambda o:o.item() if hasattr(o,"item") else str(o)); print("%.0f s"%(time.time()-t))
