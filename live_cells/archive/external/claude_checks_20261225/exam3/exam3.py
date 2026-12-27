"""Third exam: Claude's program. Rules: docs/DRAFT__20261226.md, fixed 2026-12-26 before anything was opened.
The two earlier exams' program (cd86_exam/exam.py) with three changes: the straight line is drawn in the data (fix_review/signed.py), the noise check looks at 16 times the frames, and every cell is looked at first (alarm, density).
exam.py itself is not touched; one repair in its noise check (the second frame may not fall in the first three), as in ruler_full/check.py.
usage: exam3.py cells.json unpack|check|enter|tables|fit [processes]      cells.json as in the earlier exams. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import os,sys
A=sys.argv[:]; CJ,MODE,NP=A[1],A[2],int(A[3]) if len(A)>3 else 58; HERE=_archive('external/claude_checks_20261225/cd86_exam'); EX=HERE+"/exam.py"; sys.path[:0]=[_archive('external/claude_checks_20261225/fix_review')]
S0=open(EX).read().split('if __name__=="__main__":')[0]; a0="%(N-8); ok="; assert S0.count(a0)==1; sys.argv=[EX,CJ,"x"]
exec(S0.replace(a0,"%(N-16)+8; ok=").replace("os.path.dirname(os.path.abspath(__file__))","'%s'"%HERE))
from scipy.stats import t as TT
t0=time.time(); Q0=[(c,q) for q in TIF for c in range(len(CELL))]; NAMES=("koff","kon","D","F"); ALARM=(.95,1.05); SHIFT=1000; DENSE=1.7; ED=np.array([.8,1.25,2.]); name=lambda p:"%s+%s"%(CELL[p[0]],CELL[p[1]])
def unpack(a): # as in exam.py, and what the file itself says of its pixel, exposure and frame time
    c,q=a; p=raw(c,q); w=p[:-4]+".json"; m=CF["cells"][c]["members"][q-1]
    if os.path.exists(p) and os.path.exists(w): return p,0.
    import tifffile
    t=time.time(); fd=os.memfd_create("t")
    with os.fdopen(fd,"w+b") as f:
        with subprocess.Popen(["unrar","p","-p-","-inul","-mt4",CF["cells"][c]["archive"],m],stdout=subprocess.PIPE) as u: shutil.copyfileobj(u.stdout,f,1<<20); assert u.wait()==0,("unrar",m,u.returncode)
        f.seek(0)
        with tifffile.TiffFile(f,name=m,_multifile=False) as z:
            n=len(z.pages); g=[z.pages[i].tags.get(51123) for i in(0,n-1)]; g=[{} if x is None else x.value if isinstance(x.value,dict) else json.loads(x.value) for x in g]; e="ElapsedTime-ms"
            info=dict(member=m,frames=n,shape=list(z.pages[0].shape),dtype=str(z.pages[0].dtype),pixel_um=g[0].get("PixelSizeUm"),exposure_ms=g[0].get("Exposure-ms"),ms_per_frame=(g[1][e]-g[0][e])/(n-1) if e in g[0] and e in g[1] else None)
            o=np.lib.format.open_memmap(p+".tmp.npy",mode="w+",dtype=np.uint16,shape=(n,256,256))
            for i,x in enumerate(z.pages): o[i]=x.asarray()
            o.flush()
    os.replace(p+".tmp.npy",p); json.dump(info,open(w,"w")); return p,time.time()-t
def fits_rules(i): return i["frames"]>=31500 and i["shape"]==[256,256] and i["pixel_um"] is not None and abs(i["pixel_um"]-.158)<.0005 and i["ms_per_frame"] is not None and abs(i["ms_per_frame"]-21.74)<.1
def err(v): return TT.ppf(.975,len(v)-2)*np.sqrt((len(v)-2)/(len(v)-1)*((v[1:]-v[1:].mean(0))**2).sum(0)) # v[0] with everything, v[1:] one time segment left out
def look(a): # spots of one cell alone, its film padded with one more layer of its own noise (as in alone/iso.py)
    c,q,b=a; X=dogs(np.asarray(np.load(raw(c,q),mmap_mode="r")[b*B:b*B+B],np.float32)); rng=np.random.default_rng([20261229,c,q,b]); j=rng.integers(0,60,B); O=rng.integers(0,64,(B,2)); sg=rng.choice([-1.,1.],B).astype(np.float32); Z=BANK[c,q]
    return [peaks(X[i]+sg[i]*ROOT[c,q]*Z[j[i],O[i,0]:O[i,0]+256,O[i,1]:O[i,1]+256],THC[c])[:,:2] for i in range(B)]
def near(x,y): d=np.sqrt(((x[:,None]-y[None])**2).sum(2)); return np.histogram(d,ED)[0].astype(float)
def count(a): # neighbours in the same frame, and in the film SHIFT frames away
    c,q=a; X=SPOT[a]; N=len(X); S=np.zeros((NG,2,2)); P=np.zeros(NG)
    for f in range(0,N,3):
        g=min(f*NG//N,NG-1); x=X[f]
        if not len(x): continue
        k=[h for h in(f-SHIFT,f+SHIFT) if 0<=h<N]; P[g]+=len(x); S[g,0]+=near(x,x); S[g,1]+=sum(near(x,X[h]) for h in k)/len(k)
    return a,S,P
if __name__=="__main__":
    [os.makedirs(DIR+d,exist_ok=True) for d in("raw","noise","tab")]
    if MODE=="unpack":
        with ThreadPoolExecutor(3) as ex:
            for p,s in ex.map(unpack,Q0): i=json.load(open(p[:-4]+".json")); print(p,"%.0f s"%s,i,flush=True); assert fits_rules(i),"not as the rules say: stop and ask the author"
        sys.exit()
    if MODE!="fit":
        with ProcessPoolExecutor(min(NP,3*len(CELL)),mp_context=FK) as ex: Q,V,Z=setup(ex)
        print("ready %.0f s"%(time.time()-t0),flush=True)
    if MODE=="check":
        F0=range(500,30960,31 if NB==63 else 1500); worst=0.
        with ProcessPoolExecutor(NP,mp_context=FK) as ex: O=list(ex.map(widths,[(p,q,f) for f in F0 for p in PAIR for q in TIF],chunksize=2))
        for p in PAIR:
            for q in TIF: X=[o for o in O if o[0]==p and o[1]==q]; r=np.array([[x[2][k][0]/x[2]["SS"][0] for k in LACK] for x in X])**.5; worst=max(worst,float(np.abs(r.mean(0)-1).max())); print("pair %s TIFF %d, %d places: "%(name(p),q,len(r))+"  ".join("%s %.4f±%.4f"%(k,r[:,i].mean(),2*r[:,i].std(ddof=1)/len(r)**.5) for i,k in enumerate(LACK) if k!="SS"),flush=True)
        print("largest departure %.4f; line .005: %s"%(worst,"PASS" if worst<=.005 else "STOP"))
    if MODE=="enter":
        THC={c:TH0/SIG0*float(np.mean([np.sqrt(np.mean(2*V[c,q])) for q in TIF])) for c in range(len(CELL))}; J=[(c,q,b) for c,q in Q0 for b in range(NB)]
        with ProcessPoolExecutor(NP,mp_context=FK) as ex: L=dict(zip(J,ex.map(look,J)))
        SPOT={(c,q):sum((L[c,q,b] for b in range(NB)),[]) for c,q in Q0}; out={}
        with ProcessPoolExecutor(min(NP,len(Q0)),mp_context=FK) as ex: R0=list(ex.map(count,Q0))
        for c in range(len(CELL)):
            S=sum(s for a,s,_ in R0 if a[0]==c); P=sum(p for a,_,p in R0 if a[0]==c); keep=[np.ones(NG,bool)]+[np.arange(NG)!=i for i in range(NG)]; v=np.array([[S[m,0,1].sum()/S[m,1,1].sum(),S[m,0].sum()/P[m].sum()] for m in keep]); e=err(v); ok=bool(ALARM[0]<=v[0,0]<=ALARM[1]); out[CELL[c]]=dict(ratio=v[0,0],ratio_err=e[0],neighbours=v[0,1],neighbours_err=e[1],spots_per_frame=float(np.mean([len(x) for q in TIF for x in SPOT[c,q]])),no_alarm=ok)
            print("%s same frame over shifted, 1.25-2 um: %.3f±%.3f   neighbours per spot, 0.8-2 um: %.2f±%.2f   spots per frame %.1f   %s"%(CELL[c],v[0,0],e[0],v[0,1],e[1],out[CELL[c]]["spots_per_frame"],"no alarm" if ok else "ALARM"),flush=True)
        json.dump(out,open(DIR+"enter.json","w"),indent=1)
    if MODE=="tables":
        with ProcessPoolExecutor(NP,mp_context=FK) as ex:
            for i,_ in enumerate(ex.map(block,[(p,q,b) for b in range(NB) for q in TIF for p in PAIR])):
                if i%42==41: print(i+1,"blocks %.0f s"%(time.time()-t0),flush=True)
    if MODE!="fit": print("%.0f s"%(time.time()-t0)); sys.exit()
    import fastfit as FF
    from signed import combine,leave
    C={}; T={}; rec=[]
    with ThreadPoolExecutor(8) as ex:
        for (n,q,i),d in ex.map(load,[(n,q,i) for n in range(len(PAIR)) for q in TIF for i in range(NG)]):
            by={}
            for (g,k,r),(yo,c) in d.items(): by.setdefault((g,k),[]).append((yo,c))
            for (g,k),z in by.items(): s=(g,k,n,q,i); FF.DATA[s]=FF.merge([a[0] for a in z]); C[s]=(sum(a[1][0] for a in z),sum(a[1][1] for a in z))
    crowd={n:(lambda z:z[0]/z[1])(np.sum([C[s] for s in C if s[:3]==(GATES[0],"S",n)],0)) for n in range(len(PAIR))}; GOOD=[n for n in crowd if crowd[n]<=DENSE] # pairs too dense for one copy stay out; only neighbours are looked at
    print("loaded %.0f s"%(time.time()-t0)," ".join("%s %.2f neighbours%s"%(name(PAIR[n]),crowd[n],"" if n in GOOD else " TOO DENSE, left out") for n in crowd),flush=True); covered={c for n in GOOD for c in PAIR[n]}; enough=len(GOOD)>=3 and len(covered)>=3
    if os.environ.get("EXAM_PAIRS"): json.dump(dict(written=time.strftime("%F %T UTC",time.gmtime()),limit=DENSE,pairs=[name(PAIR[n]) for n in GOOD],left_out=[name(PAIR[n]) for n in crowd if n not in GOOD],neighbours_per_spot={name(PAIR[n]):round(v,4) for n,v in crowd.items()},enough=enough),open(os.environ["EXAM_PAIRS"]+".tmp","w"),indent=1); os.replace(os.environ["EXAM_PAIRS"]+".tmp",os.environ["EXAM_PAIRS"])
    if not enough and not os.environ.get("EXAM_DRY"): print("fewer than three cells or pairs left: UNDECIDED, nothing fitted"); sys.exit(3)
    SETS=dict(apart=("A","B"),dense=("S",),apart2=("AA","BB"),dense2=("SS",),apartP=("An","Bn"),denseP=("Sn",)); zero=lambda i:0.
    with ProcessPoolExecutor(NP,mp_context=FK) as ex:
        for g in GATES:
            for who in ["all"]+(GOOD if len(GOOD)>1 else []):
                ns=GOOD if who=="all" else [who]; K={b:[(g,k,n,q,i) for k in ks for n in ns for q in TIF for i in range(NG)] for b,ks in SETS.items()}; SG={b:np.array([s[4] for s in K[b]]) for b in K}; nm=list(SETS); sol=dict(zip(nm,FF.Fits(ex).solve([(K[b],None) for b in nm],SC.noise**2))); keep=lambda b,i: np.ones(len(K[b]),bool) if i==0 else SG[b]!=i-1
                N={b:[(lambda z:(z[1],z[0]/z[1]))(np.sum([C[s] for s,m in zip(K[b],keep(b,i)) if m],0)) for i in range(NG+1)] for b in K}; Y={b:np.array([FF.read(sol[b][0] if i==0 else FF.drop(sol[b],~keep(b,i)),SC) for i in range(NG+1)]) for b in K}
                def data(b,c,at): # the line in the data, one fit; leaving a time segment out: one Newton step
                    W=[]
                    for i in range(NG+1): (s1,x1),(s2,x2)=N[b][i],N[c][i]; l=(at(i)-x1)/(x2-x1); W.append((keep(b,i)*(1-l)/s1,keep(c,i)*l/s2))
                    w=1-(at(0)-N[b][0][1])/(N[c][0][1]-N[b][0][1]); X=combine(ex,[(K[b],w/N[b][0][0]),(K[c],(1-w)/N[c][0][0])],SC.noise**2,sol[b][0]); return np.array([FF.read(X[0] if i==0 else leave(X,np.concatenate(x)),SC) for i,x in enumerate(W)])
                gap=Y["dense"]-Y["apart"]; o=dict(raw=gap,left=(data("dense","dense2",zero)-data("apart","apart2",zero))/gap,wrong=(data("dense","denseP",zero)-data("apart","apartP",zero))/gap); T[g,who]={k:(v[0],err(v)) for k,v in o.items()}
                print("gate %.2f %-9s neighbours "%(g,"all pairs" if who=="all" else name(PAIR[who]))+" ".join("%s %.3f"%(b,N[b][0][1]) for b in nm)+"  %.0f s"%(time.time()-t0))
                for k in o: v,e=T[g,who][k]; print("   %-6s"%k+"  ".join("%s %+.3f±%.3f"%(x,v[j],e[j]) for j,x in enumerate(NAMES)),flush=True); rec.append(dict(gate=g,pairs=str(who),what=k,value=v.tolist(),err=e.tolist(),neighbours={b:N[b][0][1] for b in nm}))
    one=lambda k,i,g: (T[g,"all"][k][0][i],T[g,"all"][k][1][i]); PW=GOOD if len(GOOD)>1 else ["all"]
    J={r:verdict({g:dict(raw=(lambda z:(abs(z[0]),z[1]))(one("raw",i,g)),wrong=one("wrong",i,g),left=one("left",i,g),pairs=[T[g,w]["left"][0][i] for w in PW] if r=="D" else []) for g in GATES}) for r,i in(("D",2),("koff",0))}
    print("\nrules section 3, this program:"); [print("  ",r,j) for r,j in J.items()]; json.dump(dict(cells=CELL,pairs_used=[name(PAIR[n]) for n in GOOD],neighbours_dense={name(PAIR[n]):v for n,v in crowd.items()},results=rec,verdict=J),open(DIR+"result.json","w"),default=lambda o:o.item() if hasattr(o,"item") else str(o)); print("%.0f s"%(time.time()-t0))
