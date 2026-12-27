# Shared by padA.py and padB.py: fits of the five movies of a condition, and the driver. Per condition, linking distance, counting radius (two: two linking distances; rule: that or .8 µm, whichever is smaller) and reading, the distance (log) from every molecule alone at the noise of the recording.
#  rec recorded movie; alone2 molecules alone at the padded noise; pad padded movie; two (1+c) padded - c overlay; own the same against alone2; three recorded + c' (padded - overlay), c' = n(recorded)/(n(overlay)-n(padded))
import csv,glob,io,contextlib
R1=os.environ["SPT_ROOT"]+"/external/claude_checks_20261225/"; sys.path[:0]=[os.environ["SPT_SIM"]+"/ff",R1+"fix_review"]
import fastfit as FF; from signed import combine as fitsigned,leave
class One:
    def map(self,f,it,chunksize=1): return map(f,it)
class SCn: pass
def readone(lab):
    fs=sorted(glob.glob(OUT+lab+"/s?_f??.npz")); Z=[np.load(f) for f in fs]; M=[json.loads(str(z["meta"])) for z in Z]; n=len(Z); GR=10; T=2.262; gid=np.arange(n)%GR; keep=[np.ones(n,bool)]+[gid!=j for j in range(GR)]; out=[]; ex=One(); sc=SCn(); sc.dt,sc.noise=M[0]["dt"],M[0]["noise"]; s2=sc.noise**2; NM=("rec","pad","over","iso_rec","iso_pad"); err=lambda v: T*np.sqrt((GR-1)/GR*((v[1:]-v[1:].mean(0))**2).sum(0))
    for gi,g in enumerate(M[0]["gates"]):
        FF.DATA.clear()
        for k in NM:
            for i in range(n): FF.DATA[k,i]=(Z[i]["g%d_%s_y"%(gi,k)],Z[i]["g%d_%s_o"%(gi,k)])
        K={k:[(k,i) for i in range(n)] for k in NM}; sol=dict(zip(NM,FF.Fits(ex).solve([(K[k],None) for k in NM],s2))); R={k:np.array([FF.read(sol[k][0] if j==0 else FF.drop(sol[k],~m),sc) for j,m in enumerate(keep)]) for k in NM}; C={k:np.array([m["counts"][k] for m in M],float) for k in NM}; S={k:np.array([C[k][m,0].sum() for m in keep]) for k in NM}
        def signed(parts,tag):
            b=io.StringIO()
            try:
                W=[np.concatenate([w[j]*m/S[k][j] for k,w in parts]) for j,m in enumerate(keep)]
                with contextlib.redirect_stdout(b): X=fitsigned(ex,[([q],w) for q,w in zip([q for k,_ in parts for q in K[k]],W[0])],s2,sol["rec"][0])
                WN[tag]=b.getvalue().strip().replace("\n","; ").replace(",",";"); return np.array([FF.read(X[0] if j==0 else leave(X,w),sc) for j,w in enumerate(W)])
            except Exception: return np.full((GR+1,4),np.nan)
        t0=R["iso_rec"]; one=np.ones(GR+1); WN={}
        for ri,rn in enumerate(("two","rule")):
            N={k:np.array([C[k][m,1+2*gi+ri].sum() for m in keep])/S[k] for k in NM}
            if rn=="rule" and 2*g<=.8: V=dict(V); N=N0
            else:
                c=N["pad"]/(N["over"]-N["pad"]); cr=N["rec"]/(N["over"]-N["pad"]); N0=N
                V=dict(rec=R["rec"]-t0,alone2=R["iso_pad"]-t0,pad=R["pad"]-t0,two=signed([("pad",1+c),("over",-c)],"two")-t0,three=signed([("rec",one),("pad",cr),("over",-cr)],"three")-t0); V["own"]=V["two"]-V["alone2"]
            for r,name in enumerate(("koff","kon","D","F")):
                o=dict(id=lab,gi=gi,gate=g,radius=rn,reading=name,fields=n,truth=t0[0,r],kept=S["iso_pad"][0]/S["iso_rec"][0],gain=S["over"][0]/S["pad"][0]-1,c=c[0],c3=cr[0],n_rec=N["rec"][0],n_pad=N["pad"][0],n_over=N["over"][0],warn_two=WN.get("two",""),warn_three=WN.get("three",""))
                for k,v in V.items(): o[k]=v[0,r]; o[k+"_e"]=err(v)[r]
                out.append(o)
    return out
def job(a): return pfield(a) if a[0]!="READ" else readone(a[1])
def drive(total):
    from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED; import multiprocessing as mp
    have={r["id"] for r in csv.DictReader(open(CSV))} if os.path.exists(CSV) else set(); it=iter([k for k in CONDS if k not in have]); files=lambda k:[(k,a,b) for a in range(int(CONDS[k]["seeds"])) for b in range(int(CONDS[k]["fields"]))]; left={}; F={}; q=[]; cpu=[]
    with ProcessPoolExecutor(NP,mp_context=mp.get_context("fork")) as ex:
        while True:
            while len(q)+len(F)<3*NP and time.time()<STOP:
                k=next(it,None)
                if k is None: break
                J=[j for j in files(k) if not os.path.exists(OUT+"%s/s%d_f%02d.npz"%j)]; left[k]=len(J); q+=J
                if not J: F[ex.submit(job,("READ",k))]=("R",k)
            while q and len(F)<2*NP and time.time()<STOP: j=q.pop(0); F[ex.submit(job,j)]=("F",j[0])
            if not F: break
            for f in wait(F,return_when=FIRST_COMPLETED)[0]:
                w,k=F.pop(f); r=f.result()
                if w=="F":
                    left[k]-=1; cpu+=[r] if r else []
                    if left[k]==0 and len(glob.glob(OUT+k+"/s?_f??.npz"))==len(files(k)) and time.time()<STOP+8: F[ex.submit(job,("READ",k))]=("R",k)
                else:
                    new=not os.path.exists(CSV); w_=csv.DictWriter(open(CSV,"a",newline=""),list(r[0])); new and w_.writeheader(); w_.writerows(r); have.add(k)
                    for x in glob.glob(OUT+k+"/*"): os.remove(x)
    print("%s: %d of %d conditions read, %d fields this time, %.1f s of processor time each, %.0f s"%(os.path.basename(CSV),len(have),total,len(cpu),np.mean(cpu) if cpu else 0,time.time()-T0))
