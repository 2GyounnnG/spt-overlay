"""(warn.py: run.py again for the conditions in which a fit printed a warning, to see which) PLAN.md: 20 + 20 new conditions with clusters and a wide linking distance. Per field: film, film + own copy (shift L/3), every molecule alone, one camera noise, as in conditions/fields.py and fields_B.py; neighbours counted within 1, 1.5, 2 linking distances, .5, .8, 1.2 and 2 µm.
usage: run.py A|B seconds: goes on where it stopped; films are thrown away once read. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys,os,time,csv,json,glob
T0=time.time(); FAM,LIM=sys.argv[1],float(sys.argv[2]); H=os.path.dirname(os.path.abspath(__file__)); R0=_archive(''); CK=R0+"external/claude_checks_20261225/"; D=_scratch('clusW/'); CSV=H+"/warn_read.csv"; import io,contextlib; NEW=H+"/new_%s.csv"%FAM; STOP=T0+LIM
sys.path[:0]=[os.environ.get("FF",CK+"cd86_exam"),CK+"fix_review"]; sys.argv=["x","1"]
if FAM=="A":
    s=open(CK+"conditions/fields.py").read().split('if __name__=="__main__":')[0]; os.environ["SPT_CONDITION_TABLE"]=NEW
else:
    s=open(CK+"conditions/fields_B.py").read().split('if __name__=="__main__":')[0]; os.environ["SPT_CONDITION_TABLE"]=NEW
exec(s); import fastfit as FF; from signed import combine as fitsigned,leave
CONDS={r["id"]:{k:float(v) if k!="id" else v for k,v in r.items()} for r in csv.DictReader(open(NEW))}; EXTRA=(.5,.8,1.2,2.)
def radii(g): return np.array([1.,1.5,2.]+[0]*4)*g+np.array([0,0,0,*EXTRA])
def counts(film,g): # pairs in the same frame within each radius
    of=film.offsets; r2=radii(g)**2; o=np.zeros(len(r2))
    for a,b in zip(of[:-1],of[1:]):
        if b-a>1: p=film.xy[a:b]; d=((p[:,None]-p[None])**2).sum(-1)[np.triu_indices(b-a,1)]; o+=(d[:,None]<=r2).sum(0)
    return 2*o
def new(a):
    lab,rep,fi=a; path=D+"%s/s%d_f%02d.npz"%(lab,rep,fi)
    if os.path.exists(path) or time.time()>STOP: return 0.
    t0=time.process_time(); row=CONDS[lab]; g=row["gate_um"]; o={}
    if FAM=="A":
        sc=scene(row); seed=int(np.random.SeedSequence([SEED,int(lab[1:]),rep,fi,TAG]).generate_state(1,dtype=np.uint64)[0]%np.uint64(2**61)); off,paths,ids,st,lev=latent(seed,row,sc); flux=brightness(seed+141,ids,CAM["flux"]*row["brightness_mult"],row["flicker_cv"]); flux[st==1]*=row["free_brightness"]
        keep=lev[ids]<CUT1; cs=np.r_[0,np.cumsum(keep)]; bo=cs[off]; bp,bf,bi,bs=paths[keep]+PAD*PIXEL,flux[keep],ids[keep],st[keep]; T={k:[] for k in("film","over","alone")}
        with camera_for(WIDTH+2*PAD,WIDTH+2*PAD,CAM) as cam, camera_for(15,15,CAM) as iso:
            im,sm=cam.image(),iso.image()
            for f in range(FRAMES):
                s_=slice(bo[f],bo[f+1]); q=(f-SH[0])%FRAMES; o_=slice(bo[q],bo[q+1]); m=bp[s_].mean(1); near=((m>=(PAD-1)*PIXEL)&(m<SIDE+(PAD+1)*PIXEL)).all(1); h,sel=iso.isolated(bp[s_][near]-PAD*PIXEL,bf[s_][near],bi[s_][near],seed+302,f,sm); T["alone"].append(crop(point_rows(h,f,bi[s_][near][sel],-1,bs[s_][near][sel])))
                for name,L in(("film",(s_,)),("over",(s_,o_))): cam.render(np.ascontiguousarray(np.concatenate([bp[x] for x in L])),np.ascontiguousarray(np.concatenate([bf[x] for x in L])),seed+201,f,im); T[name].append(crop(point_rows(cam.detect(im),f,-1,-1,-1),PAD*PIXEL))
        films={}
        for k,p in T.items():
            t=Points(expand_parts(p),FRAMES); films[k]=t.film()
            if k=="alone": films[k].identity=t.rows["true_id"].astype(np.uint64)
        meta=dict(dt=sc.dt,noise=sc.noise); cut=[SH[0]]
    else:
        seed=int(np.random.SeedSequence([7930189,int(lab[1:]),rep,fi,TAG]).generate_state(1,dtype=np.uint64)[0]%np.uint64(2**50)); b=emitters(N_FRAMES,seed,0,PHOTONS*row["brightness_mult"],row["patch_delta"] if row["patches"] else None,density=row["density_mult"],condition=row); r1=roll(b,SH[0],1)
        films=dict(film=detect(b,seed)[0].film,over=detect(combine([b,r1]),seed)[0].film,alone=isolated(b,seed+903)[0].film); meta=dict(dt=SCENE.dt,noise=SCENE.noise); cut=[SH[0]]
    for k,film in films.items():
        l=film.truth(g) if k=="alone" else film.links(g,laptrack=True)
        if k=="over":
            for x in cut: l[film.offsets[x-1]:film.offsets[x]]=-1
            if FAM=="A": l[film.offsets[cut[0]]:film.offsets[cut[0]+1]]=-1
        y,of=hmm_data(film.paths(l)); o[k+"_y"],o[k+"_o"]=np.asarray(y,np.float32),np.asarray(of,np.uint32); o[k+"_c"]=np.r_[len(film.xy),counts(film,g) if k!="alone" else np.zeros(7)]
    meta["cpu"]=time.process_time()-t0; o["meta"]=np.asarray(json.dumps(meta)); os.makedirs(D+lab,exist_ok=True); np.savez(path[:-4]+".tmp.npz",**o); os.replace(path[:-4]+".tmp.npz",path); return meta["cpu"]
class One:
    def map(self,f,it,chunksize=1): return map(f,it)
class SC: pass
def readone(lab):
    fs=sorted(glob.glob(D+lab+"/s?_f??.npz")); Z=[np.load(f) for f in fs]; M=json.loads(str(Z[0]["meta"])); sc=SC(); sc.dt,sc.noise=M["dt"],M["noise"]; s2=sc.noise**2; n=len(Z); GR=10; gid=np.arange(n)%GR; keep=[np.ones(n,bool)]+[gid!=j for j in range(GR)]; ex=One(); NM=("film","over","alone"); FF.DATA.clear(); g=CONDS[lab]["gate_um"]; T=2.262
    for k in NM:
        for i in range(n): FF.DATA[k,i]=(Z[i][k+"_y"],Z[i][k+"_o"])
    K={k:[(k,i) for i in range(n)] for k in NM}; sol=dict(zip(NM,FF.Fits(ex).solve([(K[k],None) for k in NM],s2))); R={k:np.array([FF.read(sol[k][0] if j==0 else FF.drop(sol[k],~m),sc) for j,m in enumerate(keep)]) for k in NM}; C={k:np.array([np.sum([z[k+"_c"] for z,q in zip(Z,m) if q],0) for m in keep]) for k in("film","over")}
    V=dict(raw=R["film"]-R["alone"]); cc={}; WN={}; low={}
    for x,name in enumerate(("g1","g1.5","g2","r.5","r.8","r1.2","r2")):
        n1,n2=[C[k][:,1+x]/C[k][:,0] for k in("film","over")]; c=n1/(n2-n1); cc[name]=c[0]
        try:
            buf=io.StringIO()
            with contextlib.redirect_stdout(buf): W=[np.r_[m*(1+c[j])/C["film"][j,0],-1.*m*c[j]/C["over"][j,0]] for j,m in enumerate(keep)]; S=fitsigned(ex,[([q],v) for q,v in zip(K["film"]+K["over"],W[0])],s2,sol["film"][0]); V[name]=np.array([FF.read(S[0] if j==0 else leave(S,w),sc) for j,w in enumerate(W)])-R["alone"]
            WN[name]=buf.getvalue().strip().replace(',',';'); low[name]=bool(S[4])
        except Exception: V[name]=np.full((GR+1,4),np.nan)
    err=lambda v: T*np.sqrt((GR-1)/GR*((v[1:]-v[1:].mean(0))**2).sum(0)); out=[]
    for r,k in enumerate(("koff","kon","D","F")):
        o=dict(id=lab,gate=g,reading=k,fields=n,truth=R["alone"][0,r],gain=C["over"][0,0]/C["film"][0,0]-1,**{"c_"+a:b for a,b in cc.items()})
        for a,v in V.items(): o[a]=v[0,r]; o[a+"_e"]=err(v)[r]
        o.update({"warn_"+a:WN.get(a,"") for a in cc}); o.update({"low_"+a:low.get(a,"") for a in cc})
        out.append(o)
    return out
def job(a): return new(a) if a[0]!="READ" else readone(a[1])
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED; import multiprocessing as mp
    have={r["id"] for r in csv.DictReader(open(CSV))} if os.path.exists(CSV) else set(); it=iter([k for k in ("B802","B803","B820") if k not in have]); files=lambda k:[(k,a,b) for a in range(int(CONDS[k]["seeds"])) for b in range(int(CONDS[k]["fields"]))]; left={}; F={}; q=[]; cpu=[]
    with ProcessPoolExecutor(1,mp_context=mp.get_context("fork")) as ex:
        while True:
            while len(q)+len(F)<12 and time.time()<STOP:
                k=next(it,None)
                if k is None: break
                J=[j for j in files(k) if not os.path.exists(D+"%s/s%d_f%02d.npz"%j)]; left[k]=len(J); q+=J
                if not J: F[ex.submit(job,("READ",k))]=("R",k)
            while q and len(F)<8 and time.time()<STOP: j=q.pop(0); F[ex.submit(job,j)]=("F",j[0])
            if not F: break
            for f in wait(F,return_when=FIRST_COMPLETED)[0]:
                w,k=F.pop(f); r=f.result()
                if w=="F":
                    left[k]-=1; cpu+=[r] if r else []
                    if left[k]==0 and len(glob.glob(D+k+"/s?_f??.npz"))==len(files(k)) and time.time()<STOP+8: F[ex.submit(job,("READ",k))]=("R",k)
                else:
                    n_=not os.path.exists(CSV); w_=csv.DictWriter(open(CSV,"a",newline=""),list(r[0])); n_ and w_.writeheader(); w_.writerows(r); have.add(k)
                    for x in glob.glob(D+k+"/*"): os.remove(x)
    print("%s: %d of %d conditions read, %d fields this time, %.1f s of processor time each, %.0f s"%(FAM,len(have),len(CONDS),len(cpu),np.mean(cpu) if cpu else 0,time.time()-T0))
