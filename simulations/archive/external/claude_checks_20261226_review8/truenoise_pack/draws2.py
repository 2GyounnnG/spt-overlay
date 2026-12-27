"""As time1/draws.py, with the noise built as in a real movie. There the padded movie and the overlay drew the same noise field, and the movie as recorded an independent one; a real overlay holds the noise of the two frames that it is made of, and only one of them is in the padded movie.
 recorded R(t) = light + camera noise;  overlay = R(t) + R(t-shift), the very frames of the movie;  padded = R(t) + new noise of the same variance as one frame (background and mean light)
Both sums are divided by 2**.5 about the background, so that the threshold stays the same multiple of the noise. Shifts of 1/3, 1/9, 4/9 and 2/9 of the length: a shift and its complement to the full length give the same sums.
Same seeds and molecules as time1/draws.py, so paired with it. usage: draws2.py seconds [seeds] [densities, comma]. Goes on where it stopped. Claude, 2026-12-26 23:3x."""
import os; NP=int(os.environ.get("SPT_NP","1"))
import os,sys
H1=os.path.dirname(os.path.abspath(__file__))+"/"; _a=sys.argv; src=open(H1+"table1_base.py").read(); src=src[:src.index("def field(seed_,fi)")]; __file__=H1+"table1_base.py"; exec(src); H=H1; DEN=tuple(float(x) for x in _a[3].split(",")) if len(_a)>3 else (1.,2.); g=.30; SHS=(FRAMES//3,FRAMES//9,4*FRAMES//9,2*FRAMES//9); D=os.environ["SPT_TMP"]+"/draws2/"; KS=["raw"]+["%s%d"%(k,i) for i in range(4) for k in("pad","over")]; BG=np.float32(CAM["background"]); W2=np.float32(2**-.5)
def onefield(a):
    sd,fi,d=a; p=D+"%d_%02d_%g.npz"%(sd,fi,d)
    if os.path.exists(p) or time.time()-T0>LIM: return 0
    t=time.process_time(); seed=int(np.random.SeedSequence([912789,sd,fi]).generate_state(1,np.uint64)[0])%(2**61); off,paths,ids,st,lev=latent_fields("2",seed); flux=brightness(seed+141,ids,CAM["flux"]); paths=paths+PAD*PIXEL; T={k:[] for k in KS}
    keep=lev[ids]<d/3; cs=np.r_[0,np.cumsum(keep)]; bo,bp,bf=cs[off],np.ascontiguousarray(paths[keep]),np.ascontiguousarray(flux[keep]); n=WIDTH+2*PAD; light=bf.sum()/FRAMES/(paths.max(0).max(0)/PIXEL).prod(); r=np.float32((1+CAM["gain_adu"]*light/CAM["noise"]**2)**.5); no,nf=np.zeros((1,bp.shape[1],2)),np.zeros(1)
    with camera_for(n,n,CAM) as c1:
        A,B,E,X=[c1.image() for _ in range(4)]
        def see(k,im,f): T[k].append(crop(point_rows(c1.detect(im),f,-1,-1,-1),PAD*PIXEL))
        for f in range(FRAMES):
            s=slice(bo[f],bo[f+1]); c1.render(bp[s],bf[s],seed+201,f,A); see("raw",A,f)
            for i,sh in enumerate(SHS):
                h=(f-sh)%FRAMES; o=slice(bo[h],bo[h+1]); c1.render(bp[o],bf[o],seed+201,h,B); np.add(A,B,out=X); X-=2*BG; X*=W2; X+=BG; see("over%d"%i,X,f)
                c1.render(no,nf,seed+205+10*i,f,E); E-=BG; E*=r; np.add(A,E,out=X); X-=BG; X*=W2; X+=BG; see("pad%d"%i,X,f)
    o=dict(light=light)
    for k,P_ in T.items():
        film=Points(expand_parts(P_),FRAMES).film(); l=film.links(g,laptrack=True)
        if k[:4]=="over": x=SHS[int(k[4])]; l[film.offsets[x-1]:film.offsets[x]]=-1; l[film.offsets[x]:film.offsets[x+1]]=-1
        y,of=hmm_data(film.paths(l)); o[k+"_y"],o[k+"_o"],o[k+"_c"]=y.astype(np.float32),of.astype(np.uint32),np.array([len(film.xy),2*int(pair_counts(film,np.array([0.,2*g]))[0][0])])
    os.makedirs(D,exist_ok=True); np.savez(p[:-4]+".tmp.npz",**o); os.replace(p[:-4]+".tmp.npz",p); return time.process_time()-t
def seed(a):
    sd,d=a; p=H+"draws2/%d_%g.json"%(sd,d); fs=[D+"%d_%02d_%g.npz"%(sd,f,d) for f in range(10)]
    if os.path.exists(p) or not all(os.path.exists(f) for f in fs) or time.time()-T0>LIM+25: return None
    Z=[np.load(f) for f in fs]; ex=One(); s2=SC.noise**2; FF.DATA.clear(); N={}
    for k in KS: N[k]=np.sum([z[k+"_c"] for z in Z],0).astype(float); FF.DATA[k]=FF.merge([(z[k+"_y"],z[k+"_o"]) for z in Z])
    sol=FF.Fits(ex).solve([(["raw"],None)],s2)[0]; r=dict(seed=sd,raw=FF.read(sol[0],SC).tolist(),spots={k:v.tolist() for k,v in N.items()})
    for K in(1,2,4):
        pk,ok=["pad%d"%i for i in range(K)],["over%d"%i for i in range(K)]; n0=N["raw"][1]/N["raw"][0]; a1=sum(N[k] for k in pk); a2=sum(N[k] for k in ok); c=n0/(a2[1]/a2[0]-a1[1]/a1[0]); S=combine(ex,[(["raw"],1/N["raw"][0]),(pk,c/a1[0]),(ok,-c/a2[0])],s2,sol[0]); r["draws%d"%K]=FF.read(S[0],SC).tolist(); r["c%d"%K]=c
    os.makedirs(H+"draws2",exist_ok=True); json.dump(r,open(p+".tmp","w")); os.replace(p+".tmp",p); [os.remove(f) for f in fs]; return 1
def summary():
    th=np.array(json.load(open(R0+"work/sp9d/results/pbp/truth.json"))["theta"])
    for d in sorted({float(f.rsplit("_",1)[1][:-5]) for f in os.listdir(H+"draws2") if f.endswith(".json")}):
        L=[json.load(open(H+"draws2/"+f)) for f in sorted(os.listdir(H+"draws2")) if f.endswith("_%g.json"%d)]; O=[json.load(open(q))["%g"%d] for l in L for q in [os.environ["SPT_ROOT"]+"/external/claude_checks_20261226_review8/time1/draws/%d.json"%l["seed"]] if os.path.exists(q) and d in(1.,2.)]
        def st(L_,k): a=100*(np.array([l[k] for l in L_])-th); return "%.2f (scatter %.2f)"%(np.sqrt((a**2).mean()),np.sqrt(a.var(0,ddof=1).mean()))
        print("density %g, %d seeds: "%(d,len(L))+"  ".join("%s %s"%(k,st(L,k)) for k in("raw","draws1","draws2","draws4"))); a=100*(np.array([l["draws4"] for l in L])-th); print("    mean error, 4 shifts: "+" ".join("%+.1f"%x for x in a.mean(0))+" ±"+" ".join("%.1f"%x for x in 2*a.std(0,ddof=1)/len(L)**.5),"  c %.2f"%np.mean([l["c4"] for l in L]))
        if O: print("    noise shared, same seeds (%d): "%len(O)+"  ".join("%s %s"%(k,st(O,k)) for k in("raw","draws1","draws2","draws4")))
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor; LIM=float(_a[1]); n=int(_a[2]) if len(_a)>2 else 16; S=[(s,d) for s in range(935000,935000+n) for d in DEN if not os.path.exists(H+"draws2/%d_%g.json"%(s,d))]
    r=[]; q=[]
    with ProcessPoolExecutor(NP,mp_context=__import__("multiprocessing").get_context("fork")) as ex: # a few seeds at a time, so that little lies on the disk
        for k in range(0,len(S),NP): r+=[x for x in ex.map(onefield,[(s,f,d) for s,d in S[k:k+NP] for f in range(10)]) if x]; q+=[x for x in ex.map(seed,S[k:k+NP]) if x]
    print("%d fields done now, %.1f s of processor time each; %.0f s; %d to do"%(len(r),np.mean(r) if r else 0,time.time()-T0,len(S)-len(q)))
    if os.path.isdir(H+"draws2"): summary()
