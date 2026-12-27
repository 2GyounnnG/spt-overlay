"""Does pooling several time shifts, each with new padding noise, bring down the scatter that padding costs? Movies of time1.py (sp9d's membrane scene), densities 1 and 2, shifts of 1/3, 2/3, 1/6 and 5/6 of the length. Paired over the same seeds: movie as it is; three terms with the first 1, 2, 4 draws pooled.
usage: draws.py seconds [seeds]. Goes on where it stopped. Claude, 2026-12-26 22:2x."""
from reproduction_paths import archive as _archive, scratch as _scratch
import os,sys
H1=os.path.dirname(os.path.abspath(__file__))+"/"; _a=sys.argv; src=open(H1+"../table1/table1.py").read(); src=src[:src.index("def field(seed_,fi)")]; __file__=H1+"../table1/table1.py"; exec(src); H=H1; DEN=(1.,2.); g=.30; SHS=(FRAMES//3,2*FRAMES//3,FRAMES//6,5*FRAMES//6); D=_scratch('draws/'); KS=["raw"]+["%s%d"%(k,i) for i in range(4) for k in("pad","over")]
def onefield(a):
    sd,fi=a; p=D+"%d_%02d.npz"%(sd,fi)
    if os.path.exists(p) or time.time()-T0>LIM: return 0
    t=time.process_time(); seed=int(np.random.SeedSequence([912789,sd,fi]).generate_state(1,np.uint64)[0])%(2**61); off,paths,ids,st,lev=latent_fields("2",seed); flux=brightness(seed+141,ids,CAM["flux"]); paths=paths+PAD*PIXEL; T={(d,k):[] for d in DEN for k in KS}; G={}
    for d in DEN: keep=lev[ids]<d/3; cs=np.r_[0,np.cumsum(keep)]; G[d]=(cs[off],paths[keep],flux[keep])
    with camera_for(WIDTH+2*PAD,WIDTH+2*PAD,CAM) as c1, camera_for(WIDTH+2*PAD,WIDTH+2*PAD,CAM2) as c2:
        im=c1.image()
        def shoot(d,k,cam,p_,b,q,s_,f): cam.render(np.ascontiguousarray(p_),np.ascontiguousarray(b/q),s_,f,im); T[d,k].append(crop(point_rows(cam.detect(im),f,-1,-1,-1),PAD*PIXEL))
        for f in range(FRAMES):
            for d,(bo,bp,bf) in G.items():
                s=slice(bo[f],bo[f+1]); shoot(d,"raw",c1,bp[s],bf[s],1.,seed+201,f)
                for i,sh in enumerate(SHS): h=(f-sh)%FRAMES; o=slice(bo[h],bo[h+1]); shoot(d,"pad%d"%i,c2,bp[s],bf[s],Q,seed+203+10*i,f); shoot(d,"over%d"%i,c2,np.concatenate([bp[s],bp[o]]),np.concatenate([bf[s],bf[o]]),Q,seed+203+10*i,f)
    o={}
    for (d,k),P_ in T.items():
        film=Points(expand_parts(P_),FRAMES).film(); l=film.links(g,laptrack=True)
        if k[:4]=="over": x=SHS[int(k[4])]; l[film.offsets[x-1]:film.offsets[x]]=-1; l[film.offsets[x]:film.offsets[x+1]]=-1
        y,of=hmm_data(film.paths(l)); o["%g_%s_y"%(d,k)],o["%g_%s_o"%(d,k)],o["%g_%s_c"%(d,k)]=y.astype(np.float32),of.astype(np.uint32),np.array([len(film.xy),2*int(pair_counts(film,np.array([0.,2*g]))[0][0])])
    os.makedirs(D,exist_ok=True); np.savez(p[:-4]+".tmp.npz",**o); os.replace(p[:-4]+".tmp.npz",p); return time.process_time()-t
def seed(a):
    p=H+"draws/%d.json"%a; fs=[D+"%d_%02d.npz"%(a,f) for f in range(10)]
    if os.path.exists(p) or not all(os.path.exists(f) for f in fs) or time.time()-T0>LIM+25: return None
    Z=[np.load(f) for f in fs]; ex=One(); s2=SC.noise**2; rec=dict(seed=a)
    for d in DEN:
        FF.DATA.clear(); N={}
        for k in KS: C=np.sum([z["%g_%s_c"%(d,k)] for z in Z],0); FF.DATA[k]=FF.merge([(z["%g_%s_y"%(d,k)],z["%g_%s_o"%(d,k)]) for z in Z]); N[k]=C.astype(float)
        sol=FF.Fits(ex).solve([(["raw"],None)],s2)[0]; r=dict(raw=FF.read(sol[0],SC).tolist())
        for K in(1,2,4):
            pk,ok=["pad%d"%i for i in range(K)],["over%d"%i for i in range(K)]; n0=N["raw"][1]/N["raw"][0]; a1=sum(N[k] for k in pk); a2=sum(N[k] for k in ok); c=n0/(a2[1]/a2[0]-a1[1]/a1[0]); S=combine(ex,[(["raw"],1/N["raw"][0]),(pk,c/a1[0]),(ok,-c/a2[0])],s2,sol[0]); r["draws%d"%K]=FF.read(S[0],SC).tolist(); r["c%d"%K]=c
        rec["%g"%d]=r
    os.makedirs(H+"draws",exist_ok=True); json.dump(rec,open(p+".tmp","w")); os.replace(p+".tmp",p); [os.remove(f) for f in fs]; return 1
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor; LIM=float(_a[1]); n=int(_a[2]) if len(_a)>2 else 16; S=[s for s in range(935000,935000+n) if not os.path.exists(H+"draws/%d.json"%s)]
    with ProcessPoolExecutor(1) as ex: r=[x for x in ex.map(onefield,[(s,f) for s in S for f in range(10)]) if x]; q=[x for x in ex.map(seed,S[:12]) if x]
    L=[json.load(open(H+"draws/"+f)) for f in sorted(os.listdir(H+"draws")) if f.endswith(".json")] if os.path.isdir(H+"draws") else []; print("%d fields done now, %.0f s of processor time each; %d seeds read; %.0f s"%(len(r),np.mean(r) if r else 0,len(L),time.time()-T0)); th=np.array(json.load(open(R0+"work/sp9d/results/pbp/truth.json"))["theta"])
    for d in DEN:
        if L: print("density %g: error of the four estimates together, %%: "%d+"  ".join("%s %.2f"%(k,100*np.sqrt(((np.array([l["%g"%d][k] for l in L])-th)**2).mean())) for k in("raw","draws1","draws2","draws4"))+" | scatter alone: "+"  ".join("%s %.2f"%(k,100*np.sqrt(np.array([l["%g"%d][k] for l in L]).var(0,ddof=1).mean())) for k in("raw","draws1","draws2","draws4") if len(L)>2)+" | mean error 4 draws "+" ".join("%+.1f"%x for x in 100*(np.array([l["%g"%d]["draws4"] for l in L]).mean(0)-th)))
