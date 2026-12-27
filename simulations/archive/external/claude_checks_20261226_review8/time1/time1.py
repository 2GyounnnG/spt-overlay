"""Figure 3b of the paper (error against labelling, same imaging time) with the final procedure: the very movies of sp9d's membrane scene (seeds 935000-935063, ten fields each, seven densities) made again, the time-shifted copy added to the images, neighbours counted within two linking distances (0.30 µm), one weighted fit.
 raw, three: as in ../table1/table1.py, that is with noise padded as real movies need it. Reference: sp9d's own, all seeds together, every molecule alone. usage: time1.py seconds. Goes on where it stopped. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import os,sys
H1=os.path.dirname(os.path.abspath(__file__))+"/"; _a=sys.argv; src=open(H1+"../table1/table1.py").read(); src=src[:src.index("def field(seed_,fi)")]; __file__=H1+"../table1/table1.py"; exec(src); H=H1; DEN=(.125,.25,.5,1.,1.5,2.,3.); g=.30; KS=("raw","pad","overpad")
def field(seed_,fi):
    seed=int(np.random.SeedSequence([912789,seed_,fi]).generate_state(1,np.uint64)[0])%(2**61); off,paths,ids,st,lev=latent_fields("2",seed); flux=brightness(seed+141,ids,CAM["flux"]); paths=paths+PAD*PIXEL; T={(d,k):[] for d in DEN for k in KS}; G={}
    for d in DEN: keep=lev[ids]<d/3; cs=np.r_[0,np.cumsum(keep)]; G[d]=(cs[off],paths[keep],flux[keep])
    with camera_for(WIDTH+2*PAD,WIDTH+2*PAD,CAM) as c1, camera_for(WIDTH+2*PAD,WIDTH+2*PAD,CAM2) as c2:
        im=c1.image()
        for f in range(FRAMES):
            h=(f-SH)%FRAMES
            for d,(bo,bp,bf) in G.items():
                s,o=slice(bo[f],bo[f+1]),slice(bo[h],bo[h+1]); one=(np.ascontiguousarray(bp[s]),np.ascontiguousarray(bf[s])); two=(np.ascontiguousarray(np.concatenate([bp[s],bp[o]])),np.ascontiguousarray(np.concatenate([bf[s],bf[o]])))
                for k,cam,q,sd,(p,b) in(("raw",c1,1.,201,one),("pad",c2,Q,203,one),("overpad",c2,Q,203,two)): cam.render(p,b/q,seed+sd,f,im); T[d,k].append(crop(point_rows(cam.detect(im),f,-1,-1,-1),PAD*PIXEL))
    out={}
    for (d,k),p in T.items():
        film=Points(expand_parts(p),FRAMES).film(); l=film.links(g,laptrack=True)
        if k.startswith("over"): l[film.offsets[SH-1]:film.offsets[SH]]=-1; l[film.offsets[SH]:film.offsets[SH+1]]=-1
        y,of=hmm_data(film.paths(l)); out[d,k]=(y.astype(np.float32),of.astype(np.uint32),len(film.xy),2*int(pair_counts(film,np.array([0.,2*g]))[0][0]))
    return out
D=_scratch('time1/')
def onefield(a): # one field, kept on disk until its seed is complete
    sd,fi=a; p=D+"%d_%02d.npz"%(sd,fi)
    if os.path.exists(p) or time.time()-T0>LIM: return 0
    t=time.process_time(); O=field(sd,fi); o={}
    for (d,k),v in O.items(): o["%g_%s_y"%(d,k)],o["%g_%s_o"%(d,k)],o["%g_%s_c"%(d,k)]=v[0],v[1],np.array(v[2:])
    os.makedirs(D,exist_ok=True); np.savez(p[:-4]+".tmp.npz",**o); os.replace(p[:-4]+".tmp.npz",p); return time.process_time()-t
def seed(a):
    p=H+"out/%d.json"%a; fs=[D+"%d_%02d.npz"%(a,f) for f in range(10)]
    if os.path.exists(p) or not all(os.path.exists(f) for f in fs) or time.time()-T0>LIM+28: return None
    Z=[np.load(f) for f in fs]; ex=One(); s2=SC.noise**2; rec=dict(seed=a)
    for d in DEN:
        FF.DATA.clear(); N={}
        for k in KS: C=np.sum([z["%g_%s_c"%(d,k)] for z in Z],0); FF.DATA[k]=FF.merge([(z["%g_%s_y"%(d,k)],z["%g_%s_o"%(d,k)]) for z in Z]); N[k]=(int(C[0]),C[1]/C[0])
        sol=FF.Fits(ex).solve([(["raw"],None)],s2)[0]; c3=N["raw"][1]/(N["overpad"][1]-N["pad"][1])
        def go(P):
            try: return FF.read(combine(ex,[([k],w/N[k][0]) for k,w in P],s2,sol[0])[0],SC).tolist()
            except Exception: return [float("nan")]*4
        rec["%g"%d]=dict(raw=FF.read(sol[0],SC).tolist(),three=go([("raw",1.),("pad",c3),("overpad",-c3)]),c3=c3,spots={k:N[k][0] for k in KS})
    os.makedirs(H+"out",exist_ok=True); json.dump(rec,open(p+".tmp","w")); os.replace(p+".tmp",p); [os.remove(f) for f in fs]; return 1
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor; LIM=float(_a[1]); S=[s for s in range(935000,935064) if not os.path.exists(H+"out/%d.json"%s)]
    with ProcessPoolExecutor(1) as ex:
        r=[x for x in ex.map(onefield,[(s,f) for s in S for f in range(10)]) if x]; q=[x for x in ex.map(seed,S[:24]) if x]
    print("%d fields done now, %.0f s of processor time each; %d of 64 seeds read; %.0f s"%(len(r),np.mean(r) if r else 0,len([f for f in os.listdir(H+"out") if f.endswith(".json")]),time.time()-T0))
