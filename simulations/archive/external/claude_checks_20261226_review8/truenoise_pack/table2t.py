"""The last two rows of Table 2 (padded noise, equation 3) with the noise built as in a real movie, see draws2.py. Movies, seeds and light of ../table1/table1.py; the movie as recorded must come out the same.
usage: table2t.py seconds. Goes on where it stopped. Claude, 2026-12-27 00:1x."""
import os; NP=int(os.environ.get("SPT_NP","1"))
import os,sys
H1=os.path.dirname(os.path.abspath(__file__))+"/"; _a=sys.argv; src=open(H1+"table1_base.py").read(); src=src[:src.index("def field(seed_,fi)")]; __file__=H1+"table1_base.py"; exec(src); H=H1; BG=np.float32(CAM["background"]); W2=np.float32(2**-.5); O=H+"table2/"; B=os.environ["SPT_ROOT"]+"/external/claude_checks_20261226_review8/table1/out/"
def field(seed_,fi):
    seed=field_seed("2",seed_,fi); off,paths,ids,st,lev=latent_fields("2",seed); flux=brightness(seed+141,ids,CAM["flux"]); paths=paths+PAD*PIXEL; n=WIDTH+2*PAD; T={(d,k):[] for d in(1,2) for k in("raw","pad","over")}; G={}
    for d in(1,2): keep=lev[ids]<d/3; cs=np.r_[0,np.cumsum(keep)]; bf=np.ascontiguousarray(flux[keep]); G[d]=(cs[off],np.ascontiguousarray(paths[keep]),bf,np.float32((1+CAM["gain_adu"]*bf.sum()/FRAMES/n**2/CAM["noise"]**2)**.5))
    no,nf=np.zeros((1,paths.shape[1],2)),np.zeros(1)
    with camera_for(n,n,CAM) as c1:
        A,C,X=[c1.image() for _ in range(3)]
        for f in range(FRAMES):
            g=(f-SH)%FRAMES
            for d,(bo,bp,bf,r) in G.items():
                def see(k,im): T[d,k].append(crop(point_rows(c1.detect(im),f,-1,-1,-1),PAD*PIXEL))
                s,o=slice(bo[f],bo[f+1]),slice(bo[g],bo[g+1]); c1.render(bp[s],bf[s],seed+201,f,A); see("raw",A); c1.render(bp[o],bf[o],seed+201,g,C); np.add(A,C,out=X); X-=2*BG; X*=W2; X+=BG; see("over",X); c1.render(no,nf,seed+205,f,C); C-=BG; C*=r; np.add(A,C,out=X); X-=BG; X*=W2; X+=BG; see("pad",X)
    out={}
    for (d,k),p in T.items():
        film=Points(expand_parts(p),FRAMES).film(); m=len(film.xy)
        for g in GATES:
            l=film.links(g,laptrack=True)
            if k=="over": l[film.offsets[SH-1]:film.offsets[SH]]=-1; l[film.offsets[SH]:film.offsets[SH+1]]=-1
            y,of=hmm_data(film.paths(l)); out[d,k,g]=(y.astype(np.float32),of.astype(np.uint32),m,2*int(pair_counts(film,np.array([0.,2*g]))[0][0]))
    return out
def seed(a):
    p=O+"%d.json"%a
    if os.path.exists(p) or time.time()-T0>LIM: return None
    t=time.process_time(); F=[field(a,f) for f in range(10)]; ex=One(); s2=SC.noise**2; rec=dict(seed=a); old=json.load(open(B+"%d.json"%a)); w=0.
    for d in(1,2):
        for g in GATES:
            FF.DATA.clear(); KS=("raw","pad","over"); N={}
            for k in KS: FF.DATA[k]=FF.merge([o[d,k,g][:2] for o in F]); N[k]=(sum(o[d,k,g][2] for o in F),sum(o[d,k,g][3] for o in F)/sum(o[d,k,g][2] for o in F))
            sol=FF.Fits(ex).solve([(["raw"],None)],s2)[0]; c3=N["raw"][1]/(N["over"][1]-N["pad"][1]); raw=FF.read(sol[0],SC); w=max(w,float(np.abs(raw-np.array(old["%d_%.2f"%(d,g)]["raw"])).max()))
            rec["%d_%.2f"%(d,g)]=dict(raw=raw.tolist(),three=FF.read(combine(ex,[(["raw"],1/N["raw"][0]),(["pad"],c3/N["pad"][0]),(["over"],-c3/N["over"][0])],s2,sol[0])[0],SC).tolist(),c3=c3)
    rec["raw_off"]=w; rec["cpu"]=time.process_time()-t; os.makedirs(O,exist_ok=True); json.dump(rec,open(p+".tmp","w")); os.replace(p+".tmp",p); return rec["cpu"]
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor; LIM=float(_a[1])
    with ProcessPoolExecutor(NP,mp_context=__import__("multiprocessing").get_context("fork")) as ex: r=[x for x in ex.map(seed,[s for s in range(2100,2164) if not os.path.exists(O+"%d.json"%s)]) if x]
    L=[json.load(open(O+f)) for f in os.listdir(O) if f.endswith(".json")] if os.path.isdir(O) else []; print("table 2: %d seeds done now, %.0f s of processor time each; %d of 64; raw against the first run at most %.1e; %.0f s"%(len(r),np.mean(r) if r else 0,len(L),max([l["raw_off"] for l in L] or [9]),time.time()-T0))
