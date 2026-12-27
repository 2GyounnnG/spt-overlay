"""Spot-On (fastspt 16.1, algorithm unchanged) on a film with a large bias: condition A084 of the 150, linking distances 0.34 and 0.40 µm. Fitted: the film's histograms, the overlay's, every molecule's alone, and h1 - c (h2 - h1), the histograms per spot of film (1) and overlay (2).
All images carry one layer of camera noise, as in the 150 conditions. usage: soft_high.py make|fit. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys,os
MODE=sys.argv[1]; D=_scratch('soft/A084/')
if MODE=="make":
    sys.argv=["fields.py","1"]; R0=_archive('')
    src=open(R0+"external/claude_checks_20261225/conditions/fields.py").read().split('if __name__=="__main__":')[0]
    exec(src)
    def one(a):
        lab,rep,fi=a; row=CONDS[lab]; sc=scene(row); seed=int(np.random.SeedSequence([SEED,int(lab[1:]),rep,fi,TAG]).generate_state(1,dtype=np.uint64)[0]%np.uint64(2**61)); off,paths,ids,st,lev=latent(seed,row,sc); flux=brightness(seed+141,ids,CAM["flux"]*row["brightness_mult"],row["flicker_cv"]); flux[st==1]*=row["free_brightness"]
        keep=lev[ids]<CUT1; cs=np.r_[0,np.cumsum(keep)]; bo=cs[off]; bp,bf,bi,bs=paths[keep]+PAD*PIXEL,flux[keep],ids[keep],st[keep]; T={k:[] for k in("film","over","alone")}
        with camera_for(WIDTH+2*PAD,WIDTH+2*PAD,CAM) as cam, camera_for(15,15,CAM) as iso:
            im,sm=cam.image(),iso.image()
            for f in range(FRAMES):
                s=slice(bo[f],bo[f+1]); g=(f-SH[0])%FRAMES; o=slice(bo[g],bo[g+1]); m=bp[s].mean(1); near=((m>=(PAD-1)*PIXEL)&(m<SIDE+(PAD+1)*PIXEL)).all(1); h,sel=iso.isolated(bp[s][near]-PAD*PIXEL,bf[s][near],bi[s][near],seed+302,f,sm); T["alone"].append(crop(point_rows(h,f,bi[s][near][sel],-1,bs[s][near][sel])))
                for name,L in(("film",(s,)),("over",(s,o))): cam.render(np.ascontiguousarray(np.concatenate([bp[x] for x in L])),np.ascontiguousarray(np.concatenate([bf[x] for x in L])),seed+201,f,im); T[name].append(crop(point_rows(cam.detect(im),f,-1,-1,-1),PAD*PIXEL))
        o={}
        for name,parts in T.items():
            t=Points(expand_parts(parts),FRAMES); film=t.film()
            for gi,g in enumerate(gates(row)):
                if name=="alone": film.identity=t.rows["true_id"].astype(np.uint64); l=film.truth(g)
                else:
                    l=film.links(g,laptrack=True)
                    if name=="over": l=trim(film,l,SH[0])
                xy,of,ln=film.paths(l); H=np.zeros((4,100)); lab_=np.repeat(np.arange(len(ln)),ln); n=[]
                for k in range(1,5): # Spot-On's histograms: jumps over 1 to 4 frames, all of each track, 10-nm bins up to 1 µm
                    q=lab_[k:]==lab_[:-k]; d=np.sqrt(((xy[k:][q]-xy[:-k][q])**2).sum(1)); H[k-1]=np.histogram(d,np.arange(101)*.01)[0]; n.append(q.sum())
                o["%s_%d"%(name,gi)]=H; o["%s_%d_n"%(name,gi)]=np.array(n)
            o[name+"_c"]=np.array([len(t.rows)]+[2*int(pair_counts(film,np.array([0.,2*g]))[0][0]) for g in gates(row)])
        os.makedirs(D,exist_ok=True); np.savez(D+"s%d_f%02d.npz"%(rep,fi),**o)
    if __name__=="__main__":
        J=[("A084",s,f) for s in range(2) for f in range(6)]
        with ProcessPoolExecutor(1) as ex: list(ex.map(one,J))
        print("made",len(J))
else:
    import numpy as np,glob,importlib.util,io,contextlib; sys.path[:0]=[_scratch('soft/lib')]; np.float_=np.float64
    import fastspt as fs
    Z=[np.load(f) for f in sorted(glob.glob(D+"*.npz"))]; n=len(Z); keep=[np.ones(n,bool)]+[np.arange(n)!=j for j in range(n)]; from scipy.stats import t as TT
    def fit(H):
        P=H/H.sum(1,keepdims=True); HP=np.arange(101)*.01; C=np.concatenate([np.zeros((4,1)),np.cumsum(P,1)],1); JP=np.concatenate([P,np.zeros((4,1))],1) # its PDF carries one empty last bin
        with contextlib.redirect_stdout(io.StringIO()): f=fs.fit_jump_length_distribution(JP,C,HP,HP,[.02,1e-6,.01,.01],[1.,.01,.99,.06],.03,1,.025,100.,2,None,None,fit2states=True,fitSigma=True,verbose=False,init=[np.array([.1,.001,.3,.03])],useZcorr=False)
        v={k:float(x.value) for k,x in f.params.items()}; return np.array([np.log(v["D_free"]),np.log(v["F_bound"]/(1-v["F_bound"]))])
    e=lambda v: TT.ppf(.975,n-1)*np.sqrt((n-1)/n*((v[1:]-v[1:].mean(0))**2).sum(0))
    OUT={}
    for gi,g in enumerate((.338,.40)):
        S={k:np.array([[z[k+"_c"][0] for z in Z],[z[k+"_c"][1+gi] for z in Z]],float) for k in("film","over","alone")}; H={k:np.array([z["%s_%d"%(k,gi)] for z in Z]) for k in S}; R={k:[] for k in("film","over","alone","signed","line")}
        for m in keep:
            N={k:S[k][0,m].sum() for k in S}; nb={k:S[k][1,m].sum()/N[k] for k in S}; c=nb["film"]/(nb["over"]-nb["film"]); h={k:H[k][m].sum(0)/N[k] for k in S}
            for k in("film","over","alone"): R[k].append(fit(h[k]))
            R["signed"].append(fit(h["film"]-c*(h["over"]-h["film"]))); R["line"].append(R["film"][-1]-c*(R["over"][-1]-R["film"][-1]))
        R={k:np.array(v) for k,v in R.items()}; print("linking distance %.2f µm: neighbours within two distances %.3f -> %.3f per spot; alone D %.4f, bound %.3f"%(g,S["film"][1].sum()/S["film"][0].sum(),S["over"][1].sum()/S["over"][0].sum(),np.exp(R["alone"][0,0]),1/(1+np.exp(-R["alone"][0,1]))))
        for k,w in(("film","film"),("over","film + copy"),("line","two readings, line"),("signed","histogram h1 - c (h2 - h1)")): v=R[k]-R["alone"]; OUT["%.2f %s"%(g,k)]=dict(q=["D","bound"],off=v[0].tolist(),e=e(v).tolist()); print("   %-28s D %+6.1f%% (±%.1f)   bound (odds) %+6.1f%% (±%.1f)"%(w,100*(np.exp(v[0,0])-1),100*np.exp(v[0,0])*e(v)[0],100*(np.exp(v[0,1])-1),100*np.exp(v[0,1])*e(v)[1]))
    import json; json.dump(OUT,open(os.path.dirname(os.path.abspath(__file__))+"/soft_high.json","w"),indent=0)
