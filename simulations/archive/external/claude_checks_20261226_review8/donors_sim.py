"""A stretch of frames is used twice: as part of the film, and, shifted, as the copy laid on another stretch. Are 95% intervals too narrow when only the first use is left out?
Three conditions of the 150 (one layer of noise in all images). Final fit, three kinds of interval: (a) independent fields left out in turn; (b) 21 stretches of 300 frames left out where they are host; (c) left out as host and as donor. c is computed again every time. The shift is 2,100 frames, 7 stretches.
usage: donors_sim.py. Claude, 2026-12-26. (An earlier donors.py took a different pair of numbers from the exam logs for this comparison; that was wrong, see _to_delete.)"""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys,os
sys.argv=["fields.py","1"]; R0=_archive('')
src=open(R0+"external/claude_checks_20261225/conditions/fields.py").read().split('if __name__=="__main__":')[0]
exec(src)
sys.path[:0]=[os.environ.get("FF",R0+"external/claude_checks_20261225/cd86_exam"),R0+"external/claude_checks_20261225/fix_review"]
import fastfit as FF; from signed import combine,leave; from scipy.stats import t as TT
NB=21; W_=FRAMES//NB
def one(a):
    lab,rep,fi=a; row=CONDS[lab]; sc=scene(row); seed=int(np.random.SeedSequence([SEED,int(lab[1:]),rep,fi,TAG]).generate_state(1,dtype=np.uint64)[0]%np.uint64(2**61)); off,paths,ids,st,lev=latent(seed,row,sc); flux=brightness(seed+141,ids,CAM["flux"]*row["brightness_mult"],row["flicker_cv"]); flux[st==1]*=row["free_brightness"]
    keep=lev[ids]<CUT1; cs=np.r_[0,np.cumsum(keep)]; bo=cs[off]; bp,bf=paths[keep]+PAD*PIXEL,flux[keep]; T={k:[] for k in("film","over")}; out={}; g=row["gate_um"]
    with camera_for(WIDTH+2*PAD,WIDTH+2*PAD,CAM) as cam:
        im=cam.image()
        for f in range(FRAMES):
            s=slice(bo[f],bo[f+1]); q=(f-SH[0])%FRAMES; o=slice(bo[q],bo[q+1])
            for name,L in(("film",(s,)),("over",(s,o))): cam.render(np.ascontiguousarray(np.concatenate([bp[x] for x in L])),np.ascontiguousarray(np.concatenate([bf[x] for x in L])),seed+201,f,im); T[name].append(crop(point_rows(cam.detect(im),f,-1,-1,-1),PAD*PIXEL))
    for name,parts in T.items():
        t=Points(expand_parts(parts),FRAMES); film=t.film(); l=film.links(g,laptrack=True)
        if name=="over": l=trim(film,l,SH[0])
        fr=np.repeat(np.arange(FRAMES),np.diff(film.offsets)); starts=np.ones(len(film.xy),bool); starts[l[l>=0]]=False; b0=fr[np.flatnonzero(starts)]//W_; xy,of,ln=film.paths(l); k=ln>=5
        d=((xy[1:]-xy[:-1])**2).sum(1); n=np.bincount(fr//W_,minlength=NB); m=np.zeros(NB); of_=film.offsets
        for f in range(FRAMES): p=film.xy[of_[f]:of_[f+1]]; m[f//W_]+=((((p[:,None]-p[None])**2).sum(-1)<4*g*g).sum()-len(p))
        for b in range(NB):
            ix=np.flatnonzero(k&(b0==b)); y=[d[of[t]:of[t+1]-1] for t in ix]; out[name,b]=(np.concatenate(y).astype(np.float32) if y else np.empty(0,np.float32),np.r_[0,np.cumsum([len(v) for v in y])].astype(np.uint32),int(n[b]),int(m[b]))
    return out
if __name__=="__main__":
    class One:
        def map(self,f,it,chunksize=1): return map(f,it)
    class SC: pass
    sc=SC(); sc.dt,sc.noise=.025,.019; s2=sc.noise**2; ex=One(); allr=[]
    for lab in("A084","A035","A020"):
        J=[(lab,s,f) for s in range(int(CONDS[lab]["seeds"])) for f in range(int(CONDS[lab]["fields"]))]
        with ProcessPoolExecutor(1) as p: O=list(p.map(one,J))
        nf=len(O); FF.DATA.clear(); K={k:[(k,i,b) for i in range(nf) for b in range(NB)] for k in("film","over")}
        for k,i,b in K["film"]+K["over"]: FF.DATA[k,i,b]=O[i][k,b][:2]
        C={k:np.array([O[i][k,b][2:] for k,i,b in K[k]],float) for k in K}; sol=FF.Fits(ex).solve([(K["film"],None)],s2)[0]; full={k:np.ones(len(K[k]),bool) for k in K}; F_={k:np.array([q[1] for q in K[k]]) for k in K}; B_={k:np.array([q[2] for q in K[k]]) for k in K}
        def w(m): N={k:C[k][m[k]].sum(0) for k in m}; n1,n2=[N[k][1]/N[k][0] for k in("film","over")]; c=n1/(n2-n1); return np.r_[m["film"]*(1+c)/N["film"][0],-1.*m["over"]*c/N["over"][0]]
        w0=w(full); S=combine(ex,[([q],v) for q,v in zip(K["film"]+K["over"],w0)],s2,sol[0]); th=FF.read(S[0],sc)[:3]
        sets=dict(fields=[{k:F_[k]!=i for k in K} for i in range(nf)],host=[{k:B_[k]!=b for k in K} for b in range(NB)],both=[dict(film=B_["film"]!=b,over=(B_["over"]!=b)&((B_["over"]-7)%NB!=b)) for b in range(NB)]); E={}
        for n,M in sets.items(): Y=np.array([FF.read(leave(S,w(m)),sc)[:3] for m in M]); G=len(M); E[n]=TT.ppf(.975,G-1)*np.sqrt((G-1)/G*((Y-Y.mean(0))**2).sum(0))
        print(lab,"%d fields | 95%% half-width in %%: "%nf+"  ".join("%s koff %.2f kon %.2f D %.2f"%(n,*100*e) for n,e in E.items())+"  | host and donor ÷ host only: %.2f %.2f %.2f"%tuple(E["both"]/E["host"]),flush=True); allr.append(np.r_[E["both"]/E["host"],E["host"]/E["fields"],E["both"]/E["fields"]])
    a=np.array(allr); print("mean of the ratios over conditions and readings: both ÷ host %.2f, host ÷ fields %.2f, both ÷ fields %.2f"%(a[:,:3].mean(),a[:,3:6].mean(),a[:,6:].mean()))
