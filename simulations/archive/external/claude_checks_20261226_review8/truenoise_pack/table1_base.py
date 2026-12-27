"""Table 1 of the paper, last rows, with the final procedure: the very movies of sp9e's scene 2 (seeds 2100-2163, ten fields each, two densities) made again, the time-shifted copy added to the images, neighbours counted within two linking distances, one weighted fit.
 raw    the movie as it is (must be the archive's)       two    (1+c) movie - c overlay, one camera noise in both
 three  movie as recorded + c' (padded movie - overlay), noise padded to two layers, as with real movies (../pad_fields.py)
Reference: sp9e's own, every molecule alone, same seed. usage: table1.py seconds. Goes on where it stopped. Claude, 2026-12-26."""
import os,sys,json,csv,time
for k in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
sys.dont_write_bytecode=True; T0=time.time(); R0=os.environ["SPT_ROOT"]+"/"; CK=R0+"external/claude_checks_20261225/"; H=os.path.dirname(os.path.abspath(__file__))+"/"; U=os.environ["SPT_SIM"]+"/sp7m"; sys.path[:0]=[U,U+"/lib",os.environ["SPT_SIM"]+"/ff",CK+"fix_review"]
import numpy as np, imaging; imaging.power_check=lambda:None
import generate as gen; gen.power_check=lambda:None
from generate import FRAMES,SIDE,WIDTH,brightness,expand_parts,point_rows
from imaging import PIXEL,camera_for
from analysis import Points
from point_operations import pair_counts
from readouts import hmm_data
from main_fields import PAD,crop,field_seed,latent_fields
import fastfit as FF; from signed import combine
CAM=json.load(open(U+"/camera.json")); Q=2**.5; CAM2=dict(CAM,gain_adu=CAM["gain_adu"]/Q); GATES=(.30,.40); SH=FRAMES//3
class SC: dt,noise=.025,.019
class One:
    def map(self,f,it,chunksize=1): return map(f,it)
def field(seed_,fi):
    seed=field_seed("2",seed_,fi); off,paths,ids,st,lev=latent_fields("2",seed); flux=brightness(seed+141,ids,CAM["flux"]); paths=paths+PAD*PIXEL; T={(d,k):[] for d in(1,2) for k in("raw","over","pad","overpad")}
    G={}
    for d in(1,2): keep=lev[ids]<d/3; cs=np.r_[0,np.cumsum(keep)]; G[d]=(cs[off],paths[keep],flux[keep])
    with camera_for(WIDTH+2*PAD,WIDTH+2*PAD,CAM) as c1, camera_for(WIDTH+2*PAD,WIDTH+2*PAD,CAM2) as c2:
        im=c1.image()
        for f in range(FRAMES):
            g=(f-SH)%FRAMES
            for d,(bo,bp,bf) in G.items():
                s,o=slice(bo[f],bo[f+1]),slice(bo[g],bo[g+1])
                for k,cam,q,sd,L in(("raw",c1,1.,201,(s,)),("over",c1,1.,201,(s,o)),("pad",c2,Q,203,(s,)),("overpad",c2,Q,203,(s,o))): cam.render(np.ascontiguousarray(np.concatenate([bp[x] for x in L])),np.ascontiguousarray(np.concatenate([bf[x] for x in L])/q),seed+sd,f,im); T[d,k].append(crop(point_rows(cam.detect(im),f,-1,-1,-1),PAD*PIXEL))
    out={}
    for (d,k),p in T.items():
        film=Points(expand_parts(p),FRAMES).film(); n=len(film.xy)
        for g in GATES:
            l=film.links(g,laptrack=True)
            if k.startswith("over"): l[film.offsets[SH-1]:film.offsets[SH]]=-1; l[film.offsets[SH]:film.offsets[SH+1]]=-1
            y,of=hmm_data(film.paths(l)); out[d,k,g]=(y.astype(np.float32),of.astype(np.uint32),n,2*int(pair_counts(film,np.array([0.,2*g]))[0][0]))
    return out
def seed(a):
    p=H+"out/%d.json"%a
    if os.path.exists(p) or time.time()-T0>LIM: return None
    t=time.process_time(); O=[field(a,f) for f in range(10)]; ex=One(); s2=SC.noise**2; rec=dict(seed=a)
    for d in(1,2):
        for g in GATES:
            FF.DATA.clear(); KS=("raw","over","pad","overpad"); N={}
            for k in KS: FF.DATA[k]=FF.merge([o[d,k,g][:2] for o in O]); N[k]=(sum(o[d,k,g][2] for o in O),sum(o[d,k,g][3] for o in O)/sum(o[d,k,g][2] for o in O))
            sol=FF.Fits(ex).solve([(["raw"],None)],s2)[0]; nb=lambda k:N[k][1]; sp=lambda k:N[k][0]; c=nb("raw")/(nb("over")-nb("raw")); c3=nb("raw")/(nb("overpad")-nb("pad"))
            def go(P): return FF.read(combine(ex,[([k],w/sp(k)) for k,w in P],s2,sol[0])[0],SC).tolist()
            rec["%d_%.2f"%(d,g)]=dict(raw=FF.read(sol[0],SC).tolist(),two=go([("raw",1+c),("over",-c)]),three=go([("raw",1.),("pad",c3),("overpad",-c3)]),c=c,c3=c3,spots={k:N[k][0] for k in KS})
    rec["cpu"]=time.process_time()-t; os.makedirs(H+"out",exist_ok=True); json.dump(rec,open(p+".tmp","w")); os.replace(p+".tmp",p); return rec["cpu"]
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor; LIM=float(sys.argv[1])
    with ProcessPoolExecutor(NP,mp_context=__import__("multiprocessing").get_context("fork")) as ex: r=[x for x in ex.map(seed,[s for s in range(2100,2164) if not os.path.exists(H+"out/%d.json"%s)]) if x]
    print("%d seeds done now, %.0f s of processor time each; %d of 64 in all; %.0f s"%(len(r),np.mean(r) if r else 0,len([f for f in os.listdir(H+"out") if f.endswith(".json")]),time.time()-T0))
