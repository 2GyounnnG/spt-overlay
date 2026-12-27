"""Other people's software as a black box, unchanged: ExTrack (likelihood, two states), saSPT (state arrays), Spot-On (jump-length histograms, fastspt).
Each is run on: the film, the film with its own copy, both pooled (film twice + copy once), the really doubled film, and the molecules imaged alone (truth).
Zero neighbours: 'line' = straight line through film and copy; 'curve' = parabola through film, pool, copy in the share of the copy. No weights, no change to any program.
usage: run.py procs batches fields_per_batch [programs] [sets]. SAME_SIZE=1: copy, pool, truth cut at random to the film's number of tracks (saSPT's answer depends on how many tracks it gets). Claude, 2026-12-25 22:40."""
from reproduction_paths import archive as _archive, scratch as _scratch
import os,sys,json,time,warnings
for k in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[k]="1"
warnings.filterwarnings("ignore")
import numpy as np
from concurrent.futures import ProcessPoolExecutor
DIR=_scratch('soft/'); EQ=os.environ.get("SAME_SIZE")=="1"; OUT=_archive('external/claude_checks_20261225/soft/fits_%d')+("_same_size/" if EQ else "/"); DT=.025
def tracks(name,b,nf):
    o=[]; n=np.zeros(2)
    for f in range(b*nf,(b+1)*nf):
        z=np.load(DIR+"f%03d.npz"%f); xy,of=z[name+"_xy"],z[name+"_off"]; fr=z[name+"_frame"]; n+=z[name+"_n"]; o+=[(xy[a:e],fr[a:e]) for a,e in zip(of[:-1],of[1:]) if e-a>=2]
    return o,n
def extrack(T):
    from extrack import tracking
    D={}
    for xy,_ in T:
        if len(xy)>=3: D.setdefault(str(min(len(xy),20)),[]).append(xy[:20])
    D={k:np.array(D[k],float) for k in sorted(D,key=int)}; p=tracking.generate_params(nb_states=2,LocErr_type=1,nb_dims=2,LocErr_bounds=[.005,.1],D_max=1.,Fractions_bounds=[.001,.99],estimated_LocErr=[.03],estimated_Ds=[1e-4,.1],estimated_Fs=[.3,.7],estimated_transition_rates=.1)
    r=tracking.param_fitting(all_tracks=D,dt=DT,params=p,nb_states=2,nb_substeps=1,frame_len=6,verbose=0,workers=1,cell_dims=[1000],steady_state=False,threshold=.2,max_nb_states=120); v={k:float(x.value) for k,x in r.params.items()}
    return dict(koff=v["p01"]/DT,kon=v["p10"]/DT,D=v["D1"],bound=v["F0"],raw=v)
def saspt(T):
    import matplotlib, matplotlib.cm as cm; cm.get_cmap=matplotlib.colormaps.get_cmap
    import pandas as pd; from saspt import StateArray,RBME
    L=np.array([len(t[0]) for t in T]); d=pd.DataFrame(dict(y=np.concatenate([t[0][:,1] for t in T]),x=np.concatenate([t[0][:,0] for t in T]),frame=np.concatenate([t[1] for t in T]),trajectory=np.repeat(np.arange(len(T)),L)))
    S=StateArray.from_detections(d,likelihood_type=RBME,pixel_size_um=1.,frame_interval=DT,focal_depth=np.inf,sample_size=10**7,start_frame=0,progress_bar=False,num_workers=1); o=S.posterior_occs; o=o.sum(1) if o.ndim==2 else o; dc=np.asarray(S.diff_coefs); fr=dc>.03
    return dict(D=float(np.exp((o[fr]*np.log(dc[fr])).sum()/o[fr].sum())),bound=float(o[~fr].sum()/o.sum()))
def spoton(T):
    import io, contextlib, importlib.util; sys.path.append(os.path.dirname(importlib.util.find_spec("fastspt").origin)); np.float_=np.float64; import fastspt # its own files import each other the old way, and use numpy 1's name for float64
    tp=[(xy.astype(float),(fr*DT)[None],fr[None].astype(int)) for xy,fr in T]
    with contextlib.redirect_stdout(io.StringIO()):
        h=fastspt.compute_jump_length_distribution(tp,CDF=True,useEntireTraj=True,TimePoints=5,GapsAllowed=0,JumpsToConsider=4,MaxJump=1.,BinWidth=.01); HP,JP,HC,JC=h[2],h[3],h[0],h[1]
        f=fastspt.fit_jump_length_distribution(JP,JC,HP,HC,[.02,1e-6,.01,.01],[1.,.01,.99,.06],.03,1,DT,100.,2,None,None,fit2states=True,fitSigma=True,verbose=False,init=[np.array([.1,.001,.3,.03])],useZcorr=False)
    v={k:float(x.value) for k,x in f.params.items()}; return dict(D=v["D_free"],bound=v["F_bound"],raw=v)
SW=dict(extrack=extrack,saspt=saspt,spoton=spoton)
def job(a):
    sw,st,b,nf=a; p=OUT%nf+"%s_%s_%d.json"%(sw,st,b)
    if os.path.exists(p): return p
    t=time.time(); f,nf0=tracks("film",b,nf); 
    if st=="pool": c,nc=tracks("copy",b,nf); T=f+f+c; lam=nc[0]/(2*nf0[0]+nc[0]); n=None
    else: T,n=tracks(st,b,nf); lam=dict(film=0.,copy=1.).get(st)
    if EQ and len(T)>len(f): ix=np.random.default_rng([20261226,b]).choice(len(T),len(f),replace=False); T=[T[i] for i in np.sort(ix)] # every run gets as many tracks as the film has
    try: r=SW[sw](T)
    except Exception as e: r=dict(error=repr(e)[:300])
    r.update(lam=lam,n=None if n is None else (n[1]/n[0]),tracks=len(T),s=time.time()-t); json.dump(r,open(p,"w")); return p
if __name__=="__main__":
    NP,NB,NF=map(int,sys.argv[1:4]); os.makedirs(OUT%NF,exist_ok=True); W=sys.argv[4].split(",") if len(sys.argv)>4 else list(SW); SETS=sys.argv[5].split(",") if len(sys.argv)>5 else ["film","copy","pool","alone","true"]; J=[(sw,st,b,NF) for b in range(NB) for sw in W for st in SETS]; t=time.time()
    with ProcessPoolExecutor(NP) as ex:
        for i,p in enumerate(ex.map(job,J)): r=json.load(open(p)); print(os.path.basename(p),{k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items() if k!="raw"},"%.0f s"%(time.time()-t),flush=True)
