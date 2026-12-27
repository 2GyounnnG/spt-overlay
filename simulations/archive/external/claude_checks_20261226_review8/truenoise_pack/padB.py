"""The 50 nuclear-factor-like conditions with padded noise: does equation (3) hold for the second kind of movie? Noise built as in a real movie: recorded frame R(t); overlay R(t)+R(t-L/3), the very frames of the movie, noise included; padded R(t) + an empty frame with new noise. optics_true.cpp is sp7n's optics.cpp with one change: the empty frame of mode 4 gets a noise seed of its own.
Conditions, seeds and fields as in conditions/fields_B.py. Read by read5.py. usage: padB.py seconds. Goes on where it stopped. Claude, 2026-12-27 00:0x."""
import os; NP=int(os.environ.get("SPT_NP","1"))
import sys,os,time
T0=time.time(); LIM=float(sys.argv[1]); HERE=os.path.dirname(os.path.abspath(__file__))+"/"; OUT=os.environ["SPT_TMP"]+"/padB/"; CSV=HERE+"padB.csv"; os.makedirs(OUT,exist_ok=True); STOP=T0+LIM; R0=os.environ["SPT_ROOT"]+"/"; sys.argv=["x","1"]; ROW=R0+"external/claude_checks_20261223/round1_checks/round2_conditions_B.csv"
s=open(R0+"external/claude_checks_20261225/conditions/fields_B.py").read().split('def field(a):')[0]; os.environ["SPT_CONDITION_TABLE"]=ROW; exec(s)
import imaging as IM, ctypes as ct
_n=ct.CDLL(os.environ["SPT_SIM"]+"/sp7n/optics_true.so"); _n.image_movie.argtypes=IM.OPTICS.image_movie.argtypes; _n.image_movie.restype=IM.OPTICS.image_movie.restype; IM.OPTICS=_n
def iso(source,seed,mode): # imaging.isolated with a choice of noise
    xy=source.pulse.mean(axis=1); ix=np.flatnonzero(np.all((xy>=0)&(xy<IM.SCENE.side),axis=1)); center=(np.floor((xy[ix]+IM.MARGIN)/IM.PIXEL)-7)*IM.PIXEL-IM.MARGIN
    st=IM.Emitters(source.pulse[ix]-center[:,None,:],np.arange(len(ix)+1,dtype=np.int32),source.ids[ix],source.state[ix],source.photons[ix]); found,_=IM.detect(st,seed,mode=mode,side=15,margin=0.,crop=False); v=found.film.identity!=NONE; t=found.film.frame[v]; fr=source.frame[ix[t]]
    return IM.Film(found.film.xy[v]+center[t],np.r_[0,np.cumsum(np.bincount(fr,minlength=source.n_frames))].astype(np.int32),found.film.identity[v],found.film.states[v],IM.SCENE.side,False)
def near(film,radii): # pairs in the same frame within each radius, twice
    of=film.offsets; r2=np.asarray(radii)**2; o=np.zeros(len(r2)); xy=film.xy; n=len(xy); fr=np.repeat(np.arange(len(of)-1),np.diff(of)); k=1
    while True: # spots of a frame are neighbours in the list
        same=fr[k:]==fr[:-k]
        if not same.any(): return 2*o
        d=((xy[k:][same]-xy[:-k][same])**2).sum(1); o+=(d[:,None]<=r2).sum(0); k+=1
def pfield(a):
    lab,rep,fi=a; path=OUT+"%s/s%d_f%02d.npz"%(lab,rep,fi)
    if os.path.exists(path) or time.time()>STOP: return 0.
    t0=time.process_time(); c=CONDS[lab]; seed=int(np.random.SeedSequence([7930189,int(lab[1:]),rep,fi,TAG]).generate_state(1,dtype=np.uint64)[0]%np.uint64(2**50)); b=emitters(N_FRAMES,seed,0,PHOTONS*c["brightness_mult"],c["patch_delta"] if c["patches"] else None,density=c["density_mult"],condition=c)
    T=dict(rec=IM.detect(b,seed)[0].film,pad=IM.detect(b,seed,mode=4,shift=SH[0])[0].film,over=IM.detect(b,seed,mode=1,shift=SH[0])[0].film,iso_rec=iso(b,seed+903,0),iso_pad=iso(b,seed+907,4)); G=gates(c); meta=dict(gates=G,dt=SCENE.dt,noise=SCENE.noise,counts={}); o={}
    for name,film in T.items():
        meta["counts"][name]=[len(film.xy)]+(near(film,[x for g in G for x in(2*g,min(2*g,.8))]).tolist() if not name.startswith("iso") else [0.]*(2*len(G)))
        for gi,g in enumerate(G): l=film.truth(g) if name.startswith("iso") else film.links(g,laptrack=True); y,of=hmm_data(film.paths(l)); o["g%d_%s_y"%(gi,name)]=np.asarray(y,np.float32); o["g%d_%s_o"%(gi,name)]=np.asarray(of,np.uint32)
    meta["cpu"]=time.process_time()-t0; o["meta"]=np.asarray(json.dumps(meta)); os.makedirs(OUT+lab,exist_ok=True); np.savez(path[:-4]+".tmp.npz",**o); os.replace(path[:-4]+".tmp.npz",path); return meta["cpu"]
exec(open(HERE+"read5.py").read())
if __name__=="__main__": drive(50)
