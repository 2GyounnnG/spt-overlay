"""As fields.py, for table B (CTCF-like nuclear factor, sp7n's camera, detector and paths), new seeds. usage: fields_B.py procs [first last [n]]   Claude, 2026-12-25 22:28."""
from reproduction_paths import archive as _archive, scratch as _scratch
import os,sys,json,time,csv
for k in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
sys.dont_write_bytecode=True; U=_archive('work/sp7n'); sys.path[:0]=[U,U+"/lib"]; os.chdir(U)
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import selfcheck; selfcheck.ready=lambda *a,**k:None
import cell; cell.ready=lambda *a,**k:None
from cell import N_FRAMES,SCENE,radial,hmm_data
from imaging import Emitters,Spots,combine,detect,emitters,isolated,LAYER_STEP,NONE
from cell import stack
OUT=_scratch('condB/'); TAG=20261225; PHOTONS=json.load(open(U+"/calibration.json"))["photons"]; RING=np.array([1.2,2.]); SH=(N_FRAMES//3,2*N_FRAMES//3); LAGS=(3000,5000,7000)
CONDS={r["id"]:{k:float(v) if k!="id" else v for k,v in r.items()} for r in csv.DictReader(open(os.environ.get("SPT_CONDITION_TABLE", _archive("external/claude_checks_20261223/round1_checks/round2_conditions_B.csv"))))}
def roll(e,s,lay): # the same molecules, s frames later
    fr=(e.frame+s)%N_FRAMES; o=np.argsort(fr,kind="stable"); return Emitters(e.pulse[o],np.r_[0,np.cumsum(np.bincount(fr,minlength=N_FRAMES))].astype(np.int32),e.ids[o]+np.uint64(lay)*np.uint64(1<<44),e.state[o],e.photons[o])
def gates(c):
    if c["gate_over_F95"]<1.5: return (c["gate_um"],)
    f=c["gate_um"]/c["gate_over_F95"]; return (c["gate_um"],f*(2. if c["gate_over_F95"]<1.75 else 1.5))
def field(a):
    lab,rep,fi=a; path=OUT+"%s/s%d_f%02d.npz"%(lab,rep,fi)
    if os.path.exists(path): return 0.
    t0=time.process_time(); c=CONDS[lab]; seed=int(np.random.SeedSequence([7930189,int(lab[1:]),rep,fi,TAG]).generate_state(1,dtype=np.uint64)[0]%np.uint64(2**50)); patch=c["patch_delta"] if c["patches"] else None
    gr=[emitters(N_FRAMES,seed+o,i,PHOTONS*c["brightness_mult"],patch,density=c["density_mult"],condition=c) for i,o in enumerate((0,491))]; b=gr[0]; r1,r2=roll(b,SH[0],1),roll(b,SH[1],2)
    T=dict(base=detect(b,seed)[0],true=detect(combine(gr),seed)[0],one=detect(combine([b,r1]),seed)[0],two=detect(combine([b,r1,r2]),seed)[0],iso1=isolated(b,seed+903)[0]); T["iso2"]=stack([T["iso1"],isolated(gr[1],seed+904)[0]],[0,0])[0]
    G=gates(c); meta=dict(gates=G,dt=SCENE.dt,noise=SCENE.noise,counts={}); o={}
    for name,sp in T.items():
        film=sp.film; meta["counts"][name]=(len(film.xy),2*int(radial(film,RING)[0][0]))
        if name=="base": q=[radial(film,RING,g) for g in LAGS]; meta["late"]=float(sum(x[0][0] for x in q)/sum(x[2] for x in q)*N_FRAMES)
        for gi,g in enumerate(G):
            l=film.truth(g) if name.startswith("iso") else film.links(g,laptrack=True)
            for x in SH[:dict(one=1,two=2).get(name,0)]: l[film.offsets[x-1]:film.offsets[x]]=-1
            y,of=hmm_data(film.paths(l)); o["g%d_%s_y"%(gi,name)]=np.asarray(y,np.float32); o["g%d_%s_o"%(gi,name)]=np.asarray(of,np.uint32)
    meta["cpu"]=time.process_time()-t0; o["meta"]=np.asarray(json.dumps(meta)); os.makedirs(OUT+lab,exist_ok=True); np.savez(path[:-4]+".tmp.npz",**o); os.replace(path[:-4]+".tmp.npz",path); return meta["cpu"]
if __name__=="__main__":
    NP=int(sys.argv[1]); L=list(CONDS); L=L[int(sys.argv[2]):int(sys.argv[3])] if len(sys.argv)>3 else L; J=[(k,s,f) for k in L for s in range(int(CONDS[k]["seeds"])) for f in range(int(CONDS[k]["fields"]))]; J.sort(key=lambda j:j[1]); t=time.time(); cp=0. # seed 0 of every condition first, so that it can stop at any seed
    if len(sys.argv)>4: J=J[:int(sys.argv[4])]
    print(len(L),"conditions",len(J),"fields",flush=True)
    with ProcessPoolExecutor(NP) as ex:
        for i,x in enumerate(ex.map(field,J,chunksize=2)):
            cp+=x
            if i%500==499: print(i+1,"fields %.0f s, cpu %.0f s"%(time.time()-t,cp),flush=True)
    print("done %.0f s wall, %.0f s cpu"%(time.time()-t,cp))
