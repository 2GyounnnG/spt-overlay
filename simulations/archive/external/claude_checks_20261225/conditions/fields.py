"""One simulated field of a random condition (table A, PBP1b-like), new seeds: film, truly doubled film, film + own copy, film + two own copies, and every molecule imaged alone (truth).
Light of the molecules is added, one camera noise, then detection and linking as in sp7m. Claude, 2026-12-25 22:26. usage: fields.py procs [first last]"""
from reproduction_paths import archive as _archive, scratch as _scratch
import os,sys,json,time,csv
for k in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
sys.dont_write_bytecode=True; ROOT=_archive(''); U=ROOT+"work/sp7m"; sys.path[:0]=[U,U+"/lib"]
import numpy as np
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import imaging; imaging.power_check=lambda:None
import generate as gen; gen.power_check=lambda:None
from generate import FRAMES,SCENE,SEED,SIDE,WIDTH,brightness,expand_parts,simulate,annotate,point_rows
from imaging import PIXEL,camera_for
from analysis import Points
from point_operations import pair_counts
from readouts import hmm_data
from main_fields import PAD,DENSITY_MULTIPLIER,crop
OUT=_scratch('cond/'); TAG=20261225; CUT1,CUT2=1/3,2/3; SH=(FRAMES//3,2*FRAMES//3); RING=np.array([.8,2.]); LAGS=(127,193,257,331); CAM=json.load(open(U+"/camera.json"))
CONDS={r["id"]:{k:float(v) if k!="id" else v for k,v in r.items()} for r in csv.DictReader(open(os.environ.get("SPT_CONDITION_TABLE", ROOT+"external/claude_checks_20261223/round1_checks/round2_conditions_A.csv")))}
def scene(row): on,off=row["k_on"],row["k_off"]; return replace(SCENE,df=row["D_free"],koff=off,fraction=on/(on+off),pulse=row["pulse_ms"]/1000)
def latent(seed,row,sc): # as sp7m/round2_fields.random_latent
    hid=row["hidden_pair_share"]; dens=SCENE.density*3*DENSITY_MULTIPLIER*row["density_mult"]*(1-hid/2); patch=row["patch_delta"] if row["patches"] else None
    off,paths,ids,st=simulate(FRAMES,seed,dens,patch,scene=sc,cohorts=(row["decay_to"],row["burst_share"],row["burst_sd_um"])); fr=np.repeat(np.arange(FRAMES),np.diff(off)); n=int(ids.max())+1; lev=np.random.default_rng(seed+139).random(n); rng=np.random.default_rng(seed+499)
    if hid:
        pair=rng.random(n)[ids]<hid/(2-hid); ang=rng.uniform(0,2*np.pi,n); d=.06*np.column_stack((np.cos(ang),np.sin(ang))); paths=np.concatenate((paths,paths[pair]+d[ids[pair],None,:])); lev=np.r_[lev,lev]; ids,st,fr=np.r_[ids,ids[pair]+n],np.r_[st,st[pair]],np.r_[fr,fr[pair]]; o=np.argsort(fr,kind="stable"); paths,ids,st,fr=paths[o],ids[o],st[o],fr[o]
    return np.r_[0,np.cumsum(np.bincount(fr,minlength=FRAMES))],paths,ids,st,lev
def gates(row): g=row["gate_um"]; a=.40 if g<=.35 else .30; return (g,a) if a>=1.2*g/row["gate_over_F95"] else (g,)
# The archive cuts outgoing links on both sides of the seam.
def trim(film,l,seam): l[film.offsets[seam-1]:film.offsets[seam]]=-1; l[film.offsets[seam]:film.offsets[seam+1]]=-1; return l
def field(a):
    lab,rep,fi=a; path=OUT+"%s/s%d_f%02d.npz"%(lab,rep,fi)
    if os.path.exists(path): return 0.
    t0=time.process_time(); row=CONDS[lab]; sc=scene(row); seed=int(np.random.SeedSequence([SEED,int(lab[1:]),rep,fi,TAG]).generate_state(1,dtype=np.uint64)[0]%np.uint64(2**61))
    off,paths,ids,st,lev=latent(seed,row,sc); flux=brightness(seed+141,ids,CAM["flux"]*row["brightness_mult"],row["flicker_cv"]); flux[st==1]*=row["free_brightness"]
    keep=lev[ids]<CUT1; cs=np.r_[0,np.cumsum(keep)]; bo=cs[off]; bp,bf,bi,bs=paths[keep]+PAD*PIXEL,flux[keep],ids[keep],st[keep]; T={k:[] for k in("base","true","one","two","iso1","iso2")}
    with camera_for(WIDTH+2*PAD,WIDTH+2*PAD,CAM) as cam, camera_for(15,15,CAM) as iso:
        im,sm=cam.image(),iso.image()
        def shoot(name,p,b,u,s,f): cam.render(np.ascontiguousarray(p),np.ascontiguousarray(b),seed+201,f,im); h=cam.detect(im); T[name].append(crop(annotate(h,f,p,b,u,s,CAM["sigma"]),PAD*PIXEL))
        for f in range(FRAMES):
            sl=slice(off[f],off[f+1]); p,b,u,s=paths[sl],flux[sl],ids[sl],st[sl]; two=lev[u]<CUT2; m=p.mean(1); near=((m>=-PIXEL)&(m<SIDE+PIXEL)).all(1)&two
            h,sel=iso.isolated(p[near],b[near],u[near],seed+302,f,sm); th=crop(point_rows(h,f,u[near][sel],-1,s[near][sel])); T["iso2"].append(th); T["iso1"].append(th[lev[th["true_id"]]<CUT1])
            shoot("true",p[two]+PAD*PIXEL,b[two],u[two],s[two],f); L=[slice(bo[f],bo[f+1])]+[slice(bo[(f-x)%FRAMES],bo[(f-x)%FRAMES+1]) for x in SH]
            for name,k in(("base",1),("one",2),("two",3)): shoot(name,*[np.concatenate([z[L[j]]+(0 if q!=2 else j<<40) for j in range(k)]) for q,z in enumerate((bp,bf,bi,bs))],f)
    o={}; G=gates(row); meta=dict(gates=G,cpu=0.,counts={})
    for name,parts in T.items():
        t=Points(expand_parts(parts),FRAMES); film=t.film(); meta["counts"][name]=(len(t.rows),2*int(pair_counts(film,RING)[0][0]))
        if name=="base": meta["late"]=sum(int(pair_counts(film,RING,g)[0][0]) for g in LAGS)/sum(FRAMES-g for g in LAGS)*FRAMES
        for gi,g in enumerate(G):
            if name.startswith("iso"): film.identity=t.rows["true_id"].astype(np.uint64); l=film.truth(g)
            else:
                l=film.links(g,laptrack=True)
                for x in SH[:("base","one","two").index(name) if name!="true" else 0]: l=trim(film,l,x)
            y,of=hmm_data(film.paths(l)); o["g%d_%s_y"%(gi,name)]=y.astype(np.float32); o["g%d_%s_o"%(gi,name)]=of.astype(np.uint32)
    meta["cpu"]=time.process_time()-t0; o["meta"]=np.asarray(json.dumps(meta)); os.makedirs(OUT+lab,exist_ok=True); np.savez(path[:-4]+".tmp.npz",**o); os.replace(path[:-4]+".tmp.npz",path); return meta["cpu"]
if __name__=="__main__":
    NP=int(sys.argv[1]); L=list(CONDS); L=L[int(sys.argv[2]):int(sys.argv[3])] if len(sys.argv)>3 else L; J=[(k,s,f) for k in L for s in range(int(CONDS[k]["seeds"])) for f in range(int(CONDS[k]["fields"]))]; t=time.time(); c=0.
    if len(sys.argv)>4: J=J[:int(sys.argv[4])]
    print(len(L),"conditions",len(J),"fields",flush=True)
    with ProcessPoolExecutor(NP) as ex:
        for i,x in enumerate(ex.map(field,J)):
            c+=x
            if i%200==199: print(i+1,"fields %.0f s, cpu %.0f s"%(time.time()-t,c),flush=True)
    print("done %.0f s wall, %.0f s cpu"%(time.time()-t,c))
