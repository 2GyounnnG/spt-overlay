"""The 150 random conditions made once more from the same seeds (conditions/fields.py, fields_B.py, unchanged up to the links; loading them without their tail follows sp11a's acquire.py), keeping only film, film + own copy and every molecule alone, and counting neighbours in the same frame within several radii (1, 1.5, 2, 3 times each gate; .8, 1.2, 2 um), also in the film shifted in time. Steps are kept as sp11a kept them (16 bits of the squared step).
usage: regen.py A|B procs [ids...]. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import os,sys,json,time,ast,ctypes as ct,glob
for k in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
sys.dont_write_bytecode=True
import numpy as np
from concurrent.futures import ProcessPoolExecutor
HERE=_archive('external/claude_checks_20261225/axis/'); CO=_archive('external/claude_checks_20261225/conditions/'); SP=_archive('work/sp11a/'); OUTR=_scratch('axis150/')
L1=ct.CDLL(HERE+"near.so"); L2=ct.CDLL(SP+"kernels.so"); P,I,D=ct.c_void_p,ct.c_int,ct.c_double; L1.near.argtypes=[P,P,I,I,I,I,P,P]; L1.near.restype=None; L2.pack.argtypes=[P,P,I,D,P]; L2.pack.restype=I
MUL=(1.,1.5,2.,3.)
def radii(G): return np.array([m*g for g in G for m in MUL]+[.8,1.2,2.])
def cnt(film,R,shift=0,wrap=False): xy=np.ascontiguousarray(film.xy,np.float64); of=np.ascontiguousarray(film.offsets,np.int32); o=np.zeros(len(R)+1,np.uint64); L1.near(xy.ctypes.data,of.ctypes.data,len(of)-1,shift,wrap,len(R),R.ctypes.data,o.ctypes.data); return o.astype(np.int64)
def packed(film,l,g): xy=np.ascontiguousarray(film.xy,np.float64); l=np.ascontiguousarray(l,np.int32); r=np.empty(len(l),np.uint16); n=L2.pack(xy.ctypes.data,l.ctypes.data,len(l),g,r.ctypes.data); return r[:n]
def save(o,name,film,G,SH,LAGS):
    if name.startswith("iso"): return
    R=radii(G); o[name+"_c"]=cnt(film,R)
    if name=="base": o["roll_c"]=cnt(film,R,SH[0],True); o["late_c"]=np.array([cnt(film,R,x) for x in LAGS])
def finish(path,o,meta,SCENE,t0): meta.update(cpu=time.process_time()-t0,dt=SCENE.dt,noise=SCENE.noise); o["meta"]=np.asarray(json.dumps(meta)); os.makedirs(os.path.dirname(path),exist_ok=True); np.savez(path+".tmp.npz",**o); os.replace(path+".tmp.npz",path); return meta["cpu"]
def load(fam):
    s=open(CO+("fields_B.py" if fam=="B" else "fields.py")).read().split('if __name__=="__main__":')[0]
    def r(a,b):
        nonlocal s
        assert s.count(a)==1,(s.count(a),a[:70]); s=s.replace(a,b)
    if fam=="A":
        r("from analysis import Points",""); r("from readouts import hmm_data",""); r("from point_operations import pair_counts",""); r('annotate(h,f,p,b,u,s,CAM["sigma"])',"point_rows(h,f,-1,-1,-1)")
        r('(("base",1),("one",2),("two",3)): shoot','(("base",1),("one",2)): shoot'); r('shoot("true",p[two]+PAD*PIXEL,b[two],u[two],s[two],f); L=','L='); r("for name,parts in T.items():","for name,parts in ((k,T[k]) for k in('base','one','iso1')):")
        r('film=t.film(); meta["counts"][name]=(len(t.rows),2*int(pair_counts(film,RING)[0][0]))','film=t.film(); save(o,name,film,G,SH,LAGS)')
    else:
        r("from cell import N_FRAMES,SCENE,radial,hmm_data","from cell import N_FRAMES,SCENE"); r("true=detect(combine(gr),seed)[0],",""); r("two=detect(combine([b,r1,r2]),seed)[0],",""); r('; T["iso2"]=stack([T["iso1"],isolated(gr[1],seed+904)[0]],[0,0])[0]',""); r('film=sp.film; meta["counts"][name]=(len(film.xy),2*int(radial(film,RING)[0][0]))','film=sp.film; save(o,name,film,G,SH,LAGS)')
    s="\n".join(x for x in s.splitlines() if 'meta["late"]=' not in x); i=s.index("y,of=hmm_data("); j=s.index("\n",i); s=s[:i]+'o["g%d_%s"%(gi,name)]=packed(film,l,g)'+s[j:]; i=s.index('    meta["cpu"]='); s=s[:i]+"    return finish(path,o,meta,SCENE,t0)\n"
    if fam=="B":
        U=_archive('work/sp7n'); sys.path[:0]=[U,U+"/lib"]; os.chdir(U); import imaging,selfcheck; from types import ModuleType
        selfcheck.ready=lambda *a,**k:None; m=ModuleType("cell"); m.__dict__.update(np=np,SCENE=imaging.SCENE,LAYER_STEP=imaging.LAYER_STEP,NONE=imaging.NONE,Spots=imaging.Spots,Film=imaging.Film); t=ast.parse(open(U+"/cell.py").read()); t.body=[n for n in t.body if (isinstance(n,ast.FunctionDef) and n.name=="stack") or (isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=="N_FRAMES" for x in n.targets))]; exec(compile(t,"cell.py","exec"),m.__dict__); sys.modules["cell"]=m; Points=None
    else:
        U=_archive('work/sp7m'); sys.path[:0]=[U,U+"/lib"]; from twin import Film
        class Points:
            def __init__(self,rows,frames): self.rows,self.frames=rows,frames
            def film(self): r=self.rows; return Film(np.column_stack((r["x_um"],r["y_um"])),np.r_[0,np.cumsum(np.bincount(r["frame"],minlength=self.frames))].astype(np.int32),r["true_id"].astype(np.uint64),r["state"].astype(np.uint8),NS["SIDE"],False)
    global NS; NS=dict(globals(),Points=Points); exec(compile(s,CO+"fields_"+fam,"exec"),NS); NS["OUT"]=OUTR+fam+"/"; return NS
def run(a):
    try: return NS["field"](a)
    except Exception as e: import traceback; print(a,traceback.format_exc()[-600:],flush=True); return -1.
if __name__=="__main__":
    fam,NP=sys.argv[1],int(sys.argv[2]); load(fam); C=NS["CONDS"]; ids=sys.argv[3:] or list(C); lim=int(os.environ.get("LIM","0")); J=[(k,s,f) for k in ids for s in range(int(C[k]["seeds"])) for f in range(int(C[k]["fields"]))]; J=J[:lim] if lim else J; t=time.time(); c=0.; bad=0; print(fam,len(ids),"conditions",len(J),"fields",flush=True)
    with ProcessPoolExecutor(NP) as ex:
        for i,x in enumerate(ex.map(run,J)):
            c+=max(x,0); bad+=x<0
            if i%200==199: print(i+1,"fields %.0f s, cpu %.0f s, failed %d"%(time.time()-t,c,bad),flush=True)
    print("done %s %.0f s, cpu %.0f s, failed %d"%(fam,time.time()-t,c,bad))
