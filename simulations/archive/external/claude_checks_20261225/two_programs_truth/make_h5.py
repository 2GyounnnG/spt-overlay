"""Made-up bacteria as crowded as JM190, written like the real films (H5, uint16), for either program. m_X: three stretches, 260 / 160 / 100 molecules, cells hold different numbers (spread .7); i_X: never more than one molecule in a cell. usage: make_h5.py out_dir procs. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys,os,time
A=sys.argv[:]; sys.argv=["x"]; sys.path[:0]=[_archive('external/claude_checks_20261225/rate_scout'),_archive('external/claude_checks_20261225/fix_review'),_archive('external/claude_checks_20261225/cd86_exam')]; os.chdir(_archive('external/claude_checks_20261225/rate_scout'))
import curve_mist as Q; from curve_mist import *; import sim_mist as S1, inspect
sys.path.append(_archive('work/sp10f/mukb/deps')); import tables
O=A[1]; NP=int(A[2]); os.makedirs(O+"/pos",exist_ok=True); Q.CACHE=S1.CACHE=O+"/pos/"; src=inspect.getsource(S1.make_film); a2="c=rng.integers(0,len(C),m);"; assert src.count(a2)==1
exec(src.replace(a2,"wc=np.exp(.7*np.random.default_rng([4444,seed]).standard_normal(len(C)))*(C_IN(C)); c=rng.choice(len(C),m,p=wc/wc.sum());"),S1.__dict__); make_film=S1.make_film; EDGE=38.; C_IN=S1.C_IN=lambda C:np.array([(c[0] if np.ndim(c[0])==0 else c[0][0])<EDGE for c in C])*1.; si=inspect.getsource(Q.iso_film); a3="n=len(C); an="; assert si.count(a3)==1; exec(si.replace(a3,"C=C[C[:,0]<38.]; "+a3),Q.__dict__); iso_film=Q.iso_film # a quarter of the field without cells: the other program measures its noise there
P=dict(P0); P.update(cells=95,D=[.012,.21,1.1],k01=4,k10=6,k12=18,k21=20); L=6000; ST=(0,7000,14000); N=(185,114,71); OFF=2000.+200.*(1-np.arange(H)/H)[:,None] # a weak, smooth, unchanging slope of light, darkest where there are no cells, as real films have; both programs filter it out
def pos(a):
    k,f,s=a; q=Q.CACHE+("f%06d.npz"%(900000+10*f+s) if k=="m" else "i%06d.npz"%(910000+10*f+s))
    if os.path.exists(q): return q
    return make_film((900000+10*f+s,L,dict(P,n=[N[s]]))) if k=="m" else iso_film((910000+10*f+s,L,P))
def shot(a): p,s,b=a; return s,b,np.clip(np.rint(read(p,np.arange(b,b+100))+OFF),0,65535).astype(np.uint16)
if __name__=="__main__":
    t=time.time(); J=[(k,f,s) for k in "mi" for f in range(3) for s in range(3)]
    with ProcessPoolExecutor(min(NP,18),mp_context=FK) as ex: F=dict(zip(J,ex.map(pos,J)))
    print("positions %.0f s"%(time.time()-t),flush=True)
    with ProcessPoolExecutor(NP,mp_context=FK) as ex:
        for k in "mi":
            for f in range(3):
                with tables.open_file(O+"/%s_%s.h5"%(k,"ABC"[f]),"w") as h:
                    d=h.create_carray("/","ImageData",tables.UInt16Atom(),(20000,H,WD),chunkshape=(10,H,WD)); g=h.create_group("/","MetaData"); c=h.create_group(g,"Camera"); c._v_attrs.CycleTime=.005542; c._v_attrs.IntegrationTime=.005067; v=h.create_group(g,"voxelsize"); v._v_attrs.x=.106; v._v_attrs.y=.106; v._v_attrs.units="um"
                    for s,b,x in ex.map(shot,[(F[k,f,s],s,b) for s in range(3) for b in range(0,L,100)]): d[ST[s]+b:ST[s]+b+100]=x
                    for q in((6000,7000),(13000,14000)): d[q[0]:q[1]]=(OFF+np.random.default_rng(f).normal(0,100,(1,H,WD))).astype(np.uint16)
                print(k,f,"%.0f s"%(time.time()-t),flush=True)
