"""Three ways of moving that the two-state readout does not know (own D, corral, drift), otherwise as how_dense/scan.py at twice the density. usage: motion.py procs fields. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys
A=sys.argv[:]; sys.argv=["fields.py","1"]; exec(open(_archive('external/claude_checks_20261225/conditions/fields.py')).read().split('if __name__=="__main__":')[0])
OUT=_scratch('condM/'); KIND={"M921":"own","M922":"corral","M923":"drift"}; L_BOX,SPEED,SD_LND=.3,1.,.7
CONDS={k:dict(density_mult=2.,D_free=SCENE.df,k_off=8.8,k_on=1.5,pulse_ms=15.,gate_um=.40,gate_over_F95=9.,brightness_mult=1.,flicker_cv=.3,free_brightness=1.,patches=1.,patch_delta=.15,decay_to=1.,burst_share=0.,burst_sd_um=0.,hidden_pair_share=0.) for k in KIND}
latent0=latent; field0=field; NOW_KIND=[None]
def remake(paths,ids,fr,kind,rng):
    """paths (rows, 5 samples, 2), periodic box [-2, SIDE+2): unwrap each molecule, change its motion about its first position, wrap back."""
    side=SIDE+4; o=np.lexsort((fr,ids)); p=paths[o].copy(); i=ids[o]; f=fr[o]; first=np.r_[True,i[1:]!=i[:-1]]; n=int(ids.max())+1
    d=np.diff(p[:,0],axis=0,prepend=p[:1,0]); d[first]=0; w=np.cumsum(-side*np.rint(d/side),axis=0); s=np.maximum.accumulate(np.where(first,np.arange(len(i)),0)); p+=(w-w[s])[:,None]
    x0=p[s,0]; r=p-x0[:,None]
    if kind=="own": r*=np.exp(.5*SD_LND*rng.standard_normal(n))[i][:,None,None]
    elif kind=="corral": u=rng.random((n,2))[i][:,None]; r=L_BOX*(1-np.abs(np.mod(r/L_BOX+u,2)-1)-u)
    elif kind=="drift": a=rng.uniform(0,2*np.pi,n)[i]; t=(f-f[s])[:,None]*SCENE.dt+np.arange(5)/5*SCENE.pulse; r+=SPEED*t[:,:,None]*np.column_stack((np.cos(a),np.sin(a)))[:,None]
    p=x0[:,None]+r; p-=side*np.floor((p[:,:1]+2)/side); q=np.empty_like(paths); q[o]=p; return q
def latent(seed,row,sc):
    off,paths,ids,st,lev=latent0(seed,row,sc); fr=np.repeat(np.arange(FRAMES),np.diff(off)); return off,remake(paths,ids,fr,NOW_KIND[0],np.random.default_rng(seed+707)),ids,st,lev
def job(a): NOW_KIND[0]=KIND[a[0]]; return field(a)
if __name__=="__main__":
    if A[1]=="check":
        off,paths,ids,st,lev=latent0(12345,CONDS["M921"],scene(CONDS["M921"])); fr=np.repeat(np.arange(FRAMES),np.diff(off)); side=SIDE+4
        for k in(None,"own","corral","drift"):
            q=paths if k is None else remake(paths,ids,fr,k,np.random.default_rng(1)); o=np.lexsort((fr,ids)); p=q[o,0]; i=ids[o]; f=fr[o]
            for lag in(1,4,16,64):
                m=(i[lag:]==i[:-lag])&(f[lag:]-f[:-lag]==lag); d=p[lag:][m]-p[:-lag][m]; d-=side*np.rint(d/side); print(k,"lag",lag,"msd %.5f"%(d**2).sum(1).mean(),"n",m.sum(),end=" | ")
            print("inside box",bool((q[:,0]>=-2-1e-9).all() and (q[:,0]<SIDE+2+1e-9).all()),"longest exposure path %.3f"%np.abs(q[:,1:]-q[:,:1]).max())
    else:
        t=time.time(); J=[(k,0,f) for f in range(int(A[2])) for k in KIND]
        with ProcessPoolExecutor(int(A[1])) as ex: c=sum(ex.map(job,J))
        print("done %.0f s wall, %.0f s cpu"%(time.time()-t,c))
