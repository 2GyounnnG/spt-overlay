"""Two other ways of linking on the very films of how_dense S902: greedy (shortest first) and strict (an ambiguous link is dropped). usage: tracker.py procs fields. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys
A=sys.argv[:]; sys.argv=["fields.py","1"]; S=open(_archive('external/claude_checks_20261225/conditions/fields.py')).read().split('if __name__=="__main__":')[0]; a="l=film.links(g,laptrack=True)"; assert S.count(a)==1
exec(S.replace(a,"l=LINK[lab[0]](film,g)")); from scipy.spatial import cKDTree
OUT=_scratch('condT2/'); CONDS={k:dict(density_mult=2.,D_free=SCENE.df,k_off=8.8,k_on=1.5,pulse_ms=15.,gate_um=.40,gate_over_F95=9.,brightness_mult=1.,flicker_cv=.3,free_brightness=1.,patches=1.,patch_delta=.15,decay_to=1.,burst_share=0.,burst_sd_um=0.,hidden_pair_share=0.) for k in("T902","U902")}
def edges(film,g): # all pairs of spots in neighbouring frames within the gate: from, to, distance
    xy=np.asarray(film.xy); fr=np.repeat(np.arange(FRAMES),np.diff(film.offsets)).astype(float); c=np.c_[xy,fr*10.]; e=cKDTree(c+[0,0,10.]).sparse_distance_matrix(cKDTree(c),g,output_type="coo_matrix"); return e.row,e.col,e.data,len(xy)
def greedy(film,g):
    i,j,d,n=edges(film,g); l=np.full(n,-1); used=np.zeros(n,bool); o=np.argsort(d,kind="stable"); i,j=i[o],j[o]
    while len(i): # shortest first = again and again the pairs that are nearest to each other
        r=np.arange(len(i)); fi=np.full(n,len(i)); fj=np.full(n,len(i)); np.minimum.at(fi,i,r); np.minimum.at(fj,j,r); m=(fi[i]==r)&(fj[j]==r); l[i[m]]=j[m]; used[j[m]]=True; k=(l[i]<0)&~used[j]; i,j=i[k],j[k]
    return l.astype(np.int32)
def strict(film,g): i,j,_,n=edges(film,g); l=np.full(n,-1); m=(np.bincount(i,minlength=n)[i]==1)&(np.bincount(j,minlength=n)[j]==1); l[i[m]]=j[m]; return l.astype(np.int32)
LINK=dict(T=greedy,U=strict)
if __name__=="__main__":
    if A[1]=="check": # against the usual linker on a few random spots
        from analysis import Points as P0; rng=np.random.default_rng(1); n=30*FRAMES; f=np.sort(rng.integers(0,FRAMES,n)); z=point_rows(np.c_[rng.uniform(0,18,(n,2)),np.ones(n)],f,np.zeros(n,int),-1,np.zeros(n,int)); t=P0(z,FRAMES); fl=t.film(); L=np.asarray(fl.links(.4,laptrack=True)); fr=np.repeat(np.arange(FRAMES),np.diff(fl.offsets)); xy=np.asarray(fl.xy)
        for k,w in(("laptrack",L),("greedy",greedy(fl,.4)),("strict",strict(fl,.4))): m=w>=0; u=w[m]; print(k,"links",m.sum(),"one frame ahead",bool((fr[u]==fr[m]+1).all()),"no end used twice",len(np.unique(u))==len(u),"longest %.3f"%np.sqrt(((xy[u]-xy[m])**2).sum(1)).max(),"same as laptrack %.4f"%(w==L).mean(),"paths",len(fl.paths(w)[2]),"spots in them",int(fl.paths(w)[2].sum())==len(xy))
    else:
        t=time.time(); J=[(k,0,f) for f in range(int(A[2])) for k in CONDS]
        with ProcessPoolExecutor(int(A[1])) as ex: c=sum(ex.map(field,J))
        print("done %.0f s wall, %.0f s cpu"%(time.time()-t,c))
