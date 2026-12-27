"""Opened cells, whole films: neighbours per spot (0.8-2 um) of every cell alone, first and last third too; spots of alone/iso.py (same detection as exam3.py enter). Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import numpy as np
from scipy.spatial import cKDTree
for c in("S51","S52","E1","E2","E3","F1","F2","F3"):
    n=[];p=[]
    for q in(1,2):
        for b in range(63):
            z=np.load(_scratch('iso/spots/%s_%d_%02d.npz')%(c,q,b)); k=z["film0_n"]; X=np.split(z["film0_xy"].astype(float),np.cumsum(k)[:-1]); a=s=0
            for x in X[::5]:
                if len(x)>1: t=cKDTree(x); a+=2*(len(t.query_pairs(2.))-len(t.query_pairs(.8)))
                s+=len(x)
            n.append(a); p.append(s)
    n=np.array(n,float).reshape(2,63); p=np.array(p,float).reshape(2,63); f=lambda s: n[:,s].sum()/p[:,s].sum()
    print("%s neighbours per spot, whole film %.2f; first ninth %.2f, first third %.2f, last third %.2f; spots per frame %.0f"%(c,f(slice(None)),f(slice(0,7)),f(slice(0,21)),f(slice(42,63)),p.sum()/(126*100)))
