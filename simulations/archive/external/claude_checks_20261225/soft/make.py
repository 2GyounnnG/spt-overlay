"""Tracks with coordinates for trying other people's software: PBP1b-like membrane scene (as sp7m's main scene), gate 0.40 um, new seeds.
Sets: film, film + own copy, really doubled film, every molecule imaged alone (truth). usage: make.py procs fields. Claude, 2026-12-25 22:38."""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys,os
ARG=sys.argv[:]; sys.argv=["fields.py","1"]; exec(open(_archive('external/claude_checks_20261225/conditions/fields.py')).read().split('if __name__=="__main__":')[0])
ROW=dict(id="S",density_mult=1.,D_free=SCENE.df,k_off=8.8,k_on=1.5,pulse_ms=15.,gate_um=.40,gate_over_F95=9.,brightness_mult=1.,flicker_cv=.3,free_brightness=1.,patches=1.,patch_delta=.15,decay_to=1.,burst_share=0.,burst_sd_um=0.,hidden_pair_share=0.); OUT=_scratch('soft/'); G=.40
def one(fi):
    path=OUT+"f%03d.npz"%fi
    if os.path.exists(path): return 0
    t0=time.process_time(); sc=scene(ROW); seed=int(np.random.SeedSequence([SEED,777,fi,TAG]).generate_state(1,dtype=np.uint64)[0]%np.uint64(2**61)); off,paths,ids,st,lev=latent(seed,ROW,sc); flux=brightness(seed+141,ids,CAM["flux"],.3)
    keep=lev[ids]<CUT1; cs=np.r_[0,np.cumsum(keep)]; bo=cs[off]; bp,bf,bi,bs=paths[keep]+PAD*PIXEL,flux[keep],ids[keep],st[keep]; T={k:[] for k in("film","copy","true","alone")}; sh=FRAMES//3
    with camera_for(WIDTH+2*PAD,WIDTH+2*PAD,CAM) as cam, camera_for(15,15,CAM) as iso:
        im,sm=cam.image(),iso.image()
        def shoot(name,p,b,u,s,f): cam.render(np.ascontiguousarray(p),np.ascontiguousarray(b),seed+201,f,im); h=cam.detect(im); T[name].append(crop(annotate(h,f,p,b,u,s,CAM["sigma"]),PAD*PIXEL))
        for f in range(FRAMES):
            sl=slice(off[f],off[f+1]); p,b,u,s=paths[sl],flux[sl],ids[sl],st[sl]; two=lev[u]<CUT2; m=p.mean(1); near=((m>=-PIXEL)&(m<SIDE+PIXEL)).all(1)&(lev[u]<CUT1); h,sel=iso.isolated(p[near],b[near],u[near],seed+302,f,sm); T["alone"].append(crop(point_rows(h,f,u[near][sel],-1,s[near][sel])))
            shoot("true",p[two]+PAD*PIXEL,b[two],u[two],s[two],f); L=[slice(bo[f],bo[f+1]),slice(bo[(f-sh)%FRAMES],bo[(f-sh)%FRAMES+1])]
            for name,k in(("film",1),("copy",2)): shoot(name,*[np.concatenate([z[L[j]]+(0 if q!=2 else j<<40) for j in range(k)]) for q,z in enumerate((bp,bf,bi,bs))],f)
    o={}
    for name,parts in T.items():
        t=Points(expand_parts(parts),FRAMES); film=t.film()
        if name=="alone": film.identity=t.rows["true_id"].astype(np.uint64); l=film.truth(G)
        else:
            l=film.links(G,laptrack=True)
            if name=="copy": l=trim(film,l,sh)
        starts=np.ones(len(film.xy),bool); starts[l[l>=0]]=False; order=[]; of=[0]
        for a in np.flatnonzero(starts):
            q=[a]
            while l[q[-1]]>=0: q.append(l[q[-1]])
            order+=q; of.append(len(order))
        order=np.array(order,int); o[name+"_xy"]=film.xy[order].astype(np.float32); o[name+"_frame"]=t.rows["frame"][order].astype(np.int32); o[name+"_off"]=np.array(of,np.int64); o[name+"_n"]=np.array([len(t.rows),2*int(pair_counts(film,RING)[0][0])])
    np.savez(path[:-4]+".tmp.npz",**o); os.replace(path[:-4]+".tmp.npz",path); return time.process_time()-t0
if __name__=="__main__":
    os.makedirs(OUT,exist_ok=True); t=time.time()
    with ProcessPoolExecutor(int(ARG[1])) as ex: c=sum(ex.map(one,range(int(ARG[2]))))
    print("done %.0f s, cpu %.0f s"%(time.time()-t,c))
