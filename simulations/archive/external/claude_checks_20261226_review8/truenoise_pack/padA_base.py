"""What padding with noise does, and a way round it. Nine of the 100 membrane-like conditions, chosen before looking: those with at most 24 fields, sorted by brightness, evenly spaced. Same molecules as in conditions/fields.py, new noise.
Kept for every field: the film as recorded (one layer of noise), the film padded to two layers, the film with its own copy (two layers), and every molecule alone at one and at two layers.
Two layers: noise 2**.5 larger, threshold raised in step, which is the same as brightness and shot-noise gain divided by 2**.5.
usage: pad_fields.py outdir seconds [ids...]: goes on where it stopped, no new field after so many seconds. Claude, 2026-12-26."""
import sys,os
A=sys.argv[:]; sys.argv=["fields.py","1"]; R0=os.environ["SPT_ROOT"]+"/"
src=open(R0+"external/claude_checks_20261225/conditions/fields.py").read().split('if __name__=="__main__":')[0]
exec(src); OUT=A[1].rstrip("/")+"/"; Q=2**.5; CAM2=dict(CAM,gain_adu=CAM["gain_adu"]/Q)
_c=[k for k,r in CONDS.items() if r["fields"]*r["seeds"]<=24]; _c.sort(key=lambda k:CONDS[k]["brightness_mult"]); IDS=[_c[int(round(i))] for i in np.linspace(0,len(_c)-1,9)]
def pfield(a):
    lab,rep,fi=a; path=OUT+"%s/s%d_f%02d.npz"%(lab,rep,fi)
    if os.path.exists(path) or time.time()>STOP: return 0.
    t0=time.process_time(); row=CONDS[lab]; sc=scene(row); seed=int(np.random.SeedSequence([SEED,int(lab[1:]),rep,fi,TAG]).generate_state(1,dtype=np.uint64)[0]%np.uint64(2**61))
    off,paths,ids,st,lev=latent(seed,row,sc); flux=brightness(seed+141,ids,CAM["flux"]*row["brightness_mult"],row["flicker_cv"]); flux[st==1]*=row["free_brightness"]
    keep=lev[ids]<CUT1; cs=np.r_[0,np.cumsum(keep)]; bo=cs[off]; bp,bf,bi,bs=paths[keep]+PAD*PIXEL,flux[keep],ids[keep],st[keep]; NM=("rec","pad","over","iso_rec","iso_pad"); T={k:[] for k in NM}
    with camera_for(WIDTH+2*PAD,WIDTH+2*PAD,CAM) as c1, camera_for(WIDTH+2*PAD,WIDTH+2*PAD,CAM2) as c2, camera_for(15,15,CAM) as i1, camera_for(15,15,CAM2) as i2:
        im,sm=c1.image(),i1.image()
        for f in range(FRAMES):
            s=slice(bo[f],bo[f+1]); g=(f-SH[0])%FRAMES; o=slice(bo[g],bo[g+1]); m=bp[s].mean(1); near=((m>=(PAD-1)*PIXEL)&(m<SIDE+(PAD+1)*PIXEL)).all(1)
            for name,cam,q,sd in(("iso_rec",i1,1.,302),("iso_pad",i2,Q,303)): h,sel=cam.isolated(bp[s][near]-PAD*PIXEL,bf[s][near]/q,bi[s][near],seed+sd,f,sm); T[name].append(crop(point_rows(h,f,bi[s][near][sel],-1,bs[s][near][sel])))
            for name,cam,q,sd,L in(("rec",c1,1.,201,(s,)),("pad",c2,Q,203,(s,)),("over",c2,Q,203,(s,o))): cam.render(np.ascontiguousarray(np.concatenate([bp[x] for x in L])),np.ascontiguousarray(np.concatenate([bf[x] for x in L])/q),seed+sd,f,im); T[name].append(crop(point_rows(cam.detect(im),f,-1,-1,-1),PAD*PIXEL))
    o={}; G=gates(row); meta=dict(gates=G,counts={})
    for name,parts in T.items():
        t=Points(expand_parts(parts),FRAMES); film=t.film(); meta["counts"][name]=[len(t.rows)]+[2*int(pair_counts(film,np.array(e))[0][0]) for e in([.8,2.],*[[0.,2*g] for g in G])]
        for gi,g in enumerate(G):
            if name.startswith("iso"): film.identity=t.rows["true_id"].astype(np.uint64); l=film.truth(g)
            else:
                l=film.links(g,laptrack=True)
                if name=="over": l=trim(film,l,SH[0])
            y,of=hmm_data(film.paths(l)); o["g%d_%s_y"%(gi,name)]=y.astype(np.float32); o["g%d_%s_o"%(gi,name)]=of.astype(np.uint32)
    meta["cpu"]=time.process_time()-t0; o["meta"]=np.asarray(json.dumps(meta)); os.makedirs(OUT+lab,exist_ok=True); np.savez(path[:-4]+".tmp.npz",**o); os.replace(path[:-4]+".tmp.npz",path); return meta["cpu"]
if __name__=="__main__":
    t=time.time(); STOP=t+float(A[2]); L=A[3:] or IDS; print([(k,CONDS[k]["brightness_mult"],int(CONDS[k]["seeds"]*CONDS[k]["fields"])) for k in L]); J=[(k,s,f) for k in L for s in range(int(CONDS[k]["seeds"])) for f in range(int(CONDS[k]["fields"]))]; J=[j for j in J if not os.path.exists(OUT+"%s/s%d_f%02d.npz"%j)]; print(len(J),"fields to do",flush=True)
    with ProcessPoolExecutor(NP,mp_context=__import__("multiprocessing").get_context("fork")) as ex: c=list(ex.map(pfield,J))
    print("done %.0f s, %d fields, %.0f s of processor time each"%(time.time()-t,sum(x>0 for x in c),np.mean([x for x in c if x>0]) if any(c) else 0))
