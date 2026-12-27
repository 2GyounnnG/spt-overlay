"""The 100 membrane-like conditions with padded noise once more, the noise built as in a real movie (see draws2.py): overlay = two frames of the movie as recorded, padded = the recorded frame plus new noise. Molecules, seeds and light as in ../pad_fields.py; the movie as recorded is identical to the one there.
Read by read5.py. usage: padA.py seconds. Goes on where it stopped; movies are thrown away once read. Claude, 2026-12-26 23:5x."""
import os; NP=int(os.environ.get("SPT_NP","1"))
import sys,os,time
T0=time.time(); LIM=float(sys.argv[1]); HERE=os.path.dirname(os.path.abspath(__file__))+"/"; D=os.environ["SPT_TMP"]+"/padA"; CSV=HERE+"padA.csv"; os.makedirs(D,exist_ok=True); STOP=T0+LIM
sys.argv=["pad_fields.py",D,"100000"]; __file__=HERE+"padA_base.py"; exec(open(HERE+"padA_base.py").read().split("def pfield(a):")[0]); W2=np.float32(2**-.5); BG=np.float32(CAM["background"])
def pfield(a):
    lab,rep,fi=a; path=OUT+"%s/s%d_f%02d.npz"%(lab,rep,fi)
    if os.path.exists(path) or time.time()>STOP: return 0.
    t0=time.process_time(); row=CONDS[lab]; sc=scene(row); seed=int(np.random.SeedSequence([SEED,int(lab[1:]),rep,fi,TAG]).generate_state(1,dtype=np.uint64)[0]%np.uint64(2**61))
    off,paths,ids,st,lev=latent(seed,row,sc); flux=brightness(seed+141,ids,CAM["flux"]*row["brightness_mult"],row["flicker_cv"]); flux[st==1]*=row["free_brightness"]
    keep=lev[ids]<CUT1; cs=np.r_[0,np.cumsum(keep)]; bo=cs[off]; bp,bf,bi,bs=np.ascontiguousarray(paths[keep]+PAD*PIXEL),np.ascontiguousarray(flux[keep]),ids[keep],st[keep]; NM=("rec","pad","over","iso_rec","iso_pad"); T={k:[] for k in NM}; n=WIDTH+2*PAD
    r=np.float32((1+CAM["gain_adu"]*bf.sum()/FRAMES/n**2/CAM["noise"]**2)**.5); no,nf=np.zeros((1,bp.shape[1],2)),np.zeros(1)
    with camera_for(n,n,CAM) as c1, camera_for(15,15,CAM) as i1, camera_for(15,15,CAM2) as i2:
        A_,B_,X=[c1.image() for _ in range(3)]; sm=i1.image()
        def see(k,im,f): T[k].append(crop(point_rows(c1.detect(im),f,-1,-1,-1),PAD*PIXEL))
        for f in range(FRAMES):
            s=slice(bo[f],bo[f+1]); g=(f-SH[0])%FRAMES; o=slice(bo[g],bo[g+1]); m=bp[s].mean(1); near=((m>=(PAD-1)*PIXEL)&(m<SIDE+(PAD+1)*PIXEL)).all(1)
            for name,cam,q,sd in(("iso_rec",i1,1.,302),("iso_pad",i2,Q,303)): h,sel=cam.isolated(bp[s][near]-PAD*PIXEL,bf[s][near]/q,bi[s][near],seed+sd,f,sm); T[name].append(crop(point_rows(h,f,bi[s][near][sel],-1,bs[s][near][sel])))
            c1.render(bp[s],bf[s],seed+201,f,A_); see("rec",A_,f); c1.render(bp[o],bf[o],seed+201,g,B_); np.add(A_,B_,out=X); X-=2*BG; X*=W2; X+=BG; see("over",X,f)
            c1.render(no,nf,seed+205,f,B_); B_-=BG; B_*=r; np.add(A_,B_,out=X); X-=BG; X*=W2; X+=BG; see("pad",X,f)
    o={}; G=gates(row); meta=dict(gates=G,counts={},dt=.025,noise=.019)
    for name,parts in T.items():
        t=Points(expand_parts(parts),FRAMES); film=t.film(); meta["counts"][name]=[len(t.rows)]+[2*int(pair_counts(film,np.array([0.,x]))[0][0]) for g in G for x in(2*g,min(2*g,.8))]
        for gi,g in enumerate(G):
            if name.startswith("iso"): film.identity=t.rows["true_id"].astype(np.uint64); l=film.truth(g)
            else:
                l=film.links(g,laptrack=True)
                if name=="over": l=trim(film,l,SH[0])
            y,of=hmm_data(film.paths(l)); o["g%d_%s_y"%(gi,name)]=y.astype(np.float32); o["g%d_%s_o"%(gi,name)]=of.astype(np.uint32)
    meta["cpu"]=time.process_time()-t0; o["meta"]=np.asarray(json.dumps(meta)); os.makedirs(OUT+lab,exist_ok=True); np.savez(path[:-4]+".tmp.npz",**o); os.replace(path[:-4]+".tmp.npz",path); return meta["cpu"]
exec(open(HERE+"read5.py").read())
if __name__=="__main__": drive(100)
