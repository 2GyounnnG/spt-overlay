"""Exam 4: width of the filtered noise in every kind of image, against each other, where there are no cells: all blocks, every 24th frame. Usage: check4.py films.json procs out.json. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys; FJ,NPR,OU=sys.argv[1],int(sys.argv[2]),sys.argv[3]; sys.argv=["bact.py",FJ,_scratch('jm190/none'),"check",str(NPR)]
s=open(_archive('external/claude_checks_20261225/bact/bact.py')).read().rsplit('\nif __name__=="__main__":',1)[0]; a="np.arange(b*B+5,b*B+B-5,12)"; assert s.count(a)==1; exec(s.replace(a,"np.arange(b*B+5,b*B+B-5,24)"))
if __name__=="__main__":
    t=time.time(); [free_mask(p) for r in REP for p in r["films"]]
    with ProcessPoolExecutor(12,mp_context=FK) as ex: ENV=dict(enumerate(ex.map(setupj,JOB)))
    with ProcessPoolExecutor(NPR,mp_context=FK) as ex: O=list(ex.map(checkj,[(n,b) for b in range(L//B) for n in range(len(JOB))]))
    res={}
    for kind,ks in(("time",("A","B","S","AA","BB","SS")),("field",("A","B","S","AA","BB"))):
        o=[x for x in O if JOB[x[0]][0]==kind and all(np.isfinite(x[1][k]) for k in ks)]; r=np.array([[x[1][k] for k in ks] for x in o])**.5; r/=r.mean(1,keepdims=True); m=r.mean(0); D=r[:,:,None]-r[:,None,:]; md=D.mean(0); se=2*D.std(0,ddof=1)/len(r)**.5; i,j=np.unravel_index(np.abs(md).argmax(),md.shape); res[kind]=dict(kinds=ks,width=m.tolist(),largest=float(abs(md[i,j])),largest_err=float(se[i,j]),pair=[ks[i],ks[j]],blocks=len(o)); print(kind,"%d blocks  "%len(o)+"  ".join("%s %.4f"%(k,x) for k,x in zip(ks,m))+"  | largest difference %s-%s %.2f%%±%.2f"%(ks[i],ks[j],100*abs(md[i,j]),100*se[i,j]),flush=True)
    json.dump(res,open(OU,"w")); print("%.0f s"%(time.time()-t))
