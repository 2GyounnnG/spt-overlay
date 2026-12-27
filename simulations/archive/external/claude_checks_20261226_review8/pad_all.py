"""pad_fields.py and pad_read.py over all 100 membrane-like conditions, a few at a time: films made, read, thrown away (seeds remake them). Goes on where it stopped. usage: pad_all.py seconds. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys,os,time,csv,glob
T0=time.time(); LIM=float(sys.argv[1]); HERE=os.path.dirname(os.path.abspath(__file__)); D=_scratch('pad100'); CSV=HERE+"/pad100.csv"; os.makedirs(D,exist_ok=True)
a=sys.argv; sys.argv=["pad_fields.py",D,"100000"]; exec(open(HERE+"/pad_fields.py").read().split('if __name__=="__main__":\n    t=time.time(); STOP')[0]); STOP=T0+LIM
sys.argv=["pad_read.py",D,CSV]; RD_=open(HERE+"/pad_read.py").read().split('if __name__=="__main__":')[0]; NSR={"__name__":"reader"}; exec(compile(RD_,"pad_read","exec"),NSR); readone=NSR["cond"]
def job(a): return pfield(a) if a[0]!="READ" else readone(a[1:])
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED; import multiprocessing as mp
    have={r["id"] for r in csv.DictReader(open(CSV))} if os.path.exists(CSV) else set(); todo=[k for k in CONDS if k not in have]; rows=[]; left={}; F={}
    files=lambda k:[(k,s,f) for s in range(int(CONDS[k]["seeds"])) for f in range(int(CONDS[k]["fields"]))]
    with ProcessPoolExecutor(1,mp_context=mp.get_context("fork")) as ex:
        q=[]; it=iter(todo)
        def more():
            while len(q)+sum(1 for x in F)<12 and time.time()<STOP:
                try: k=next(it)
                except StopIteration: return
                J=[j for j in files(k) if not os.path.exists(OUT+"%s/s%d_f%02d.npz"%j)]; left[k]=len(J)
                if not J: F[ex.submit(job,("READ",D,k))]=("R",k)
                q.extend(J)
        while True:
            more()
            while q and len(F)<8 and time.time()<STOP: j=q.pop(0); F[ex.submit(job,j)]=("F",j[0])
            if not F: break
            done,_=wait(F,return_when=FIRST_COMPLETED)
            for f in done:
                w,k=F.pop(f); r=f.result()
                if w=="F":
                    left[k]-=1
                    if left[k]==0 and len(glob.glob(OUT+k+"/s?_f??.npz"))==len(files(k)) and time.time()<STOP+8: F[ex.submit(job,("READ",D,k))]=("R",k)
                else:
                    new=not os.path.exists(CSV); w_=csv.DictWriter(open(CSV,"a",newline=""),list(r[0])); new and w_.writeheader(); w_.writerows(r); have.add(k)
                    for x in glob.glob(OUT+k+"/*"): os.remove(x)
            if time.time()>=STOP and not any(v[0]=="R" for v in F.values()) and not F: break
    print("%d of 100 conditions done, %.0f s"%(len(have),time.time()-T0))
