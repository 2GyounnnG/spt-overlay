"""conditions/read_cond.py for conditions with many tracks: the same program, only the fits of one condition are spread over a pool of processes. usage: read_big.py procs out.csv folder LAB [LAB ...]. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys
A=sys.argv[:]; NPROC=int(A[1]); S=open(_archive('external/claude_checks_20261225/conditions/read_cond.py')).read().split('if __name__=="__main__":')[0]; a="F=FF.Fits(ex)"; assert S.count(a)==1
exec(S.replace(a,"ex=ProcessPoolExecutor(NPROC,mp_context=FF.FK); F=FF.Fits(ex)"))
if __name__=="__main__":
    DIR=A[3]; t=time.time(); rows=[]
    for lab in A[4:]: rows+=cond(lab); print(lab,len(glob.glob(DIR+lab+"/*.npz")),"fields, %.0f s"%(time.time()-t),flush=True)
    ks=list(dict.fromkeys(k for r in rows for k in r)); w=csv.DictWriter(open(A[2],"w",newline=""),ks); w.writeheader(); w.writerows(rows)
