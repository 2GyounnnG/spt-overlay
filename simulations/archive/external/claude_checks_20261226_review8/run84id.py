"""Condition A084 of the 150, run again from its seeds: besides film, film + copy, twice the molecules and every molecule alone, also the crowded film's own spots linked by who they really are (brightest molecule of a spot; false spots stay single). FLUX divides the brightness: 1 as it is, 2**.5 and 2 stand for a film padded to two and to four layers of noise with the threshold raised in step. usage: run84id.py outdir flux_divisor [id]. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys,os
A=sys.argv[:]; sys.argv=["fields.py","1"]; R0=_archive('')
src=open(R0+"external/claude_checks_20261225/conditions/fields.py").read().split('if __name__=="__main__":')[0]
a='            y,of=hmm_data(film.paths(l)); o["g%d_%s_y"%(gi,name)]=y.astype(np.float32); o["g%d_%s_o"%(gi,name)]=of.astype(np.uint32)'; assert a in src
src=src.replace(a,a+"""
            meta.setdefault("false",{})[name]=int((t.rows["true_id"]==NO_ID).sum())
            if name in("base","one"):
                i=t.rows["true_id"].astype(np.int64).copy(); z=i==NO_ID; i[z]=(1<<62)+np.arange(z.sum()); film.identity=i.astype(np.uint64); l=film.truth(g); y,of=hmm_data(film.paths(l)); o["g%d_%sid_y"%(gi,name)]=y.astype(np.float32); o["g%d_%sid_o"%(gi,name)]=of.astype(np.uint32); meta["counts"][name+"id"]=meta["counts"][name]
""")
exec(src); from generate import NO_ID
OUT=A[1].rstrip("/")+"/"; CONDS["A084"]["brightness_mult"]/=float(A[2])
if __name__=="__main__":
    t=time.time(); J=[("A084",s,f) for s in range(int(CONDS["A084"]["seeds"])) for f in range(int(CONDS["A084"]["fields"]))]
    with ProcessPoolExecutor(1) as ex:
        for x,j in zip(ex.map(field,J),J): print(j,"%.0f s cpu"%x,"%.0f s"%(time.time()-t),flush=True)
    print("done %.0f s wall"%(time.time()-t))
