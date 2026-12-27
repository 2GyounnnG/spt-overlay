"""One independent scene (PBP1b-like), density 1 to 8 times: the same program as conditions/fields.py, only the condition table is replaced. usage: scan.py procs fields. Claude, 2026-12-26."""
from reproduction_paths import archive as _archive, scratch as _scratch
import sys
A=sys.argv[:]; sys.argv=["fields.py","1"]; exec(open(_archive('external/claude_checks_20261225/conditions/fields.py')).read().split('if __name__=="__main__":')[0])
OUT=_scratch('condS/'); MULT={901:1,902:2,903:3,904:4,906:6,908:8}
CONDS={"S%d"%i:dict(density_mult=float(m),D_free=SCENE.df,k_off=8.8,k_on=1.5,pulse_ms=15.,gate_um=.40,gate_over_F95=9.,brightness_mult=1.,flicker_cv=.3,free_brightness=1.,patches=1.,patch_delta=.15,decay_to=1.,burst_share=0.,burst_sd_um=0.,hidden_pair_share=0.) for i,m in MULT.items()}
if __name__=="__main__":
    t=time.time(); J=[(k,0,f) for f in range(int(A[2])) for k in sorted(CONDS,reverse=True)]
    with ProcessPoolExecutor(int(A[1])) as ex: c=sum(ex.map(field,J))
    print("done %.0f s wall, %.0f s cpu"%(time.time()-t,c))
