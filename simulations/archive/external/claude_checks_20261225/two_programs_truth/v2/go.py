"""sp10f's second version on the made-up films: its preparation, noise check, detection, links (run.py without the fits), film and film with its own copy only. usage: go.py workers [same]. Claude, 2026-12-26."""
import sys,json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from common import REHEARSAL,OUT,SHM,comparisons,repeat_ids,save_json,name_for
from frames import movie,prepare_segment,qc
from track import track_block
def main(w,kinds):
    OUT.mkdir(exist_ok=True); (SHM/"links").mkdir(parents=True,exist_ok=True); ck=[movie(f) for f in REHEARSAL]; print([(c["film"],c["valid"],c["why"]) for c in ck],flush=True); al=comparisons(REHEARSAL); allp=[p for g in al.values() for p in g]; num={name_for(p):i for i,p in enumerate(allp)}; inv=[(k,p) for k in kinds for p in al[k] if not(k=="same" and p[0][0][0]=="i")]; seg=sorted({u for _,p in inv for u in p})
    with ProcessPoolExecutor(w) as ex:
        list(ex.map(prepare_segment,*zip(*seg))); r=list(ex.map(qc,[p for _,p in inv],[num[name_for(p)] for _,p in inv])); det=[dict(kind=k,pair=p,**x) for (k,p),x in zip(inv,r)]; save_json(OUT/"rehearsal_qc.json",dict(details=det)); print("noise ok:",[(d["key"],d["passed"],round(d["spread"],4)) for d in det],flush=True)
        J=[(p,num[name_for(p)],rr,b) for _,p in inv for rr,b in product(repeat_ids(8),range(12))]; list(ex.map(track_block,*zip(*J),chunksize=1)); print("links done",len(J),flush=True)
main(int(sys.argv[1]),("natural","same") if len(sys.argv)>2 else ("natural",))
