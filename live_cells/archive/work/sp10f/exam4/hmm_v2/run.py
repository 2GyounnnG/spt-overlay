import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json

from common import EXAM, HERE, REHEARSAL, OUT, SHM, comparisons, measured, name_for, repeat_ids, save_json
from frames import movie, prepare_segment, qc
from track import track_block


def apply(pool, fn, tasks):
    if tasks:
        return list(pool.map(fn, *zip(*tasks), chunksize=1))
    return []


def run(stage, repeats, workers):
    if not 1<=workers<=62:
        raise ValueError("Requested pool exceeds the available process budget")
    name = "exam" if stage=="exam" else "rehearsal"
    OUT.mkdir(exist_ok=True)
    SHM.mkdir(parents=True,exist_ok=True)
    (SHM/"links").mkdir(exist_ok=True)
    if stage=="exam":
        import subprocess
        subprocess.run(["sha256sum","-c","START_2.sha256"],cwd=HERE.parent,check=True)
    films=REHEARSAL if name=="rehearsal" else EXAM
    checks=[]
    for film in films:
        with measured("movie_metadata",film):
            try:
                checks.append(movie(film))
            except (OSError,ValueError,RuntimeError,AttributeError) as error:
                checks.append(dict(film=film,valid=False,why=str(error)))
    films=[r["film"] for r in checks if r["valid"]]
    save_json(OUT/f"{name}_movies.json",checks)
    if len(films)<(3 if name=="rehearsal" else 4):
        raise ValueError("Too few films after metadata gate")
    pairs=comparisons(films)
    if stage=="bench":
        pairs={"same":pairs["same"][:1],"cross":pairs["cross"][:1],
               "natural":[pairs["natural"][0],pairs["natural"][4],pairs["natural"][8]]}
    inventory=[(kind,pair) for kind,items in pairs.items() for pair in items]
    all_pairs=[pair for group in comparisons(REHEARSAL if name=="rehearsal" else EXAM).values()
               for pair in group]
    numbering={name_for(pair):index for index,pair in enumerate(all_pairs)}
    segments=sorted({unit for _,pair in inventory for unit in pair})
    with ProcessPoolExecutor(max_workers=workers) as pool:
        apply(pool,prepare_segment,segments)
        outcomes=apply(pool,qc,[(pair,numbering[name_for(pair)]) for _,pair in inventory])
        details=[dict(kind=kind,pair=pair,**result) for (kind,pair),result in zip(inventory,outcomes)]
        groups={k:all(row["passed"] for row in details if row["kind"]==k) for k in pairs}
        save_json(OUT/f"{stage}_qc.json",dict(groups=groups,details=details))
        if stage=="preflight":
            return
        jobs=[(pair,numbering[name_for(pair)],r,b)
              for (_,pair),result in zip(inventory,outcomes)
              if result["passed"] for r,b in product(repeat_ids(repeats),range(12))]
        apply(pool,track_block,jobs)
    if stage in ("rehearsal","exam"):
        from score import score
        score(name,repeats,details,workers)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("bench","preflight","rehearsal","exam"))
    parser.add_argument("--repeats",type=int,choices=(4,8),default=8)
    parser.add_argument("--workers",type=int,default=60)
    args=parser.parse_args()
    run(args.stage,args.repeats,args.workers)


if __name__=="__main__":
    main()
