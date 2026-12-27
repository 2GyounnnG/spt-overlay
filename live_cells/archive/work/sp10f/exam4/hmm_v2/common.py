from reproduction_paths import archive as _archive, scratch as _scratch
import csv
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import resource
import time


HERE = Path(__file__).resolve().parent
SHM = Path(_scratch('work/sp10f/exam4/hmm_v2'))
OUT = HERE / "out"
STARTS = (0, 7000, 14000)
LENGTH = 6000
BLOCK = 500
GATES = (.35, .40)
PIXEL = .106
SEED = 1560400
REHEARSAL = ("1_C", "1_F", "1_I")
EXAM = ("2_F", "2_I", "2_L", "3_C", "3_F", "3_I")


def repeat_ids(repeats):
    return (0,2,5,7) if repeats==4 else range(8)


def path_for(film):
    if film not in (*REHEARSAL, *EXAM):
        raise ValueError(f"Movie not authorized: {film}")
    rep, field = film.split("_")
    folder = (Path(_archive('external/claude_checks_20261225/mist_jm190/raw'))
              if rep == "1" else Path(_scratch(f"jm190/raw{rep}")))
    return folder / f"JM190_rep{rep}_{field}.h5"


def save_json(path, value):
    draft = path.with_name(f".{path.name}.{os.getpid()}.writing")
    draft.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    draft.replace(path)


@contextmanager
def measured(stage, unit):
    start = datetime.now(timezone.utc).isoformat()
    clock, cpu = time.monotonic(), time.process_time()
    status, detail = "ok", ""
    try:
        yield
    except BaseException as error:
        status, detail = "failed", str(error)
        raise
    finally:
        wall, cpu = time.monotonic()-clock, time.process_time()-cpu
        mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with (HERE / "EXPERIMENTS.csv").open("a+", newline="") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            writer = csv.writer(stream)
            if stream.tell() == 0:
                writer.writerow(("start_utc", "stage", "unit", "seed", "wall_s",
                                 "cpu_s", "max_rss_kib", "status", "detail"))
            writer.writerow((start, stage, unit, SEED, wall, cpu, mem, status, detail))
        print(f"{stage} {unit}: {status}; {wall:.2f}s wall, {cpu:.2f}s CPU", flush=True)


def comparisons(films):
    from itertools import combinations, product

    result = {"same": [], "cross": [], "natural": []}
    for film in films:
        result["natural"].extend(((film, segment),) for segment in range(3))
        result["same"].extend(((film, a), (film, b)) for a, b in combinations(range(3), 2))
    for a, b in combinations(films, 2):
        if a[0] == b[0]:
            result["cross"].extend(((a, s), (b, s)) for s in range(3))
    return result


def name_for(pair):
    return "-".join(f"{film}s{segment}" for film, segment in pair)
