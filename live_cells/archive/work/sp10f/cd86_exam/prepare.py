from reproduction_paths import archive as _archive, scratch as _scratch
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
SCRATCH = Path(_scratch('work/sp10f/cd86_exam'))
N_FRAMES = 31_500
SEED = 1554000
ALLOWED = ("S51", "S52")
sys.path.append(str(HERE.parent / "cd86"))
from analyze import open_frames


@contextmanager
def measured(stage, unit, seed=""):
    date = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    status, detail = "ok", ""
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = time.process_time()
    try:
        yield
    except BaseException as error:
        status, detail = "failed", str(error)
        raise
    finally:
        own = resource.getrusage(resource.RUSAGE_SELF)
        child = resource.getrusage(resource.RUSAGE_CHILDREN)
        row = [date, stage, unit, seed, time.perf_counter() - start,
               time.process_time() - cpu + child.ru_utime + child.ru_stime
               - before.ru_utime - before.ru_stime, own.ru_maxrss,
               child.ru_maxrss, status, detail]
        with (HERE / "EXPERIMENTS.csv").open("a+", newline="") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            writer = csv.writer(stream)
            if stream.tell() == 0:
                writer.writerow(["start_utc", "stage", "unit", "seed", "wall_s", "cpu_s",
                                 "process_max_rss_kib", "child_max_rss_kib", "success", "detail"])
            writer.writerow(row)
        print(f"{stage} {unit}: {status} wall={row[4]:.2f}s cpu={row[5]:.2f}s", flush=True)


def save_json(path, data):
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + "\n")
    os.replace(temporary, path)


def choices(manifest=None):
    path = HERE.parent / "cd86" / "selected.json" if manifest is None else Path(manifest)
    rows = json.loads(path.read_text())
    sources = {}
    for source in rows:
        cell = source["cell_id"]
        if manifest is None and cell not in ALLOWED:
            continue
        if not cell.isalnum() or cell in sources:
            raise ValueError(f"Invalid or repeated cell label: {cell}")
        if len(source["members"]) != 2 or len(source["bytes"]) != 2:
            raise ValueError(f"Expected exactly two TIFF members for {cell}")
        if not all(member.endswith(".tif") and not any(c in member for c in "*?[")
                   for member in source["members"]):
            raise ValueError(f"Expected exact TIFF member names for {cell}")
        sources[cell] = source
    if len(sources) not in (2, 3):
        raise ValueError("The selection must contain either two or three cells")
    return sources


def prepare(cell, part, manifest=None):
    source = choices(manifest)[cell]
    unit = f"{cell}_{part}"
    marker = HERE / "out" / f"prepare_{unit}.json"
    target = SCRATCH / f"{unit}.npy"
    if marker.is_file() and target.is_file():
        if json.loads(marker.read_text())["member"] != source["members"][part]:
            raise ValueError(f"The existing result for {unit} belongs to another member")
        return
    with measured("prepare", unit):
        source_dir = HERE.parent / "cd86"
        member = source["members"][part]
        repaired = source_dir / f"{cell}_part{part}.recovered.rar"
        receipt = repaired.with_name(repaired.name + ".sha256")
        archive = source["archive"]
        if manifest is None and receipt.is_file():
            with repaired.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != receipt.read_text().split()[0]:
                raise ValueError(f"Recovery SHA-256 mismatch for {unit}")
            archive = str(repaired)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        marker.parent.mkdir(exist_ok=True)
        tiff_path = SCRATCH / f"{unit}.tif"
        if not tiff_path.exists():
            buffering = SCRATCH / f"{unit}.{os.getpid()}.tif.partial"
            with buffering.open("xb") as output:
                subprocess.run(["unrar", "p", "-p-", "-inul", "-mt1", archive, member],
                               stdout=output, check=True)
                if output.tell() != source["bytes"][part]:
                    raise ValueError(f"Unexpected extracted byte count for {unit}: {output.tell()}")
            buffering.rename(tiff_path)
        with tifffile.TiffFile(tiff_path, _multifile=False) as tif:
            pages, info = open_frames(tif)
            if (len(pages) < N_FRAMES or not np.isclose(info["pixel_um"], 0.158)
                    or not np.isclose(info["observed_ms_per_frame"], 21.74, atol=0.1)):
                raise ValueError(f"Unexpected calibration/length for {unit}: {info}")
            data = np.lib.format.open_memmap(
                target.with_suffix(".npy.writing"), mode="w+", dtype=np.uint16,
                shape=(N_FRAMES, 256, 256))
            for i in range(N_FRAMES):
                data[i] = pages[i].asarray()
            data.flush()
            target.with_suffix(".npy.writing").rename(target)
        save_json(marker, dict(unit=unit, archive=archive, member=member, frames=N_FRAMES, **info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cell")
    parser.add_argument("part", type=int, choices=(0, 1))
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.cell not in choices(args.manifest):
        parser.error("The cell is not in the selected manifest")
    prepare(args.cell, args.part, args.manifest)
