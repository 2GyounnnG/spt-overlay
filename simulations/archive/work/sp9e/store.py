"""Atomic checkpoints and reproducible experiment metadata."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from uuid import uuid4

import numpy as np

HERE = Path(__file__).resolve().parent
DEADLINE = datetime(2026, 12, 27, 5, tzinfo=timezone.utc).timestamp()


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, data):
    temp = path.with_name(f"{path.name}.{uuid4().hex}.partial")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def atomic_arrays(path, arrays):
    temp = path.with_name(f"{path.name}.{uuid4().hex}.partial")
    with temp.open("wb") as fh:
        np.savez(fh, **arrays)
    temp.replace(path)


def measure(path, stage, seed, field, operation):
    if path.exists():
        return json.loads(path.read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    wall, cpu = time.perf_counter(), time.process_time()
    result = dict(stage=stage, seed=seed, field=field, pid=os.getpid(), start_utc=utc(),
                  plan_sha=sha(HERE / os.getenv("SP9_PLAN_FILE", "PLAN.md")),
                  code_sha=sha(HERE / os.getenv("SP9_CODE_MANIFEST", "CODE.sha256")))
    try:
        if time.time() >= DEADLINE:
            raise TimeoutError("Deadline")
        result.update(operation(), status="ok")
    except Exception:
        result.update(status="failed", error=traceback.format_exc())
    result.update(wall_s=time.perf_counter()-wall, cpu_s=time.process_time()-cpu, end_utc=utc())
    atomic_json(path, result)
    return result
