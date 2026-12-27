"""Run the rehearsal code unchanged with isolated exam input/output paths."""

import argparse
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
SOURCE = next(parent for parent in HERE.parents if (parent / "cd86" / "analyze.py").is_file())
sys.path.extend(str(SOURCE / name) for name in ("cd86", "cd86_restore"))
import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("program", choices=("exam", "track", "summarize", "hmm"))
    args, remaining = parser.parse_known_args()
    prepare.SCRATCH = Path("/dev/shm") / HERE.relative_to(SOURCE.parent.parent)
    program = HERE / f"{args.program}.py"
    sys.argv = [str(program), *remaining, "--manifest", str(HERE / "selected.json")]
    runpy.run_path(str(program), run_name="__main__")


if __name__ == "__main__":
    main()
