"""Stage prepublication workflows in an explicitly selected output directory."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from overlay.build import gnu_command

HERE = Path(__file__).resolve().parent
FIRST = "external/claude_checks_20261225"
SECOND = "external/claude_checks_20261226_review8"
NOISE = f"{SECOND}/truenoise"
OFFLINE = {
    "clustered-summary": (f"{SECOND}/cluster/sum2.py", SECOND),
    "padded-summary": (f"{NOISE}/sumA.py", NOISE),
    "padded-nuclear-comparison": (f"{NOISE}/whyB.py", NOISE),
    "padded-imaging-time-summary": (f"{NOISE}/sum3b.py", NOISE),
    "padded-table-2-summary": (f"{NOISE}/sum_table2.py", NOISE),
}
WORKFLOWS = {
    "membrane-fields": (f"{FIRST}/conditions/fields.py", "."),
    "nuclear-fields": (f"{FIRST}/conditions/fields_B.py", "."),
    "random-condition-fits": (f"{FIRST}/conditions/read_cond.py", "."),
    "clustered": (f"{SECOND}/cluster/run.py", f"{SECOND}/cluster"),
    "compare-software": (f"{FIRST}/soft/run.py", f"{FIRST}/soft"),
    "density-range": (f"{FIRST}/how_dense/scan.py", f"{FIRST}/how_dense"),
    "other-motion": (f"{FIRST}/other_motion/motion.py", f"{FIRST}/other_motion"),
    "other-linker": (f"{FIRST}/other_tracker/tracker.py", f"{FIRST}/other_tracker"),
    "imaging-time": (f"{SECOND}/time1/time1.py", f"{SECOND}/time1"),
    "imaging-time-four-shifts": (f"{SECOND}/time1/draws.py", f"{SECOND}/time1"),
    "padded-membrane": (f"{NOISE}/padA.py", NOISE),
    "padded-nuclear": (f"{NOISE}/padB.py", NOISE),
    "padded-table-2": (f"{NOISE}/table2t.py", NOISE),
    "padded-imaging-time": (f"{NOISE}/draws2.py", NOISE),
    "simulated-bacteria": (f"{FIRST}/two_programs_truth/make_h5.py", f"{FIRST}/two_programs_truth"),
    "live-membrane-first": (f"{FIRST}/cd86_exam/exam.py", f"{FIRST}/cd86_exam"),
    "live-exam3-first": (f"{FIRST}/exam3/exam3.py", f"{FIRST}/exam3"),
    "live-bacteria-first": (f"{FIRST}/bact/bact.py", f"{FIRST}/bact"),
    "live-exam3-second": ("work/sp10f/exam3/run.py", "work/sp10f/exam3"),
    "live-exam4-second": ("work/sp10f/exam4/hmm_v2/run.py", "work/sp10f/exam4/hmm_v2"),
}


def build_library(root, directory, output, sources, *, standard="20", flags=()):
    folder = root / directory
    target = folder / output
    if not target.exists():
        command = [*gnu_command(), "-O3", "-DNDEBUG", "-shared", "-fPIC",
                   f"-std=c++{standard}", *flags, *sources, "-o", output]
        subprocess.run(command, cwd=folder, check=True)


def prepare(root, *, build):
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "work").exists():
        shutil.copytree(HERE / "archive", root, dirs_exist_ok=True)
        shutil.copytree(HERE.parent / "live_cells/archive", root, dirs_exist_ok=True)
    if build:
        for family in ("sp7m", "sp7n"):
            build_library(root, f"work/{family}", "lib/twin_sp4c.dylib",
                          ["lib/simulator.cpp", "lib/hmm.cpp"], flags=["-DSP3T_LIBRARY"])
        build_library(root, "work/sp7m", "lib/image.dylib", ["image.cpp"])
        build_library(root, "work/sp7n", "optics.dylib", ["optics.cpp"])
        true_noise = root / NOISE / "optics_true.cpp"
        shutil.copyfile(true_noise, root / "work/sp7n/optics_true.cpp")
        build_library(root, "work/sp7n", "optics_true.so", ["optics_true.cpp"])
        build_library(root, f"{FIRST}/fastfit", "fast.so", ["fast.cpp"], standard="17",
                      flags=["-ffast-math"])
        build_library(root, "work/sp10f/exam4/hmm_v2", "likelihood.so",
                      ["forward.cpp", "paths.cpp", "scorer.cpp", "width.cpp"], standard="17")
        for test in ("cd86_exam", "ctla4_exam", "exam3"):
            build_library(root, f"work/sp10f/{test}", "likelihood.so",
                          ["forward.cpp"], standard="17")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workdir", type=Path)
    parser.add_argument("workflow", choices=("stage", *WORKFLOWS, *OFFLINE))
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root = args.workdir.resolve()
    if root == HERE.parent or HERE.parent in root.parents:
        parser.error("Choose a separate output directory, outside the repository.")
    prepare(root, build=args.workflow in WORKFLOWS)
    if args.workflow == "stage":
        return
    script, cwd = (WORKFLOWS | OFFLINE)[args.workflow]
    (root / "scratch").mkdir(exist_ok=True)
    env = os.environ.copy()
    search = [str(HERE), str(root / f"{FIRST}/fastfit"), str(root / f"{FIRST}/fix_review")]
    env.update(SPT_ROOT=str(root), SPT_SIM=str(root / "work"), SPT_TMP=str(root / "scratch"),
               SPT_RESULTS=str(HERE.parent / "results"),
               SPT_NP="1", PYTHONPATH=os.pathsep.join(search), PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1")
    subprocess.run([sys.executable, str(root / script), *args.arguments], cwd=root / cwd,
                   env=env, check=True)


if __name__ == "__main__":
    main()
