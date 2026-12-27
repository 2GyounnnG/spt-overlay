"""SP7 CTCF acquisition, fitting, and resumable batch entry point."""
import argparse
import csv
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np

from cell import (
    FIELDS, GATE, N_FRAMES, ROOT, SCENE, checkpoint, collapse, curve_fit, curve_stats,
    displacement_alarm, field_seed, measure, merge_pairs, real_curve, save_json,
    shift_sets, span, stack, track_labels, zero_measure,
)
from imaging import Spots, combine, detect, emitters, isolated
from selfcheck import ready
from summarize import analyze

BASE_TABLES = ("D1", "D2", "theta_D1", "theta_D2")
OVERLAY_TABLES = ("C2", "C3", "C_alt2", "Cjitter2", "B2")
FIXED_TABLES = (*BASE_TABLES, "C2", "C3")

PROJECT = ROOT.parent.parent
REFERENCE = ROOT.parent / "sp5n" / "runs" / "seed_00" / "patch"
CONDITIONS = PROJECT / "external/claude_checks_20261223/round1_checks/round2_conditions_B.csv"
CONDITIONS_DIGEST = "09a8f51b7792e3b82fae6c30f2f49087e47c2c8297764a5782cc3a1ecd802848"
PHOTONS = json.loads((ROOT / "calibration.json").read_text())["photons"]
EDGES, _ = real_curve()
MAIN_SEEDS = range(100, 300)
EXPORT_SEEDS = (100, 199, 299)
LEGACY_MARKER = ROOT / "reproduction.json"


def conditions():
    if sha256(CONDITIONS.read_bytes()).hexdigest() != CONDITIONS_DIGEST:
        raise SystemExit("Condition table B SHA-256 mismatch.")
    with CONDITIONS.open(newline="") as stream:
        rows = [{key: float(value) if key != "id" else value for key, value in row.items()}
                for row in csv.DictReader(stream)]
    return rows


def films(seed, field, condition=None, legacy=False):
    """Draw the twofold trajectory set before rendering either subset."""
    optical_seed = field_seed(seed, field)
    density = 1. if legacy else .5
    patch = .15
    photons = PHOTONS
    if condition is not None:
        density = condition["density_mult"]
        patch = condition["patch_delta"] if condition["patches"] else None
        photons *= condition["brightness_mult"]
    groups = [emitters(N_FRAMES, optical_seed+offset, group, photons, patch,
                       density=density, condition=condition)
              for group, offset in enumerate((0, 491))]
    base, timing1 = detect(groups[0], optical_seed)
    doubled, timing2 = detect(combine(groups), optical_seed)
    return groups, base, doubled, {"D1": timing1, "D2": timing2}


def compare_npz(path, reference):
    with np.load(path) as actual, np.load(reference) as expected:
        if actual.files != expected.files:
            raise ValueError(f"{path}: NPZ keys differ")
        for key in actual.files:
            a, b = actual[key], expected[key]
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                unequal = np.count_nonzero(a != b) if a.shape == b.shape else "different shape"
                raise ValueError(f"{path}: {key} differs ({unequal})")
        return len(actual["frame"])


def reproducibility(worker):
    if LEGACY_MARKER.exists():
        return
    for field in range(worker, FIELDS, 3):
        ready()
        directory = ROOT / "reproduction" / f"field_{field:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        record = directory / "matched.json"
        if record.exists():
            continue
        start, cpu = time.perf_counter(), time.process_time()
        _, base, doubled, timings = films(0, field, legacy=True)
        counts = {}
        for name, spots in (("D1", base), ("D2", doubled)):
            output = directory / f"{name}.npz"
            checkpoint(output, spots, lambda path, value: value.save(path, field))
            counts[name] = compare_npz(output, REFERENCE / directory.name / output.name)
        save_json(record, dict(field=field, points=counts, timings=timings,
                               wall_s=time.perf_counter()-start, cpu_s=time.process_time()-cpu))
        print(f"SP5n seed 0 field {field:02d}: {counts} bitwise identical", flush=True)


def finish_reproduction():
    fields = [json.loads((ROOT / "reproduction" / f"field_{field:02d}" / "matched.json").read_text())
              for field in range(FIELDS)]
    totals = {name: sum(row["points"][name] for row in fields) for name in ("D1", "D2")}
    save_json(LEGACY_MARKER, dict(fields=fields, points=totals, bitwise_identical=True))
    print(f"Reproduction passed: {len(fields)} fields, {totals} points", flush=True)


def field_dir(condition, seed, field):
    name = "main" if condition is None else condition["id"]
    return ROOT / "checkpoints" / name / f"seed_{seed}" / f"field_{field:02d}"


def seed_dir(condition, seed):
    return field_dir(condition, seed, 0).parent


def save_npz(path, arrays, compressed=False):
    def write(destination, values):
        with destination.open("wb") as stream:
            function = np.savez_compressed if compressed else np.savez
            function(stream, **values)
    checkpoint(path, arrays, write)


def save_spots(directory, name, spots, field):
    checkpoint(directory / f"{name}.npz", spots, lambda path, value: value.save(path, field))


def read_npz(path):
    with np.load(path) as archive:
        return dict(archive.items())


def read_json(path):
    return json.loads(path.read_text())


def gate_for(condition):
    return GATE if condition is None else condition["gate_um"]


def alternative_gate(condition):
    # Between 1.5 and 2 F95 the isolated free-step tail is at most 0.05**2.25.
    if condition is None or condition["gate_over_F95"] < 1.5:
        return None
    f95 = condition["gate_um"]/condition["gate_over_F95"]
    return f95*(2. if condition["gate_over_F95"] < 1.75 else 1.5)


def collect(name, spots, gate, summaries, data, theta=False):
    summaries[name], (squared, offsets) = measure(spots, theta, gate)
    data[f"{name}_squared"], data[f"{name}_offsets"] = squared, offsets


def acquire_field(condition, seed, field):
    directory = field_dir(condition, seed, field)
    if (directory / "acquired.json").exists():
        return
    ready()
    directory.mkdir(parents=True, exist_ok=True)
    started, cpu = time.perf_counter(), time.process_time()
    groups, base, doubled, timing = films(seed, field, condition)
    optical_seed = field_seed(seed, field)
    gate = gate_for(condition)
    alternate_gate = alternative_gate(condition)
    theta = []
    expected = []
    for number, group in enumerate(groups):
        points, stages = isolated(group, optical_seed+903+number)
        theta.append(points)
        timing[f"isolated_{number}"] = stages
        centroid = group.pulse.mean(axis=1)
        expected.append(int(np.all((centroid >= 0) & (centroid < SCENE.side), axis=1).sum()))
    theta2 = stack(theta, [0, 0])[0]
    tables = dict(zip(BASE_TABLES, (base, doubled, theta[0], theta2)))
    summaries, arrays = {}, {}
    for name, spots in tables.items():
        collect(name, spots, gate, summaries, arrays, theta=name.startswith("theta_"))
        if (condition is None and seed in EXPORT_SEEDS) or name == "D1":
            save_spots(directory, name, spots, field)
    if alternate_gate is not None:
        collect("gate_D1", base, alternate_gate, summaries, arrays)
    save_npz(directory / "base_hmm.npz", arrays)
    delays, alternates = shift_sets(N_FRAMES, span(groups[0]), optical_seed+372)
    save_json(directory / "acquired.json", dict(
        summaries=summaries, timings=timing, shifts=delays, alternate=alternates.tolist(),
        expected_D1=expected[0], expected_D2=sum(expected), stats=curve_stats(base.film, EDGES),
        pid=os.getpid(), wall_s=time.perf_counter()-started, cpu_s=time.process_time()-cpu,
    ))


def overlays(base, curve, info, seed, gate):
    shifts, alternate = info["shifts"], info["alternate"]
    optical_seed = seed+537
    rng = np.random.default_rng(optical_seed)
    film = base.film
    labels, n = track_labels(film, film.links(gate, laptrack=True))
    fixed = [rng.lognormal(-.29**2/2, .29, n)[labels] for _ in range(3)]
    jitter = np.concatenate(
        [values*rng.lognormal(-.29**2/2, .29, len(labels)) for values in fixed])
    doubled, order = stack([base]*2, shifts[:2])
    pairs = merge_pairs(doubled, curve, optical_seed)
    common = collapse(doubled, curve, optical_seed, "C", doubled.bright, pairs)
    random = collapse(doubled, curve, optical_seed, "Cjitter", jitter[order], pairs)
    triple = stack([base]*3, shifts)[0]
    tripled = collapse(triple, curve, optical_seed, "C", triple.bright)
    delayed = []
    for offset in alternate:
        shifted = stack([base]*2, [0, offset])[0]
        delayed.append(collapse(shifted, curve, optical_seed, "C", shifted.bright))
    return dict(zip(OVERLAY_TABLES, (common, tripled, delayed[0], random, doubled))), delayed


def measure_field(condition, seed, field, curve, info):
    directory = field_dir(condition, seed, field)
    if (directory / "measured.json").exists():
        return
    ready()
    started, cpu = time.perf_counter(), time.process_time()
    gate = gate_for(condition)
    base = Spots.load(directory / "D1.npz")
    tables, delayed = overlays(base, curve, info, field_seed(seed, field), gate)
    summaries, arrays = {}, {}
    for name, points in tables.items():
        collect(name, points, gate, summaries, arrays)
    if condition is None and seed in EXPORT_SEEDS:
        save_spots(directory, "C2", tables["C2"], field)
    alt_gate = alternative_gate(condition)
    if alt_gate is not None:
        collect("gate_C2", tables["C2"], alt_gate, summaries, arrays)
    zero = {name: zero_measure(points, gate) for name, points in
            zip(("D1", "zero_C1", "zero_C2"), (base, *delayed))}
    displacements = displacement_alarm(base, gate)
    for key, points in zip(("same", "lag"), displacements):
        a, b = points.T
        zero[f"displacements_{key}"] = [len(a), a.sum(), b.sum(), a@a, b@b, a@b]
    save_npz(directory / "overlay_hmm.npz", arrays)
    save_json(directory / "measured.json", dict(
        summaries=summaries, zero=zero, pid=os.getpid(),
        wall_s=time.perf_counter()-started, cpu_s=time.process_time()-cpu,
    ))


def seed_acquisitions(condition, seed, count):
    return [read_json(field_dir(condition, seed, i) / "acquired.json") for i in range(count)]


def read_field(condition, seed, field):
    directory = field_dir(condition, seed, field)
    acquisition = read_json(directory / "acquired.json")
    measured = read_json(directory / "measured.json")
    return (acquisition, measured,
            read_npz(directory / "base_hmm.npz") | read_npz(directory / "overlay_hmm.npz"))


def fit_fields(condition, members, target, diagnostics=True):
    if target.exists():
        return
    ready()
    cpu = time.process_time()
    acquisitions, measures, pieces = zip(*(read_field(condition, seed, field) for seed, field in members))
    selected = range(len(members))
    measures = [{"summaries": a["summaries"] | m["summaries"]} for a, m in zip(acquisitions, measures)]
    names = list(measures[0]["summaries"]) if diagnostics else [*BASE_TABLES, "C2", "C3"]
    regular, _ = analyze(measures, pieces, selected, names=names)
    first, overlay = regular["D1"], regular["C2"]
    dx = overlay["x_2"]-first["x_2"]
    fixed_diffusion = np.exp(np.log(first["D_free"]) - first["x_2"]*(
        np.log(overlay["D_free"])-np.log(first["D_free"]))/dx) if dx else np.nan
    fixed, _ = analyze(measures, pieces, selected, fixed_free=fixed_diffusion, names=FIXED_TABLES)
    save_json(target, dict(regular=regular, fixed=fixed, fixed_diffusion=fixed_diffusion,
                           fields=len(members), cpu_s=time.process_time()-cpu))


def run_main(worker, deadline, last):
    for seed in MAIN_SEEDS[worker::3]:
        if seed > last or time.monotonic()+15 > deadline:
            return
        directory = seed_dir(None, seed)
        result = directory / "fit.json"
        if result.exists():
            continue
        for field in range(FIELDS):
            if time.monotonic()+12 > deadline:
                return
            acquire_field(None, seed, field)
        acq = seed_acquisitions(None, seed, FIELDS)
        curve, _ = curve_fit([a["stats"] for a in acq], EDGES)
        for field, info in enumerate(acq):
            if time.monotonic()+12 > deadline:
                return
            measure_field(None, seed, field, curve, info)
        if time.monotonic()+18 > deadline:
            return
        fit_fields(None, [(seed, field) for field in range(FIELDS)], result)
        print(f"Main seed {seed} complete", flush=True)


def run_condition(worker, deadline, condition):
    count, seeds, members = condition_members(condition)
    for seed, field in members[worker::3]:
        if time.monotonic()+12 > deadline:
            return
        acquire_field(condition, seed, field)
    for seed in seeds:
        if not all((field_dir(condition, seed, f) / "acquired.json").exists() for f in range(count)):
            continue
        acq = seed_acquisitions(condition, seed, count)
        curve, _ = curve_fit([a["stats"] for a in acq], EDGES)
        for j, (s, field) in enumerate(members):
            if s != seed or j % 3 != worker:
                continue
            if time.monotonic()+12 > deadline:
                return
            measure_field(condition, s, field, curve, acq[field])
    directory = seed_dir(condition, seeds[0]).parent
    if not all((field_dir(condition, s, f) / "measured.json").exists() for s, f in members):
        return
    tasks = condition_fit_tasks(condition, count, seeds, members)
    for group, target in tasks[worker::3]:
        if time.monotonic()+25 > deadline:
            return
        fit_fields(condition, group, target, diagnostics=target.parent == directory or target.name == "fit.json")


def condition_fit_tasks(condition, count, seeds, members):
    directory = seed_dir(condition, seeds[0]).parent
    tasks = [(members[i::8], directory / f"group_{i}.json") for i in range(8)]
    tasks += [([(seed, f) for f in range(count)], seed_dir(condition, seed) / "fit.json") for seed in seeds]
    tasks += [([(seed, f) for f in range(block, count, 8)],
               seed_dir(condition, seed) / f"group_{block}.json")
              for seed in seeds for block in range(8)]
    return tasks


def condition_members(condition):
    count = int(condition["fields"])
    seeds = [1000+4*(int(condition["id"][1:])-1)+i for i in range(int(condition["seeds"]))]
    return count, seeds, [(seed, field) for seed in seeds for field in range(count)]


def finish_condition(condition):
    count, seeds, members = condition_members(condition)
    tasks = condition_fit_tasks(condition, count, seeds, members)
    if not all(target.exists() for _, target in tasks):
        return False
    directory = seed_dir(condition, seeds[0]).parent
    save_json(directory / "complete.json", dict(id=condition["id"], fields=count, seeds=seeds))
    return True


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("reproduce", "verify-reproduction", "main", "condition"))
    cli.add_argument("--worker", type=int, choices=range(3), default=0)
    cli.add_argument("--last-seed", type=int, choices=MAIN_SEEDS, default=max(MAIN_SEEDS))
    cli.add_argument("--condition", type=int, choices=range(1, 51))
    cli.add_argument("--seconds", type=float, default=150)
    args = cli.parse_args()
    if args.stage == "reproduce":
        reproducibility(args.worker)
    elif args.stage == "verify-reproduction":
        finish_reproduction()
    else:
        if not LEGACY_MARKER.is_file():
            cli.error("complete the SP5n reproduction first")
        rows = conditions()
        deadline = time.monotonic()+args.seconds
        if args.stage == "main":
            run_main(args.worker, deadline, args.last_seed)
        elif args.condition is None:
            cli.error("--condition is required for the condition phase")
        else:
            if not all((seed_dir(None, seed) / "fit.json").is_file() for seed in MAIN_SEEDS):
                cli.error("complete all 200 main cells first")
            for row in rows[:args.condition-1]:
                if not (seed_dir(row, 0).parent / "complete.json").is_file():
                    cli.error(f"complete {row['id']} first")
            run_condition(args.worker, deadline, rows[args.condition-1])


if __name__ == "__main__":
    main()
