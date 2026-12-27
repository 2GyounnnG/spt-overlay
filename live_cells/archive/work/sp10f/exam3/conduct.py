"""Orchestrate the frozen estimators on the authorized third-exam inputs."""
from reproduction_paths import archive as _archive, scratch as _scratch

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import combinations, product
import json
from pathlib import Path

import run
from prepare import measured as measure_image, prepare, save_json as save_path

run.prepare.SCRATCH = Path(_scratch('work/sp10f/exam3'))
import data
import diffusion
import matched_density
import noise
import rates
import track


HERE = data.HERE
OUT = data.OUT
SCRATCH = run.prepare.SCRATCH
RULE_HASH = "faa6a931bd2956326abe6150a67790f4181a5c45ce11fc5fea0ec01bdcbf85d7"
STEMS = {
    "G1": "231205_CS13/cells/231205_CS13_CTLA4dHT7_SiRHy5_30mincell_1",
    "G2": "231205_CS5/cells/231205_CS5_CTLA4dHT7_SiRHy5_30mincell_1",
    "G3": "231212_CS1/cells/231212_CS1_CTLA4dHT7_SiRHy5_30min_cell_1",
    "G4": "231215_CSHy5/cells/231215_CSHy5_CTLA4dHT7_SiR_30min_cell_1",
}

# Both copied programs report through the image program's existing CSV schema.
data.measured = diffusion.measured = rates.measured = measure_image


def read(path):
    return json.loads(path.read_text())


def ready():
    source = read(HERE / "READY.json")
    if source["rules_sha256"] != RULE_HASH or digest(HERE / "RULES.md") != RULE_HASH:
        raise ValueError("READY rules SHA-256 does not match the finalized rules")
    return source


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def raw_manifest(source, accepted, sizes_by_cell):
    manifest = []
    for row in source["cells"]:
        cell = row["id"] if "id" in row else row["cell_id"]
        if cell not in accepted:
            continue
        archive = Path(row["archive"])
        if (archive.parent != Path(_archive('external/claude_checks_20261225/exam3/cells'))
                or archive.suffix.lower() != ".rar"):
            raise ValueError(f"Unexpected archive location: {archive}")
        members = row["members"]
        for part, member in enumerate(members):
            path = Path(member)
            expected = f"{STEMS[cell]}_{part}.tif"
            if ".." in path.parts or path.is_absolute() or not (
                member == expected or member.endswith("/" + expected)
            ):
                raise ValueError(f"Unexpected TIFF path for {cell}: {member}")
        sizes = sizes_by_cell.get(cell, row.get("tiff_bytes", row.get("member_bytes", row.get("bytes"))))
        if isinstance(sizes, dict):
            sizes = [sizes[m] for m in members]
        if (len(members) != 2 or not isinstance(sizes, list) or len(sizes) != 2
                or not all(type(n) is int and n > 0 for n in sizes)):
            raise ValueError(f"Missing exact TIFF sizes for {cell}")
        manifest.append(dict(cell_id=cell, archive=str(archive), members=members, bytes=sizes))
    if set(accepted) != {row["cell_id"] for row in manifest}:
        raise ValueError("READY does not supply all authorized inputs")
    return sorted(manifest, key=lambda row: row["cell_id"])


def authorize():
    source = ready()
    approval = read(HERE / "approved.json")
    accepted = approval["cells"]
    if len(set(accepted)) != len(accepted) or not set(accepted) <= STEMS.keys():
        raise ValueError("Invalid eligible cell list")
    if len(accepted) < 3:
        raise ValueError(f"Fewer than three cells passed READY: {accepted}")
    manifest = raw_manifest(source, accepted, approval.get("sizes", {}))
    hashes = {row.get("id", row.get("cell_id")): row["sha256"] for row in source["cells"]}
    for row in manifest:
        key = row["cell_id"]
        archive = Path(row["archive"])
        with measure_image("archive_sha256", key):
            if archive.resolve().parent != archive.parent or digest(archive) != hashes[key]:
                raise ValueError(f"Archive path or SHA-256 mismatch for {key}")
    save_path(HERE / "selected.json", manifest)
    input_files = ("READY.json", "approved.json", "selected.json")
    (HERE / "INPUTS.sha256").write_text(
        "".join(f"{digest(HERE / path)}  {path}\n" for path in input_files))


def authorized():
    if not (HERE / "INPUTS.sha256").is_file():
        raise ValueError("Missing verified input manifest")
    for line in (HERE / "INPUTS.sha256").read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        if checksum != digest(HERE / name):
            raise ValueError(f"Input hash mismatch: {name}")
    return [row["cell_id"] for row in read(HERE / "selected.json")]


def prepare_fragment(cell, part):
    prepare(cell, part, HERE / "selected.json")
    unit = f"{cell}_{part}"
    info = read(OUT / f"prepare_{unit}.json")
    if round(info["observed_ms_per_frame"], 2) != 21.74:
        raise ValueError(f"{unit}: measured interval {info['observed_ms_per_frame']} ms; expected 21.74 ms")
    tiff = SCRATCH / f"{unit}.tif"
    if tiff.is_file():
        tiff.unlink()


def pool_map(fn, jobs, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, *zip(*jobs), chunksize=1))


def image_noise(cells):
    fragments = list(product(cells, (0, 1)))
    pool_map(prepare_fragment, fragments, len(fragments))
    pool_map(noise.fit, [(*unit, False) for unit in fragments], len(fragments))
    pairs = list(combinations(cells, 2))
    pool_map(noise.validation, list(product(pairs, (0, 1), range(8))), 36)
    validity = []
    for pair in pairs:
        key = "-".join(pair)
        with measure_image("noise_summary", key):
            noise.summarize(pair)
        validity.extend(row["passed"] for row in read(OUT / f"noise_summary_{key}.json"))
    if not all(validity):
        raise ValueError("Noise verification failed")


def image_track(cells, stage):
    for pair in combinations(cells, 2):
        summary = read(OUT / f"noise_summary_{'-'.join(pair)}.json")
        if not all(row["passed"] for row in summary):
            raise ValueError("Noise verification did not pass")
    jobs = [(pair, fragment, repeat, segment, stage == "bench")
            for pair, fragment, repeat, segment in product(
                combinations(cells, 2), range(2), range(1) if stage == "bench" else range(8),
                (0, 10) if stage == "bench" else range(21))]
    pool_map(track.process, [(job,) for job in jobs], 36)


def pair_names():
    path = HERE / "pair_selection.json"
    meta = read(path)
    if digest(HERE / "PAIRS.json") != meta["pairs_sha256"]:
        raise ValueError("PAIRS.json hash changed")
    names = tuple(meta["pairs"])
    valid = {"-".join(pair) for pair in combinations(authorized(), 2)}
    if len(names) < 3 or len(set(names)) != len(names) or not set(names) <= valid:
        raise ValueError("Fewer than three eligible pairs, or invalid pair IDs")
    return names


def diffusion_group(group, pairs):
    groups = [(f"{group}_all", pairs), *((pair, (pair,)) for pair in pairs)]
    tasks = [(group, label, pair_set, gate, method)
             for (label, pair_set), gate, method in product(groups, range(2), data.BRANCHES)]
    results = pool_map(diffusion.calculate, [(task,) for task in tasks], 24)
    return [row for batch in results for row in batch]


def f_regression():
    import csv
    actual = diffusion_group("F", data.SOURCES["F"][1])
    data.save_rows("F_REGRESSION", actual)
    with (HERE.parent / "line_in_data/out/DIFFUSION.csv").open() as stream:
        expected = [row for row in csv.DictReader(stream) if row["group"].startswith("F")]
    with (OUT / "F_REGRESSION.csv").open() as stream:
        got = list(csv.DictReader(stream))
    if len(expected) != 32 or got != expected:
        raise ValueError("F regression CSV rows differ")
    print("F regression: 32/32 rows match all CSV fields exactly.", flush=True)


def rate_selftest():
    rates.LIB = rates.library()
    with data.measured("self_test", "short_path_likelihood"):
        rates.self_test()


def g_rates(pairs, stage):
    rates.LIB = rates.library()
    groups = [("G", pairs), *((pair, (pair,)) for pair in pairs)]
    for group, members in groups:
        data.SOURCES[group] = ("exam3", members)
    for group, _ in groups:
        with data.measured("load_sequences", f"2_{group}"):
            rates.PARTS[group] = rates.setup(group, 2)
    settings = list(product((2,), (group for group, _ in groups), range(2), data.BRANCHES))
    if stage == "rate-bench":
        settings = [settings[0]]
    with ProcessPoolExecutor(max_workers=36) as pool:
        for omitted in ((-1,), (0,) if stage == "rate-bench" else range(21)):
            list(pool.map(rates.process, [(*task, i) for i in omitted for task in settings], chunksize=1))
    if stage == "rate-bench":
        return
    results = []
    for (group, _), gate, method in product(groups, data.GATES, data.BRANCHES):
        key = f"rate_2_{group}_{gate:.2f}_{method}"
        fits = [read(OUT / f"{key}_{i}.json") for i in range(-1, 21)]
        for fit in fits:
            for name in ("base", "new", "old"):
                fit[name] = [[d, off, on, on / (off + on)] for d, off, on in fit[name]]
        rows = data.result_rows(fits[0], fits[1:], ("D_HMM", "k_off", "k_on", "bound_fraction"))
        results.extend(dict(group="G_all" if group == "G" else group,
                            gate_um=gate, method=method, replicates=2, **row)
                       for row in rows if row["readout"] != "D_HMM")
    data.save_rows("RATES", results)


def density_match(pairs):
    rows = []
    for (label, pair_set), gate, method in product(
            [("G_all", pairs), *((pair, (pair,)) for pair in pairs)], data.GATES, data.BRANCHES):
        with data.measured("matched_density", f"{label}/{gate}/{method}"):
            hist, counts = data.inputs(data.source_paths("G", pair_set, 8))
            hist = hist[:, :, data.GATES.index(gate)]
            h, c = hist.sum(axis=0), counts.sum(axis=0)
            full = matched_density.estimate(h, c, gate, method)
            leave = [matched_density.estimate(h-hh, c-cc, gate, method) for hh, cc in zip(hist, counts)]
            densities, diffusivities, matched = full[2]
            rows.append(dict(group=label, gate_um=gate, method=method, densities=densities,
                             diffusivities=diffusivities, matched_D=matched,
                             **data.confidence(full, leave, 0)))
    data.save_rows("MATCHED_DENSITY", rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("f-check", "self-test", "authorize", "noise", "bench",
                                          "track", "diffusion", "rate-bench", "rates"))
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    if stage == "authorize":
        authorize()
    elif stage == "f-check":
        f_regression()
    elif stage == "self-test":
        rate_selftest()
    elif stage == "noise":
        image_noise(authorized())
    elif stage in ("bench", "track"):
        image_track(authorized(), stage)
    else:
        pairs = pair_names()
        if stage == "diffusion":
            data.save_rows("DIFFUSION", diffusion_group("G", pairs))
            density_match(pairs)
        else:
            g_rates(pairs, stage)


if __name__ == "__main__":
    main()
