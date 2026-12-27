import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
import json
from pathlib import Path

from noise import OUT, fit, summarize, validation
from prepare import choices, prepare


def design(cells):
    pairs = list(combinations(cells, 2))
    return dict(source_fragments=list(product(cells, (0, 1))),
                pair_fragments=[(pair, part) for pair in pairs for part in (0, 1)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("design", "noise"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 24), default=16)
    args = parser.parse_args()
    cells = tuple(choices(args.manifest))
    layout = design(cells)
    if args.stage == "design":
        print(json.dumps(layout, indent=2))
        return
    sources = layout["source_fragments"]
    comparisons = layout["pair_fragments"]
    # Each unpack worker also starts one unrar process.
    with ProcessPoolExecutor(max_workers=min(args.workers, len(sources))) as pool:
        units = [pool.submit(prepare, cell, part, args.manifest) for cell, part in sources]
        for unit in units:
            unit.result()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        units = [pool.submit(fit, cell, part, False) for cell, part in sources]
        for unit in units:
            unit.result()
        units = [pool.submit(validation, pair, part, offset)
                 for pair, part in comparisons for offset in range(8)]
        for unit in units:
            unit.result()
    for pair in combinations(cells, 2):
        summarize(pair)
        summary = json.loads((OUT / f"noise_summary_{'-'.join(pair)}.json").read_text())
        if not all(part["passed"] for part in summary):
            raise SystemExit(f"Noise validation did not pass for {pair}")


if __name__ == "__main__":
    main()
