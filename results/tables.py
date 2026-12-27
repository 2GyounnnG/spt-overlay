"""Export the manuscript tables as CSV, preserving display precision and labels."""

import argparse
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=("main", "supplementary"))
    parser.add_argument("number", type=int)
    args = parser.parse_args()
    source = HERE / f"{args.section}_table_{args.number}.json"
    if not source.is_file():
        parser.error("No such table.")
    with source.open() as stream:
        saved = json.load(stream)
    writer = csv.writer(sys.stdout)
    for row in saved["manuscript_rows"]:
        writer.writerow(row["cells"])


if __name__ == "__main__":
    main()
