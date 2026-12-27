"""Adjacent candidate rules from the copied SP5k adapters."""
import ast
import csv
import json
import os
from pathlib import Path

import numpy as np

from point_operations import track_labels
from store import HERE

GATE = .40
NOTEBOOK = HERE / "vendor/fidl/FidlTrack_ambiguity.ipynb"


def adjacent_candidates(film):
    """Expand only the Cartesian products for actual adjacent frames."""
    size = np.diff(film.offsets)
    source = np.repeat(np.arange(len(film.xy)), np.repeat(np.r_[size[1:], 0], size))
    products = size[:-1] * size[1:]
    ends = np.r_[0, np.cumsum(products)]
    nonempty = products > 0
    n = size[1:][nonempty]
    starts = film.offsets[1:-1][nonempty]
    target = np.repeat(starts, products[nonempty])
    target += (np.arange(ends[-1]) - np.repeat(ends[:-1], products)) % np.repeat(n, products[nonempty])
    delta = film.xy[target] - film.xy[source]
    distance2 = np.einsum("ij,ij->i", delta, delta)
    keep = distance2 <= GATE**2
    return source[keep], target[keep], distance2[keep]


def fidl_and_izeddin(film, lap, candidates):
    source, target, _ = candidates
    outgoing = np.bincount(source, minlength=len(lap))
    incoming = np.bincount(target, minlength=len(lap))
    marks = (lap >= 0) & (outgoing > 1)
    documented = lap.copy()
    documented[marks] = -1
    # Notebook cell 8 splits before the row flagged by cell 6.
    notebook = lap.copy()
    keep = lap >= 0
    notebook[keep & marks[np.maximum(lap, 0)]] = -1
    conservative = np.full_like(lap, -1)
    unique = (outgoing[source] == 1) & (incoming[target] == 1) & (incoming[source] <= 1)
    conservative[source[unique]] = target[unique]
    return notebook, documented, conservative


def official_notebook(film, links, folder):
    """SP5k notebook cells 6 and 8 with only local CSV parameter substitutions."""
    folder.mkdir(parents=True, exist_ok=True)
    spots = str(folder / "spots.csv")
    tracks = str(folder / "tracks.csv")
    labels, _ = track_labels(film, links)
    order = np.lexsort((film.frame, labels))
    for path, header, data in (
        (spots, ("frame", "x_um", "y_um"), zip(film.frame, *film.xy.T)),
        (tracks, ("track", "frame", "x_um", "y_um"),
         zip(labels[order], film.frame[order], *film.xy[order].T)),
    ):
        with Path(path).open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            writer.writerows(data)
    parameters = dict(traj_path=tracks, spot_path=spots, traj_frame_col=1, spt_frame_col=0,
                      getAmbiguityFrom="spots", link_dist=GATE, show_ambiguous_disps=False)
    namespace = dict(np=np, os=os, **parameters)
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    for index in (6, 8):
        source = ast.parse("".join(cells[index]["source"]))
        source.body = [node for node in source.body if not (
            isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in parameters)]
        exec(compile(source, str(NOTEBOOK), "exec"), namespace)
    np.testing.assert_array_equal(namespace["tab"][:, :2],
                                  np.column_stack((labels[order], film.frame[order])))
    split = namespace["tab_noa"][:, 0]
    keep = (split[:-1] == split[1:]) & (labels[order[:-1]] == labels[order[1:]])
    notebook = np.full_like(links, -1)
    notebook[order[:-1][keep]] = order[1:][keep]
    documented = links.copy()
    documented[order[namespace["tab"][:, 4] > 0]] = -1
    return notebook, documented
