"""Read a staged reproduction tree and place derived files in its scratch area."""

import os
from pathlib import Path


def _join(variable, relative):
    try:
        base = Path(os.environ[variable])
    except KeyError as error:
        raise RuntimeError("Use simulations/reproduce.py to stage the archived workflow.") from error
    path = base / relative
    return str(path) + (os.sep if not relative or relative.endswith("/") else "")


def archive(relative):
    return _join("SPT_ROOT", relative)


def scratch(relative):
    return _join("SPT_TMP", relative)
