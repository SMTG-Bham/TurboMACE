"""Reading PLUMED output of path-integral runs (#60) and free-energy analysis of umbrella windows (#61)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = ["read_colvar"]


def read_colvar(path, exclude_bootstrap: bool = True) -> np.ndarray:
    """A PLUMED ``PRINT`` file as a structured array with the ``#! FIELDS`` names.

    Records written by a restart's bootstrap (the non-propagating update at the checkpoint step, listed in
    ``<path>.continuation.json`` by :class:`~turbomace.pimd.plumed.PlumedBias`) are dropped unless
    ``exclude_bootstrap`` is false, so a restarted run reads like an uninterrupted one."""
    path = Path(path)
    data = path.read_bytes()
    skip = []
    meta = Path(str(path) + ".continuation.json")
    if exclude_bootstrap and meta.exists():
        skip = [(b["start"], b["end"]) for b in json.loads(meta.read_text())["bootstrap"]]
    fields, rows, pos = None, [], 0
    for raw in data.split(b"\n"):
        start, pos = pos, pos + len(raw) + 1
        line = raw.decode()
        if line.startswith("#! FIELDS"):
            names = line.split()[2:]
            if fields is not None and names != fields:
                raise ValueError(f"{path}: the FIELDS line changes")
            fields = names
            continue
        if not line.strip() or line.startswith("#"):
            continue
        if any(a <= start < b for a, b in skip):
            continue
        rows.append(tuple(float(x) for x in line.split()))
    if fields is None:
        raise ValueError(f"{path} has no '#! FIELDS' line")
    return np.array(rows, dtype=[(f, "f8") for f in fields])
