"""Atomic, versioned checkpoints of path-integral runs (#59).

Layout of ``checkpoint_dir``:

* ``step<10 digits>/``: one complete checkpoint: ``.npy`` arrays (positions, momenta, masses, atomic numbers,
  image counters, cells, periodicity, walker ids, temperatures, the cached forces and energies the next step starts
  from, the thermostat heat), ``meta.json`` (schema name and version, the run configuration, step, model identity,
  bias state) and ``files/`` (snapshots of output files that must match this step, such as PLUMED's HILLS);
* ``latest``: the name of the newest complete checkpoint;
* ``walker_<id>/``: per-walker output files that a restart truncates back to the sizes recorded in the checkpoint.

A checkpoint is written to a temporary directory, its files flushed to disk (``fsync``), the directory renamed into
place and only then ``latest`` replaced (also through a rename), so a crash at any point leaves the previous
complete checkpoint in force. Older checkpoints beyond ``keep`` are removed afterwards.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

__all__ = ["SCHEMA", "VERSION", "latest", "load", "read_meta", "save", "truncate_outputs"]

SCHEMA = "turbomace.pimd.checkpoint"
VERSION = 1


def _fsync_file(path):
    with open(path, "rb") as f:
        os.fsync(f.fileno())


def _fsync_dir(path):
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def save(directory, step: int, arrays: dict, meta: dict, files: dict = None, keep: int = 1) -> Path:
    """Write checkpoint ``step`` under ``directory`` and point ``latest`` at it.

    ``arrays``: name to NumPy array; ``meta``: JSON-serialisable; ``files``: name to the path of a file to copy
    into the checkpoint's ``files/`` (its content at this moment)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = f"step{int(step):010d}"
    final = directory / name
    tmp = directory / f".{name}.tmp{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    for key, value in arrays.items():
        np.save(tmp / f"{key}.npy", np.ascontiguousarray(value), allow_pickle=False)
        _fsync_file(tmp / f"{key}.npy")
    if files:
        (tmp / "files").mkdir()
        for key, src in files.items():
            shutil.copyfile(src, tmp / "files" / key)
            _fsync_file(tmp / "files" / key)
        _fsync_dir(tmp / "files")
    with open(tmp / "meta.json", "w") as f:
        json.dump(dict(meta, schema=SCHEMA, version=VERSION, step=int(step)), f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    _fsync_dir(tmp)
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)
    _fsync_dir(directory)
    pointer = directory / f".latest.tmp{os.getpid()}"
    with open(pointer, "w") as f:
        f.write(name + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(pointer, directory / "latest")
    _fsync_dir(directory)
    steps = sorted(p for p in directory.glob("step??????????") if p.is_dir())
    for old in steps[:-keep] if keep > 0 else []:
        if old != final:
            shutil.rmtree(old, ignore_errors=True)
    return final


def latest(directory):
    """Path of the newest complete checkpoint under ``directory``, or ``None``."""
    pointer = Path(directory) / "latest"
    if not pointer.is_file():
        return None
    path = Path(directory) / pointer.read_text().strip()
    if not (path / "meta.json").is_file():
        raise FileNotFoundError(f"{pointer} names {path.name}, which is not a complete checkpoint")
    return path


def read_meta(path) -> dict:
    """``meta.json`` of a checkpoint directory, after checking its schema and version (no arrays are read)."""
    path = Path(path)
    with open(path / "meta.json") as f:
        meta = json.load(f)
    if meta.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a path-integral checkpoint (schema {meta.get('schema')!r})")
    if int(meta.get("version", 0)) > VERSION:
        raise ValueError(f"{path} has checkpoint version {meta['version']}; this TurboMACE reads up to {VERSION}")
    return meta


def load(path):
    """``(arrays, meta)`` of a checkpoint directory, after checking its schema and version."""
    path = Path(path)
    meta = read_meta(path)
    arrays = {p.stem: np.load(p, allow_pickle=False) for p in path.glob("*.npy")}
    return arrays, meta


def truncate_outputs(sizes: dict):
    """Cut every output file back to the byte size recorded at the checkpoint (its content then), so no record
    written after the checkpoint survives a restart; a missing file is created empty when its size is 0."""
    for name, size in sizes.items():
        p = Path(name)
        if not p.exists():
            if size:
                raise FileNotFoundError(f"{p} is missing; the checkpoint expects {size} bytes")
            continue
        if p.stat().st_size < size:
            raise ValueError(f"{p} is shorter ({p.stat().st_size} bytes) than at the checkpoint ({size} bytes)")
        with open(p, "r+b") as f:
            f.truncate(size)


def _plain_record(v):
    """A JSON form of a driver argument: arrays and structures as digests, objects by their ``to_dict``."""
    from .config import array_digest

    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (np.integer, np.floating, np.bool_)):
        return v.item()
    if isinstance(v, dict):
        return {str(k): _plain_record(x) for k, x in v.items()}
    if hasattr(v, "to_dict"):
        return _plain_record(v.to_dict())
    if hasattr(v, "get_positions") and hasattr(v, "numbers"):  # ase.Atoms
        return {"atoms": array_digest(np.asarray(v.numbers, dtype=np.int64), np.asarray(v.positions, dtype=np.float64),
                                      np.asarray(v.cell.array, dtype=np.float64), np.asarray(v.pbc),
                                      np.asarray(v.get_masses(), dtype=np.float64))}
    if isinstance(v, (list, tuple)) and all(np.ndim(x) == 0 for x in v):
        return [_plain_record(x) for x in v]
    return {"array": array_digest(np.asarray(v, dtype=np.float64))}


def driver_record(run_dir, driver: str, args: dict, *, mutable=()):
    """Write ``run_dir/driver.json`` for a multi-stage driver (#144), or check that a resumed call has the same
    arguments (``ValueError`` naming the ones that differ). Returns ``run_dir`` as a path."""
    run_dir = Path(run_dir).absolute()
    run_dir.mkdir(parents=True, exist_ok=True)
    record = json.loads(json.dumps({"driver": driver, "args": _plain_record(args)}))  # as read back
    path = run_dir / "driver.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("driver") != driver:
            raise ValueError(f"{run_dir} holds a {old.get('driver')} run, not {driver}; use a new run_dir")
        bad = sorted(k for k in (set(old["args"]) | set(record["args"])).difference(mutable)
                     if old["args"].get(k) != record["args"].get(k))
        if bad:
            raise ValueError(f"{run_dir} was run with other {', '.join(bad)}; resume with the same arguments or "
                             "use a new run_dir")
    else:
        path.write_text(json.dumps(record, indent=1, sort_keys=True))
    return run_dir

