"""Atomic ASE snapshots for restarting searches between completed steps."""

import gzip
import zlib
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io.jsonio import decode, encode

from ._displacement_store import _atomic_write, _json, geometry_key, model_identity


def snapshot(atoms):
    """Encode only geometry and physical results. Keep arbitrary calculators out of the file."""
    if not isinstance(atoms.calc, SinglePointCalculator):
        raise TypeError("checkpoint needs an unmodified single-point snapshot")
    data = encode(atoms)
    key = geometry_key(atoms)
    if geometry_key(decode(data, always_array=False)) != key:
        raise ValueError("structure metadata cannot round-trip through ASE JSON")
    return {"atoms": data, "geometry": key, "energy": atoms.get_potential_energy(apply_constraint=False),
            "forces": atoms.get_forces(apply_constraint=False)}


def restore(record):
    atoms = decode(record["atoms"], always_array=False)
    if not isinstance(atoms, Atoms) or geometry_key(atoms) != record["geometry"]:
        raise ValueError("checkpoint geometry does not match its saved inputs")
    energy = float(record["energy"])
    forces = np.asarray(record["forces"], dtype=float)
    if (not np.isfinite(energy) or forces.shape != atoms.positions.shape
            or not np.isfinite(forces).all() or not np.isfinite(atoms.positions).all()):
        raise ValueError("invalid geometry or forces in checkpoint")
    atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces)
    return atoms


def write(path, model, settings, state):
    """Complete the record before replacing the previous checkpoint."""
    data = encode({"version": 1, "model": model_identity(model), "settings": _json(settings), "state": state})
    payload = gzip.compress(data.encode(), compresslevel=1, mtime=0)
    _atomic_write(Path(path), lambda f: f.write(payload))


def read(path, model, settings):
    data = Path(path).read_bytes()
    try:
        record = decode(gzip.decompress(data).decode(), always_array=False)
    except (EOFError, gzip.BadGzipFile, zlib.error, ValueError) as exc:
        raise ValueError("invalid or truncated search checkpoint") from exc
    if not isinstance(record, dict) or record.get("version") != 1 or "state" not in record:
        raise ValueError("unknown search checkpoint format")
    if record.get("settings") != _json(settings) or record.get("model") != model_identity(model):
        raise ValueError("checkpoint requires the same model and search settings")
    return record["state"]
