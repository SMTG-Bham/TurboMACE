"""Validated force records and a read-only ASE finite-displacement cache.

Grouped columns store only raw forces. Other records also store the native energy, so resuming
never depends on ASE's cache layout. ASE reads copies through a bounded adapter.
"""

from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np


def _normalise(value):
    """Deterministic JSON identity, including array dtype, shape and contents."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return _normalise(value.tolist())
        array = np.ascontiguousarray(value)
        return {"dtype": array.dtype.str, "shape": list(array.shape),
                "sha256": hashlib.sha256(array.tobytes()).hexdigest()}
    if isinstance(value, np.generic):
        return _normalise(value.item())
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            raise ValueError("finite-displacement metadata keys must be strings")
        return {k: _normalise(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_normalise(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return {f.name: _normalise(getattr(value, f.name)) for f in fields(value)}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    # Standard ASE structures may carry objects such as Spacegroup in info.
    # Preserve their type and public serialization without using repr/address.
    todict = getattr(value, "todict", None)
    if callable(todict):
        return {"type": f"{type(value).__module__}.{type(value).__qualname__}",
                "data": _normalise(todict())}
    raise ValueError(f"unsupported finite-displacement metadata type: {type(value).__name__}")


def _json(value):
    return json.dumps(_normalise(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def atoms_identity(atoms):
    """Include all supplied arrays/features; calculators and cached results are excluded."""
    return dict(arrays=atoms.arrays, cell=np.asarray(atoms.cell), pbc=atoms.pbc,
                info=atoms.info, celldisp=atoms.get_celldisp(),
                constraints=[constraint.todict() for constraint in atoms.constraints])


def geometry_key(atoms):
    return hashlib.sha256(_json(atoms_identity(atoms)).encode()).hexdigest()


def model_identity(model):
    """Fingerprint loaded programs/settings; custom models supply provenance.

    Native engine.set_options() has no readback API. Persistent runs require the
    model's radial options to remain as loaded; construct a new model to change
    them rather than mutating the engine behind the model's configuration.
    """
    from .model import TurboMACE

    if isinstance(model, TurboMACE):
        program = model.program
        engine = model.engine
        identity = dict(
            kind="TurboMACE", meta=program.meta,
            ops=[op.to_json() for op in program.ops], tensors=program.tensors,
            settings={name: getattr(model, name) for name in (
                "device", "precision", "radial", "spline_tol", "spline_mem_budget", "dispersion")},
        )
        if getattr(model, "_metal_auto_budget", False):
            identity["settings"]["metal_auto_budget"] = True
        # TF32 is a live engine option, not part of model.precision: changing it
        # must invalidate saved finite differences even on the same model object.
        # Include switches used to select arithmetic paths as well as the actual
        # native engine type (CPU ISA and precision/backend implementation).
        identity["runtime"] = dict(
            engine=f"{type(engine).__module__}.{type(engine).__qualname__}",
            tf32=getattr(engine, "tf32", False),
            graph_embeddings=getattr(model, "_hx_per_system", None),
            environment={key: value for key, value in os.environ.items()
                         if key.startswith(("TM_", "TURBOMACE_"))
                         or key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        )
        # Native rebuilds must not silently reuse records from an older engine.
        import sys
        native = {}
        for name, mod in sorted(sys.modules.copy().items()):
            path = getattr(mod, "__file__", None)
            relevant = name.startswith("turbomace._core") or (model.is_hip and name == "turbomace._hip")
            if relevant and path:
                stat = os.stat(path)
                native[name] = [stat.st_size, stat.st_mtime_ns]
        identity["native_build"] = native
    else:
        fingerprint = getattr(model, "checkpoint_fingerprint", None)
        if not callable(fingerprint):
            raise ValueError("checkpoint_dir requires a TurboMACE model or a custom model with "
                             "checkpoint_fingerprint() describing every force-model setting")
        identity = dict(kind=f"{type(model).__module__}.{type(model).__qualname__}",
                        fingerprint=fingerprint())
        if identity["fingerprint"] is None:
            raise ValueError("checkpoint_fingerprint() must return a stable model identity")
    return hashlib.sha256(_json(identity).encode()).hexdigest()


@contextmanager
def checkpoint_store(checkpoint_dir, manifest):
    """Hold an advisory lock; interrupted jobs release it without stale lock recovery."""
    if checkpoint_dir is None:
        with tempfile.TemporaryDirectory(prefix="tm-displacements-") as directory:
            yield ForceStore(Path(directory), persistent=False)
        return

    import fcntl

    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"checkpoint directory is already in use: {directory}") from exc
        try:
            expected = _json(dict(format=1, **manifest))
            path = directory / "manifest.json"
            if path.exists():
                if path.read_text() != expected:
                    raise ValueError("checkpoint manifest does not match the model, structures, "
                                     "ASE version or calculation settings; use another checkpoint_dir")
            else:
                if (directory / "forces").exists():
                    raise ValueError("checkpoint has force records but no manifest")
                _atomic_write(path, lambda stream: stream.write(expected.encode()))
            yield ForceStore(directory, persistent=True)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _atomic_write(path, write, *, durable=True):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
            temporary = Path(stream.name)
            write(stream)
            stream.flush()
            if durable:
                os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class ForceStore:
    """Bounded host records with disk spill; persistent entries are written at once.

    Keeping small runs in memory avoids per-displacement file writes.
    Large runs spill beyond 64 MiB, independent
    of the number of displacement geometries. Incomplete/corrupt disk entries
    are recomputed on resume.
    """

    def __init__(self, directory, *, persistent=False, memory_budget=64 << 20):
        self.directory = Path(directory) / "forces"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.persistent = persistent
        self.memory_budget = memory_budget
        self._resident = OrderedDict()
        self._resident_bytes = 0
        self._spilled = set()

    def get(self, atoms, key=None):
        key = geometry_key(atoms) if key is None else key
        return self.get_by_key(key, len(atoms))

    def get_by_key(self, key, natoms):
        """Read one validated record without reconstructing its input geometry."""
        force_only = key.startswith("force-")
        if key in self._resident:
            self._resident.move_to_end(key)
            energy, forces = self._resident[key]
            valid = (forces.shape == (natoms, 3) and (energy is None if force_only else np.isfinite(energy))
                     and np.isfinite(forces).all())
            return (energy, forces.copy()) if valid else None
        if not self.persistent and key not in self._spilled:
            return None
        path = self.directory / f"{key}.npz"
        try:
            with np.load(path, allow_pickle=False) as record:
                if force_only and "energy" in record:
                    return None
                energy = None if force_only else float(record["energy"])
                forces = np.array(record["forces"], dtype=np.float64, copy=True)
                valid = (str(record["key"]) == key and forces.shape == (natoms, 3)
                         and (force_only or np.isfinite(energy)) and np.isfinite(forces).all())
                return (energy, forces) if valid else None
        except (OSError, ValueError, TypeError, OverflowError, KeyError, EOFError, zipfile.BadZipFile):
            return None

    def put_by_key(self, key, natoms, energy, forces):
        """:meth:`put` for a geometry known only by its key and atom count (results gathered from other ranks)."""
        return self.put(range(natoms), energy, forces, key=key)

    def put(self, atoms, energy, forces, key=None):
        key = geometry_key(atoms) if key is None else key
        forces = np.array(forces, dtype=np.float64, copy=True)
        force_only = key.startswith("force-")
        if force_only != (energy is None):
            raise ValueError("only decoded displacement force records omit the energy")
        if (forces.shape != (len(atoms), 3) or not np.isfinite(forces).all()
                or (not force_only and not np.isfinite(energy))):
            raise ValueError("cannot checkpoint nonfinite displacement results")
        energy = None if force_only else float(energy)
        if self.persistent or forces.nbytes > self.memory_budget:
            self._persist(key, energy, forces)
        if key in self._resident:
            self._resident_bytes -= self._resident.pop(key)[1].nbytes
        if forces.nbytes > self.memory_budget:
            return
        while self._resident_bytes + forces.nbytes > self.memory_budget:
            old_key, (old_energy, old_forces) = self._resident.popitem(last=False)
            if not self.persistent:
                self._persist(old_key, old_energy, old_forces)
            self._resident_bytes -= old_forces.nbytes
        self._resident[key] = (energy, forces)
        self._resident_bytes += forces.nbytes

    def _persist(self, key, energy, forces):
        path = self.directory / f"{key}.npz"
        data = dict(key=key, forces=forces)
        if energy is not None:
            data["energy"] = np.float64(energy)
        _atomic_write(path, lambda stream: np.savez(stream, **data), durable=self.persistent)
        self._spilled.add(key)


class ASEForceCache(Mapping):
    """Expose bounded force records to ASE's read-only numerical analysis.

    ``entries`` maps ASE displacement names to ``(geometry_key, atom_count)``.
    Only that small index is retained here; arrays stay in the bounded store
    and are copied on each read because ASE's force corrections mutate them.
    The adapter deliberately has no write/lock interface: native evaluation
    must finish before ASE's ``read`` or ``get_vibrations`` is called.
    """

    writable = False

    def __init__(self, store, entries, directory):
        self._store = store
        self._entries = dict(entries)
        self.directory = Path(directory)

    def __getitem__(self, label):
        key, natoms = self._entries[label]
        record = self._store.get_by_key(key, natoms)
        if record is None:
            raise RuntimeError("ASE requested a missing or mismatched displacement force record")
        return {"forces": record[1]}

    def __iter__(self):
        return iter(self._entries)

    def __len__(self):
        return len(self._entries)
