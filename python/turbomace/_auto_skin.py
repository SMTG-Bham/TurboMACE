"""Automatic list admission for small, repeated CUDA host calls."""

import numpy as np
import torch

from . import _core
from ._batching import _is_device_oom
from ._repeated import _MP, _MPA
from ._stress import stress_volume
from .neighbors import SkinGraphBuilder, _same_flags

try:
    from ase import Atoms as _Atoms
except ImportError:  # ASE is optional
    _Atoms = ()


def _build_width(model, atoms, nl):
    """Sampling selects a padding width only. It never authorises reuse."""
    n = len(atoms)
    step = max(1, n // 16)
    sample = atoms.positions[::step].copy()
    cell = atoms.cell.array
    previous = getattr(model, "_auto_probe", None)
    model._auto_probe = n, cell.copy(), sample
    if nl is not None:
        ref = nl._ref
        if ref["n"] != n:
            return None
        old_cell = ref["cell"]
        old = ref["pos"][::step].copy()
    elif previous is not None and previous[0] == n:
        _, old_cell, old = previous
    else:
        return None
    if not _core._skin_small_motion(sample, old, .48):
        return None
    if cell.tobytes() != old_cell.tobytes() and not np.max(np.abs(cell - old_cell)) <= .25:
        return None
    if nl is None:
        if _core._skin_small_motion(sample, old, .04):
            return .04
        return .16 if _core._skin_small_motion(sample, old, .16) else .32
    if model._auto_hits >= 4:
        return nl.skin
    if nl.skin >= .32 and not model._auto_hits:
        return None
    return min(.32, 2 * nl.skin)


def _run(model, atoms, stress):
    nl = getattr(model, "_auto_nl", None)
    pos, cell, pbc = atoms.positions, atoms.cell.array, atoms.pbc
    if nl is not None:
        ref = nl._ref
        fixed = cell.tobytes() == ref["cell"].tobytes()
        # The same sufficient fixed-cell test as SkinGraphBuilder. It
        # checks every coordinate. Use the complete strain test otherwise.
        small = (fixed and pos.flags.c_contiguous and _same_flags(atoms.numbers, ref["numbers"])
                 and _same_flags(pbc, ref["pbc"]) and _core._skin_small_motion(pos, ref["pos"], nl.skin))
        if small or nl.reusable(atoms):
            model._auto_hits += 1
            volume = model._auto_volume if fixed else None
            index = model._cuda_index()
            if torch.cuda.current_device() == index:
                return model._compute_skin_cuda(atoms, ref, cell, pbc, pos, stress, False, {}, volume)
            with torch.cuda.device(index):
                return model._compute_skin_cuda(atoms, ref, cell, pbc, pos, stress, False, {}, volume)
        model._auto_nl = None

    width = _build_width(model, atoms, nl)
    if width is None:
        return None
    nl = SkinGraphBuilder(model.r_max, model.species_of, skin=width, backend="cuda")
    nl.device_lists = len(atoms)
    with torch.cuda.device(model._cuda_index()):
        topology = nl.topology(atoms)
        volume = stress_volume(cell, pbc)
        result = model._compute_skin_cuda(atoms, *topology, stress, False, {}, volume)
    if result is not None:
        model._auto_hits = 0
        model._auto_volume = volume
        model._auto_nl = nl
    return result


def evaluate(model, atoms, stress):
    """Return None for a fresh evaluation on ineligible inputs or a cache miss."""
    if (not isinstance(atoms, _Atoms) or atoms.numbers.dtype.kind not in "iu"
            or atoms.numbers.shape != (len(atoms),) or atoms.positions.dtype != np.float64
            or atoms.positions.shape != (len(atoms), 3)):
        return None
    supported = getattr(model, "_auto_skin_supported", None)
    if supported is None:
        supported = model._sm100_repeated() and " ".join(op.op for op in model.program.ops) in (_MP, _MPA)
        model._auto_skin_supported = supported
    if not supported:
        return None
    try:
        return _run(model, atoms, stress)
    except RuntimeError as exc:
        if not _is_device_oom("cuda", exc):
            raise
    # Drop the padded list before retrying the ordinary tight cutoff.
    model._auto_nl = model._auto_probe = None
    torch.cuda.empty_cache()
    return None
