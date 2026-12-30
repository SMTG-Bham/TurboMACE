"""Batch handling shared by the batched workflow drivers (:class:`turbomace.md.MD`, :class:`turbomace.relax.Relaxation`).

Both drivers take a list of structures, check their queue limits, split the run into element groups whose
radial spline tables fit the engine's budget, fill batches up to an atom budget and, on a CUDA out-of-memory
error, return the batch's structures to the queue and halve the budget. The steps they share live here; the
admission rules themselves differ (MD batches run to the end in queue order, relaxation refills in flight
with a look-ahead and a dense-Hessian budget) and stay in the drivers.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from ._memory import _auto_max_atoms, _is_oom


def _structure_list(structures):
    """``(structures as a list, single)``: one ``ase.Atoms`` is accepted like ``TurboMACE.compute`` accepts
    it, and its caller then returns one result instead of a list."""
    from ase import Atoms

    if isinstance(structures, Atoms):
        return [structures], True
    return list(structures), False


_ATOMS_FIELDS = {"_cellobj", "_pbc", "_celldisp", "_constraints", "_calc", "arrays", "info"}


def _copy_atoms(atoms):
    """``atoms.copy()``, some five times faster for an ``ase.Atoms`` without constraints: most of the time goes into the
    arguments of its constructor. Everything else (subclasses, further attributes) is left to ``Atoms.copy``."""
    from ase import Atoms
    from ase.cell import Cell

    if type(atoms) is not Atoms:
        return atoms.copy()
    old = vars(atoms)
    if old.keys() != _ATOMS_FIELDS or old["_constraints"]:
        return atoms.copy()
    new = Atoms.__new__(Atoms)
    vars(new).update(_cellobj=Cell(old["_cellobj"].array.copy()), _pbc=old["_pbc"].copy(),
                     _celldisp=old["_celldisp"].copy(), _constraints=[], _calc=None,
                     arrays={name: a.copy() for name, a in old["arrays"].items()},
                     info=copy.deepcopy(old["info"]) if old["info"] else {})
    return new


def _validate_batch_limits(**limits):
    """Reject invalid queue limits before any structures are admitted."""
    for name, value in limits.items():
        if value is not None and (not math.isfinite(value) or value <= 0 or int(value) != value):
            raise ValueError(f"{name} must be a positive integer or None")


def _atom_budget(max_atoms, dev, kind, tm) -> int:
    """Atoms per batch: ``max_atoms`` if given, else the device default (native free memory on CUDA/HIP)."""
    if kind == "hip":
        dev = tm.device  # the owning engine fixes the native ordinal
    return int(max_atoms) if max_atoms else _auto_max_atoms(dev, kind, tm)


def _is_cuda_oom(kind, exc: BaseException) -> bool:
    """Whether ``exc`` is an allocation failure the drivers back off from (CUDA only: the CUDA engine
    stays usable after one, and the CPU engine has no device memory to free)."""
    if getattr(exc, "device_oom", False):  # e.g. turbomace.gaudi.GaudiOutOfMemory (host-tensor models)
        return True
    return kind == "cuda" and _is_oom(exc)


def _is_device_oom(kind, exc: BaseException) -> bool:
    """Recognise allocation errors without mistaking other HIP runtime failures for OOM."""
    if kind == "hip":
        from ._hip_backend import load_backend

        if isinstance(exc, getattr(load_backend(), "OutOfMemoryError", ())):
            return True
        # The resident drivers also allocate tensors. Host inference does
        # not require torch or a ROCm environment.
        import sys

        torch = sys.modules.get("torch")
        return bool(torch is not None and getattr(torch.version, "hip", None)
                    and isinstance(exc, torch.cuda.OutOfMemoryError))
    return _is_cuda_oom(kind, exc)


def _release_device_workspace(kind, model, workspace=True):
    """Release retryable workspace using the owning backend's allocator.

    ``workspace=False`` keeps the engine's workspace and returns only the allocator caches (``TurboMACE.compute`` on
    CUDA backs off this way)."""
    engine = getattr(model, "engine", None)
    release = getattr(engine, "release_workspace", None)
    if workspace and callable(release):
        release()
    if kind == "hip" and hasattr(model, "_hx_cache"):
        model._hx_cache = None
    if kind == "cuda":
        import torch

        from . import _graphed

        _graphed._POOLS.clear()
        torch.cuda.empty_cache()


def _halved_budget(n_atoms: int) -> int:
    """Atom budget after a batch of ``n_atoms`` ran out of memory."""
    return max(1, n_atoms // 2)


def _dispersion_inputs(tm, charges, cell, pbc, items, polar=None):
    """Extra ``compute_torch`` arguments for a dispersion-corrected or polar model: cells, periodicity and the
    systems' total charges (``charges``: ``Dispersion.charges_from_atoms`` over all structures, indexed
    by ``_Item.index``), plus a polar model's charges, spin multiplicities and external fields (``polar``:
    :func:`_polar_inputs`). Empty for a model with neither, which may not accept them."""
    kw = {}
    idx = [it.index for it in items]
    if getattr(tm, "dispersion", None) is not None:
        kw = dict(cells=cell, pbc=pbc, total_charges=None if charges is None else charges[idx])
    if polar is not None:
        from .polar import reconcile_charges

        q = reconcile_charges(kw.get("total_charges"), polar["total_charge"][idx])
        kw.update(cells=cell, pbc=pbc, total_charges=q, total_spins=polar["total_spin"][idx],
                  external_fields=polar["external_field"][idx])
    return kw


def _polar_inputs(tm, structures):
    """A polar model's per-structure charge, spin multiplicity and external field (``None`` otherwise). A MACELES
    model takes them too (the defaults, which it ignores), so that its cells and periodic flags reach it, and a
    MACEField model reads its external field from them."""
    if not getattr(tm, "takes_system_inputs", False):  # is_polar, is_les or is_field
        return None
    from .polar import inputs_from_atoms

    return inputs_from_atoms(structures)


def _dispersion_charges(tm, structures):
    """Total charge of every structure for a dispersion-corrected model (``None`` otherwise or for D3)."""
    disp = getattr(tm, "dispersion", None)
    return None if disp is None else disp.charges_from_atoms(structures)


def _element_groups(tm, dev, items):
    """Split the run into parts whose radial spline tables fit the engine's memory budget.

    Normally one part holds every structure, with the tables built once for all the run's elements.
    Tables grow with the number of element pairs for models with pair-dependent radials (e.g.
    MACE-OMAT-0). An engine that raises when they exceed the budget has the structures grouped by
    element set, greedily merging sets while the union still fits, and the parts run one after
    another with their own tables (warned once). The CPU, CUDA and Metal engines fall back to the
    exact radial MLP with their own warning instead, so their runs are not split.
    """
    if not items:
        return []
    species = np.asarray(tm.species_of(np.concatenate([it.numbers for it in items])), dtype=np.int64)
    stride = int(species.max(initial=0)) + 1
    keys = np.repeat(np.arange(len(items)), [it.n for it in items])
    keys *= stride
    keys += species
    system, species = np.divmod(np.unique(keys), stride)
    union = np.unique(species).tolist()
    # Each (system, species) occurs once. Equality means every system has the full set.
    if len(species) == len(items) * len(union) or _tables_fit(tm, dev, union):
        return [(union, items)]
    import warnings

    from ._warn import TurboMACEWarning

    # Only materialise individual keys on a split. Repeated boundaries retain empty systems.
    boundaries = np.bincount(system, minlength=len(items)).cumsum()[:-1]
    sets: dict = {}
    for it, key in zip(items, np.split(species, boundaries)):
        sets.setdefault(tuple(key.tolist()), []).append(it)
    parts, cur, cur_items = [], set(), []
    for key in sorted(sets, key=lambda k: (-len(k), k)):
        if cur_items and not _tables_fit(tm, dev, sorted(cur | set(key))):
            parts.append((sorted(cur), cur_items))
            cur, cur_items = set(), []
        cur |= set(key)
        cur_items = cur_items + sets[key]
    parts.append((sorted(cur), cur_items))
    warnings.warn(f"radial spline tables for all {len(union)} elements of the run exceed the spline memory "
                  f"budget; relaxing {len(parts)} groups of structures by element set one after another. "
                  "Raise the budget (turbomace.load(..., spline_mem_budget=bytes)) to batch them together.",
                  TurboMACEWarning, stacklevel=3)
    return parts


def _set_present_elements(tm, elements):
    if hasattr(tm, "models"):
        for model in tm.models:
            _set_present_elements(model, model.species_of(elements).tolist())
    elif hasattr(tm, "engine"):
        tm.engine.set_present_elements(elements)


def _tables_fit(tm, dev, elements):
    """Whether the engine can build spline tables for ``elements`` (an engine that raises over the budget)."""
    if hasattr(tm, "models"):
        return all(_tables_fit(model, dev, model.species_of(elements).tolist()) for model in tm.models)
    if not hasattr(tm, "engine") or (not getattr(tm, "is_cuda", False) and not getattr(tm, "is_metal", False)):
        return True
    import torch

    tm.engine.set_present_elements(list(elements))
    f64 = dict(dtype=torch.float32 if dev.type == "mps" else torch.float64, device=dev)  # (MPS: no float64)
    i32 = dict(dtype=torch.int32, device=dev)
    # a dispersion-corrected model, or one that reads per-system inputs (polar, MACELES), needs a cell for the probe
    # too: one isolated atom
    plain = getattr(tm, "dispersion", None) is None and not getattr(tm, "takes_system_inputs", False)
    extra = {} if plain else dict(
        cells=torch.zeros((1, 3, 3), **f64), pbc=torch.zeros((1, 3), dtype=torch.bool, device=dev))
    try:  # one atom, no edges: prepares the tables only
        tm.compute_torch(torch.zeros((1, 3), **f64), torch.tensor([elements[0]], **i32),
                         torch.zeros(1, **i32), torch.zeros(0, **i32), torch.zeros(0, **i32),
                         torch.zeros((0, 3), **f64), 1, forces=False, virial=False, **extra)
    except RuntimeError as exc:
        if "spline tables" in str(exc):
            return False
        raise
    return True
