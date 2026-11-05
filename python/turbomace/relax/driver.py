"""Batched structure relaxation driving the TurboMACE engine directly.

Structures wait in a host-side queue and are relaxed together on the model's device. Each step
evaluates the whole batch in one engine call, moves every live structure with the chosen optimiser
and synchronises with the host once, to read a small status tensor (whether the neighbour list must
be rebuilt and how many structures have finished).

**In-flight refill.** A structure that converges, fails or runs out of steps is frozen (zero step)
but stays in the engine graph until the next *refill*, which returns the finished structures,
compacts the batch and admits queued ones. Every refill changes the graph, so it costs a
neighbour-list rebuild and the engine's graph preparation; frozen structures cost engine time on
every step they remain. ``refill="auto"`` balances the two: it refills whenever the skin forces a
rebuild anyway (the refill is then free), and otherwise once the time lost to frozen atoms since the
last refill exceeds the measured cost of a refill (the ski-rental rule, at most twice the cost of the
best fixed choice). ``"eager"`` refills as soon as anything finishes; a number ``t`` refills once
fewer than ``t`` of the batch's atoms are still live.

**Cost model.** A step of ``n`` atoms takes ``t(n) = a + b n``: a fixed part ``a`` (kernel launches,
the optimiser, the host sync) and a part per atom ``b``, fitted online to the plain steps (no refill,
no rebuild) with exponential forgetting. Frozen atoms that queued structures could replace waste their
share ``t(n) / n`` of every step; frozen atoms with nothing to replace them waste only ``b`` (removing
them saves the per-atom work, not the fixed part). The same model decides batching: ``k`` structures
in one batch cost ``a + b sum(n_i)`` per step against ``sum(a + b n_i)`` alone, so batching saves
``(k - 1) a`` per step and the refill rule bounds what frozen atoms cost. ``batching="auto"`` therefore
batches whatever fits the atom budget together; a structure runs alone when nothing else fits next to
it (on an A100, batching was never slower than serial, 1.1x faster at 4096 atoms per structure and
equal from 8000, where one structure fills the budget; see ``PERF_NOTES.md``).

**Neighbour lists** are TurboMACE's own (:func:`turbomace.neighbors.batched_neighbor_list`), built
at ``r_max + skin`` and reused under the strain-aware rule of
:func:`turbomace.neighbors.skin_bound`, so a changing cell does not force rebuilds.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import torch

from .._graph_version import next_graph_version
from ..neighbors import batched_neighbor_list, image_shifts, skin_bound, skin_reference
from .filters import ExpCell, as_cell_filter
from .optimizers import BFGS, LBFGS, Layout, Optimizer, StepContext

LOOKAHEAD = 64           # queued structures examined past one that does not fit
BFGS_BUDGET = 2 << 30    # bytes of padded inverse Hessians per batch
_BYTES_PER_ATOM = {"fp32": 2.4e6, "fp64": 4.8e6}  # CUDA working set per atom for auto max_atoms
_STEP_OVERHEAD = {"cuda": 3e-3, "cpu": 1e-3}  # prior for the fixed part of a step (s), until fitted
_DEFAULT_CPU_MAX_ATOMS = 4096


@dataclass
class RelaxResult:
    """Outcome of one structure.

    Attributes
    ----------
    atoms : ase.Atoms
        Final structure, with a ``SinglePointCalculator`` holding the final energy, forces and (for
        a variable cell) stress. A failed structure is returned with its input geometry.
    energy : float
        Final energy in eV (NaN if ``failed``).
    converged : bool
        Whether the force criterion was met.
    failed : bool
        Stopped early: non-finite energy or forces, or the cell volume left
        ``VOLUME_RANGE`` of its start (or a single structure ran out of device memory).
    steps : int
        Optimiser steps taken; each is followed by one evaluation, so the trial points of a line search count.
        A structure stopped by the step limit in the middle of a line search is moved back to the lowest point of
        that line and evaluated there once more; that move is not counted (``Optimizer.retreat``).
    domain : turbomace.dd.DomainSystem or None
        With ``domains``: this rank's part of the run (its atoms in ``domain.atoms``).
    """

    atoms: object
    energy: float
    converged: bool
    failed: bool
    steps: int
    domain: Optional[object] = None


@dataclass
class RelaxStats:
    """Counters of one :func:`relax` call (for benchmarks)."""

    steps: int = 0
    rebuilds: int = 0
    refills: int = 0
    host_syncs: int = 0
    oom_retries: int = 0
    wall: float = 0.0
    max_atoms: int = 0
    batch_atoms: List[int] = field(default_factory=list)
    step_time_per_atom: float = 0.0  # b of the fitted step time a + b n (s per batch atom)
    step_overhead: float = 0.0       # a of the fitted step time (s)
    refill_costs: List[float] = field(default_factory=list)  # measured extra time of each refill (s)


@dataclass
class _Item:
    index: int
    numbers: np.ndarray
    positions: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    steps_done: int = 0
    masses: Optional[np.ndarray] = None
    cons: list = field(default_factory=list)  # [(constraint, data)] (turbomace.constraints)

    @property
    def n(self):
        return len(self.numbers)


class _Batch:
    """Packed state of the structures on the device. Atoms are grouped by system, in system order;
    optimiser rows are the atom rows followed by three cell rows per system (variable cell)."""

    def __init__(self, items, dev, cellf, species_of, opt, max_rows):
        relax_cell = cellf.variable_cell
        self.items = list(items)
        self.counts = [it.n for it in items]
        S = len(items)
        cat = np.concatenate
        self.numbers = torch.from_numpy(cat([it.numbers for it in items]).astype(np.int64)).to(dev)
        self.species = torch.from_numpy(
            np.asarray(species_of(cat([it.numbers for it in items])), dtype=np.int32)).to(dev)
        self.s = torch.from_numpy(cat([it.positions for it in items])).to(dev)
        self.masses = torch.from_numpy(cat([it.masses for it in items]).astype(np.float64)).to(dev)
        self.ref_cell = torch.from_numpy(np.stack([it.cell for it in items])).to(dev)
        self.pbc = torch.from_numpy(np.stack([it.pbc for it in items])).to(dev)
        self.cf = torch.tensor(self.counts, dtype=torch.float64, device=dev)
        self.x_cell = torch.zeros((S, 3, 3), dtype=torch.float64, device=dev)
        self.steps = torch.tensor([it.steps_done for it in items], dtype=torch.int64, device=dev)
        z = lambda dt: torch.zeros(S, dtype=dt, device=dev)  # noqa: E731
        self.done, self.converged, self.failed = z(torch.bool), z(torch.bool), z(torch.bool)
        self.retreated = z(torch.bool)  # moved back by Optimizer.retreat at the step limit: stops at the next step
        self.energy = torch.full((S,), float("nan"), dtype=torch.float64, device=dev)
        self.forces = torch.zeros_like(self.s)
        self.stress = torch.zeros((S, 3, 3), dtype=torch.float64, device=dev)
        self.opt_state = opt.new_state(self.s.shape[0] + (3 * S if relax_cell else 0), S, max_rows, self.s)
        self.relax_cell, self.cellf = relax_cell, cellf
        self.nl = None
        self.finish(dev)

    def finish(self, dev):
        """Rebuild the index tensors from ``counts`` (host data only, no sync)."""
        S, counts = len(self.counts), np.asarray(self.counts, dtype=np.int64)
        self.n_atoms = int(counts.sum())
        sysi = np.repeat(np.arange(S), counts)
        self.system = torch.from_numpy(sysi).to(dev)
        self.system32 = self.system.to(torch.int32)
        local = np.arange(self.n_atoms) - np.repeat(np.cumsum(counts) - counts, counts)
        if self.relax_cell:
            row_sys = np.concatenate([sysi, np.repeat(np.arange(S), 3)])
            local = np.concatenate([local, np.tile(np.arange(3), S) + np.repeat(counts, 3)])
            max_rows = int(counts.max(initial=0)) + 3
        else:
            row_sys, max_rows = sysi, int(counts.max(initial=0))
        cell_sys = cell_dense = cell_scale = None
        if self.relax_cell:
            cell_sys, cell_dense = Layout.cell_index(counts, dev)
            cell_scale = self.cellf.stiffness_scale(self.ref_cell, self.cf)
        self.layout = Layout(torch.from_numpy(row_sys).to(dev), S, torch.from_numpy(local).to(dev),
                             max_rows, cell_sys, cell_dense, cell_scale)
        from ..constraints import BatchConstraints

        # the projections use unit weights (the optimiser's metric); cell: the reference cells (fixed cell: the cell)
        self.cons = BatchConstraints.build([it.cons for it in self.items], np.cumsum(counts) - counts, S, dev,
                                           torch.ones(self.n_atoms, dtype=torch.float64, device=dev), self.masses)

    @property
    def cell(self):
        """The reference cells: what the constraints' image shifts use (constraints that need them only run at a
        fixed cell)."""
        return self.ref_cell


def _split_join(t, n_atoms, n_sys, cell, dim, atom_idx=None, sys_idx=None):
    """Gather the rows of kept atoms/systems from a row-indexed tensor (atom rows, then cell rows)."""
    if dim == 1:
        t = t.transpose(0, 1)
    a = t[:n_atoms] if atom_idx is None else t[:n_atoms][atom_idx]
    if cell:
        c = t[n_atoms:].reshape(n_sys, 3, *t.shape[1:])
        c = c if sys_idx is None else c[sys_idx]
        return a, c.reshape(-1, *t.shape[1:])
    return a, None


def _join_rows(parts_a, parts_c, cell, dim):
    out = torch.cat(parts_a + (parts_c if cell else []), 0)
    return out.transpose(0, 1) if dim == 1 else out


def _merge(old: Optional[_Batch], keep: List[int], new: Optional[_Batch], opt, dev) -> Optional[_Batch]:
    """Compact ``old`` to the systems ``keep`` and append the fresh batch ``new``."""
    if old is None or not keep:
        return new
    S_old, N_old, cell = len(old.counts), old.n_atoms, old.relax_cell
    sys_idx = torch.tensor(keep, dtype=torch.int64, device=dev)
    keep_mask = torch.zeros(S_old, dtype=torch.bool, device=dev)
    keep_mask[sys_idx] = True
    atom_idx = torch.nonzero(keep_mask[old.system]).squeeze(1)  # refill steps only: syncs
    b = old
    b.items = [old.items[k] for k in keep]
    b.counts = [old.counts[k] for k in keep]
    for name in ("numbers", "species", "s", "forces", "masses"):
        setattr(b, name, getattr(old, name)[atom_idx])
    for name in ("ref_cell", "pbc", "cf", "x_cell", "steps", "done", "converged", "failed", "retreated", "energy",
                 "stress"):
        setattr(b, name, getattr(old, name)[sys_idx])
    st = {}
    for k, tag in opt.tags.items():
        t = old.opt_state[k]
        if tag == "sys":
            st[k] = t[sys_idx]
        elif tag == "hist_sys":
            st[k] = t[:, sys_idx]
        elif tag == "dense":
            st[k] = t[sys_idx]
        else:
            dim = 1 if tag == "hist_row" else 0
            st[k] = _split_join(t, N_old, S_old, cell, dim, atom_idx, sys_idx)
    if new is not None:
        b.items += new.items
        b.counts += new.counts
        for name in ("numbers", "species", "s", "forces", "masses", "ref_cell", "pbc", "cf", "x_cell", "steps",
                     "done", "converged", "failed", "retreated", "energy", "stress"):
            setattr(b, name, torch.cat([getattr(b, name), getattr(new, name)]))
    max_rows = max(b.counts) + (3 if cell else 0)
    if any(tag == "dense" for tag in opt.tags.values()):  # pad/crop both parts to the new size
        opt.resize_dense(st, max_rows)
        if new is not None:
            opt.resize_dense(new.opt_state, max_rows)
    for k, tag in opt.tags.items():
        if tag in ("row", "hist_row"):
            dim = 1 if tag == "hist_row" else 0
            ka, kc = st[k]
            pa, pc = [ka], ([kc] if cell else [])
            if new is not None:
                na, nc = _split_join(new.opt_state[k], new.n_atoms, len(new.counts), cell, dim)
                pa.append(na)
                if cell:
                    pc.append(nc)
            st[k] = _join_rows(pa, pc, cell, dim)
        elif new is not None:
            st[k] = torch.cat([st[k], new.opt_state[k]], 1 if tag == "hist_sys" else 0)
    b.opt_state = st
    b.nl = None
    b.finish(dev)
    return b


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _dispersion_inputs(tm, charges, cell, pbc, items):
    """Extra ``compute_torch`` arguments for a dispersion-corrected model: cells, periodicity and the
    systems' total charges (``charges``: ``Dispersion.charges_from_atoms`` over all structures, indexed
    by ``_Item.index``). Empty for a model without dispersion, which may not accept them."""
    if getattr(tm, "dispersion", None) is None:
        return {}
    q = None if charges is None else charges[[it.index for it in items]]
    return dict(cells=cell, pbc=pbc, total_charges=q)


def _image_shift_engine(tm, shifts_idx) -> bool:
    """Whether the engine should own the graph and its image indices (``prepare_graph``): a CUDA TurboMACE
    model with the compact (int32) list, or a CPU one (whose list has float64 indices; :func:`_engine_images`
    converts them). Metal and duck-typed models keep receiving float64 shift vectors."""
    from ..model import TurboMACE

    if not isinstance(tm, TurboMACE) or tm.is_metal:
        return False
    return bool(not tm.is_cuda or shifts_idx.dtype == torch.int32)


def _engine_images(shifts_idx):
    """Integer image indices as the contiguous int32 tensor ``prepare_graph`` takes (a no-op on CUDA's
    compact list)."""
    return shifts_idx if shifts_idx.dtype == torch.int32 else shifts_idx.to(torch.int32).contiguous()


def _release_for_rebuild(tm, n_atoms: int) -> None:
    """Free a large engine's workspace before a neighbour-list rebuild, which must fit next to it (#32; the CPU
    engine's per-call buffers likewise, #23)."""
    from ..model import _CUDA_RELEASE_CACHE_ATOMS, TurboMACE

    if isinstance(tm, TurboMACE) and not tm.is_metal and n_atoms >= _CUDA_RELEASE_CACHE_ATOMS:
        tm.engine.release_workspace()


def _dispersion_charges(tm, structures):
    """Total charge of every structure for a dispersion-corrected model (``None`` otherwise or for D3)."""
    disp = getattr(tm, "dispersion", None)
    return None if disp is None else disp.charges_from_atoms(structures)


def _structure_list(structures):
    """``(structures as a list, single)``: one ``ase.Atoms`` is accepted like ``TurboMACE.compute`` accepts
    it, and its caller then returns one result instead of a list."""
    from ase import Atoms

    if isinstance(structures, Atoms):
        return [structures], True
    return list(structures), False


def _validate_batch_limits(**limits):
    """Reject invalid queue limits before any structures are admitted."""
    for name, value in limits.items():
        if value is not None and (not math.isfinite(value) or value <= 0 or int(value) != value):
            raise ValueError(f"{name} must be a positive integer or None")


DEFAULT_OPTIMIZER = LBFGS()
DEFAULT_CELL = ExpCell()


def relax(structures: Sequence, model, optimizer: Optimizer = DEFAULT_OPTIMIZER, cell=DEFAULT_CELL,
          fmax: float = 0.01, steps: int = 1500, skin: float = 0.5,
          max_atoms: Optional[int] = None, max_systems: Optional[int] = None,
          batching: str = "auto", serial_atoms: Optional[int] = None, refill="auto",
          return_stats: bool = False, domains=None, gather="auto",
          halo_buffer_mb: float = 256.0, balance=None, constraints="auto"):
    """Relax a list of structures in batches on the model's device.

    Parameters
    ----------
    structures : ase.Atoms or sequence of ase.Atoms
        Structures to relax (not modified). Results come back in the same order; a single
        ``ase.Atoms`` gives a single result.
    model : TurboMACE or str or path-like
        A loaded model or a ``.tmace`` path (loaded on the CPU).
    optimizer : turbomace.relax.Optimizer, optional
        ``FIRE(...)``, ``FIRE2(...)`` (``abc=True``: ABC-FIRE), ``LBFGS(...)`` (default ``LBFGS()``),
        ``BFGS(...)``, ``CellAwareBFGS(...)``, ``LBFGSLineSearch(...)``, ``BFGSLineSearch(...)``, ``MDMin(...)``,
        ``PreconLBFGS(...)`` or ``PreconFIRE(...)`` from
        :mod:`turbomace.relax`, configured with its own parameters (for example
        ``LBFGS(maxstep=0.1, memory=10)``). The object is not changed (each run uses a copy).
    cell : turbomace.relax.CellFilter, optional
        ``ExpCell(pressure=0.0, ...)`` (default: relax the cell too, all three directions periodic; ``pressure`` in
        eV/Angstrom^3, the enthalpy ``E + pV`` is minimised and the reported energy is ``E``; ``mask``,
        ``hydrostatic_strain`` and ``constant_volume`` constrain it) or ``NoCell()`` (positions only at a fixed
        cell; molecules and slabs). ``FrechetCell`` (``ExpCell`` with a ``cell_factor``), ``UnitCell`` (the
        deformation gradient as a linear variable) and ``StrainCell`` (symmetric strain, atoms at fixed
        fractional coordinates) take the same options. See :mod:`turbomace.relax.filters`.
    fmax : float, optional
        Convergence threshold in eV/Angstrom on the largest atomic force and, for a variable cell,
        on the largest row of the cell force (default 0.01).
    steps : int, optional
        Maximum optimiser steps per structure (default 1500). A step is one evaluation, so the trial points of a
        line search (``LBFGSLineSearch``, ``BFGSLineSearch``) count as steps. A structure that reaches the limit
        in the middle of a line search is moved back to the lowest point of that line it has evaluated and
        evaluated there once more (not counted), so it never ends at a rejected trial.
    skin : float, optional
        Verlet skin in Angstrom (default 0.5).
    max_atoms : int, optional
        Atom budget of a batch. Default: from free device memory on CUDA (halved and retried after
        an out-of-memory error), 4096 on the CPU.
    max_systems : int, optional
        Cap on the number of structures in a batch (default unlimited).
    batching : str, optional
        ``"auto"`` (default) batches the structures that fit the atom budget together and runs a
        structure alone when nothing else fits next to it (see the cost model in the module
        docstring); ``"batched"`` is the same without ``serial_atoms``; ``"serial"`` relaxes one
        structure at a time.
    serial_atoms : int, optional
        With ``batching="auto"``, relax structures of at least this many atoms on their own
        (default: no size limit).
    refill : str or float, optional
        Refill policy: ``"auto"`` (default), ``"eager"`` or a live-atom fraction (see the module
        docstring).
    return_stats : bool, optional
        Also return a :class:`RelaxStats`.
    domains : None, "auto", tuple or turbomace.dd.Grid, optional
        Relax one fully periodic structure over the ranks of a ``torch.distributed`` job with
        :mod:`turbomace.dd` (one GPU per rank, the model loaded on it; every rank calls ``relax`` with the same
        arguments), at a fixed or variable cell, with every optimiser: the optimiser's sums run over all ranks
        (BFGS: its rows are gathered, within the dense-matrix budget), so the result is the single-GPU one to
        rounding. ``structures`` may also be a :class:`turbomace.dd.DistributedAtoms`.
    gather : bool or "auto", optional
        With ``domains``: gather the final structure on every rank (``"auto"``: up to 20 million atoms).
    halo_buffer_mb : float, optional
        With ``domains``: size of each per-layer exchange buffer.
    balance : bool, optional
        With ``domains``: balance the domains by work (neighbour counts) before relaxing.
    constraints : "auto", None, list or list of lists, optional
        Constraints and restraints (:mod:`turbomace.constraints`: ``FixAtoms``, ``FixCom``, ``FixCartesian``,
        ``FixedLine``, ``FixedPlane``, ``FixBondLengths``, ``Hookean``, ``ExternalForce``, ``FixSymmetry``):
        ``"auto"`` (default) converts each structure's ``atoms.constraints`` (``ValueError`` for one without an
        equivalent), ``None`` or ``[]`` uses none, a list applies to every structure and a list of lists (one per
        structure) gives each its own. Forces are projected before the convergence test (a fixed atom's force does
        not count) and every step is moved back onto the constraints. With a variable cell only ``FixAtoms``,
        ``FixCom`` and ``FixSymmetry`` (which also symmetrises the cell) are implemented, acting in the reference
        frame of the cell; with ``domains`` none (``NotImplementedError``).

    Returns
    -------
    list of RelaxResult or RelaxResult
        One per input structure, in input order, or one for a single ``ase.Atoms`` (and the stats if
        ``return_stats``). The final structure of each is ``result.atoms``.

    Raises
    ------
    ValueError
        For an optimiser or cell that is not an :class:`Optimizer` or :class:`CellFilter` (the old strings
        included), an unknown batching mode or refill policy, a non-positive or non-finite ``fmax``,
        non-positive or non-integer ``steps``, invalid batch limits, a negative or non-finite ``skin``, or
        a variable-cell filter (``ExpCell``, ``FrechetCell``, ``UnitCell``, ``StrainCell``) with a structure that
        is not periodic in all three directions. Batch limits must be
        positive integers or ``None``.
    """
    from ..model import as_model

    optimizer = _as_optimizer(optimizer)
    cell = as_cell_filter(cell)
    if domains is not None:
        from ..md.driver import _has_constraints
        from .domains import relax_domains

        if _has_constraints(constraints, structures):
            raise NotImplementedError("constraints with domains= are not implemented (one structure over many GPUs); "
                                      "pass constraints=[] to ignore the structure's ASE constraints")

        if max_atoms is not None or max_systems is not None or serial_atoms is not None:
            raise ValueError("max_atoms / max_systems / serial_atoms are batch limits; domains= runs one structure")
        return relax_domains(structures, model, optimizer=optimizer, cell=cell, fmax=fmax, steps=steps, skin=skin,
                             return_stats=return_stats, domains=domains, gather=gather, halo_buffer_mb=halo_buffer_mb,
                             balance=True if balance else None)
    if batching not in ("auto", "batched", "serial"):
        raise ValueError("batching must be 'auto', 'batched' or 'serial'")
    if not (refill in ("auto", "eager") or (isinstance(refill, (int, float))
                                            and not isinstance(refill, bool) and 0 < refill <= 1)):
        raise ValueError("refill must be 'auto', 'eager' or a fraction in (0, 1]")
    if not math.isfinite(fmax) or fmax <= 0:
        raise ValueError("fmax must be positive and finite")
    if not math.isfinite(steps) or steps <= 0 or int(steps) != steps:
        raise ValueError("steps must be a positive integer")
    _validate_batch_limits(max_atoms=max_atoms, max_systems=max_systems, serial_atoms=serial_atoms)
    if not math.isfinite(skin) or skin < 0:
        raise ValueError("skin must be finite and non-negative")
    structures, single = _structure_list(structures)
    # anything with the TurboMACE evaluation interface (compute_torch, species_of, r_max) is accepted
    tm = model if hasattr(model, "compute_torch") else as_model(model)
    from .. import constraints as cons_mod

    for i, at in enumerate(structures):
        cell.check_structure(i, np.asarray(at.pbc, dtype=bool).reshape(3))
    bound = cons_mod.bind_all(cons_mod.per_structure(constraints, structures), structures, "relax",
                              variable_cell=cell.variable_cell)
    items = []
    for i, at in enumerate(structures):
        pbc = np.asarray(at.pbc, dtype=bool).reshape(3)
        items.append(_Item(i, np.asarray(at.numbers, dtype=np.int64),
                           np.ascontiguousarray(at.positions, dtype=np.float64),
                           np.ascontiguousarray(at.cell.array, dtype=np.float64), pbc,
                           masses=np.asarray(at.get_masses(), dtype=np.float64), cons=bound[i]))
    dev = torch.device(tm.device) if tm.is_cuda else torch.device("cpu")
    kind = "cuda" if dev.type == "cuda" else "cpu"
    stats = RelaxStats()
    t0 = time.perf_counter()
    results: list = [None] * len(items)
    for elements, part in _element_groups(tm, dev, items):
        tm.engine.set_present_elements(elements)  # spline tables for the group's elements, built once
        if batching == "serial":
            groups = [(part, 1)]
        elif batching == "batched" or serial_atoms is None:
            groups = [(part, max_systems)]
        else:
            groups = [([it for it in part if it.n < serial_atoms], max_systems),
                      ([it for it in part if it.n >= serial_atoms], 1)]
        for group, cap in groups:
            if group:
                _run(group, tm, dev, kind, optimizer, fmax, steps, cell, skin, max_atoms, cap, refill, structures,
                     results, stats)
    stats.wall = time.perf_counter() - t0
    out = results[0] if single else results
    return (out, stats) if return_stats else out


def _as_optimizer(optimizer) -> Optimizer:
    if isinstance(optimizer, Optimizer):
        return optimizer
    raise ValueError(f"optimizer must be an optimizer object such as LBFGS(), FIRE(), FIRE2() or BFGS() from "
                     f"turbomace.relax, got {optimizer!r} (the names and optimizer_kwargs were replaced in #48)")


def _element_groups(tm, dev, items):
    """Split the run into parts whose radial spline tables fit the engine's memory budget.

    Normally one part holds every structure, with the tables built once for all the run's elements.
    Tables grow with the number of element pairs for models with pair-dependent radials (e.g.
    MACE-OMAT-0), and the CUDA and Metal engines raise when they exceed the budget. Then the
    structures are grouped by element set, greedily merging sets while the union still fits, and
    the parts run one after another with their own tables (warned once). The CPU engine falls back
    to the exact radial MLP with its own warning instead, so it is not split.
    """
    if not items:
        return []
    sets: dict = {}
    for it in items:
        key = tuple(sorted({int(v) for v in tm.species_of(np.unique(it.numbers))}))
        sets.setdefault(key, []).append(it)
    union = sorted({e for k in sets for e in k})
    if len(sets) == 1 or _tables_fit(tm, dev, union):
        return [(union, items)]
    import warnings

    from .._warn import TurboMACEWarning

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


def _tables_fit(tm, dev, elements):
    """Whether the engine can build spline tables for ``elements`` (CUDA and Metal raise if not)."""
    if not getattr(tm, "is_cuda", False) and not getattr(tm, "is_metal", False):
        return True
    tm.engine.set_present_elements(list(elements))
    f64 = dict(dtype=torch.float64, device=dev)
    i32 = dict(dtype=torch.int32, device=dev)
    # a dispersion-corrected model needs a cell for the probe too: one isolated atom
    extra = {} if getattr(tm, "dispersion", None) is None else dict(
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


def _auto_max_atoms(dev, kind, tm):
    if kind == "cpu":
        return _DEFAULT_CPU_MAX_ATOMS
    free, _ = torch.cuda.mem_get_info(dev)
    per_atom = _BYTES_PER_ATOM["fp32" if getattr(tm, "precision", "fp64") == "fp32" else "fp64"]
    return int(max(256, min(1 << 17, 0.8 * free / per_atom)))


def _run(items, tm, dev, kind, optimizer, fmax, max_steps, cellf, skin, max_atoms, max_systems, refill, structures,
         results, stats):
    opt = optimizer.fresh()
    relax_cell = cellf.variable_cell
    queue = deque(items)
    budget = int(max_atoms) if max_atoms else _auto_max_atoms(dev, kind, tm)
    stats.max_atoms = budget
    charges = _dispersion_charges(tm, structures)
    bfgs = any(tag == "dense" for tag in opt.tags.values())
    r_list = tm.r_max + skin
    batch: Optional[_Batch] = None
    model = _StepModel(_STEP_OVERHEAD[kind])  # step time a + b n
    queued_atoms = 0     # atoms waiting in the queue (changes only at refills)
    waste = 0.0
    need_refill = True
    t_prev = time.perf_counter()
    refilled_last = rebuilt_last = False

    def admit(kept_counts):
        """Pop the queued items that fit next to ``kept_counts``."""
        taken, atoms, n_sys = [], sum(kept_counts), len(kept_counts)
        biggest = max(kept_counts, default=0)
        looked = 0
        i = 0
        while i < len(queue) and looked < LOOKAHEAD:
            it = queue[i]
            if max_systems is not None and n_sys >= max_systems:
                break
            rows = it.n + (3 if relax_cell else 0)
            big = max(biggest, rows)
            fits = atoms + it.n <= budget
            if bfgs:
                fits = fits and (n_sys + 1) * (3 * big) ** 2 * 8 <= BFGS_BUDGET
            if fits or (n_sys == 0 and not taken):
                taken.append(it)
                del queue[i]
                atoms += it.n
                n_sys += 1
                biggest = big
                continue
            looked += 1
            i += 1
        return taken

    def harvest(b: _Batch, which: List[int]):
        if not which:
            return
        from ase.calculators.singlepoint import SinglePointCalculator

        idx = torch.tensor(which, dtype=torch.int64, device=dev)
        pos, cell = _geometry(b)
        host = {k: v.cpu().numpy() for k, v in (
            ("pos", pos), ("cell", cell[idx]), ("e", b.energy[idx]), ("conv", b.converged[idx]),
            ("fail", b.failed[idx]), ("steps", b.steps[idx]), ("f", b.forces), ("st", b.stress[idx]))}
        offs = np.concatenate([[0], np.cumsum(b.counts)])
        for j, k in enumerate(which):
            it = b.items[k]
            at = structures[it.index].copy()
            failed = bool(host["fail"][j])
            if not failed:
                at.positions = host["pos"][offs[k]:offs[k + 1]]
                at.cell = host["cell"][j]
                props = {"energy": float(host["e"][j]), "forces": host["f"][offs[k]:offs[k + 1]]}
                if relax_cell:
                    st = host["st"][j]
                    props["stress"] = np.array([st[0, 0], st[1, 1], st[2, 2], st[1, 2], st[0, 2], st[0, 1]])
                at.calc = SinglePointCalculator(at, **props)
            results[it.index] = RelaxResult(at, float("nan") if failed else float(host["e"][j]),
                                            bool(host["conv"][j]) and not failed, failed,
                                            int(host["steps"][j]))

    while queue or batch is not None:
        # ---- refill: return finished structures, compact, admit queued ones
        if need_refill:
            t_fill = time.perf_counter()
            if batch is not None:
                done = batch.done.cpu().tolist()
                stats.host_syncs += 1
                harvest(batch, [k for k, d in enumerate(done) if d])
                keep = [k for k, d in enumerate(done) if not d]
                kept_counts = [batch.counts[k] for k in keep]
            else:
                keep, kept_counts = [], []
            new_items = admit(kept_counts)
            max_rows = max(kept_counts + [it.n for it in new_items], default=0) + (3 if relax_cell else 0)
            new = (_Batch(new_items, dev, cellf, tm.species_of, opt, max_rows)
                   if new_items else None)
            first_fill = batch is None
            if batch is not None and not keep:
                batch = None
            batch = _merge(batch, keep, new, opt, dev)
            if batch is None:
                break
            queued_atoms = sum(it.n for it in queue)
            if not first_fill:  # the first fill also prepares the engine: not a refill cost
                stats.refills += 1
            stats.batch_atoms.append(batch.n_atoms)
            need_refill, waste, refilled_last = False, 0.0, not first_fill
            host_refill = time.perf_counter() - t_fill  # harvest, admission, merge: the GPU is idle then

        b = batch
        lay = b.layout
        pos, cell = _geometry(b)
        if b.nl is None:
            rebuild = True
        else:
            bound = skin_bound(pos, cell, b.nl["ref"], r_list)
            flag = ~(bound < skin) if skin > 0 else torch.ones((), dtype=torch.bool, device=dev)
            live_atoms = (~b.done).to(torch.float64)[b.system].sum()
            status = torch.stack([flag.to(torch.float64), live_atoms]).cpu()  # the one sync per step
            stats.host_syncs += 1
            rebuild = bool(status[0])
            live_frac = float(status[1]) / max(b.n_atoms, 1)
            now = time.perf_counter()
            dt_step = now - t_prev
            t_prev = now
            # dt_step spans everything since the previous sync. After a refill that is the refill, the
            # first step of the new batch (which has no status read: its neighbour list is new) and
            # this step; otherwise one step, with a skin rebuild if the previous step needed one.
            fit = model.coef()
            if refilled_last:
                t_two = 2 * (fit[0] + fit[1] * b.n_atoms) if fit else 0.0
                # the timing window can hide the refill in the noise of two steps; the host part is a floor
                stats.refill_costs.append(max(dt_step - t_two, host_refill))
                refilled_last = False
            elif not rebuilt_last:
                model.add(b.n_atoms, dt_step)
                fit = model.coef()
                stats.step_overhead, stats.step_time_per_atom = fit
            if live_frac == 0.0:
                need_refill = True
                continue
            if live_frac < 1.0:
                if refill == "eager":
                    need_refill = True
                elif refill == "auto":
                    dead = (1.0 - live_frac) * b.n_atoms
                    if fit is None:
                        waste += (1.0 - live_frac) * dt_step
                    else:  # replaceable frozen atoms waste their share of the step, the rest only b
                        a, per_atom = fit
                        r = min(dead, queued_atoms)
                        waste += (a + per_atom * b.n_atoms) * r / b.n_atoms + per_atom * (dead - r)
                    # median of the recent refills: robust to a one-off (an allocation, a new shape)
                    costs = stats.refill_costs[-8:]
                    t_refill = float(np.median(costs)) if costs else (
                        fit[0] + fit[1] * b.n_atoms if fit else dt_step)
                    need_refill = rebuild or waste >= t_refill
                else:
                    need_refill = live_frac < float(refill)
                if need_refill:
                    continue
        if rebuild:
            b.nl = None  # the old list is not needed while the new one is built (about 20 bytes per edge)
            _release_for_rebuild(tm, b.n_atoms)
            snd, rcv, esys, shifts_idx = batched_neighbor_list(pos, cell, b.pbc, r_list, b.system,
                                                               len(b.counts), compact=True)
            b.nl = {"sender": snd.to(dev), "receiver": rcv.to(dev), "esys": esys.to(dev),
                    "shifts_idx": shifts_idx.to(dev), "version": next_graph_version(),
                    "ref": skin_reference(pos, cell, b.pbc, b.system)}
            stats.rebuilds += 1
        nl = b.nl
        kw = _dispersion_inputs(tm, charges, cell, b.pbc, b.items)
        try:
            if "sender" in nl and _image_shift_engine(tm, nl["shifts_idx"]):
                # the engine keeps the graph and image indices (#32): the list's arrays are freed here
                tm.prepare_graph(b.species, b.system32, nl.pop("sender"), nl.pop("receiver"),
                                 _engine_images(nl.pop("shifts_idx")), len(b.counts), nl["version"])
                nl.pop("esys", None)
            if "sender" not in nl:  # engine-owned graph: the cell forms the shifts (#31)
                edges = (None, None, None)
                kw["cells"] = cell.contiguous()
            else:
                edges = (nl["sender"], nl["receiver"], image_shifts(nl["shifts_idx"], cell, nl["esys"]))
            res = tm.compute_torch(pos.contiguous(), b.species, b.system32, *edges, len(b.counts), nl["version"],
                                   forces=True, virial=relax_cell, **kw)
        except RuntimeError as exc:
            if kind != "cuda" or not _is_oom(exc):
                raise
            stats.oom_retries += 1
            if len(b.counts) == 1:  # a single structure that does not fit: report it as failed
                b.failed[:] = True
                b.done[:] = True
                harvest(b, [0])
                batch, need_refill = None, True
                continue
            budget = max(1, b.n_atoms // 2)
            done = b.done.cpu().tolist()
            harvest(b, [k for k, d in enumerate(done) if d])
            p_host, c_host = (t.cpu().numpy() for t in _geometry(b))
            offs = np.concatenate([[0], np.cumsum(b.counts)])
            steps_h = b.steps.cpu().tolist()
            for k in reversed([k for k, d in enumerate(done) if not d]):
                it = b.items[k]
                queue.appendleft(_Item(it.index, it.numbers, p_host[offs[k]:offs[k + 1]].copy(),
                                       c_host[k].copy(), it.pbc, steps_h[k], masses=it.masses, cons=it.cons))
            batch, need_refill = None, True
            torch.cuda.empty_cache()
            continue
        stats.steps += 1
        rebuilt_last = rebuild
        _advance(b, res, pos, cell, opt, lay, fmax, max_steps)
    return results


class _StepModel:
    """Wall time of a plain step, ``t(n) = a + b n`` for a batch of ``n`` atoms.

    Least squares over the observed steps with exponential forgetting (weight ``decay`` per step).
    The batch size changes only at refills, so the observations often span too narrow a range to
    separate ``a`` from ``b``; then ``a`` is the prior ``a0`` (bounded by the observed time) and ``b``
    follows from the mean.
    """

    def __init__(self, a0: float, decay: float = 0.98):
        self.a0, self.decay = a0, decay
        self.w = self.sn = self.snn = self.st = self.snt = 0.0

    def add(self, n: float, t: float):
        d = self.decay
        self.w = d * self.w + 1.0
        self.sn = d * self.sn + n
        self.snn = d * self.snn + n * n
        self.st = d * self.st + t
        self.snt = d * self.snt + n * t

    def coef(self):
        """``(a, b)``, or None before the first observation."""
        if self.w == 0.0:
            return None
        mn, mt = self.sn / self.w, self.st / self.w
        var = self.snn / self.w - mn * mn
        if var > (0.1 * mn) ** 2:  # batch sizes spread by more than 10%: fit both
            b = (self.snt / self.w - mn * mt) / var
            a = mt - b * mn
            if a >= 0.0 and b >= 0.0:
                return a, b
        a = min(self.a0, 0.5 * mt)
        return a, (mt - a) / max(mn, 1.0)


def _geometry(b: _Batch):
    """Current Cartesian positions ``(N, 3)`` and cells ``(S, 3, 3)``."""
    if not b.relax_cell:
        return b.s, b.ref_cell
    return b.cellf.geometry(b.s, b.x_cell, b.ref_cell, b.cf, b.system)


def _advance(b: _Batch, res, pos, cell, opt, lay, fmax, max_steps):
    """Convergence bookkeeping and one optimiser step for every live structure."""
    S = len(b.counts)
    energy, forces = res["energy"], res["forces"]
    cons = b.cons
    if cons is not None:  # restraint forces and energies, then the forces projected onto the constraints
        energy, forces = energy.clone(), forces.clone()
        cons.forces(b, pos, forces, energy)
    fa = forces.new_zeros(S).scatter_reduce(0, b.system, torch.linalg.vector_norm(forces, dim=-1),
                                            "amax", include_self=True)
    relax_cell = b.relax_cell
    if relax_cell:
        cell_f, f_atoms, vol = b.cellf.gradients(b.x_cell, b.cf, cell, forces, res["dE_dstrain"], b.system)
        if cons is not None and cons.has_cell:
            cell_f = b.cellf.project(cons.cell(b, cell_f))
        fc = torch.linalg.vector_norm(cell_f, dim=-1).amax(-1)
        if not b.cellf.relax_positions:  # the atoms follow the cell: only the cell forces converge
            fa = torch.where(torch.isfinite(fa), torch.zeros_like(fa), fa)
        f_rows = torch.cat([f_atoms, cell_f.reshape(-1, 3)])
        x_rows = torch.cat([b.s, b.x_cell.reshape(-1, 3)])
        stress = res["dE_dstrain"] / vol.view(-1, 1, 1)
    else:
        fc = torch.zeros_like(fa)
        f_rows, x_rows = forces, b.s
        stress = None
    conv = (fa < fmax) & (fc < fmax)
    bad = ~torch.isfinite(energy) | ~torch.isfinite(fa) | ~torch.isfinite(fc)
    live = ~b.done
    newly = live & (conv | bad | (b.steps >= max_steps))
    b.converged = b.converged | (newly & conv & ~bad)
    b.failed = b.failed | (newly & bad)
    # a system stopped by the step limit at a point its optimiser did not accept goes back to a better point it
    # has evaluated (Optimizer.retreat) and stops after one more evaluation, which is not counted as a step
    kw = {}
    if opt.needs_energy:  # the objective whose gradient f_rows is: E, or the enthalpy E + pV of a variable cell
        kw["energy"] = b.cellf.objective(energy, vol if relax_cell else None)
    limit = newly & ~conv & ~bad & ~b.retreated
    back = opt.retreat(b.opt_state, lay, x_rows, limit, **kw)
    dx_back = None
    if back is not None:
        dx_back, back = back
        b.retreated = b.retreated | back
        newly = newly & ~back
    b.done = b.done | newly
    b.energy = torch.where(live, energy, b.energy)
    b.forces = torch.where(live[b.system].unsqueeze(-1), forces, b.forces)
    if stress is not None:
        b.stress = torch.where(live.view(-1, 1, 1), stress, b.stress)
    live = ~b.done
    f_rows = torch.where(torch.isfinite(f_rows), f_rows, torch.zeros_like(f_rows))
    if dx_back is not None:
        live = live & ~back
    if opt.uses_context:  # geometry and objective (the same E or E + pV the line searches get as energy=)
        objective = b.cellf.objective(energy, vol if relax_cell else None)
        kw["ctx"] = StepContext(pos, cell, b.pbc, b.system, b.n_atoms, objective)
    dx = opt.step(b.opt_state, lay, x_rows, f_rows, live, **kw)
    b.steps = b.steps + live.to(torch.int64)
    if dx_back is not None:
        dx = dx + dx_back
        live = live | back
    n = b.n_atoms
    if relax_cell and not b.cellf.relax_positions:
        dx[:n] = 0.0  # fractional coordinates fixed (their force rows are zero already)
    s_old = b.s
    s_new = s_old + dx[:n]
    if cons is not None:  # the step back onto the constraints (SHAKE for bonds, projections, symmetrisation)
        cons.adjust_positions(b, s_old, s_new)
    if relax_cell:
        dxc = dx[n:].view(-1, 3, 3)
        if cons is not None and cons.has_cell:
            dxc = cons.cell(b, dxc)
        b.x_cell, runaway = b.cellf.advance(b.x_cell, dxc, b.cf, live)
        s_new = torch.where(runaway[b.system].unsqueeze(-1), s_old, s_new)
        b.failed = b.failed | runaway
        b.done = b.done | runaway
    b.s = s_new
