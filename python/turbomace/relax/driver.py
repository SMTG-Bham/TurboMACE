"""Batched structure relaxation driving the TurboMACE engine directly.

Structures wait in a host-side queue and are relaxed together on the model's device. Each step
evaluates the whole batch in one engine call, moves every live structure with the chosen optimiser
and synchronises with the host once, to read a small status tensor (whether the neighbour list must
be rebuilt and how many structures have finished).

**In-flight refill.** A structure that converges, fails or runs out of steps is frozen (zero step)
but stays in the engine graph until the next *refill*, which returns the finished structures,
compacts the batch and admits queued ones. Every refill changes the graph, so it costs a
neighbour-list rebuild and the engine's graph preparation; frozen structures cost engine time on
every step they remain. ``refill="auto"`` balances the two with the ski-rental rule (at most twice the
cost of the best fixed choice): it refills once the time lost to frozen atoms since the last refill
exceeds the cost of a refill, which is smaller when the skin forces a neighbour-list rebuild at that step
anyway (the rebuild is then not an extra cost). The costs are modelled constants (``_REFILL_MODEL``), not
the run's measured times, so the same run refills at the same steps every time (``TM_REFILL_RULE=timed``:
the earlier rule that measured them). ``"eager"`` refills as soon as anything finishes; a number ``t``
refills once fewer than ``t`` of the batch's atoms are still live.

**Refill cost.** The finished structures are gathered and copied to pinned host memory without waiting (their
ASE objects are built while the GPU computes later steps), the index tensors of the new batch come from one host
copy, and the cell stiffness scale is built only for the optimiser that reads it (``TM_REFILL_FAST=0``: the earlier
path, bit-identical results).

**Cost model.** A step of ``n`` atoms takes ``t(n) = a + b n``: a fixed part ``a`` (kernel launches,
the optimiser, the host sync) and a part per atom ``b``, fitted online to the plain steps (no refill,
no rebuild) with exponential forgetting (reported in :class:`RelaxStats`). Frozen atoms that queued
structures could replace waste their
share ``t(n) / n`` of every step; frozen atoms with nothing to replace them waste only ``b`` (removing
them saves the per-atom work, not the fixed part). The same model decides batching: ``k`` structures
in one batch cost ``a + b sum(n_i)`` per step against ``sum(a + b n_i)`` alone, so batching saves
``(k - 1) a`` per step and the refill rule bounds what frozen atoms cost. ``batching="auto"`` therefore
batches whatever fits the atom budget together; a structure runs alone when nothing else fits next to
it (batching is never slower than serial, and ties once one structure fills the budget).

**Neighbour lists** are TurboMACE's own (:func:`turbomace.neighbors.batched_neighbor_list`), built
at ``r_max + skin`` and reused under the strain-aware rule of
:func:`turbomace.neighbors.skin_bound`, so a changing cell does not force rebuilds. A refill rebuilds the
whole batch's list: splicing the kept structures' lists in and searching only the admitted ones saves little (the
search it would skip is a small share of the run) and is not bit-identical to the rebuild (a kept list built at older
positions has a different skin shell), while splicing lists built at the same positions is.
"""

from __future__ import annotations

import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import List, Optional

import numpy as np
import torch

from .._batching import (_atom_budget, _copy_atoms, _element_groups, _halved_budget,
                         _is_device_oom, _set_present_elements, _structure_list, _validate_batch_limits)
from .._bricks import HostModel, may_cut, starts_cut
from .._driver_graph import EngineReserve, _release_for_optimizer, optimizer_work_bytes
from .._evaluation import BatchedEvaluator, make_evaluator
from .._segsum import Segments
from .._simulation import BatchGeometry, _SimulationConfig, driver_kind, state_device
from .._stress import voigt6
from ..neighbors import AUTO_SKIN_ATOMS, call_atoms, check_skin, packed_skin, resolve_skin, skin_bound
from . import _host
from ._fused import fused_step
from ._stepgraph import AFTER, graph_step
from .cell import inv33
from .filters import ExpCell, _LinearCell, as_cell_filter
from .optimizers import LBFGS, Layout, Optimizer, StepContext

LOOKAHEAD = 64           # queued structures examined past one that does not fit
BFGS_BUDGET = 2 << 30    # bytes of padded inverse Hessians per batch
_STEP_OVERHEAD = {"cuda": 3e-3, "hip": 3e-3, "cpu": 1e-3}  # prior for the fixed part of a step (s), until fitted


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
    domain : turbomace.domain_decomposition.DomainSystem or None
        With ``domains``: this rank's part of the run (its atoms in ``domain.atoms``).
    symmetry_kept : bool or None
        Only for a structure run with :class:`turbomace.constraints.FixSymmetry`: whether its operations still map
        the final structure within ``symprec`` (``None`` otherwise, or for a failed structure).
    space_group_start, space_group_end : tuple or None
        Only with ``FixSymmetry`` and moyopy installed: ``(number, symbol)`` of the start and the final structure
        (:func:`turbomace.constraints.space_group`).
    """

    atoms: object
    energy: float
    converged: bool
    failed: bool
    steps: int
    domain: Optional[object] = None
    symmetry_kept: Optional[bool] = None
    space_group_start: Optional[tuple] = None
    space_group_end: Optional[tuple] = None


@dataclass
class RelaxStats:
    """Counters of one :func:`relax` call (for benchmarks)."""

    steps: int = 0
    rebuilds: int = 0
    skin: float = 0.0  # the Verlet skin of the last batch in Angstrom: the one given, or what "auto" chose
    refills: int = 0
    host_syncs: int = 0
    oom_retries: int = 0
    workspace_releases: int = 0  # fallback workspace releases for the optimiser
    wall: float = 0.0
    max_atoms: int = 0
    batch_atoms: List[int] = field(default_factory=list)
    step_time_per_atom: float = 0.0  # b of the fitted step time a + b n (s per batch atom)
    step_overhead: float = 0.0       # a of the fitted step time (s)
    refill_costs: List[float] = field(default_factory=list)  # measured extra time of each refill (s)
    local_steps: int = 0  # evaluations restricted to mobile force support
    local_rebuilds: int = 0  # full reference evaluations that also built a local graph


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

    def __init__(self, items, dev, cellf, species_of, opt, max_rows, fast=False, finish=True, real=torch.float64):
        relax_cell = cellf.variable_cell
        self.real = real  # float32 on mps (Metal)
        geometry = BatchGeometry(items, dev, species_of, real)
        self.items, self.counts = geometry.items, geometry.counts
        self.n_atoms = geometry.n_atoms
        S = geometry.S
        cat = np.concatenate
        self.numbers = torch.from_numpy(cat([it.numbers for it in items]).astype(np.int64)).to(dev)
        self.species, self.s = geometry.species, geometry.pos
        self.masses = torch.from_numpy(cat([it.masses for it in items]).astype(np.float64)).to(dtype=real, device=dev)
        self.ref_cell = geometry.cell
        self.pbc = geometry.pbc
        self.cf = torch.tensor(self.counts, dtype=real, device=dev)
        self.x_cell = torch.zeros((S, 3, 3), dtype=real, device=dev)
        self.steps = torch.tensor([it.steps_done for it in items], dtype=torch.int64, device=dev)
        z = lambda dt: torch.zeros(S, dtype=dt, device=dev)  # noqa: E731
        self.done, self.converged, self.failed = z(torch.bool), z(torch.bool), z(torch.bool)
        self.retreated = z(torch.bool)  # moved back by Optimizer.retreat at the step limit: stops at the next step
        self.energy = torch.full((S,), float("nan"), dtype=real, device=dev)
        # float32 state: the per-atom energies of the last evaluation, summed in float64 on the host for the results
        self.node_e = torch.full((self.n_atoms,), float("nan"), dtype=real, device=dev) if real != torch.float64 \
            else None
        self.forces = torch.zeros_like(self.s)
        self.stress = torch.zeros((S, 3, 3), dtype=real, device=dev)
        self.opt_state = opt.new_state(self.s.shape[0] + (3 * S if relax_cell else 0), S, max_rows, self.s)
        self.relax_cell, self.cellf = relax_cell, cellf
        self.fast = fast
        self.need_scale = getattr(opt, "uses_cell_scale", False)
        self.maxstep = opt.maxstep if cellf.max_strain is not None else None
        self.nl = None
        if finish:
            self.finish(dev)

    def finish(self, dev):
        """Rebuild the index tensors from ``counts`` (host data only, no sync)."""
        if self.fast and dev.type in ("cuda", "mps"):
            return self._finish_packed(dev)
        S, counts = len(self.counts), np.asarray(self.counts, dtype=np.int64)
        self.n_atoms = int(counts.sum())
        sysi = np.repeat(np.arange(S), counts)
        self.system, self.system32 = BatchGeometry.system_indices(counts, dev, sysi)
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
                             max_rows, cell_sys, cell_dense, cell_scale).plan_from_host(row_sys)
        self.layout.step_scale = self.cellf._step_scale(self.cf, self.n_atoms, self.maxstep)
        from ..constraints import BatchConstraints

        # the projections use unit weights (the optimiser's metric); cell: the reference cells (fixed cell: the cell)
        self.cons = BatchConstraints.build([it.cons for it in self.items], np.cumsum(counts) - counts, S, dev,
                                           torch.ones(self.n_atoms, dtype=self.real, device=dev), self.masses)

    def _finish_packed(self, dev):
        """:meth:`finish` with one host-to-device copy for every index array (system, rows, local index, the sum
        plan's order and offsets, the cell block positions), the cell stiffness scale only for an optimiser that reads
        it, and the constraint weights only when a structure has constraints (same tensors, ``TM_REFILL_FAST=0`` for
        the one-copy-each version)."""
        S, counts = len(self.counts), np.asarray(self.counts, dtype=np.int64)
        N = self.n_atoms = int(counts.sum())
        starts = np.cumsum(counts) - counts
        sysi = np.repeat(np.arange(S, dtype=np.int64), counts)
        local = np.arange(N, dtype=np.int64) - np.repeat(starts, counts)
        parts = {"system": sysi}
        if self.relax_cell:
            row_sys = np.concatenate([sysi, np.repeat(np.arange(S, dtype=np.int64), 3)])
            local = np.concatenate([local, np.tile(np.arange(3, dtype=np.int64), S) + np.repeat(counts, 3)])
            max_rows = int(counts.max(initial=0)) + 3
            parts["row_sys"] = row_sys
            parts["cell_sys"] = np.arange(S, dtype=np.int64)
            parts["cell_dense"] = (3 * counts[:, None] + np.arange(9, dtype=np.int64)).reshape(-1)
        else:
            row_sys, max_rows = sysi, int(counts.max(initial=0))
        parts["local"] = local
        perm = None
        h = row_sys
        if h.size > 1 and not bool((h[1:] >= h[:-1]).all()):  # as Segments.from_host
            perm = np.argsort(h, kind="stable")
            h = h[perm]
            parts["perm"] = perm.astype(np.int64)
        parts["offsets"] = np.searchsorted(h, np.arange(S + 1)).astype(np.int64)
        names = list(parts)
        flat = torch.from_numpy(np.concatenate([parts[k] for k in names])).to(dev)
        views, o = {}, 0
        for k in names:
            n = parts[k].size
            views[k] = flat[o:o + n]
            o += n
        self.system = views["system"]
        self.system32 = self.system.to(torch.int32)
        row_t = views.get("row_sys", self.system)
        cell_sys = cell_dense = cell_scale = None
        if self.relax_cell:
            cell_sys, cell_dense = views["cell_sys"], views["cell_dense"].view(S, 9)
            if self.need_scale:
                cell_scale = self.cellf.stiffness_scale(self.ref_cell, self.cf)
        lay = Layout(row_t, S, views["local"], max_rows, cell_sys, cell_dense, cell_scale)
        lay.step_scale = self.cellf._step_scale(self.cf, self.n_atoms, self.maxstep)
        lay._seg = Segments(row_t, S, offsets=views["offsets"], perm=views.get("perm"))
        self.layout = lay
        self.cons = None
        if any(it.cons for it in self.items):
            from ..constraints import BatchConstraints

            self.cons = BatchConstraints.build([it.cons for it in self.items], starts, S, dev,
                                               torch.ones(N, dtype=self.real, device=dev), self.masses)

    @property
    def cell(self):
        """The reference cells: what the constraints' image shifts use (constraints that need them only run at a
        fixed cell)."""
        return self.ref_cell


def _result(structure, pos, cell, energy, forces, stress, converged, failed, steps):
    """:class:`RelaxResult` of one structure from its rows on the host (``stress``: ``None`` for a fixed cell)."""
    from ase.calculators.singlepoint import SinglePointCalculator

    at, failed = _copy_atoms(structure), bool(failed)
    if not failed:
        at.positions, at.cell = pos, cell
        props = {"energy": float(energy), "forces": forces}
        if stress is not None:
            props["stress"] = voigt6(stress)
        at.calc = SinglePointCalculator(SimpleNamespace(copy=lambda: _copy_atoms(at)), **props)  # (it keeps a copy)
    return RelaxResult(at, float("nan") if failed else float(energy), bool(converged) and not failed, failed,
                       int(steps))


def _harvest(b: _Batch, which: List[int], dev, structures, results, relax_cell):
    """Return the finished systems ``which`` of ``b`` as :class:`RelaxResult` (one host copy of each field)."""
    if not which:
        return
    idx = torch.tensor(which, dtype=torch.int64, device=dev)
    pos, cell = _geometry(b)
    host = {k: v.cpu().numpy() for k, v in (
        ("pos", pos), ("cell", cell[idx]), ("e", b.energy[idx]), ("conv", b.converged[idx]),
        ("fail", b.failed[idx]), ("steps", b.steps[idx]), ("f", b.forces), ("st", b.stress[idx]))}
    offs = np.concatenate([[0], np.cumsum(b.counts)])
    if b.node_e is not None:  # float32 state: float64 sums of the per-atom energies
        ne = b.node_e.cpu().numpy().astype(np.float64)
        host["e"] = np.array([ne[offs[k]:offs[k + 1]].sum() for k in which])
    for j, k in enumerate(which):
        i, atoms = b.items[k].index, slice(offs[k], offs[k + 1])
        results[i] = _result(structures[i], host["pos"][atoms], host["cell"][j], host["e"][j], host["f"][atoms],
                             host["st"][j] if relax_cell else None, host["conv"][j], host["fail"][j], host["steps"][j])


def _index_arrays(counts, which):
    """Atom rows of the systems ``which`` (sorted) of a batch with per-system ``counts``, from host data."""
    which = np.asarray(which, dtype=np.int64)
    c = counts[which]
    starts = np.cumsum(counts) - counts
    return np.repeat(starts[which] - (np.cumsum(c) - c), c) + np.arange(int(c.sum()), dtype=np.int64)


def _to_host_async(t):
    """Copy of a device tensor on the host; into pinned memory without waiting when the device is CUDA (the copy is
    ordered after the work queued so far, and read after a synchronisation), else a plain copy."""
    if t.device.type != "cuda":
        return t.cpu()
    try:
        h = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
    except RuntimeError:  # no pinned memory to be had: wait for the copy
        return t.cpu()
    return h.copy_(t, non_blocking=True)


def _stash(b: _Batch, which, keep, pos, cell, finished, dev):
    """Hand the finished systems ``which`` of ``b`` to ``finished`` (:class:`_Finished`) and return the device index
    tensors ``(systems, atoms)`` of the systems ``keep`` that stay (what :func:`_merge` gathers). The index arrays of
    both sets are built on the host and sent in one copy; the finished systems' rows are gathered on the device and
    copied to pinned host memory without waiting (the host reads them beside later steps), so a refill does not
    synchronise again, read the whole batch or build ASE objects (``TM_REFILL_FAST=0``: :func:`_harvest`).
    ``pos`` and ``cell`` are the batch's current geometry."""
    counts = np.asarray(b.counts, dtype=np.int64)
    s_keep, s_done = np.asarray(keep, dtype=np.int64), np.asarray(which, dtype=np.int64)
    a_keep, a_done = _index_arrays(counts, s_keep), _index_arrays(counts, s_done)
    flat = torch.from_numpy(np.concatenate([s_keep, a_keep, s_done, a_done])).to(dev)
    cuts = np.cumsum([0, s_keep.size, a_keep.size, s_done.size, a_done.size])
    sk, ak, sd, ad = (flat[cuts[i]:cuts[i + 1]] for i in range(4))
    if s_done.size:
        host = {k: _to_host_async(v) for k, v in (
            ("pos", pos.index_select(0, ad)), ("cell", cell.index_select(0, sd)),
            ("e", b.energy.index_select(0, sd)), ("conv", b.converged.index_select(0, sd)),
            ("fail", b.failed.index_select(0, sd)), ("steps", b.steps.index_select(0, sd)),
            ("f", b.forces.index_select(0, ad)), ("st", b.stress.index_select(0, sd)))}
        if b.node_e is not None:  # float32 state: float64 sums of the per-atom energies
            ne = b.node_e.index_select(0, ad).cpu().numpy().astype(np.float64)
            c = counts[s_done]
            host["e"] = torch.from_numpy(np.bincount(np.repeat(np.arange(len(c)), c), weights=ne, minlength=len(c)))
        finished.add([b.items[k].index for k in which], counts[s_done], host)
    return sk, ak


class _Finished:
    """Finished systems on their way to being :class:`RelaxResult`. A result takes the host some 30 microseconds
    (ASE's objects), so they are built while the GPU computes the run's steps, and the rest at its end."""

    def __init__(self, structures, results, relax_cell, dev):
        self.structures, self.results, self.relax_cell, self.dev = structures, results, relax_cell, dev
        self.waiting = deque()  # (event after the copies, index, rows of the atoms, row of the system, host arrays)

    def _event(self):
        """An event after the work queued on the device so far (``None`` on the CPU, which has done it)."""
        return torch.cuda.current_stream(self.dev).record_event() if self.dev.type == "cuda" else None

    def add(self, indices, counts, host):
        """The systems ``indices`` with ``counts`` atoms, in the rows of the tensors ``host`` (still being copied)."""
        host, copied = {k: v.numpy() for k, v in host.items()}, self._event()
        for j, (i, n, end) in enumerate(zip(indices, counts, np.cumsum(counts))):
            self.waiting.append((copied, i, slice(end - n, end), j, host))

    def _build(self):
        _, i, atoms, j, h = self.waiting.popleft()
        self.results[i] = _result(self.structures[i], h["pos"][atoms], h["cell"][j], h["e"][j], h["f"][atoms],
                                  h["st"][j] if self.relax_cell else None, h["conv"][j], h["fail"][j], h["steps"][j])

    def beside(self):
        """Build results until the GPU has done the work queued so far."""
        if not self.waiting:
            return
        queued = self._event()
        if queued is not None:
            self._drain(queued)

    def finish(self):
        """Build the results that are left."""
        self._drain(None)

    def _drain(self, queued):
        """Check each group's copy once, but check for the end of the step before every result."""
        ready = None
        while self.waiting:
            copied = self.waiting[0][0]
            if copied is not ready:
                if queued is None:
                    copied.synchronize()
                elif not copied.query():
                    return
                ready = copied
            if queued is not None and queued.query():
                return
            self._build()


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


def _merge(old: Optional[_Batch], keep: List[int], new: Optional[_Batch], opt, dev, idx=None) -> Optional[_Batch]:
    """Compact ``old`` to the systems ``keep`` and append the fresh batch ``new`` (built with ``finish=False``: only
    the merged batch gets its index tensors). ``idx``: the device index tensors ``(systems, atoms)`` of the kept
    systems when the caller has them already (from host data); else they are found on the device (a sync)."""
    if old is None or not keep:
        if new is not None and "layout" not in new.__dict__:
            new.finish(dev)
        return new
    S_old, N_old, cell = len(old.counts), old.n_atoms, old.relax_cell
    if idx is not None:
        sys_idx, atom_idx = idx
    else:
        sys_idx = torch.tensor(keep, dtype=torch.int64, device=dev)
        keep_mask = torch.zeros(S_old, dtype=torch.bool, device=dev)
        keep_mask[sys_idx] = True
        atom_idx = torch.nonzero(keep_mask[old.system]).squeeze(1)  # refill steps only: syncs
    b = old
    b.items = [old.items[k] for k in keep]
    b.counts = [old.counts[k] for k in keep]
    atom_names = ("numbers", "species", "s", "forces", "masses") + (("node_e",) if old.node_e is not None else ())
    for name in atom_names:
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
        for name in atom_names + ("ref_cell", "pbc", "cf", "x_cell", "steps",
                                  "done", "converged", "failed", "retreated", "energy", "stress"):
            setattr(b, name, torch.cat([getattr(b, name), getattr(new, name)]))
    max_rows = max(b.counts) + (3 if cell else 0)
    if any(tag == "dense" for tag in opt.tags.values()):  # pad/crop both parts to the new size
        opt.resize_dense(st, max_rows)
        if new is not None:
            opt.resize_dense(new.opt_state, max_rows)
            if hasattr(opt, "align_fresh"):
                opt.align_fresh(st, new.opt_state)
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


DEFAULT_OPTIMIZER = LBFGS()
DEFAULT_CELL = ExpCell()


class Relaxation(_SimulationConfig):
    """Reusable relaxation configuration for batched or distributed execution.

    Construct once and call ``run`` for independent inputs. Options are read-only;
    model paths load lazily once. Calls sharing a native model run sequentially.

    Parameters
    ----------
    model : TurboMACE or str or path-like
        A loaded model or a ``.tmace`` path (loaded with the load options below: CPU fp64 by default).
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
        cell; molecules and slabs). ``FrechetCell`` (equivalent to ``ExpCell``), ``UnitCell`` (the
        deformation gradient as a linear variable) and ``StrainCell`` (symmetric strain, atoms at fixed
        fractional coordinates) take the same options. See :mod:`turbomace.relax.filters`.
    skin : float or "auto", optional
        Verlet skin in Angstrom: the neighbour list reaches ``r_max + skin`` and is rebuilt when an atom
        has moved half of it. The default ``"auto"`` is 1.0 on a CUDA model when an engine call of the run
        has under 1024 atoms, and 0.5 otherwise (larger batches, other devices, ``domains``). Small GPU
        calls are limited by their launches, not by their pairs, so the wider skin costs little there and
        saves most rebuilds. Periodic structures under most spline models use up to 2.0 on SM80 and SM100, as
        in MD (see the MD guide). ``stats.skin`` reports the value used.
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
    domains : None, "auto", tuple or turbomace.domain_decomposition.Grid, optional
        Relax one fully periodic structure over the ranks of a ``torch.distributed`` job with
        :mod:`turbomace.domain_decomposition` (one GPU per rank, the model loaded on it; every rank calls
        ``relax`` with the same arguments), at a fixed or variable cell, with every optimiser: the optimiser's sums
        run over all ranks (BFGS: its rows are gathered, within the dense-matrix budget), so the result is the
        single-GPU one to rounding. ``structures`` may also be a
        :class:`turbomace.domain_decomposition.DistributedAtoms`.
    gather : bool or "auto", optional
        With ``domains``: gather the final structure on every rank (``"auto"``: up to 20 million atoms).
    halo_buffer_mb : float, optional
        With ``domains``: size of each per-layer exchange buffer.
    balance : bool, optional
        With ``domains``: balance the domains by work (neighbour counts) before relaxing.
    constraints : "auto", None, list or list of lists, optional
        Constraints and restraints (:mod:`turbomace.constraints`: ``FixAtoms``, ``FixCom``, ``FixCartesian``,
        ``FixedLine``, ``FixedPlane``, ``FixBondLengths``, ``FixInternals``, ``Hookean``, ``ExternalForce``,
        ``FixSymmetry``):
        ``"auto"`` (default) converts each structure's ``atoms.constraints`` (``ValueError`` for one without an
        equivalent), ``None`` or ``[]`` uses none, a list applies to every structure and a list of lists (one per
        structure) gives each its own. Forces are projected before the convergence test (a fixed atom's force does
        not count) and every step is moved back onto the constraints. With a variable cell every constraint works as
        in ASE's cell filters: each step first moves the atoms with the cell, then the constraints act on the
        rest of the step in Cartesian coordinates (``FixAtoms``, ``FixCom`` and ``FixSymmetry``, which also
        symmetrises the cell, hold in the reference frame of the cell). The cell force has no constraint term, as in
        ASE, but unlike ASE it includes the virial of the atom-pair restraints (``Hookean`` between two atoms and
        ``ExternalForce``), whose energy is part of the one minimised; ``TM_RELAX_RESTRAINT_VIRIAL=0`` leaves
        it out, as ASE's cell filters do. ``StrainCell`` refuses
        ``FixBondLengths`` and ``FixInternals``; with ``domains`` and a variable cell only ``FixAtoms``, ``FixCom``
        and ``FixSymmetry`` are implemented. With ``domains``, constraint fields are gathered on every rank.
    device, precision, radial, spline_tol, dispersion, elements, spline_mem_budget, num_threads, head : optional
        Options of :func:`turbomace.load` for a model given as a path (``head`` picks one head of a multi-head
        file; ``precision`` defaults to ``"fp32"``
        on Metal, ``"fp64"`` elsewhere). With a loaded model an option that differs from its configuration raises
        ``ValueError``, and with another potential (``SumModel``, ``Electrostatics``, ``MultiGPU``) any option does.
    """

    def __init__(
        self,
        model,
        *,
        optimizer=DEFAULT_OPTIMIZER,
        cell=DEFAULT_CELL,
        skin="auto",
        max_atoms=None,
        max_systems=None,
        batching="auto",
        serial_atoms=None,
        refill="auto",
        domains=None,
        gather="auto",
        halo_buffer_mb=256.0,
        balance=None,
        constraints="auto",
        device=None,
        precision=None,
        radial=None,
        spline_tol=None,
        dispersion=None,
        elements=None,
        spline_mem_budget=None,
        num_threads=None,
        head=None,
    ):
        optimizer = _as_optimizer(optimizer)
        cell = as_cell_filter(cell)
        if batching not in ("auto", "batched", "serial"):
            raise ValueError("batching must be 'auto', 'batched' or 'serial'")
        if not (
            refill in ("auto", "eager")
            or (isinstance(refill, (int, float)) and not isinstance(refill, bool) and 0 < refill <= 1)
        ):
            raise ValueError("refill must be 'auto', 'eager' or a fraction in (0, 1]")
        _validate_batch_limits(max_atoms=max_atoms, max_systems=max_systems, serial_atoms=serial_atoms)
        check_skin(skin)
        options = dict(
            optimizer=optimizer,
            cell=cell,
            skin=skin,
            max_atoms=max_atoms,
            max_systems=max_systems,
            batching=batching,
            serial_atoms=serial_atoms,
            refill=refill,
            domains=domains,
            gather=gather,
            halo_buffer_mb=halo_buffer_mb,
            balance=balance,
            constraints=constraints,
            device=device,
            precision=precision,
            radial=radial,
            spline_tol=spline_tol,
            dispersion=dispersion,
            elements=elements,
            spline_mem_budget=spline_mem_budget,
            num_threads=num_threads,
            head=head,
        )
        self._configure(model, options)

    _run_options = frozenset(("fmax", "steps", "return_stats"))

    def run(self, structures, *, fmax=0.01, steps=1500, return_stats=False):
        """Run relaxation on fresh inputs using this configuration.

        Every call creates independent optimiser history,
        graphs and statistics. ASE inputs are never modified; distributed owned
        buffers retain their existing in-place execution semantics.

        Parameters
        ----------
        structures : ase.Atoms or sequence of ase.Atoms
            Structures to relax (not modified). Results come back in the same order; a single
            ``ase.Atoms`` gives a single result.
        fmax : float, optional
            Convergence threshold in eV/Angstrom on the largest atomic force and, for a variable cell,
            on the largest row of the cell force (default 0.01).
        steps : int, optional
            Maximum optimiser steps per structure (default 1500). A step is one evaluation, so the trial points of a
            line search (``LBFGSLineSearch``, ``BFGSLineSearch``) count as steps. A structure that reaches the limit
            in the middle of a line search is moved back to the lowest point of that line it has evaluated and
            evaluated there once more (not counted), so it never ends at a rejected trial.
        return_stats : bool, optional
            Also return a :class:`RelaxStats`.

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
        if not math.isfinite(fmax) or fmax <= 0:
            raise ValueError("fmax must be positive and finite")
        if not math.isfinite(steps) or steps <= 0 or int(steps) != steps:
            raise ValueError("steps must be a positive integer")
        dispatched, result = self._multi_gpu(
            structures, dict(fmax=fmax, steps=steps, return_stats=return_stats)
        )
        if dispatched:
            return result
        optimizer = self.optimizer
        cell = self.cell
        skin = self.skin
        max_atoms = self.max_atoms
        max_systems = self.max_systems
        batching = self.batching
        serial_atoms = self.serial_atoms
        refill = self.refill
        domains = self.domains
        gather = self.gather
        halo_buffer_mb = self.halo_buffer_mb
        balance = self.balance
        constraints = self.constraints

        if domains is not None:
            from ..domain_decomposition.relax import _DomainRelaxRun

            if max_atoms is not None or max_systems is not None or serial_atoms is not None:
                raise ValueError(
                    "max_atoms / max_systems / serial_atoms are batch limits; domains= runs one structure"
                )
            return _DomainRelaxRun(
                structures,
                self,
                optimizer=optimizer,
                cell=cell,
                fmax=fmax,
                steps=steps,
                skin=resolve_skin(skin, AUTO_SKIN_ATOMS, False),  # many atoms per rank: "auto" is 0.5
                return_stats=return_stats,
                domains=domains,
                gather=gather,
                halo_buffer_mb=halo_buffer_mb,
                balance=True if balance else None,
                constraints=constraints,
            ).run()
        structures, single = _structure_list(structures)
        # anything with the TurboMACE evaluation interface (compute_torch, species_of, r_max) is accepted
        tm = self._resolve_model()
        from .. import constraints as cons_mod

        for i, at in enumerate(structures):
            cell.check_structure(i, np.asarray(at.pbc, dtype=bool).reshape(3), at.cell.array)
        bound = cons_mod.bind_all(
            cons_mod.per_structure(constraints, structures),
            structures,
            "relax",
            variable_cell=cell.variable_cell,
        )
        if cell.variable_cell and not cell.relax_positions:
            for i, cons in enumerate(bound):
                for c, _ in cons:
                    if isinstance(c, (cons_mod.FixBondLengths, cons_mod.FixInternals)):
                        raise NotImplementedError(
                            f"structure {i}: {type(c).__name__} with {type(cell).__name__} is not implemented: the "
                            "atoms follow the cell, so the strain stretches the constraint (ASE's StrainFilter never "
                            "applies position constraints); use UnitCell(), ExpCell() or FrechetCell()")
        items = []
        for i, at in enumerate(structures):
            pbc = np.asarray(at.pbc, dtype=bool).reshape(3)
            items.append(
                _Item(
                    i,
                    np.asarray(at.numbers, dtype=np.int64),
                    np.ascontiguousarray(at.positions, dtype=np.float64),
                    np.ascontiguousarray(at.cell.array, dtype=np.float64),
                    pbc,
                    masses=np.asarray(at.get_masses(), dtype=np.float64),
                    cons=bound[i],
                )
            )
        n_call = max([call_atoms((it.n for it in items), _atom_budget(max_atoms, None, "cpu", tm), max_systems),
                      *(it.n for it in items)])  # (a structure beyond the budget is one call of its own)
        dense = any(tag == "dense" for tag in optimizer.tags.values())
        dev, real = state_device(tm, _mps_unsupported(tm, optimizer, cell, bound), n_call,
                                 MPS_STATE_ATOMS_DENSE if dense else MPS_STATE_ATOMS)
        kind = driver_kind(tm, dev)
        stats = RelaxStats()
        t0 = time.perf_counter()
        results: list = [None] * len(items)
        try:
            for elements, part in _element_groups(tm, dev, items):
                _set_present_elements(tm, elements)  # spline tables for the group's elements, built once
                cut = [it for it in part if starts_cut(tm, it.n)]  # (see TurboMACE.bricks)
                if cut:
                    part = [it for it in part if not starts_cut(tm, it.n)]
                if batching == "serial":
                    groups = [(part, 1)]
                elif batching == "batched" or serial_atoms is None:
                    groups = [(part, max_systems)]
                else:
                    groups = [
                        ([it for it in part if it.n < serial_atoms], max_systems),
                        ([it for it in part if it.n >= serial_atoms], 1),
                    ]
                for group, cap in groups:
                    if group:
                        run = _BatchedRelaxRun(
                            group,
                            tm,
                            dev,
                            real,
                            kind,
                            optimizer,
                            fmax,
                            steps,
                            cell,
                            skin,
                            max_atoms,
                            cap,
                            refill,
                            structures,
                            results,
                            stats,
                        )
                        run.run()
                        cut += run.cut
                if cut:  # state in host memory, no list to keep
                    _BatchedRelaxRun(cut, HostModel(tm), torch.device("cpu"), torch.float64, "cpu", optimizer, fmax, steps,
                                     cell, 0.0, None, 1, refill, structures, results, stats).run()
        finally:
            EngineReserve(tm, dev).close()
        stats.wall = time.perf_counter() - t0
        cons_mod.annotate_symmetry(results, structures, bound)
        out = results[0] if single else results
        return (out, stats) if return_stats else out


# Metal: from this many atoms per engine call the float32 state on mps is faster than the host state. An
# optimiser step is many small operations (FIRE with ExpCell: about 300 kernels, 6 ms on mps against 1 ms on the
# host). The dense inverse Hessian of BFGS and CellAwareBFGS is a GPU workload of its own, so those take the mps state
# from MPS_STATE_ATOMS_DENSE.
# TM_METAL_STATE=mps uses it at any size.
MPS_STATE_ATOMS = 6144
MPS_STATE_ATOMS_DENSE = 192


def _mps_unsupported(tm, optimizer, cell, bound):
    """Why a Metal relaxation keeps its state on the CPU instead of ``mps`` (see
    :func:`turbomace._simulation.state_device`), or ``None``. The float32 device state covers the optimisers and cell
    filters marked ``mps_state`` (FIRE, FIRE2, L-BFGS, BFGS, MDMin, GradientDescent, CellAwareBFGS; every cell
    filter); line searches, preconditioned optimisers, GPMin and the Hessian-diagonalising optimisers (their
    tolerances assume float64), constraints, polar and MACELES models keep the float64 host state."""
    bad = [type(x).__name__ for x in (optimizer, cell) if not getattr(x, "mps_state", False)]
    if bad:
        return ", ".join(bad)
    if any(bound):
        return "constraints"
    if getattr(tm, "is_polar", False):
        return "polar models"
    if getattr(tm, "is_les", False):  # its latent Ewald op runs on the host in float64, as the polar ops
        return "MACELES models"
    return None


def _as_optimizer(optimizer) -> Optimizer:
    if isinstance(optimizer, Optimizer):
        return optimizer
    raise ValueError(f"optimizer must be an optimizer object such as LBFGS(), FIRE(), FIRE2() or BFGS() from "
                     f"turbomace.relax, got {optimizer!r} (the optimizer names and optimizer_kwargs are no longer accepted)")


# Modelled costs of ``refill="auto"`` (seconds; CUDA: a B200, MACE-MPA-0 medium, 10,000 crystals of 4 to 48 atoms,
# ExpCell; CPU: MACE-OMAT-0 medium): a step takes ``a + b n`` for ``n`` atoms, a refill costs ``refill`` of host time
# beyond a rebuild, a rebuild ``rebuild`` beyond a plain step. Constants, not measurements of the run, so the same run
# refills at the same steps every time.
_REFILL_MODEL = {
    ("cuda", "fp32"): (0.4e-3, 0.45e-6, 2.0e-3, 2.0e-3),
    ("cuda", "fp64"): (0.4e-3, 1.0e-6, 2.0e-3, 2.0e-3),
    ("cpu", "fp32"): (1.0e-3, 5.0e-5, 3.0e-3, 3.0e-3),
    ("cpu", "fp64"): (1.0e-3, 1.0e-4, 3.0e-3, 3.0e-3),
}


def _packed_skin(skin, items, dev, model, n_call):
    """The automatic skin where the lists have the active edges first (:func:`turbomace.neighbors.packed_skin`), or 0
    for the usual width. Large structures with fixed atoms keep that: the smaller graph of a few mobile atoms
    (``_local.for_batch``) grows with the list."""
    if skin != "auto" or dev.type != "cuda" or any(it.n >= 4096 and it.cons for it in items):
        return 0.0
    return packed_skin(model, n_call, np.array([it.cell for it in items]), np.array([it.pbc for it in items]), dev,
                       np.array([it.n for it in items]), np.concatenate([it.numbers for it in items]))


def _refill_model(kind, precision):
    """``(a, b, refill, rebuild)`` of :data:`_REFILL_MODEL` for the device kind and precision."""
    # Share only the initial queue policy until refill costs are measured on AMD.
    prior = "cuda" if kind == "hip" else kind
    a, b, refill, rebuild = _REFILL_MODEL[(prior, "fp32" if precision in ("fp32", "mixed") else "fp64")]
    tune = os.environ.get("TM_REFILL_COST", "").strip()
    if tune:  # "refill_ms,rebuild_ms": the two host costs (tuning)
        refill, rebuild = (1e-3 * float(v) for v in tune.split(","))
    return a, b, refill, rebuild


@dataclass(eq=False, repr=False)
class _BatchedRelaxRun:
    """State of one execution; never retained by its configuration object."""

    items: list
    tm: object
    dev: torch.device
    real: torch.dtype
    kind: str
    optimizer: object
    fmax: float
    max_steps: int
    cellf: object
    skin: float
    max_atoms: int | None
    max_systems: int | None
    refill: object
    structures: object
    results: list
    stats: RelaxStats
    cut: list = field(default_factory=list)  # structures that do not fit on the device and go on in bricks

    def run(self):
        opt = self.optimizer.fresh()
        reserve = EngineReserve(self.tm, self.dev)
        self.relax_cell = self.cellf.variable_cell
        # the atom-pair restraints' virial in the cell gradient; =0 leaves it out, as ASE's cell filters
        restraint_virial = os.environ.get("TM_RELAX_RESTRAINT_VIRIAL", "") != "0"
        self.queue = deque(self.items)
        fast = os.environ.get("TM_REFILL_FAST", "") != "0"  # cheaper refills (A/B)
        finished = _Finished(self.structures, self.results, self.relax_cell, self.dev)  # (fast refills)
        rmodel = (
            _refill_model(self.kind, getattr(self.tm, "precision", "fp64"))
            if os.environ.get("TM_REFILL_RULE", "") != "timed"
            else None
        )
        self.budget = _atom_budget(self.max_atoms, self.dev, self.kind, self.tm)
        self.stats.max_atoms = self.budget
        # skin="auto": by the atoms of an engine call of this run (all of them, or a batch within the limits)
        n_call = call_atoms((it.n for it in self.items), self.budget, self.max_systems)
        wide = _packed_skin(self.skin, self.items, self.dev, self.tm, n_call)
        self.skin = max(resolve_skin(self.skin, n_call, self.kind in ("cuda", "hip")), wide)
        self.stats.skin = self.skin
        self.bfgs = any(tag == "dense" for tag in opt.tags.values())
        r_list = self.tm.r_max + self.skin
        evaluator = make_evaluator(self.tm, self.structures, r_list, self.stats)
        if not self.relax_cell:  # the dispersion reads the fixed cell from the host once per graph
            evaluator.host_fixed_cell = True
        batch: Optional[_Batch] = None
        warm = None  # the batch whose optimiser has taken its first step (_release_for_optimizer)
        # its steps as one kernel (relax/_fused.py) or graph (relax/_stepgraph.py), whether to try the kernel next, and the
        # steps before the graph is tried
        fused, fuse, wait = None, False, 0
        model = _StepModel(_STEP_OVERHEAD[self.kind])  # step time a + b n
        queued_atoms = 0  # atoms waiting in the queue (changes only at refills)
        waste = 0.0
        need_refill = True
        t_prev = time.perf_counter()
        refilled_last = rebuilt_last = False

        while self.queue or batch is not None:
            # ---- refill: return finished structures, compact, admit queued ones
            if need_refill:
                t_fill = time.perf_counter()
                idx = None
                if batch is not None:
                    done = batch.done.cpu().tolist()
                    self.stats.host_syncs += 1
                    if batch.cons is not None:
                        batch.cons.check()
                    if (
                        fast
                    ):  # the finished systems are gathered and copied beside the next steps (no sync, no ASE yet)
                        which = [k for k, d in enumerate(done) if d]
                        keep = [k for k, d in enumerate(done) if not d]
                        pos, cell = _geometry(batch)
                        idx = _stash(batch, which, keep, pos, cell, finished, self.dev)
                    else:
                        self.harvest(batch, [k for k, d in enumerate(done) if d])
                        keep = [k for k, d in enumerate(done) if not d]
                    kept_counts = [batch.counts[k] for k in keep]
                else:
                    keep, kept_counts = [], []
                new_items = self.admit(kept_counts)
                max_rows = max(kept_counts + [it.n for it in new_items], default=0) + (
                    3 if self.relax_cell else 0
                )
                new = (
                    _Batch(
                        new_items,
                        self.dev,
                        self.cellf,
                        self.tm.species_of,
                        opt,
                        max_rows,
                        fast=fast,
                        finish=not fast,
                        real=self.real,
                    )
                    if new_items
                    else None
                )
                first_fill = batch is None
                if batch is not None and not keep:
                    batch = None
                batch = _merge(batch, keep, new, opt, self.dev, idx)
                if batch is None:
                    break
                batch_evaluator = evaluator
                if self.kind == "cuda" and not self.relax_cell and batch.cons is not None:
                    from ._local import for_batch

                    batch_evaluator = for_batch(evaluator, batch, self.max_steps, self.skin, opt)
                fused, fuse = None, batch_evaluator is evaluator  # (a refill can keep the batch object)
                wait = AFTER if fuse else -1
                queued_atoms = sum(it.n for it in self.queue)
                if not first_fill:  # the first fill also prepares the engine: not a refill cost
                    self.stats.refills += 1
                self.stats.batch_atoms.append(batch.n_atoms)
                need_refill, waste, refilled_last = False, 0.0, not first_fill
                host_refill = time.perf_counter() - t_fill  # harvest, admission, merge: the GPU is idle then

            b = batch
            lay = b.layout
            pos, cell = _geometry(b) if fused is None else (fused.pos, fused.cell)
            if b.nl is None:
                rebuild = True
            else:
                if fused is not None:
                    bound, live_atoms = fused.read()  # the one sync per step
                    status = (self.skin <= 0 or not bound < self.skin, live_atoms)
                else:
                    flag = (
                        ~(skin_bound(pos, cell, b.nl["ref"], r_list, fixed_cell=not self.relax_cell) < self.skin)
                        if self.skin > 0
                        else torch.ones((), dtype=torch.bool, device=self.dev)
                    )
                    live_atoms = (~b.done).to(b.real)[b.system].sum()
                    status = torch.stack([flag.to(b.real), live_atoms]).cpu()  # the one sync per step
                self.stats.host_syncs += 1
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
                    self.stats.refill_costs.append(max(dt_step - t_two, host_refill))
                    refilled_last = False
                elif not rebuilt_last:
                    model.add(b.n_atoms, dt_step)
                    fit = model.coef()
                    self.stats.step_overhead, self.stats.step_time_per_atom = fit
                if live_frac == 0.0:
                    need_refill = True
                    continue
                if live_frac < 1.0:
                    if self.refill == "eager":
                        need_refill = True
                    elif self.refill == "auto" and rmodel is not None:
                        # modelled costs only (no clock): the same decisions in every run. Frozen atoms that queued
                        # structures can replace waste their share of a step, the others only b per step; refilling
                        # costs the model's refill part, plus a rebuild when the skin does not force one anyway
                        a_m, b_m, c_refill, c_rebuild = rmodel
                        dead = (1.0 - live_frac) * b.n_atoms
                        r = min(dead, queued_atoms)
                        waste += (a_m + b_m * b.n_atoms) * r / b.n_atoms + b_m * (dead - r)
                        need_refill = waste >= c_refill + (0.0 if rebuild else c_rebuild)
                    elif self.refill == "auto":
                        dead = (1.0 - live_frac) * b.n_atoms
                        if fit is None:
                            waste += (1.0 - live_frac) * dt_step
                        else:  # replaceable frozen atoms waste their share of the step, the rest only b
                            a, per_atom = fit
                            r = min(dead, queued_atoms)
                            waste += (a + per_atom * b.n_atoms) * r / b.n_atoms + per_atom * (dead - r)
                        # median of the recent refills: robust to a one-off (an allocation, a new shape)
                        costs = self.stats.refill_costs[-8:]
                        t_refill = (
                            float(np.median(costs))
                            if costs
                            else (fit[0] + fit[1] * b.n_atoms if fit else dt_step)
                        )
                        need_refill = rebuild or waste >= t_refill
                    else:
                        need_refill = live_frac < float(self.refill)
                    if need_refill:
                        continue
            try:
                if fused is None and (fuse or wait == 0):
                    make, fuse = fused_step if fuse else graph_step, False
                    fused = make(b, opt, self.fmax, self.max_steps, r_list, restraint_virial)
                    pos, cell = (pos, cell) if fused is None else (fused.pos, fused.cell)
                wait -= 1
                rows = b.n_atoms + (3 * len(b.counts) if self.relax_cell else 0)
                res = batch_evaluator.evaluate(
                    b, pos, cell, rebuild=rebuild, virial=self.relax_cell, reserve=reserve,
                    reserve_bytes=optimizer_work_bytes(opt, rows, len(b.counts), max(b.counts) + 3),
                    node_energy=b.node_e is not None,
                    **({"out": fused.out} if fused is not None and type(evaluator) is BatchedEvaluator else {}),
                )
            except RuntimeError as exc:
                if not _is_device_oom(self.kind, exc):
                    raise
                self.stats.oom_retries += 1
                if self.kind == "hip":
                    self.release(b.n_atoms, retry=b)
                if len(b.counts) == 1:  # a single structure that does not fit: bricks go on, or report it as failed
                    if may_cut(self.tm, b.n_atoms) and not bool(b.done[0]):
                        it, (p_host, c_host) = b.items[0], (t.cpu().numpy() for t in _geometry(b))
                        self.cut.append(_Item(it.index, it.numbers, p_host.copy(), c_host[0].copy(), it.pbc,
                                              int(b.steps[0]), masses=it.masses, cons=it.cons))
                    else:
                        b.failed[:] = True
                        b.done[:] = True
                        self.harvest(b, [0])
                    batch, need_refill = None, True
                    continue
                self.budget = _halved_budget(b.n_atoms)
                done = b.done.cpu().tolist()
                self.harvest(b, [k for k, d in enumerate(done) if d])
                p_host, c_host = (t.cpu().numpy() for t in _geometry(b))
                offs = np.concatenate([[0], np.cumsum(b.counts)])
                steps_h = b.steps.cpu().tolist()
                for k in reversed([k for k, d in enumerate(done) if not d]):
                    it = b.items[k]
                    self.queue.appendleft(
                        _Item(
                            it.index,
                            it.numbers,
                            p_host[offs[k] : offs[k + 1]].copy(),
                            c_host[k].copy(),
                            it.pbc,
                            steps_h[k],
                            masses=it.masses,
                            cons=it.cons,
                        )
                    )
                batch, need_refill = None, True
                torch.cuda.empty_cache()
                continue
            self.stats.steps += 1
            rebuilt_last = rebuild
            if (
                warm is not b
            ):  # the optimiser's first step on this batch captures its graph and needs working memory
                warm = b
                if fused is None and not reserve.active(b.n_atoms):
                    self.release(b.n_atoms)
            if fused is not None:
                fused.step(res)
                finished.beside()
                continue
            _advance(
                b,
                res,
                pos,
                cell,
                opt,
                lay,
                self.fmax,
                self.max_steps,
                on_oom=lambda: self.release(b.n_atoms, retry=b),
                model=self.tm,
                restraint_virial=restraint_virial,
            )
            finished.beside()
        finished.finish()
        return self.results

    def release(self, n_atoms, retry=None):
        if self.kind == "hip" and retry is not None:
            from .._hip_sim import release_for_retry

            release_for_retry(self.tm)
            retry.nl = None
            self.stats.workspace_releases += 1
            return True
        if _release_for_optimizer(self.tm, n_atoms):
            self.stats.workspace_releases += 1
            return True
        return False

    def admit(self, kept_counts):
        """Pop the queued items that fit next to ``kept_counts``."""
        taken, atoms, n_sys = [], sum(kept_counts), len(kept_counts)
        # Retained counts are atom counts. Include their cell rows as well as
        # incoming ones when reserving the padded dense fallback.
        cell_rows = 3 if self.relax_cell else 0
        biggest = max(kept_counts, default=0) + cell_rows
        looked = 0
        i = 0
        while i < len(self.queue) and looked < LOOKAHEAD:
            it = self.queue[i]
            if self.max_systems is not None and n_sys >= self.max_systems:
                break
            rows = it.n + cell_rows
            big = max(biggest, rows)
            fits = atoms + it.n <= self.budget
            if self.bfgs:
                fits = fits and (n_sys + 1) * (3 * big) ** 2 * 8 <= BFGS_BUDGET
            if fits or (n_sys == 0 and not taken):
                taken.append(it)
                del self.queue[i]
                atoms += it.n
                n_sys += 1
                biggest = big
                continue
            looked += 1
            i += 1
        return taken

    def harvest(self, b: _Batch, which: List[int]):
        _harvest(b, which, self.dev, self.structures, self.results, self.relax_cell)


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


# the batch fields _advance_once replaces (it never writes into them): what a retry restores
_ADVANCE_FIELDS = ("s", "x_cell", "steps", "done", "converged", "failed", "retreated", "energy", "forces", "node_e",
                   "stress")


def _advance(b: _Batch, res, pos, cell, opt, lay, fmax, max_steps, on_oom=None, model=None, restraint_virial=False):
    """Convergence bookkeeping and one optimiser step for every live structure.

    ``on_oom``: when anything in the step runs out of device memory (the optimiser step, the cell algebra, the
    constraints; a large engine holds what the neighbour-list rebuild left free), the batch fields and the
    optimiser state go back to what they were, ``on_oom()`` gives the engine's workspace back, and the whole step
    is taken again (before, only the optimiser step was repeated). The batch fields are replaced, not written
    into, and the optimisers that write their state in place (the history rings of L-BFGS and the line searches)
    write the same values to the same slots when the step is repeated from the restored state."""
    if on_oom is None:
        return _advance_once(b, res, pos, cell, opt, lay, fmax, max_steps, model, restraint_virial)
    fields = {k: getattr(b, k) for k in _ADVANCE_FIELDS}
    state = dict(b.opt_state)
    try:
        return _advance_once(b, res, pos, cell, opt, lay, fmax, max_steps, model, restraint_virial)
    except RuntimeError as exc:
        backend = "hip" if getattr(model, "is_hip", False) else "cuda"
        if not _is_device_oom(backend, exc) or not on_oom():
            raise
    for k, v in fields.items():
        setattr(b, k, v)
    b.opt_state.clear()
    b.opt_state.update(state)
    return _advance_once(b, res, pos, cell, opt, lay, fmax, max_steps, model, restraint_virial)


def _bookkeep(b: _Batch, res, energy, forces, fc, x_rows, opt, lay, fmax, max_steps, kw):
    """Which systems converged, failed or reached the step limit at this evaluation, and its energies and forces for
    those that were not done: ``(dx_back, back, live)`` with the displacement of the systems ``back`` that a line search
    sends to a better point (``None`` without any) and the systems ``live`` that take a step. ``fc``: the largest cell
    force per system (``None``: a fixed cell)."""
    fa = forces.new_zeros(len(b.counts)).scatter_reduce(0, b.system, torch.linalg.vector_norm(forces, dim=-1),
                                                        "amax", include_self=True)
    if fc is None:
        fc = torch.zeros_like(fa)
    elif not b.cellf.relax_positions:  # the atoms follow the cell: only the cell forces converge
        fa = torch.where(torch.isfinite(fa), torch.zeros_like(fa), fa)
    conv = (fa < fmax) & (fc < fmax)
    bad = ~torch.isfinite(energy) | ~torch.isfinite(fa) | ~torch.isfinite(fc)
    live = ~b.done
    newly = live & (conv | bad | (b.steps >= max_steps))
    b.converged = b.converged | (newly & conv & ~bad)
    b.failed = b.failed | (newly & bad)
    # a system stopped by the step limit at a point its optimiser did not accept goes back to a better point it
    # has evaluated (Optimizer.retreat) and stops after one more evaluation, which is not counted as a step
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
    if b.node_e is not None:
        b.node_e = torch.where(live[b.system], res["node_energy"], b.node_e)
    live = ~b.done
    if dx_back is not None:
        live = live & ~back
    return dx_back, back, live


def _advance_once(b: _Batch, res, pos, cell, opt, lay, fmax, max_steps, model=None, restraint_virial=False):
    """One attempt of :func:`_advance`."""
    energy, forces = res["energy"], res["forces"]
    cons = b.cons
    w_strain = res["dE_dstrain"] if b.relax_cell else None
    if cons is not None:  # restraint forces and energies, then the forces projected onto the constraints
        energy, forces, w_strain = cons.relax_forces(b, pos, cell, energy, forces, w_strain, restraint_virial)
    relax_cell = b.relax_cell
    if relax_cell:
        cell_f, f_atoms, vol = b.cellf.gradients(b.x_cell, b.cf, cell, forces, w_strain, b.system)
        if cons is not None and cons.has_cell:
            cell_f = cons.cell(b, cell_f)
            if isinstance(b.cellf, _LinearCell):
                cell_f = b.cellf.project(cell_f, b.cellf.deformation(b.x_cell, b.cf))
            else:
                cell_f = b.cellf.project(cell_f)
        fc = b.cellf._convergence(cell_f, b.cf)
        f_rows = torch.cat([f_atoms, cell_f.reshape(-1, 3)])
        x_rows = torch.cat([b.s, b.x_cell.reshape(-1, 3)])
        stress = w_strain / vol.view(-1, 1, 1)
    else:
        fc = None
        f_rows, x_rows = forces, b.s
        stress = None
    kw = {}
    if opt.needs_energy:  # the objective whose gradient f_rows is: E, or the enthalpy E + pV of a variable cell
        kw["energy"] = b.cellf.objective(energy, vol if relax_cell else None)
    live = ~b.done
    dx_back = None
    if stress is not None:
        b.stress = torch.where(live.view(-1, 1, 1), stress, b.stress)
    if _host.on_host(energy, forces, f_rows) and type(opt).retreat is Optimizer.retreat and b.node_e is None:
        live = _host.bookkeep(b, energy, forces, fc, fmax, max_steps)
        finite = _host.all_finite(f_rows)
    else:
        dx_back, back, live = _bookkeep(b, res, energy, forces, fc, x_rows, opt, lay, fmax, max_steps, kw)
        finite = False
    if not finite:
        f_rows = torch.where(torch.isfinite(f_rows), f_rows, torch.zeros_like(f_rows))
    if opt.uses_context:  # geometry and objective (the same E or E + pV the line searches get as energy=)
        objective = b.cellf.objective(energy, vol if relax_cell else None)
        kw["ctx"] = StepContext(pos, cell, b.pbc, b.system, b.n_atoms, objective, model)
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
    # a variable cell with constraints that act in Cartesian coordinates: after the cell's step
    cartesian = cons is not None and relax_cell and cons.cartesian_steps and b.cellf.relax_positions
    if cons is not None and not cartesian:  # the step back onto the constraints (SHAKE for bonds, projections,
        cons.adjust_positions(b, s_old, s_new)  # symmetrisation); with a variable cell in its reference frame
    if relax_cell:
        dxc = dx[n:].view(-1, 3, 3)
        if cons is not None and cons.has_cell:
            dxc = cons.cell(b, dxc)
        b.x_cell, runaway = b.cellf.advance(b.x_cell, dxc, b.cf, live)
        if cartesian:
            s_new = _constrain_cartesian(b, cons, s_old, s_new)
        if runaway.device.type != "cpu" or bool(runaway.any()):  # (nothing waits for a CPU tensor)
            s_new = torch.where(runaway[b.system].unsqueeze(-1), s_old, s_new)
            b.failed = b.failed | runaway
            b.done = b.done | runaway
    b.s = s_new


def _constrain_cartesian(b: _Batch, cons, s_old, s_new):
    """The step of a variable cell back onto constraints that act in Cartesian coordinates, as ASE's cell filters
    (``UnitCellFilter``, ``FrechetCellFilter``) do it: ``set_cell(..., scale_atoms=True)`` moves every atom
    with the new cell, to ``x_old = F s_old``, then ``set_positions(F s_new)`` applies the constraints to the rest of
    the step, from ``x_old`` at the new cell. ``b.x_cell`` is the new cell variable; returns the reference-frame
    positions with the Cartesian correction mapped back, ``s_new + F^-1 (x - F s_new)``. Costs a deformation gradient
    and its inverse per system, two ``N x 3 x 3`` gathers, three ``N x 3`` products and a few ``N x 3`` temporaries per
    step, only for batches with such constraints."""
    f_def = b.cellf.deformation(b.x_cell, b.cf)
    cell = b.ref_cell @ f_def.transpose(-1, -2)
    f_atoms = f_def[b.system]
    x_old = torch.einsum("nj,nij->ni", s_old, f_atoms)
    x_trial = torch.einsum("nj,nij->ni", s_new, f_atoms)
    x_new = x_trial.clone()
    cons.adjust_positions(b, x_old, x_new, cell=cell)
    return s_new + torch.einsum("nj,nij->ni", x_new - x_trial, inv33(f_def)[b.system])
