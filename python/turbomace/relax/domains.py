"""Relaxation of one structure over the ranks of a ``torch.distributed`` job (#44).

``turbomace.relax(structure, model, ..., domains="auto", relax_cell=False)`` lands here. Every rank holds its
domain's atoms (:mod:`turbomace.dd`) as the optimiser's rows; the optimisers of :mod:`turbomace.relax.optimizers`
run unchanged through :class:`DistLayout`, whose per-system sums and maxima are reduced over the ranks, so every
rank takes the same decisions (FIRE's velocity mixing and time step, L-BFGS's two-loop scalars). Atoms that move
to another domain take their optimiser state (velocities, L-BFGS history rows) with them. The optimiser works on
unwrapped positions, as the single-GPU path does. Fixed cell only.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch

from .optimizers import Layout, make_optimizer

DOMAIN_OPTIMIZERS = ("fire", "fire2", "abc_fire", "lbfgs")


@dataclass
class DistLayout(Layout):
    """One system spread over the ranks: this rank's rows; sums and maxima over all ranks."""

    comm: object = None

    def ssum(self, rowvals):
        out = super().ssum(rowvals)
        self.comm.allreduce(out)
        return out

    def smax(self, rowvals):
        out = super().smax(rowvals)
        self.comm.allreduce(out, "max")
        return out


def _layout(comm, n, dev):
    return DistLayout(torch.zeros(n, dtype=torch.int64, device=dev), 1, torch.arange(n, device=dev), max(n, 1), comm)


def relax_domains(structures, model, optimizer="lbfgs", fmax=0.01, steps=1500, relax_cell=True, pressure=0.0,
                  skin=0.5, optimizer_kwargs=None, return_stats=False, domains="auto", gather="auto",
                  halo_buffer_mb=256.0):
    """:func:`turbomace.relax.relax` with ``domains``; see there."""
    from ase.calculators.singlepoint import SinglePointCalculator

    from ..dd.driver import _migrate
    from ..md.domains import gather_rows, setup, unwrapped, want_gather
    from .driver import RelaxResult, RelaxStats

    if relax_cell:
        raise ValueError("domains= relaxes positions at a fixed cell: pass relax_cell=False")
    if optimizer.lower() not in DOMAIN_OPTIMIZERS:
        raise ValueError(f"domains= supports the optimizers {', '.join(DOMAIN_OPTIMIZERS)} (BFGS keeps a dense "
                         "matrix per structure)")
    if not math.isfinite(fmax) or fmax <= 0:
        raise ValueError("fmax must be positive and finite")
    if not math.isfinite(steps) or steps <= 0 or int(steps) != steps:
        raise ValueError("steps must be a positive integer")
    if not math.isfinite(skin) or skin <= 0:
        raise ValueError("domains= needs a positive skin (the domains' halo is cutoff + skin)")
    t_start = time.perf_counter()
    tm, dev, comm, dom, at_in, n_total, single = setup(structures, model, domains, float(skin), 0, False,
                                                       lambda: 0.0, 0, halo_buffer_mb, False)
    gathering = want_gather(gather, n_total)
    at = dom.atoms
    opt = make_optimizer(optimizer, **dict(optimizer_kwargs or {}))
    f64 = torch.float64
    st = opt.new_state(len(at), 1, max(len(at), 1), at.positions)
    stats = RelaxStats(max_atoms=n_total, batch_atoms=[n_total])
    live = torch.ones(1, dtype=torch.bool, device=dev)

    def move_state(state):
        """The row state of the optimiser as per-atom tensors (history slots after the atom dimension)."""
        out = {}
        for k, tag in opt.tags.items():
            if tag == "row":
                out[k] = state[k]
            elif tag == "hist_row":
                out[k] = state[k].transpose(0, 1).contiguous()
        return out

    dom.build()
    stats.rebuilds += 1
    ref = at.positions.clone()
    n_steps, converged, failed = 0, False, False
    while True:
        out = dom.compute(forces=True, stress=False)
        f = out["forces"]
        fa = torch.linalg.vector_norm(f, dim=-1).max().reshape(1) if len(at) else torch.zeros(1, dtype=f64, device=dev)
        bad = torch.tensor([0.0 if math.isfinite(out["energy"]) else 1.0], dtype=f64, device=dev)
        bad = bad + (~torch.isfinite(fa)).to(f64)
        comm.allreduce(fa, "max")
        comm.allreduce(bad)
        failed = bool(bad.item() > 0) or not math.isfinite(float(fa.item()))
        converged = (float(fa.item()) < fmax) and not failed
        if converged or failed or n_steps >= steps:
            break
        f_rows = torch.where(torch.isfinite(f), f, torch.zeros_like(f))
        lay = _layout(comm, len(at), dev)
        dx = opt.step(st, lay, unwrapped(at), f_rows, live)
        at.positions.add_(dx)
        n_steps += 1
        stats.steps += 1
        moved = ((at.positions - ref) ** 2).sum(1).max().sqrt().reshape(1) if len(at) else \
            torch.zeros(1, dtype=f64, device=dev)
        comm.allreduce(moved, "max")
        if float(moved.item()) > 0.5 * dom.skin:  # rebuild; atoms leaving the domain take their state along
            moved_state = _migrate(dom, move_state(st))
            for k, v in moved_state.items():
                st[k] = v.transpose(0, 1).contiguous() if opt.tags[k] == "hist_row" else v
            dom.build()
            ref = at.positions.clone()
            stats.rebuilds += 1
        else:
            dom.update_ghosts()
    stats.wall = time.perf_counter() - t_start
    atoms = None
    energy = float("nan") if failed else float(out["energy"])
    if gathering:
        atoms = at_in.copy() if at_in is not None else None
        if not failed:
            pos = gather_rows(at, n_total, comm, unwrapped(at)).cpu().numpy()
            if atoms is None:
                from ase import Atoms

                num = gather_rows(at, n_total, comm, at.numbers.to(f64)).cpu().numpy().astype(int)
                atoms = Atoms(numbers=num, positions=pos, cell=dom.grid.cell, pbc=True)
            atoms.positions = pos
            atoms.calc = SinglePointCalculator(atoms, energy=energy,
                                               forces=gather_rows(at, n_total, comm, out["forces"]).cpu().numpy())
    result = RelaxResult(atoms, energy, converged, failed, n_steps, dom)
    res = result if single else [result]
    return (res, stats) if return_stats else res
