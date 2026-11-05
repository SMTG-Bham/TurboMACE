"""Relaxation of one structure over the ranks of a ``torch.distributed`` job (#44).

``turbomace.relax(structure, model, ..., domains="auto")`` lands here. Every rank holds its domain's atoms
(:mod:`turbomace.dd`). As in the single-GPU path, the optimiser's rows are the atoms' positions ``s`` in the
starting frame (unwrapped) and, for a variable cell, three rows of the cell's log-strain ``L`` (deformation
``F = expm(L / n)``, cell ``C0 F^T``, positions ``s F^T``; :mod:`turbomace.relax.cell`).

FIRE, FIRE 2.0, ABC-FIRE, L-BFGS, MDMin and L-BFGS with a line search run unchanged through :class:`DistLayout`,
whose per-system sums and maxima are reduced over the ranks, so every rank takes the same decisions (a line search
also gets the total energy); each rank's rows are its atoms, the cell rows live on rank 0 (their step is
broadcast), and atoms that move to another domain take their optimiser state with them. BFGS (also with a line
search) keeps a dense inverse Hessian over all rows: its rows are gathered on every rank (by atom id, the
single-GPU order) and the step of rank 0 is used, within the single-GPU path's dense-matrix budget.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .cell import MAX_LOG_STRAIN, VOLUME_RANGE, cell_gradient, expm
from .linesearch import BFGSLineSearch, LBFGSLineSearch
from .optimizers import BFGS, FIRE, FIRE2, LBFGS, CellAwareBFGS, Layout, MDMin

# classes whose sums run through DistLayout (dense state, as BFGS's: gathered rows)
DOMAIN_OPTIMIZERS = (FIRE, FIRE2, LBFGS, BFGS, CellAwareBFGS, MDMin, LBFGSLineSearch, BFGSLineSearch)


@dataclass
class DistLayout(Layout):
    """One system spread over the ranks: this rank's rows; sums and maxima over all ranks."""

    comm: object = field(default=None, kw_only=True)  # keyword only: Layout has later optional positional fields

    def ssum(self, rowvals):
        out = super().ssum(rowvals)
        self.comm.allreduce(out)
        return out

    def smax(self, rowvals):
        out = super().smax(rowvals)
        self.comm.allreduce(out, "max")
        return out


def _layout(comm, n, dev):
    return DistLayout(torch.zeros(n, dtype=torch.int64, device=dev), 1, torch.arange(n, device=dev), max(n, 1),
                      comm=comm)


def split_rows(tags, st, n):
    """``(mine, keep)``: the optimiser state rows of a rank's ``n`` atoms (first in every row tensor; they migrate
    with their atoms, one row per atom in ``mine``) and the rows after them (the cell rows, which stay)."""
    mine, keep = {}, {}
    for k, tag in tags.items():
        if tag == "row":
            mine[k], keep[k] = st[k][:n], st[k][n:]
        elif tag == "hist_row":
            mine[k], keep[k] = st[k][:, :n].transpose(0, 1).contiguous(), st[k][:, n:]
    return mine, keep


def join_rows(tags, st, mine, keep):
    """Inverse of :func:`split_rows` after migration: this rank's atom rows ``mine`` then the rows ``keep``."""
    for k, tag in tags.items():
        if tag == "row":
            st[k] = torch.cat([mine[k], keep[k]])
        elif tag == "hist_row":
            st[k] = torch.cat([mine[k].transpose(0, 1), keep[k]], 1).contiguous()


def relax_domains(structures, model, optimizer, cell, fmax=0.01, steps=1500, skin=0.5, return_stats=False,
                  domains="auto", gather="auto", halo_buffer_mb=256.0, balance=None):
    """:func:`turbomace.relax.relax` with ``domains``; see there (``optimizer`` and ``cell`` are objects)."""
    from ase.calculators.singlepoint import SinglePointCalculator

    from ..dd.driver import _migrate
    from ..md.domains import SkinRule, gather_rows, setup, unwrapped, want_gather
    from .driver import BFGS_BUDGET, RelaxResult, RelaxStats

    if getattr(optimizer, "uses_context", False):
        raise NotImplementedError(f"{type(optimizer).__name__} does not run with domains= yet: its preconditioner "
                                  "graph, solve and line search are not distributed; use FIRE, FIRE2, LBFGS or BFGS")
    if type(optimizer) not in DOMAIN_OPTIMIZERS:
        raise ValueError(f"domains= runs {', '.join(c.__name__ for c in DOMAIN_OPTIMIZERS)}, not {optimizer!r}")
    cellf = cell
    if not cellf.supports_domains:
        raise NotImplementedError(
            f"domains= runs the cell filters NoCell, ExpCell and FrechetCell, not {cellf!r}: the linear cell "
            "variables (UnitCell, StrainCell) are implemented for the single-device batched relax only")
    relax_cell, pressure = cellf.variable_cell, cellf.pressure
    if not math.isfinite(fmax) or fmax <= 0:
        raise ValueError("fmax must be positive and finite")
    if not math.isfinite(steps) or steps <= 0 or int(steps) != steps:
        raise ValueError("steps must be a positive integer")
    if not math.isfinite(skin) or skin <= 0:
        raise ValueError("domains= needs a positive skin (the domains' halo is cutoff + skin)")
    t_start = time.perf_counter()
    tm, dev, comm, dom, at_in, n_total, single, _ = setup(structures, model, domains, float(skin), 0, False,
                                                          lambda: 0.0, 0, halo_buffer_mb, False)
    gathering = want_gather(gather, n_total)
    at = dom.atoms
    f64 = torch.float64
    rank0 = comm.rank == 0
    n_cell = 3 if relax_cell else 0
    dense = any(tag == "dense" for tag in optimizer.tags.values())
    if dense and 8 * (3 * (n_total + n_cell)) ** 2 > BFGS_BUDGET:
        raise ValueError(f"BFGS over {n_total} atoms needs a {3 * (n_total + n_cell)}-row dense inverse Hessian "
                         f"(over {BFGS_BUDGET >> 30} GiB): use L-BFGS or FIRE")
    vol = None
    opt = optimizer.fresh()
    stats = RelaxStats(max_atoms=n_total, batch_atoms=[n_total])
    live = torch.ones(1, dtype=torch.bool, device=dev)
    # the cell rows are scaled by the number of atoms or the filter's cell_factor (as on one GPU)
    cf = float(cellf.row_scale(torch.tensor([float(n_total)], dtype=torch.float64))[0])

    dom.build()
    if balance is not None:
        dom.rebalance("edges")
    stats.rebuilds += 1
    ref_cell = torch.as_tensor(dom.grid.cell, dtype=f64, device=dev)
    x_cell = torch.zeros((3, 3), dtype=f64, device=dev)
    s = unwrapped(at)  # positions in the starting frame

    def rows_now():
        return n_total + n_cell if dense else len(at) + (n_cell if rank0 else 0)

    st = opt.new_state(rows_now(), 1, rows_now(), s)

    def deformation():
        if not relax_cell:
            return torch.eye(3, dtype=f64, device=dev)
        return expm((x_cell / cf)[None])[0]

    def place(f_def):
        """Cell and Cartesian positions from s and the deformation (images kept by the domains)."""
        cell = ref_cell @ f_def.T
        if relax_cell:
            dom.set_cell(cell.cpu().numpy())
        cnow = torch.as_tensor(dom.grid.cell, dtype=f64, device=dev)
        at.positions = s @ f_def.T - at.image.to(f64) @ cnow

    rule = SkinRule(dom, tm.r_max + dom.skin)
    n_steps, converged, failed, retreated = 0, False, False, False
    stress = None
    while True:
        f_def = deformation()
        out = dom.compute(forces=True, stress=relax_cell)
        forces = out["forces"]
        fa = torch.linalg.vector_norm(forces, dim=-1).max().reshape(1) if len(at) else torch.zeros(1, dtype=f64,
                                                                                                      device=dev)
        comm.allreduce(fa, "max")
        energy = out["energy"]
        if relax_cell:
            vol = abs(float(np.linalg.det(dom.grid.cell)))
            w = out["stress"] * vol  # dE/dstrain over all ranks
            stress = out["stress"]
            log_f = x_cell / cf
            cell_f = cellf.project(-cell_gradient(log_f[None], f_def[None], w[None],
                                                 torch.tensor([vol], dtype=f64, device=dev), pressure)[0] / cf)
            fc = float(torch.linalg.vector_norm(cell_f, dim=-1).max())
            f_atoms = forces @ f_def
        else:
            cell_f, fc, f_atoms = None, 0.0, forces
        failed = not (math.isfinite(energy) and math.isfinite(float(fa.item())) and math.isfinite(fc))
        converged = not failed and float(fa.item()) < fmax and fc < fmax
        if converged or failed or retreated:
            break
        f_atoms = torch.where(torch.isfinite(f_atoms), f_atoms, torch.zeros_like(f_atoms))
        kw = {}
        if opt.needs_energy:  # the same objective on every rank: E, or the enthalpy E + pV
            kw["energy"] = torch.tensor([energy + (pressure * vol if relax_cell else 0.0)], dtype=f64, device=dev)
        at_limit = n_steps >= steps

        def move(lay, x_rows, f_rows):
            """The optimiser step, or at the step limit (Optimizer.retreat) the move back to a better evaluated
            point, which is evaluated once more and not counted; ``(dx, go)``, ``go`` false to stop here."""
            if not at_limit:
                return opt.step(st, lay, x_rows, f_rows, live, **kw), True
            back = opt.retreat(st, lay, x_rows, live, **kw)
            if back is None:
                return None, False
            go = back[1].to(f64) if rank0 or not dense else torch.zeros(1, dtype=f64, device=dev)
            if dense:  # rank 0's decision (its state is the one used); the others agree through the sums
                comm.allreduce(go)
            return back[0], bool(go.item())

        if dense:  # every row on every rank, in atom-id order; rank 0's step is used
            x_rows = gather_rows(at, n_total, comm, s)
            f_rows = gather_rows(at, n_total, comm, f_atoms)
            if relax_cell:
                x_rows = torch.cat([x_rows, x_cell])
                f_rows = torch.cat([f_rows, cell_f])
            R = x_rows.shape[0]
            cell_sys = cell_dense = cell_scale = None
            if relax_cell:
                cell_sys, cell_dense = Layout.cell_index([n_total], dev)
                cell_scale = cellf.stiffness_scale(ref_cell[None], torch.tensor([cf], dtype=f64, device=dev))
            lay = Layout(torch.zeros(R, dtype=torch.int64, device=dev), 1, torch.arange(R, device=dev), R,
                         cell_sys, cell_dense, cell_scale)
            dx_all, go = move(lay, x_rows, f_rows)
            if not go:
                break
            if not rank0:
                dx_all = torch.zeros_like(dx_all)
            comm.allreduce(dx_all)
            dx_atoms, dx_cell = dx_all[at.ids], dx_all[n_total:]
        else:  # the per-system decisions use sums over the ranks, so every rank takes the same one
            x_rows, f_rows = s, f_atoms
            if relax_cell and rank0:
                x_rows = torch.cat([s, x_cell])
                f_rows = torch.cat([f_atoms, cell_f])
            dx, go = move(_layout(comm, x_rows.shape[0], dev), x_rows, f_rows)
            if not go:
                break
            dx_atoms = dx[:len(at)]
            dx_cell = torch.zeros((3, 3), dtype=f64, device=dev)
            if relax_cell:
                if rank0:
                    dx_cell = dx[len(at):].clone()
                comm.allreduce(dx_cell)  # the cell rows' step from rank 0
        retreated = at_limit
        if not at_limit:
            n_steps += 1
            stats.steps += 1
        s = s + dx_atoms
        if relax_cell:
            x_new = x_cell + cellf.project(dx_cell)
            lim = MAX_LOG_STRAIN * cf
            x_new = torch.maximum(torch.minimum(x_new, torch.full_like(x_new, lim)), torch.full_like(x_new, -lim))
            x_new = cellf.project(x_new)
            ratio = math.exp(float(torch.diagonal(x_new / cf).sum()))
            if not (VOLUME_RANGE[0] <= ratio <= VOLUME_RANGE[1]):  # runaway cell: stop, as the single-GPU path
                s = s - dx_atoms
                failed = True
                break
            x_cell = x_new
        try:
            place(deformation())
            due = rule.due()
        except (ValueError, FloatingPointError):
            failed = True
            break
        if due:  # rebuild; atoms leaving the domain take s and their optimiser state along
            if dense:
                moved = _migrate(dom, {"s": s})
            else:
                mine, keep = split_rows(opt.tags, st, len(at))
                mine["__s"] = s
                moved = _migrate(dom, mine)
                s = moved.pop("__s")
                join_rows(opt.tags, st, moved, keep)
            if dense:
                s = moved["s"]
            dom.build()
            rule.take()
            stats.rebuilds += 1
        else:
            dom.update_ghosts()
    stats.wall = time.perf_counter() - t_start
    atoms = None
    energy_out = float("nan") if failed else float(out["energy"])
    if gathering:
        atoms = at_in.copy() if at_in is not None else None
        if not failed:
            f_def = deformation()
            pos = gather_rows(at, n_total, comm, s @ f_def.T).cpu().numpy()
            if atoms is None:
                from ase import Atoms

                num = gather_rows(at, n_total, comm, at.numbers.to(f64)).cpu().numpy().astype(int)
                atoms = Atoms(numbers=num, positions=pos, cell=dom.grid.cell, pbc=True)
            atoms.set_cell(dom.grid.cell)
            atoms.positions = pos
            props = {"energy": energy_out, "forces": gather_rows(at, n_total, comm, forces).cpu().numpy()}
            if relax_cell and stress is not None:
                st3 = stress.cpu().numpy()
                props["stress"] = np.array([st3[0, 0], st3[1, 1], st3[2, 2], st3[1, 2], st3[0, 2], st3[0, 1]])
            atoms.calc = SinglePointCalculator(atoms, **props)
    result = RelaxResult(atoms, energy_out, converged, failed, n_steps, dom)
    res = result if single else [result]
    return (res, stats) if return_stats else res
