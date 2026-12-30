"""Relaxation of one structure over the ranks of a ``torch.distributed`` job.

``Relaxation(model, domains="auto").run(structure)`` lands here. Every rank holds its domain's atoms
(:mod:`turbomace.domain_decomposition`). As in the single-GPU path, the optimiser's rows are the atoms' positions
``s`` in the starting frame (unwrapped) and, for a variable cell, three rows of the cell's log-strain ``L`` (deformation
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
import os
import time
from dataclasses import dataclass, field

import torch

from .._stress import voigt6
from ..relax.cell import VOLUME_RANGE
from ..relax.filters import _LinearCell
from ..relax.linesearch import BFGSLineSearch, LBFGSLineSearch
from ..relax.optimizers import BFGS, FIRE, FIRE2, LBFGS, CellAwareBFGS, Layout, MDMin

# classes whose sums run through DistLayout (dense state, as BFGS's: gathered rows)
DOMAIN_OPTIMIZERS = (FIRE, FIRE2, LBFGS, BFGS, CellAwareBFGS, MDMin, LBFGSLineSearch, BFGSLineSearch)


@dataclass
class DistLayout(Layout):
    """One system spread over the ranks: this rank's rows; sums and maxima over all ranks."""

    _distributed = True
    comm: object = field(default=None, kw_only=True)  # keyword only: Layout has later optional positional fields

    def ssum(self, rowvals):
        out = super().ssum(rowvals)
        self.comm.allreduce(out)
        return out

    def _reduce_columns(self, local):
        out = local.contiguous()
        self.comm.allreduce(out)
        return out

    def smax(self, rowvals):
        out = super().smax(rowvals)
        self.comm.allreduce(out, "max")
        return out


def _layout(comm, n, dev):
    return DistLayout(torch.zeros(n, dtype=torch.int64, device=dev), 1, torch.arange(n, device=dev), max(n, 1),
                      comm=comm).plan_sorted()


def _packed_fire(comm, dev):
    """Agree on the reduction schedule once, even if an environment setting only reached rank zero."""
    enabled = comm.rank == 0 and os.environ.get("TM_FIRE_PACKED", "").strip() == "1"
    flag = torch.tensor([float(enabled)], device=dev, dtype=torch.float64)
    comm.allreduce(flag)
    return bool(flag.item())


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


@dataclass(eq=False, repr=False)
class _DomainRelaxRun:
    """State of one execution; never retained by its configuration object."""

    structures: object
    model: object
    optimizer: object
    cell: object
    fmax: float = 0.01
    steps: int = 1500
    skin: float = 0.5
    return_stats: bool = False
    domains: object = "auto"
    gather: object = "auto"
    halo_buffer_mb: float = 256.0
    balance: object = None
    constraints: object = None

    def run(self):
        """:class:`turbomace.relax.Relaxation` with ``domains``; see there (``optimizer`` and ``cell`` are objects)."""
        from ase.calculators.singlepoint import SinglePointCalculator

        from .driver import _migrate
        from .constraints import DomainConstraints, constraint_structure, domain_constraints
        from .execution import SkinRule, gather_rows, setup, unwrapped, want_gather
        from .._evaluation import DistributedEvaluator
        from ..relax.driver import BFGS_BUDGET, RelaxResult, RelaxStats

        if getattr(self.optimizer, "uses_context", False):
            raise NotImplementedError(
                f"{type(self.optimizer).__name__} does not run with domains= yet: its preconditioner "
                "graph, solve and line search are not distributed; use FIRE, FIRE2, LBFGS or BFGS"
            )
        if type(self.optimizer) not in DOMAIN_OPTIMIZERS:
            raise ValueError(
                f"domains= runs {', '.join(c.__name__ for c in DOMAIN_OPTIMIZERS)}, not {self.optimizer!r}"
            )
        self.cellf = self.cell
        if not self.cellf.supports_domains:
            raise NotImplementedError(f"domains= does not run the cell filter {self.cellf!r}")
        self.linear = isinstance(self.cellf, _LinearCell)
        self.relax_cell, pressure = self.cellf.variable_cell, self.cellf.pressure
        # fmax and steps were checked by Relaxation.run (the only caller)
        if not math.isfinite(self.skin) or self.skin <= 0:
            raise ValueError("domains= needs a positive skin (the domains' halo is cutoff + skin)")
        t_start = time.perf_counter()
        tm, self.dev, self.comm, self.dom, at_in, self.n_total, single, _ = setup(
            self.structures,
            self.model,
            self.domains,
            float(self.skin),
            0,
            False,
            lambda: 0.0,
            0,
            self.halo_buffer_mb,
            False,
        )
        gathering = want_gather(self.gather, self.n_total)
        self.at = self.dom.atoms
        self.f64 = torch.float64
        self.rank0 = self.comm.rank == 0
        cat = constraint_structure(self.constraints, at_in, self.dom.atoms, self.n_total, self.comm)
        bound, constrained = domain_constraints(self.constraints, cat, "relax", variable_cell=self.relax_cell)
        self.n_cell = 3 if self.relax_cell else 0
        self.dense = any(tag == "dense" for tag in self.optimizer.tags.values())
        if self.dense and 8 * (3 * (self.n_total + self.n_cell)) ** 2 > BFGS_BUDGET:
            raise ValueError(
                f"BFGS over {self.n_total} atoms needs a {3 * (self.n_total + self.n_cell)}-row dense inverse Hessian "
                f"(over {BFGS_BUDGET >> 30} GiB): use L-BFGS or FIRE"
            )
        vol = None
        self.opt = self.optimizer.fresh()
        if type(self.opt) is FIRE:
            self.opt._packed = _packed_fire(self.comm, self.dev)
        stats = RelaxStats(max_atoms=self.n_total, batch_atoms=[self.n_total])
        self.live = torch.ones(1, dtype=torch.bool, device=self.dev)
        # The filter owns the cell-row scaling.
        self.cf = torch.tensor([float(self.n_total)], dtype=self.f64, device=self.dev)
        cell_row_scale = self.cellf.row_scale(self.cf).view(-1, 1, 1)

        self.dom.build()
        if self.balance is not None:
            self.dom.rebalance("edges")
        stats.rebuilds += 1
        self.ref_cell = torch.as_tensor(self.dom.grid.cell, dtype=self.f64, device=self.dev)
        self.x_cell = torch.zeros((3, 3), dtype=self.f64, device=self.dev)
        self.s = unwrapped(self.at)  # positions in the starting frame

        cons = None
        if constrained:
            from types import SimpleNamespace

            cons = DomainConstraints(bound, self.at, self.n_total, self.comm, unit_weights=True, wrapped=False)
            cref = SimpleNamespace(cell=self.ref_cell[None])

        self.st = self.opt.new_state(self.rows_now(), 1, self.rows_now(), self.s)

        rule = SkinRule(self.dom, tm.r_max + self.dom.skin)
        n_steps, converged, failed, retreated = 0, False, False, False
        stress = None
        evaluator = DistributedEvaluator(self.dom)
        while True:
            out = evaluator.evaluate(virial=self.relax_cell)
            forces = out["forces"]
            if cons is not None:
                e_c = cons.forces(cref, self.s @ self.deformation().T, forces, None)
                out["energy"] = out["energy"] + float(e_c.item())
            fa = (
                torch.linalg.vector_norm(forces, dim=-1).max().reshape(1)
                if len(self.at)
                else torch.zeros(1, dtype=self.f64, device=self.dev)
            )
            self.comm.allreduce(fa, "max")
            energy = out["energy"]
            if self.relax_cell:
                vol = out["volume"]
                w = out["dE_dstrain"][0]  # dE/dstrain over all ranks
                stress = out["stress"]
                if self.linear:  # UnitCell, StrainCell: the filter's own batched algebra, one system
                    cell_now = torch.as_tensor(self.dom.grid.cell, dtype=self.f64, device=self.dev)
                    system = torch.zeros(len(self.at), dtype=torch.int64, device=self.dev)
                    cell_f, f_atoms, _ = self.cellf.gradients(self.x_cell[None], self.cf, cell_now[None], forces,
                                                              w[None], system)
                    f_def = self.deformation()
                    if cons is not None and cons.has_cell:
                        cell_f = self.cellf.project(cons.cell(cref, cell_f), f_def[None])
                    cell_f = cell_f[0]
                    if not self.cellf.relax_positions:  # StrainCell: the atoms follow the cell, only it converges
                        fa = torch.where(torch.isfinite(fa), torch.zeros_like(fa), fa)
                else:
                    cell_f, f_def = self.cellf._cell_forces(
                        self.x_cell[None], self.cf, w[None], torch.tensor([vol], dtype=self.f64, device=self.dev)
                    )
                    cell_f, f_def = cell_f[0], f_def[0]
                    if cons is not None and cons.has_cell:
                        cell_f = self.cellf.project(cons.cell(cref, cell_f[None]))[0]
                    f_atoms = forces @ f_def
                fc = float(self.cellf._convergence(cell_f[None], self.cf)[0])
            else:
                cell_f, fc, f_atoms = None, 0.0, forces
            failed = not (math.isfinite(energy) and math.isfinite(float(fa.item())) and math.isfinite(fc))
            converged = not failed and float(fa.item()) < self.fmax and fc < self.fmax
            if converged or failed or retreated:
                break
            f_atoms = torch.where(torch.isfinite(f_atoms), f_atoms, torch.zeros_like(f_atoms))
            self.kw = {}
            if self.opt.needs_energy:  # the same objective on every rank: E, or the enthalpy E + pV
                self.kw["energy"] = torch.tensor(
                    [energy + (pressure * vol if self.relax_cell else 0.0)], dtype=self.f64, device=self.dev
                )
            self.at_limit = n_steps >= self.steps

            def move(lay, x_rows, f_rows):
                """The optimiser step, or at the step limit (Optimizer.retreat) the move back to a better evaluated
                point, which is evaluated once more and not counted; ``(dx, go)``, ``go`` false to stop here.
                """
                if self.relax_cell and (self.dense or self.rank0):
                    lay.step_scale = self.cellf._step_scale(self.cf, len(x_rows) - 3, self.opt.maxstep)
                if not self.at_limit:
                    return self.opt.step(self.st, lay, x_rows, f_rows, self.live, **self.kw), True
                back = self.opt.retreat(self.st, lay, x_rows, self.live, **self.kw)
                if back is None:
                    return None, False
                go = (
                    back[1].to(self.f64)
                    if self.rank0 or not self.dense
                    else torch.zeros(1, dtype=self.f64, device=self.dev)
                )
                if (
                    self.dense
                ):  # rank 0's decision (its state is the one used); the others agree through the sums
                    self.comm.allreduce(go)
                return back[0], bool(go.item())

            if self.dense:  # every row on every rank, in atom-id order; rank 0's step is used
                x_rows = gather_rows(self.at, self.n_total, self.comm, self.s)
                f_rows = gather_rows(self.at, self.n_total, self.comm, f_atoms)
                if self.relax_cell:
                    x_rows = torch.cat([x_rows, self.x_cell])
                    f_rows = torch.cat([f_rows, cell_f])
                R = x_rows.shape[0]
                cell_sys = cell_dense = cell_scale = None
                if self.relax_cell:
                    cell_sys, cell_dense = Layout.cell_index([self.n_total], self.dev)
                    cell_scale = self.cellf.stiffness_scale(self.ref_cell[None], self.cf)
                lay = Layout(
                    torch.zeros(R, dtype=torch.int64, device=self.dev),
                    1,
                    torch.arange(R, device=self.dev),
                    R,
                    cell_sys,
                    cell_dense,
                    cell_scale,
                ).plan_sorted()
                dx_all, go = move(lay, x_rows, f_rows)
                if not go:
                    break
                if not self.rank0:
                    dx_all = torch.zeros_like(dx_all)
                self.comm.allreduce(dx_all)
                dx_atoms, dx_cell = dx_all[self.at.ids], dx_all[self.n_total :]
            else:  # the per-system decisions use sums over the ranks, so every rank takes the same one
                x_rows, f_rows = self.s, f_atoms
                if self.relax_cell and self.rank0:
                    x_rows = torch.cat([self.s, self.x_cell])
                    f_rows = torch.cat([f_atoms, cell_f])
                dx, go = move(_layout(self.comm, x_rows.shape[0], self.dev), x_rows, f_rows)
                if not go:
                    break
                dx_atoms = dx[: len(self.at)]
                dx_cell = torch.zeros((3, 3), dtype=self.f64, device=self.dev)
                if self.relax_cell:
                    if self.rank0:
                        dx_cell = dx[len(self.at) :].clone()
                    self.comm.allreduce(dx_cell)  # the cell rows' step from rank 0
            retreated = self.at_limit
            if not self.at_limit:
                n_steps += 1
                stats.steps += 1
            if self.relax_cell and not self.cellf.relax_positions:
                dx_atoms = torch.zeros_like(dx_atoms)  # StrainCell: fractional coordinates fixed
            s_new = self.s + dx_atoms
            if cons is not None:
                cons.adjust_positions(cref, self.s, s_new)
                dx_atoms = s_new - self.s
                if self.relax_cell and cons.has_cell:
                    dx_cell = cons.cell(cref, dx_cell[None])[0]
            self.s = s_new
            if self.relax_cell and self.linear:
                # the filter's projected, clamped step (and det F = 1 Newton for constant_volume); the same result
                # on every rank, as x_cell and dx_cell are
                x_new, runaway = self.cellf.advance(self.x_cell[None], dx_cell[None], self.cf, self.live)
                if bool(runaway[0]):
                    self.s = self.s - dx_atoms
                    failed = True
                    break
                self.x_cell = x_new[0]
            elif self.relax_cell:
                x_new = self.cellf._project_step(self.x_cell[None], dx_cell[None], cell_row_scale)[0]
                # Keep the distributed guard's host exp and inclusive boundaries, including NaN rejection.
                ratio = math.exp(float(torch.diagonal(x_new / cell_row_scale[0]).sum()))
                if not (VOLUME_RANGE[0] <= ratio <= VOLUME_RANGE[1]):
                    self.s = self.s - dx_atoms
                    failed = True
                    break
                self.x_cell = x_new
            try:
                self.place(self.deformation())
                due = rule.due()
            except (ValueError, FloatingPointError):
                failed = True
                break
            if due:  # rebuild; atoms leaving the domain take s and their optimiser state along
                if self.dense:
                    moved = _migrate(self.dom, {"s": self.s})
                else:
                    mine, keep = split_rows(self.opt.tags, self.st, len(self.at))
                    mine["__s"] = self.s
                    moved = _migrate(self.dom, mine)
                    self.s = moved.pop("__s")
                    join_rows(self.opt.tags, self.st, moved, keep)
                if self.dense:
                    self.s = moved["s"]
                self.dom.build()
                rule.take()
                stats.rebuilds += 1
            else:
                self.dom.update_ghosts()
        if cons is not None:
            cons.check()
        stats.wall = time.perf_counter() - t_start
        atoms = None
        energy_out = float("nan") if failed else float(out["energy"])
        if gathering:
            atoms = at_in.copy() if at_in is not None else None
            if not failed:
                f_def = self.deformation()
                pos = gather_rows(self.at, self.n_total, self.comm, self.s @ f_def.T).cpu().numpy()
                if atoms is None:
                    from ase import Atoms

                    num = (
                        gather_rows(self.at, self.n_total, self.comm, self.at.numbers.to(self.f64))
                        .cpu()
                        .numpy()
                        .astype(int)
                    )
                    atoms = Atoms(numbers=num, positions=pos, cell=self.dom.grid.cell, pbc=True)
                atoms.set_cell(self.dom.grid.cell)
                atoms.positions = pos
                props = {
                    "energy": energy_out,
                    "forces": gather_rows(self.at, self.n_total, self.comm, forces).cpu().numpy(),
                }
                if self.relax_cell and stress is not None:
                    st3 = stress.cpu().numpy()
                    props["stress"] = voigt6(st3)
                atoms.calc = SinglePointCalculator(atoms, **props)
        result = RelaxResult(atoms, energy_out, converged, failed, n_steps, self.dom)
        if constrained and atoms is not None:
            from ..constraints import annotate_symmetry

            annotate_symmetry([result], [cat], [bound])
        res = result if single else [result]
        return (res, stats) if self.return_stats else res

    def rows_now(self):
        return self.n_total + self.n_cell if self.dense else len(self.at) + (self.n_cell if self.rank0 else 0)

    def deformation(self):
        if not self.relax_cell:
            return torch.eye(3, dtype=self.f64, device=self.dev)
        return self.cellf.deformation(self.x_cell[None], self.cf)[0]

    def place(self, f_def):
        """Cell and Cartesian positions from s and the deformation (images kept by the domains)."""
        cell = self.ref_cell @ f_def.T
        if self.relax_cell:
            self.dom.set_cell(cell.cpu().numpy())
        cnow = torch.as_tensor(self.dom.grid.cell, dtype=self.f64, device=self.dev)
        self.at.positions = self.s @ f_def.T - self.at.image.to(self.f64) @ cnow
