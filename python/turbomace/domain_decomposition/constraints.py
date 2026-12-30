"""Gathered constraint adapter shared by distributed MD and relaxation."""

import os

import numpy as np
import torch

from .execution import gather_rows


class DomainConstraints:
    """The constraints of one structure spread over the ranks: every call gathers the full field (by atom id) on
    every rank, applies the single-device :class:`turbomace.constraints.BatchConstraints` to it and keeps this
    rank's rows, so every constraint (bonds across domains, :class:`FixSymmetry`, :class:`FixCom`) acts as on one
    device, at the cost of an ``N x 3`` all-reduce per call. ``wrapped``: the positions passed are the domains'
    wrapped ones (MD), unwrapped here with the atoms' image counters; otherwise they are already unwrapped (relax).
    The methods take the same arguments as :class:`BatchConstraints`'; the first (``batch``) only gives the cell.
    """

    zero_drift = False

    class _Full:
        __slots__ = ("system", "S", "cell")

        def sum(self, values):
            return values.sum(0, keepdim=True)

    def __init__(self, bound, da, n_total, comm, unit_weights, wrapped, sparse=None):
        from ..constraints import BatchConstraints

        self.da, self.n, self.comm, self.wrapped = da, int(n_total), comm, wrapped
        mass = gather_rows(da, self.n, comm, da.masses[:, None])[:, 0]
        w = torch.ones_like(mass) if unit_weights else 1.0 / mass
        self.full = BatchConstraints(
            [bound], [0], 1, da.device, w, mass
        )  # one structure
        self.has_cell, self.has_bonds = self.full.has_cell, self.full.has_bonds
        self.has_restraint_virial = self.full.has_restraint_virial
        self.system = torch.zeros(self.n, dtype=torch.int64, device=da.device)
        self.rowmap, self.cidx = None, None
        if sparse is None:
            sparse = os.environ.get("TM_DD_CONS_SPARSE", "0") not in ("", "0")
        if sparse:
            touched = [c.touched(d) for c, d in bound]
            if touched and all(t is not None for t in touched):
                cidx = np.unique(np.concatenate(touched))
                if len(cidx) < self.n:
                    self.cidx = torch.as_tensor(cidx, dtype=torch.int64, device=da.device)
                    self.rowmap = torch.full((self.n,), -1, dtype=torch.int64, device=da.device)
                    self.rowmap[self.cidx] = torch.arange(len(cidx), dtype=torch.int64, device=da.device)

    def _batch(self, batch):
        b = DomainConstraints._Full()
        cell = batch.cell
        b.system, b.S, b.cell = self.system, 1, cell if cell.dim() == 3 else cell[None]
        return b

    def _shift(self, batch):
        if not self.wrapped:
            return None
        return self.da.image.to(torch.float64) @ self._batch(batch).cell[0]

    def _gather(self, values):
        """``values`` (this rank's atoms) as a full ``N``-row array on every rank. Sparse: only the rows of the
        constrained atoms are exchanged (``C x 3`` instead of ``N x 3``; the other rows are zero)."""
        if self.cidx is None:
            return gather_rows(self.da, self.n, self.comm, values)
        nc = len(self.cidx)
        r = self.rowmap[self.da.ids]
        buf = torch.zeros((nc + 1,) + tuple(values.shape[1:]), dtype=values.dtype, device=values.device)
        buf[torch.where(r >= 0, r, nc)] = values  # rows of unconstrained atoms land in the spare last row
        part = buf[:nc]
        self.comm.allreduce(part)
        out = torch.zeros((self.n,) + tuple(values.shape[1:]), dtype=values.dtype, device=values.device)
        out[self.cidx] = part
        return out

    def _keep(self, mine, current):
        """This rank's rows of a full array after the constraints: only the constrained atoms' rows are taken from
        it in the sparse path (the others were not exchanged), the rest stay as they were."""
        if self.cidx is None:
            return mine
        return torch.where((self.rowmap[self.da.ids] >= 0).reshape((-1,) + (1,) * (mine.dim() - 1)), mine, current)

    def _x(self, x, shift):
        return self._gather(x if shift is None else x + shift)

    def forces(self, batch, pos, forces, energy, virial=None):
        b = self._batch(batch)
        x = self._x(pos, self._shift(batch))
        f = self._gather(forces)
        e = torch.zeros(1, dtype=torch.float64, device=f.device)
        self.full.forces(b, x, f, e, virial=virial)
        forces.copy_(self._keep(f[self.da.ids], forces))
        if energy is not None:
            energy.add_(
                e.to(energy.dtype).reshape(energy.shape) if energy.numel() == 1 else e
            )
        return e

    def project(self, batch, u, pos):
        b = self._batch(batch)
        full = self._gather(u)
        self.full.project(b, full, self._x(pos, self._shift(batch)))
        u.copy_(self._keep(full[self.da.ids], u))

    def adjust_positions(self, batch, x_old, x_new):
        b = self._batch(batch)
        shift = self._shift(batch)
        old, new = self._x(x_old, shift), self._x(x_new, shift)
        self.full.adjust_positions(b, old, new)
        mine = new[self.da.ids]
        x_new.copy_(self._keep(mine if shift is None else mine - shift, x_new))

    def cell(self, batch, g):
        return self.full.cell(self._batch(batch), g)

    def check(self):
        self.full.check()

    def axes_invariant(self, e, mask):
        return self.full.axes_invariant(e, mask)

    def shake_virial(self, batch, x_old, x_free, h, dt):
        b = self._batch(batch)
        shift = self._shift(batch)
        return self.full.shake_virial(
            b, self._x(x_old, shift), self._x(x_free, shift), h, dt
        )


def _none_given(constraints):
    return constraints in (None, "auto") or (isinstance(constraints, (list, tuple)) and not constraints)


def constraint_structure(constraints, at_in, da, n_total, comm):
    """The ``ase.Atoms`` the constraints bind to: ``at_in``, or, for a :class:`DistributedAtoms` input with
    explicit constraints, the structure gathered from the ranks (numbers, masses, unwrapped positions, cell; every
    rank calls it). :class:`DomainConstraints` gathers the full per-atom arrays at every call anyway, so a
    constrained run already holds the whole structure on each rank."""
    if at_in is not None or _none_given(constraints):
        return at_in
    from ase import Atoms

    from .execution import gather_rows, unwrapped

    f64 = torch.float64
    num = gather_rows(da, n_total, comm, da.numbers.to(f64)).cpu().numpy().round().astype(int)
    pos = gather_rows(da, n_total, comm, unwrapped(da)).cpu().numpy()
    mass = gather_rows(da, n_total, comm, da.masses.to(f64)).cpu().numpy()
    at = Atoms(numbers=num, positions=pos, cell=da.grid.cell, pbc=True)
    at.set_masses(mass)
    return at


def domain_constraints(constraints, at_in, driver, variable_cell=False):
    """``(bound, has_any)`` of the one structure of a domains run (``constraints`` as for the drivers)."""
    from .. import constraints as cons_mod

    if at_in is None:
        if _none_given(constraints):
            return [], False
        raise ValueError("constraints with domains= need the structure: pass the ase.Atoms, or the gathered one "
                         "from constraint_structure")
    bound = cons_mod.bind_all(
        cons_mod.per_structure(constraints, [at_in]),
        [at_in],
        driver,
        variable_cell=variable_cell,
    )[0]
    if variable_cell:
        for c, _ in bound:
            if isinstance(c, (cons_mod.Hookean, cons_mod.ExternalForce)):  # their virial is added on one device
                raise NotImplementedError(f"{type(c).__name__} with a variable cell and domains= is not implemented "
                                          "(its virial is added on one device only)")
            if driver == "relax" and c.cell_frame == "cartesian":  # the single-device driver's Cartesian step
                raise NotImplementedError(f"{type(c).__name__} in a variable-cell relaxation with domains= is not "
                                          "implemented (the constraint acts on the Cartesian step after the atoms "
                                          "move with the cell, on one device only); FixAtoms, FixCom and FixSymmetry "
                                          "work there")
    return bound, bool(bound)
