"""SHAKE and RATTLE in one native loop on the CPU or one CUDA kernel per correction, for groups of connected constraints
(``TM_BONDS_FUSED``): :class:`NativeGroups`, and :class:`CoordinateGroups` for sums of internal coordinates."""

from __future__ import annotations

import warnings
from typing import Dict, List

import numpy as np
import torch

from .. import _core
from .._env import env_off
from .base import _Packed


def native_on(device):
    """``TM_BONDS_FUSED``: one native loop or CUDA kernel per correction (default on; ``0`` for the tensor operations,
    which HIP uses)."""
    if env_off("TM_BONDS_FUSED"):
        return False
    if device.type == "cuda":
        return torch.version.hip is None and hasattr(_core, "_bonds_cuda")
    return device.type == "cpu"


def colouring(groups) -> List[int]:
    """Greedy colours so that no atom appears twice in a colour: one per entry (a sequence of atoms) of ``groups``."""
    used: Dict[int, set] = {}
    out = []
    for atoms in groups:
        taken = [used.setdefault(int(a), set()) for a in atoms]
        c = 0
        while any(c in t for t in taken):
            c += 1
        for t in taken:
            t.add(c)
        out.append(c)
    return out


class NativeGroups:
    """Groups of connected constraints that share no atom, each corrected on its own, so no correction waits for the
    host. ``args``: the C++ arguments, whose addresses the tensors ``keep`` hold. ``corrections``: what the warnings call
    a correction of positions and one of velocities or forces."""

    POSITIONS, DRIFT, VELOCITIES, FORCES = range(4)  # BondField of turbomace/bonds.hpp

    def __init__(self, args, host, cuda, keep, maxiter, tol, device, name, corrections):
        self.args, self._host, self._cuda, self._keep = args, host, cuda, keep
        self.name, self.corrections = name, corrections
        self.missed = torch.zeros(1, dtype=torch.float64, device=device)
        self.warned = False
        args.maxiter, args.tolerance, args.missed = maxiter, tol, self.missed.data_ptr()

    def correct(self, field, ctx, x, u, h=0.0):
        """Correct ``u`` in place at the positions ``x`` (see ``BondField``)."""
        x, cell, out = x.contiguous(), ctx.cell.contiguous(), u.contiguous()
        self.args.cell = cell.data_ptr()
        if u.device.type == "cpu":
            missed = self._host(self.args, field, x.data_ptr(), out.data_ptr(), h)
            if missed != 0.0:
                self._warn(self.corrections[field not in (self.POSITIONS, self.DRIFT)], missed)
        else:
            with torch.cuda.device(u.device):
                self._cuda(self.args, field, x.data_ptr(), out.data_ptr(), h, torch.cuda.current_stream().cuda_stream)
        if out is not u:
            u.copy_(out)

    def check(self):
        """Warn if a correction on CUDA has missed the tolerance (the drivers call this where they read results)."""
        if self.missed.is_cuda and not self.warned:
            missed = float(self.missed)
            if missed != 0.0:
                self._warn(" or ".join(self.corrections), missed)

    def _warn(self, what, err):
        if not self.warned:
            warn_unconverged(self.name, what, self.args.maxiter, err)
            self.warned = True


def warn_unconverged(name, what, maxiter, err):
    warnings.warn(f"{name}: {what} did not converge in {maxiter} sweeps (residual {err:.2e}); "
                  "the time step may be too large", RuntimeWarning, stacklevel=5)


class PackedGroups(_Packed):
    """One constraint class whose connected groups are all solved natively."""

    internal = True  # internal constraint forces (sum and torque zero per constraint): in a barostat's virial
    graph_safe = zero_drift = True

    def __init__(self, groups):
        self.groups = groups

    def adjust_positions(self, ctx, x_old, x_new):
        for g in self.groups:
            g.correct(g.POSITIONS, ctx, x_old, x_new)

    def adjust_velocities(self, ctx, x, v, h):
        for g in self.groups:
            g.correct(g.DRIFT, ctx, x, v, h)

    def project(self, ctx, u, pos):
        for g in self.groups:
            g.correct(g.VELOCITIES, ctx, pos, u)

    def project_forces(self, ctx, forces, pos):
        for g in self.groups:
            g.correct(g.FORCES, ctx, pos, forces)

    def check(self):
        for g in self.groups:
            g.check()


class CoordinateGroups(NativeGroups):
    """Constraints on sums of bond lengths, angles and dihedral angles, solved by ``math/internal_group.hpp``.

    ``target``, ``period`` (0 for none), ``unit`` (of the tolerance) and ``system`` per constraint. ``terms``: per kind
    the constraint ``(t,)``, the atoms ``(t, s)``, their images ``(t, s, 3)`` and the coefficient ``(t,)`` of each term,
    with ``s`` = 2 for bonds, 3 for angles and 4 for dihedrals."""

    def __init__(self, target, period, unit, system, terms, weights, tol, maxiter, name, corrections):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        n, n_atoms = len(target), len(weights)
        width = np.concatenate([np.full(len(t[0]), t[1].shape[1]) for t in terms])
        con = np.concatenate([t[0] for t in terms])
        atoms = np.concatenate([np.pad(t[1], ((0, 0), (0, 4 - t[1].shape[1]))) for t in terms])
        image = np.concatenate([np.pad(t[2], ((0, 0), (0, 4 - t[2].shape[1]), (0, 0))) for t in terms])
        coef = np.concatenate([t[3] for t in terms])
        real = np.arange(4) < width[:, None]  # the slots a term has
        # the constraints by group and colour
        each, used = np.nonzero(real)
        link = coo_matrix((np.ones(len(used)), (con[each], n + atoms[real])), shape=(n + n_atoms,) * 2)
        _, group = np.unique(connected_components(link, directed=False)[1][:n], return_inverse=True)
        members = [[] for _ in range(n)]
        for k, a in zip(con[each].tolist(), atoms[real].tolist()):
            members[k].append(a)
        colour = np.asarray(colouring(set(m) for m in members))
        order = np.lexsort((np.arange(n), colour, group))
        rank = np.empty(n, dtype=np.int64)
        rank[order] = np.arange(n)
        group, con = group[order], rank[con]
        by_con = np.argsort(con, kind="stable")
        con, atoms, image, coef, width, real = (v[by_con] for v in (con, atoms, image, coef, width, real))
        # a key is an atom of a constraint, a row an atom of a group
        keys, slot = np.unique(con[np.nonzero(real)[0]] * n_atoms + atoms[real], return_inverse=True)
        key_con, key_atom = np.divmod(keys, n_atoms)
        term_key = np.zeros((len(con), 4), dtype=np.int64)
        term_key[real] = slot
        rows, key_row = np.unique(group[key_con] * n_atoms + key_atom, return_inverse=True)

        def first(index, size):
            return np.searchsorted(index, np.arange(size + 1))

        n_groups = int(group[-1]) + 1
        ints = dict(group_con=first(group, n_groups), group_row=first(rows // n_atoms, n_groups),
                    system=np.asarray(system)[order][first(group, n_groups)[:-1]], colour=colour[order],
                    con_term=first(con, n), con_key=first(key_con, n), term_atoms=width, term_key=term_key,
                    key_con=key_con, key_atom=key_atom, key_row=key_row, row_atom=rows % n_atoms,
                    row_first=first(np.sort(key_row), len(rows)), row_key=np.argsort(key_row, kind="stable"))
        reals = dict(target=np.asarray(target)[order], period=np.asarray(period)[order], unit=np.asarray(unit)[order],
                     term_image=image, term_coef=coef, work=np.zeros(6 * len(keys) + 3 * len(rows)))
        args, device = _core.InternalArgs(), weights.device
        keep = {k: torch.as_tensor(v, dtype=torch.int64, device=device).contiguous() for k, v in ints.items()}
        keep.update({k: torch.as_tensor(v, dtype=torch.float64, device=device).contiguous() for k, v in reals.items()})
        keep["weight"] = weights.contiguous()
        for k, v in keep.items():
            setattr(args, k, v.data_ptr())
        args.n_groups, args.n_keys = n_groups, len(keys)
        super().__init__(args, _core._internals_host, getattr(_core, "_internals_cuda", None), keep, maxiter, tol, device,
                         name, corrections)
