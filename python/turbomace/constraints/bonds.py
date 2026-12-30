"""Fixed bond lengths (:class:`FixBondLengths`): batched SHAKE/RATTLE for small connected components."""

from __future__ import annotations

import os
import warnings
from typing import Dict, List

import numpy as np
import torch

from .. import _core
from .._env import env_off
from .._validation import count
from .base import Constraint, _Packed, _cat, _check_range, _mic_images, _number


# ---------------------------------------------------------------- bond lengths (SHAKE / RATTLE)

class FixBondLengths(Constraint):
    """Fix the distances of the atom ``pairs`` (rigid bonds, e.g. rigid water with its three pairs O-H, O-H, H-H).

    In MD the positions and velocities are corrected by RATTLE (Andersen 1983): after each drift the SHAKE iteration
    (Ryckaert, Ciccotti and Berendsen 1977) moves the atoms along the bond vectors of the previous positions, weighted
    by their inverse masses, until every length is within ``tolerance`` (relative), and the velocities take the same
    correction divided by the drift time; after each kick (and each thermostat step) the velocity components along the
    bonds are removed (``r_ij . v_ij = 0``). In a relaxation the forces are projected the same way (unit weights) and
    the step is followed by SHAKE. Atoms fixed by :class:`FixAtoms` take part with zero inverse mass. Removes one
    degree of freedom per pair (the pairs must be independent constraints). With a variable cell (``relax``,
    not :class:`~turbomace.relax.StrainCell`) the atoms first move with the cell, which stretches the bonds, and SHAKE
    then restores the lengths in Cartesian coordinates at the new cell (ASE's cell filters).

    For up to eight connected bonds, a batched Newton solve couples all lengths and a single
    linear solve projects the velocities. Larger components and failed solves use coloured sweeps.

    Parameters
    ----------
    pairs : sequence of (int, int)
        Atom pairs (minimum-image distance in periodic directions, from the starting structure).
    bondlengths : sequence of float, optional
        Target lengths in Angstrom (default: the lengths in the starting structure).
    tolerance : float
        Relative tolerance on the lengths and on ``r_ij . v_ij / (|r_ij| |v|)`` (default 1e-10).
    maxiter : int
        Largest number of sweeps over the pairs per correction (default 500; a warning is issued if it is reached).
    """

    params = ("pairs", "bondlengths", "tolerance", "maxiter")
    order = 50
    CHECK_EVERY = 4  # sweeps between convergence checks (each one synchronises with the host)

    def __init__(self, pairs, bondlengths=None, tolerance=1e-10, maxiter=500):
        try:
            p = np.asarray(pairs)
        except (TypeError, ValueError):
            raise ValueError(f"pairs must be a sequence of atom index pairs, got {pairs!r}") from None
        if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] == 0 or not np.issubdtype(p.dtype, np.integer) or p.min() < 0:
            raise ValueError(f"pairs must be a non-empty sequence of (i, j) atom indices, got {pairs!r}")
        if np.any(p[:, 0] == p[:, 1]):
            raise ValueError("a pair joins an atom to itself")
        key = np.sort(p, axis=1)
        if len(np.unique(key, axis=0)) != len(key):
            raise ValueError("pairs has a repeated pair")
        self.pairs = tuple((int(a), int(b)) for a, b in p)
        if bondlengths is None:
            self.bondlengths = None
        else:
            bl = np.asarray(bondlengths, dtype=np.float64).reshape(-1)
            if bl.shape != (len(self.pairs),) or not np.all(np.isfinite(bl)) or np.any(bl <= 0):
                raise ValueError("bondlengths must be one positive length per pair")
            self.bondlengths = tuple(float(x) for x in bl)
        self.tolerance = _number("tolerance", tolerance, positive=True)
        self.maxiter = count("maxiter", maxiter)

    def bind(self, atoms):
        p = np.asarray(self.pairs, dtype=np.int64)
        _check_range("FixBondLengths", p.reshape(-1), len(atoms))
        image = _mic_images(atoms, p[:, 0], p[:, 1])
        if self.bondlengths is None:
            cell = np.asarray(atoms.cell.array, dtype=np.float64)
            r = atoms.positions[p[:, 0]] - atoms.positions[p[:, 1]] + image @ cell
            d = np.linalg.norm(r, axis=1)
            if np.any(d <= 0):
                raise ValueError("FixBondLengths: a pair of atoms sits at the same position")
        else:
            d = np.asarray(self.bondlengths)
        vec = atoms.positions[p[:, 0]] - atoms.positions[p[:, 1]] + image @ np.asarray(atoms.cell.array, np.float64)
        return {"pairs": p, "image": image, "d2": d * d, "vec": vec}

    def removed_dof(self, data):
        return len(self.pairs)

    def bond_rows(self, data):
        return data["pairs"], data["vec"]

    def links(self, data):
        return data["pairs"], data["image"]

    @classmethod
    def pack(cls, entries, ctx):
        dev, f64, i64 = ctx.device, torch.float64, torch.int64
        pairs = np.concatenate([d["pairs"] + off for _, d, off, _ in entries])
        psys = np.concatenate([np.full(len(d["pairs"]), j) for _, d, _, j in entries])
        tol = min(c.tolerance for c, _, _, _ in entries)
        maxiter = max(c.maxiter for c, _, _, _ in entries)
        image = _cat([d["image"] for _, d, _, _ in entries], f64, dev, (0, 3))
        d2 = _cat([d["d2"] for _, d, _, _ in entries], f64, dev)
        psys = torch.as_tensor(psys, dtype=i64, device=dev)
        fused = _fused_on(dev)
        parts, rows_of_groups, sizes = [], [], []
        for (size, _), (rows, atoms) in _components(pairs).items():
            idx = np.asarray(rows).ravel()
            p = pairs[idx]
            colours = _colour(p)
            if size and fused:  # a group's bonds in the order of a sweep
                colour = np.empty(len(p), dtype=np.int64)
                for k, members in enumerate(colours):
                    colour[members] = k
                rows_of_groups.append(idx[np.lexsort((colour, np.arange(len(p)) // size))])
                sizes.append(np.full(len(p) // size, size))
                continue
            take = torch.as_tensor(idx, dtype=i64, device=dev)
            colours = [torch.as_tensor(c, dtype=i64, device=dev) for c in colours]
            sweep = _Sweeps(torch.as_tensor(p, dtype=i64, device=dev), image[take], d2[take], psys[take],
                            colours, tol, maxiter)
            if size:
                nodes = torch.as_tensor(np.asarray(atoms), dtype=i64, device=dev)
                parts.append(_CoupledBonds(sweep, size, nodes, ctx.w_bonds))
            else:
                parts.append(sweep)
        groups = None
        if sizes:
            order = np.concatenate(rows_of_groups)
            take = torch.as_tensor(order, dtype=i64, device=dev)
            groups = _FusedGroups(np.concatenate(sizes), torch.as_tensor(pairs[order], dtype=i64, device=dev),
                                  image[take], d2[take], psys[take], ctx.w_bonds, tol, maxiter)
        return _PackedBonds(parts, groups)


_DIRECT_LIMIT = 8  # at most kMaxBonds of cpp/include/turbomace/math/bond_group.hpp


def _fused_on(device):
    """``TM_BONDS_FUSED``: the groups of up to eight bonds in one native loop or CUDA kernel per correction (default on;
    ``0`` for the tensor operations, which HIP and the experimental ``TM_MD_GRAPH_BONDS=1`` use)."""
    if env_off("TM_BONDS_FUSED") or os.environ.get("TM_MD_GRAPH_BONDS") == "1":
        return False
    if device.type == "cuda":
        return torch.version.hip is None and hasattr(_core, "_bonds_cuda")
    return device.type == "cpu"


def _components(pairs):
    """Group disconnected molecules by bond and atom count, leaving long chains in one sweep."""
    incident = {}
    for k, (a, b) in enumerate(pairs):
        incident.setdefault(a, []).append(k)
        incident.setdefault(b, []).append(k)
    groups = {}
    seen = set()
    for row in range(len(pairs)):
        if row in seen:
            continue
        stack, edges, atoms = [row], [], []
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            seen.add(k)
            edges.append(k)
            for a in pairs[k]:
                if a in incident:
                    atoms.append(a)
                    stack.extend(incident.pop(a))
        if len(edges) <= _DIRECT_LIMIT:
            rows, nodes = groups.setdefault((len(edges), len(atoms)), ([], []))
            rows.append(sorted(edges))
            nodes.append(atoms)
        else:
            groups.setdefault((0, 0), ([], []))[0].extend(edges)
    if (0, 0) in groups:
        groups[(0, 0)][0].sort()
    return groups


def _colour(pairs):
    """Greedy colouring of the pairs so that no atom appears twice in a colour: lists of pair indices."""
    used: Dict[int, set] = {}
    colours: List[List[int]] = []
    for k, (a, b) in enumerate(pairs):
        ua, ub = used.setdefault(int(a), set()), used.setdefault(int(b), set())
        c = 0
        while c in ua or c in ub:
            c += 1
        if c == len(colours):
            colours.append([])
        colours[c].append(k)
        ua.add(c)
        ub.add(c)
    return colours


class _PackedBonds(_Packed):
    internal = True  # internal constraint forces (sum and torque zero per bond): in a barostat's virial

    def __init__(self, parts, groups=None):
        self.parts, self.groups = parts, groups
        self.zero_drift = groups is not None and not parts

    def small_groups(self):
        """Fixed-shape solves only. A single long component keeps the batch eager."""
        if self.groups is None and all(isinstance(p, _CoupledBonds) and p.i.shape[1] <= 3 for p in self.parts):
            return tuple(self.parts)
        return ()

    def adjust_positions(self, ctx, x_old, x_new):
        if self.groups is not None:
            self.groups.correct(self.groups.POSITIONS, ctx, x_old, x_new)
        for part in self.parts:
            part.adjust_positions(ctx, x_old, x_new)

    def adjust_velocities(self, ctx, x, v, h):
        self.groups.correct(self.groups.DRIFT, ctx, x, v, h)

    def project(self, ctx, u, pos):
        if self.groups is not None:
            self.groups.correct(self.groups.VELOCITIES, ctx, pos, u)
        for part in self.parts:
            part.project(ctx, u, pos)

    def project_forces(self, ctx, forces, pos):
        if self.parts:
            super().project_forces(ctx, forces, pos)
        else:
            self.groups.correct(self.groups.FORCES, ctx, pos, forces)

    def check(self):
        if self.groups is not None:
            self.groups.check()


class _FusedGroups:
    """The groups of up to eight bonds of a batch, each solved on its own by ``math/bond_group.hpp``: in one loop on the
    CPU, in one kernel on CUDA. A group whose direct solve fails takes the sweeps there and then, so no correction waits
    for the host. ``sizes``: the bonds of each group, whose rows follow one another."""

    POSITIONS, DRIFT, VELOCITIES, FORCES = range(4)  # BondField of turbomace/bonds.hpp

    def __init__(self, sizes, pairs, image, d2, psys, weights, tol, maxiter):
        first = torch.as_tensor(np.concatenate([[0], np.cumsum(sizes)]), dtype=torch.int64, device=pairs.device)
        self.missed = torch.zeros(1, dtype=torch.float64, device=pairs.device)
        self.warned = False
        self._keep = (first, pairs, image, d2, psys, weights.contiguous())  # the addresses stay valid
        a = self.args = _core.BondArgs()
        a.n_groups, a.maxiter, a.tolerance = len(sizes), maxiter, tol
        a.first, a.pair, a.image, a.d2, a.system, a.weight = (t.data_ptr() for t in self._keep)
        a.missed = self.missed.data_ptr()

    def correct(self, field, ctx, x, u, h=0.0):
        """Correct ``u`` in place at the positions ``x`` (see ``BondField``)."""
        x, cell, out = x.contiguous(), ctx.cell.contiguous(), u.contiguous()
        self.args.cell = cell.data_ptr()
        if u.device.type == "cpu":
            missed = _core._bonds_host(self.args, field, x.data_ptr(), out.data_ptr(), h)
            if missed != 0.0:
                self._warn("SHAKE" if field in (self.POSITIONS, self.DRIFT) else "RATTLE", missed)
        else:
            with torch.cuda.device(u.device):
                _core._bonds_cuda(self.args, field, x.data_ptr(), out.data_ptr(), h,
                                  torch.cuda.current_stream().cuda_stream)
        if out is not u:
            u.copy_(out)

    def check(self):
        """Warn if a correction on CUDA has missed the tolerance (the drivers call this where they read results)."""
        if self.missed.is_cuda and not self.warned:
            missed = float(self.missed)
            if missed != 0.0:
                self._warn("SHAKE or RATTLE", missed)

    def _warn(self, what, err):
        if not self.warned:
            _warn_unconverged(what, self.args.maxiter, err)
            self.warned = True


def _warn_unconverged(what, maxiter, err):
    warnings.warn(f"FixBondLengths: {what} did not converge in {maxiter} sweeps (residual {err:.2e}); "
                  "the time step may be too large", RuntimeWarning, stacklevel=5)


def _small_solve(matrix, rhs):
    """Adjugate solve for two or three bonds, including nonsymmetric SHAKE systems.

    Return a device mask in place of the solver info array. Test the determinant
    against the scale of its expansion. The original residual checks still decide
    whether a correction can be used. Do not divide by a rejected determinant.
    """
    if matrix.shape[-1] == 2:
        (a, b), (c, d) = (row.unbind(-1) for row in matrix.unbind(-2))
        x, y = rhs.unbind(-1)
        det = a * d - b * c
        product = torch.stack((d * x - b * y, a * y - c * x), -1)
    else:
        a, b, c = matrix.unbind(-2)
        bc = torch.linalg.cross(b, c)
        det = (a * bc).sum(-1)
        product = (bc * rhs[..., :1] + torch.linalg.cross(c, a) * rhs[..., 1:2]
                   + torch.linalg.cross(a, b) * rhs[..., 2:3])
    scale = matrix.abs().amax(-1).prod(-1)
    valid = torch.isfinite(det) & (det.abs() > 32 * torch.finfo(det.dtype).eps * scale)
    solution = product / torch.where(valid, det, 1.)[..., None]
    return solution.unsqueeze(-1), ~valid


class _CoupledBonds:
    """Solve one small constraint system per molecule, grouped into equal-sized batches."""

    # Enabled only on the opt-in fixed-cell MD path. Capture records a single
    # failure bit shared by all size groups, never a Python decision per solve.
    explicit = False
    failure = None

    def __init__(self, sweep, size, atoms, weights):
        self.sweep, self.atoms = sweep, atoms
        self.i = sweep.i.view(-1, size)
        self.j = sweep.j.view(-1, size)
        self.d2 = sweep.d2.view(-1, size)
        # Each row of C is +1 at i and -1 at j. W = C diag(w) C^T converts a
        # correction along the bonds to the resulting changes in bond vectors.
        c = ((self.i[..., None] == atoms[:, None]).to(weights.dtype)
             - (self.j[..., None] == atoms[:, None]).to(weights.dtype))
        self.distribute = (c * weights[atoms][:, None]).mT.contiguous()
        self.W = c @ self.distribute
        # A row with both ends fixed cannot change and must not make the solve singular.
        self.active = self.W.diagonal(dim1=1, dim2=2) > 0
        self.fixed = torch.diag_embed((~self.active).to(weights.dtype))

    def _solve(self, s, r, rhs):
        system = self.W * (s @ r.mT) + self.fixed
        if self.i.shape[1] == 1:
            return (rhs / system[..., 0]).unsqueeze(-1), None
        if self.explicit:
            return _small_solve(system, rhs)
        return torch.linalg.solve_ex(system, rhs.unsqueeze(-1), check_errors=False)

    def _apply(self, x, correction):
        # Distinct groups never share an atom. Sum all of its bond contributions
        # first, so the index_add has no competing writes even for a rigid ring.
        change = self.distribute @ correction
        x.index_add_(0, self.atoms.flatten(), change.reshape(-1, 3))

    def adjust_positions(self, ctx, x_old, x_new):
        shift = self.sweep._shift(ctx).view(*self.i.shape, 3)
        r = x_old[self.i] - x_old[self.j] + shift
        s = x_new[self.i] - x_new[self.j] + shift
        correction = 0.
        failed = torch.zeros((), dtype=torch.bool, device=s.device)
        for _ in range(min(4, self.sweep.maxiter)):
            # Newton step for (|s|² - d²)/2, moving only along the old bonds r.
            lam, info = self._solve(s, r, 0.5 * (self.d2 - (s * s).sum(-1)))
            if info is not None:
                failed |= (info != 0).any()
            step = lam * r
            correction = correction + step
            s = s + self.W @ step
        err = ((self.d2 - (s * s).sum(-1)).abs() / (2 * self.d2)).amax()
        passed = (err <= self.sweep.tol) & ~failed
        if self.failure is not None:
            self.failure.logical_or_(~passed)
            self._apply(x_new, torch.where(passed, correction, 0.))
        elif passed:
            self._apply(x_new, correction)
        else:
            # Neither input field has been touched. A dependent constraint, a bad
            # linearization or a large drift can use the original iteration safely.
            self.sweep.adjust_positions(ctx, x_old, x_new)

    def project(self, ctx, u, pos):
        r = pos[self.i] - pos[self.j] + self.sweep._shift(ctx).view(*self.i.shape, 3)
        v = u[self.i] - u[self.j]
        lam, info = self._solve(r, r, -(r * v).sum(-1))
        correction = lam * r
        remaining = v + self.W @ correction
        scale = torch.sqrt((u * u).sum() / max(u.shape[0], 1)).clamp_min(1e-300)
        residual = (remaining * r).sum(-1).abs() * self.active
        passed = (residual <= self.sweep.tol * r.norm(dim=-1) * scale).all()
        if info is not None:
            passed = passed & (info == 0).all()
        if self.failure is not None:
            self.failure.logical_or_(~passed)
            self._apply(u, torch.where(passed, correction, 0.))
        elif passed:
            self._apply(u, correction)
        else:
            self.sweep.project(ctx, u, pos)


class _Sweeps:
    def __init__(self, pairs, image, d2, psys, colours, tol, maxiter):
        self.i, self.j = pairs[:, 0].contiguous(), pairs[:, 1].contiguous()
        self.image, self.d2, self.psys, self.colours = image, d2, psys, colours
        self.ci = [self.i[c] for c in colours]
        self.cj = [self.j[c] for c in colours]
        self.tol, self.maxiter = tol, maxiter
        self.warned = False

    def _shift(self, ctx):
        return torch.einsum("pk,pkl->pl", self.image, ctx.cell[self.psys])

    def _warn(self, what, err):
        if not self.warned:
            _warn_unconverged(what, self.maxiter, err)
            self.warned = True

    def adjust_positions(self, ctx, x_old, x_new):
        """SHAKE (Ryckaert et al. 1977, eqs. 11-13; Andersen 1983, eqs. 2.4-2.9): ``x_new`` onto the bond lengths,
        moving along the bond vectors of ``x_old``."""
        shift = self._shift(ctx)
        w = ctx.w_bonds
        r_old = x_old[self.i] - x_old[self.j] + shift
        wsum = w[self.i] + w[self.j]
        for it in range(self.maxiter):
            for c, ci, cj in zip(self.colours, self.ci, self.cj):
                ro = r_old[c]
                s = x_new[ci] - x_new[cj] + shift[c]
                diff = self.d2[c] - (s * s).sum(-1)
                den = 2 * (s * ro).sum(-1) * wsum[c]
                g = torch.where(den.abs() > 1e-300, diff / torch.where(den.abs() > 1e-300, den, torch.ones_like(den)),
                                torch.zeros_like(den))
                x_new.index_add_(0, ci, (g * w[ci])[:, None] * ro)
                x_new.index_add_(0, cj, -(g * w[cj])[:, None] * ro)
            if (it + 1) % FixBondLengths.CHECK_EVERY == 0 or it + 1 == self.maxiter:
                s = x_new[self.i] - x_new[self.j] + shift
                err = float(((self.d2 - (s * s).sum(-1)).abs() / (2 * self.d2)).max()) if len(self.d2) else 0.0
                if err <= self.tol:
                    return
        self._warn("SHAKE", err)

    def project(self, ctx, u, pos):
        """Remove the components of ``u`` along the bonds (RATTLE's velocity step, Andersen 1983, eqs. 2.10-2.12),
        orthogonally in the metric ``w``: afterwards ``r_ij . (u_i - u_j) = 0`` for every pair."""
        w = ctx.w_bonds
        r = pos[self.i] - pos[self.j] + self._shift(ctx)
        rr = (r * r).sum(-1)
        wsum = w[self.i] + w[self.j]
        den = rr * wsum
        ok = den > 1e-300
        inv_den = torch.where(ok, 1.0 / torch.where(ok, den, torch.ones_like(den)), torch.zeros_like(den))
        scale = torch.sqrt((u * u).sum() / max(u.shape[0], 1)).clamp_min(1e-300)
        for it in range(self.maxiter):
            for c, ci, cj in zip(self.colours, self.ci, self.cj):
                rc = r[c]
                k = ((u[ci] - u[cj]) * rc).sum(-1) * inv_den[c]
                u.index_add_(0, ci, -(k * w[ci])[:, None] * rc)
                u.index_add_(0, cj, (k * w[cj])[:, None] * rc)
            if (it + 1) % FixBondLengths.CHECK_EVERY == 0 or it + 1 == self.maxiter:
                res = ((u[self.i] - u[self.j]) * r).sum(-1).abs() * ok / (rr.sqrt() * scale)
                err = float(res.max()) if len(res) else 0.0
                if err <= self.tol:
                    return
        self._warn("RATTLE", err)
