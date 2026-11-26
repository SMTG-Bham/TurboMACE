"""Fixed bond lengths (:class:`FixBondLengths`): SHAKE/RATTLE, the pairs processed colour by colour."""

from __future__ import annotations

import warnings
from typing import Dict, List

import numpy as np
import torch

from .._validation import count
from .base import Constraint, _Packed, _cat, _check_range, _mic_image, _number


# ---------------------------------------------------------------- bond lengths (SHAKE / RATTLE)

class FixBondLengths(Constraint):
    """Fix the distances of the atom ``pairs`` (rigid bonds, e.g. rigid water with its three pairs O-H, O-H, H-H).

    In MD the positions and velocities are corrected by RATTLE (Andersen 1983): after each drift the SHAKE iteration
    (Ryckaert, Ciccotti and Berendsen 1977) moves the atoms along the bond vectors of the previous positions, weighted
    by their inverse masses, until every length is within ``tolerance`` (relative), and the velocities take the same
    correction divided by the drift time; after each kick (and each thermostat step) the velocity components along the
    bonds are removed (``r_ij . v_ij = 0``). In a relaxation the forces are projected the same way (unit weights) and
    the step is followed by SHAKE. Atoms fixed by :class:`FixAtoms` take part with zero inverse mass. Removes one
    degree of freedom per pair (the pairs must be independent constraints). With a variable cell (``relax``, #514,
    not :class:`~turbomace.relax.StrainCell`) the atoms first move with the cell, which stretches the bonds, and SHAKE
    then restores the lengths in Cartesian coordinates at the new cell (ASE's cell filters).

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
        image = np.stack([_mic_image(atoms, a, b) for a, b in p])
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

    @classmethod
    def pack(cls, entries, ctx):
        dev, f64, i64 = ctx.device, torch.float64, torch.int64
        pairs = np.concatenate([d["pairs"] + off for _, d, off, _ in entries])
        psys = np.concatenate([np.full(len(d["pairs"]), j) for _, d, _, j in entries])
        colours = _colour(pairs)
        tol = min(c.tolerance for c, _, _, _ in entries)
        maxiter = max(c.maxiter for c, _, _, _ in entries)
        return _PackedBonds(torch.as_tensor(pairs, dtype=i64, device=dev),
                            _cat([d["image"] for _, d, _, _ in entries], f64, dev, (0, 3)),
                            _cat([d["d2"] for _, d, _, _ in entries], f64, dev),
                            torch.as_tensor(psys, dtype=i64, device=dev),
                            [torch.as_tensor(c, dtype=i64, device=dev) for c in colours], tol, maxiter)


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
            warnings.warn(f"FixBondLengths: {what} did not converge in {self.maxiter} sweeps (residual {err:.2e}); "
                          "the time step may be too large", RuntimeWarning, stacklevel=4)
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
