"""Fixed internal coordinates (:class:`FixInternals`): bonds, angles, dihedrals and bond combinations, with the
analytic gradients ``_ic_bond``, ``_ic_angle`` and ``_ic_dihedral`` (:func:`internal_coordinate` measures them).
"""

from __future__ import annotations

import math
import warnings
from typing import Dict, List

import numpy as np
import torch

from .._validation import count
from .base import Constraint, _Packed, _cat, _check_range, _mic_images, _number
from .bonds import FixBondLengths
from .native import CoordinateGroups, PackedGroups, colouring, native_on


# ---------------------------------------------------------------- internal coordinates

def _ic_bond(p):
    """Length of ``p[:, 0] - p[:, 1]`` and its gradient per slot, ``(n,)`` and ``(n, 2, 3)``."""
    r = p[:, 0] - p[:, 1]
    d = torch.linalg.vector_norm(r, dim=-1)
    u = r / d.clamp_min(1e-300)[:, None]
    return d, torch.stack([u, -u], 1)


def _ic_angle(p):
    """Angle at ``p[:, 1]`` between ``p[:, 0]`` and ``p[:, 2]`` (radians) and its gradient ``(n, 3, 3)``."""
    u, v = p[:, 0] - p[:, 1], p[:, 2] - p[:, 1]
    nu, nv = torch.linalg.vector_norm(u, dim=-1), torch.linalg.vector_norm(v, dim=-1)
    uh, vh = u / nu[:, None], v / nv[:, None]
    c = (uh * vh).sum(-1)
    sn = torch.linalg.vector_norm(torch.linalg.cross(uh, vh), dim=-1)
    theta = torch.atan2(sn, c)
    s = sn.clamp_min(1e-300)[:, None]
    g0 = -(vh - c[:, None] * uh) / (nu[:, None] * s)
    g2 = -(uh - c[:, None] * vh) / (nv[:, None] * s)
    return theta, torch.stack([g0, -(g0 + g2), g2], 1)


def _ic_dihedral(p):
    """Dihedral angle of ``p[:, 0..3]`` (radians, in (-pi, pi]) and its gradient ``(n, 4, 3)`` (the derivatives of
    Blondel and Karplus, J. Comput. Chem. 17, 1132 (1996))."""
    b1, b2, b3 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], p[:, 3] - p[:, 2]
    m, n = torch.linalg.cross(b1, b2), torch.linalg.cross(b2, b3)
    nb2 = torch.linalg.vector_norm(b2, dim=-1)
    phi = torch.atan2(nb2 * (b1 * n).sum(-1), (m * n).sum(-1))
    mm, nn = (m * m).sum(-1).clamp_min(1e-300), (n * n).sum(-1).clamp_min(1e-300)
    g0 = -(nb2 / mm)[:, None] * m
    g3 = (nb2 / nn)[:, None] * n
    t1 = ((b1 * b2).sum(-1) / (nb2 * nb2))[:, None]
    t3 = ((b3 * b2).sum(-1) / (nb2 * nb2))[:, None]
    g1 = -(1 + t1) * g0 + t3 * g3  # Blondel and Karplus eq. 27 with F = -b1, G = -b2, H = b3
    g2 = t1 * g0 - (1 + t3) * g3
    return phi, torch.stack([g0, g1, g2, g3], 1)


_IC_KINDS = (("bond", 2, _ic_bond), ("angle", 3, _ic_angle), ("dihedral", 4, _ic_dihedral))
_IC_FN = {k: f for k, _, f in _IC_KINDS}


def _chain_images(atoms, idx):
    """Integer images ``(len(idx), 3)`` that unwrap the atoms ``idx`` along the chain idx[0] -> idx[1] -> ... (each
    link the minimum image)."""
    out = np.zeros((len(idx), 3), dtype=np.int64)
    out[1:] = -np.cumsum(_mic_images(atoms, idx[:-1], idx[1:]), axis=0)
    return out


def _joins(terms):
    """Atom pairs ``(a, b)`` that connect the bonds of a combination which share no atom."""
    parts = []
    for a, b, _ in terms:
        touching = [p for p in parts if a in p or b in p]
        parts = [p for p in parts if p not in touching] + [sorted({a, b}.union(*touching))]
    return [(p[-1], q[0]) for p, q in zip(parts, parts[1:])]


def internal_coordinate(atoms, kind, idx):
    """The value of one internal coordinate of ``atoms`` as :class:`FixInternals` measures it: ``kind`` ``"bond"``
    (Angstrom), ``"angle"`` or ``"dihedral"`` (degrees), atoms ``idx`` unwrapped along their chain of minimum
    images."""
    img = _chain_images(atoms, list(idx))
    p = atoms.positions[list(idx)] + img @ np.asarray(atoms.cell.array, dtype=np.float64)
    v, _ = _IC_FN[kind](torch.as_tensor(p, dtype=torch.float64)[None])
    return float(v[0]) if kind == "bond" else math.degrees(float(v[0]))


class FixInternals(Constraint):
    """Fix internal coordinates: bond lengths, angles, dihedral angles and linear combinations of bond lengths (the
    constraint set of ASE's ``FixInternals``, with its argument layout).

    Each constraint ``sigma_k(x) = s_k`` is holonomic, so the methods of :class:`FixBondLengths` carry over with the
    gradient ``grad sigma_k`` in place of the bond vector (the SHAKE iteration of Ryckaert, Ciccotti and Berendsen
    1977, Sec. 4, is written for any holonomic constraint; Andersen 1983 for the velocities): after each drift (or
    relaxation step) the iteration ``x <- x + sum_k lambda_k W grad sigma_k(x_old)`` runs until every residual is within
    ``tolerance``; velocities, forces and steps lose their components along ``W grad sigma_k`` the same way. The
    multipliers of up to 32 connected constraints are solved together. Larger groups and failed solves take the
    constraints one after another, ``lambda_k = (s_k - sigma_k(x)) / (grad sigma_k(x) . W grad sigma_k(x_old))``, colour
    by colour (no atom twice in a colour). ``W`` is the metric of the projections (inverse masses in MD, ones in a
    relaxation; zero on :class:`FixAtoms` atoms). Gradients are analytic (angles: the derivative of ``arccos``;
    dihedrals: Blondel and Karplus, J. Comput. Chem. 17, 1132 (1996)). Removes one degree of freedom per constraint
    (they must be independent). With a variable cell (``relax``, not :class:`~turbomace.relax.StrainCell`) the
    atoms first move with the cell and the iteration then restores the coordinates in Cartesian coordinates at the new
    cell, as for :class:`FixBondLengths` (ASE's cell filters; unlike ASE's ``FixInternals`` the forces keep the whole
    structure's rigid translations and rotations).

    Parameters
    ----------
    bonds : sequence of (value, (a, b)), optional
        Bond lengths in Angstrom; ``value`` ``None`` fixes the starting length.
    angles_deg : sequence of (value, (a, b, c)), optional
        Angles at atom ``b`` in degrees (``None``: the starting angle).
    dihedrals_deg : sequence of (value, (a, b, c, d)), optional
        Dihedral angles in degrees (``None``: the starting angle); the angle is ASE's ``get_dihedral`` modulo 360.
    bondcombos : sequence of (value, ((a, b, coef), ...)), optional
        Linear combinations ``sum coef |r_ab|`` of bond lengths, in Angstrom (``None``: the starting value).
    tolerance : float
        Tolerance on the residuals (Angstrom or radians) and on the projected components, relative (default 1e-10).
    maxiter : int
        Largest number of sweeps per correction (default 500; a warning is issued if it is reached).

    Periodic structures: each coordinate's atoms are unwrapped along the chain of minimum images of the starting
    structure.
    """

    params = ("bonds", "angles_deg", "dihedrals_deg", "bondcombos", "tolerance", "maxiter")
    order = 55

    def __init__(self, bonds=None, angles_deg=None, dihedrals_deg=None, bondcombos=None, tolerance=1e-10,
                 maxiter=500):
        self.bonds = self._simple("bonds", bonds, 2)
        self.angles_deg = self._simple("angles_deg", angles_deg, 3)
        self.dihedrals_deg = self._simple("dihedrals_deg", dihedrals_deg, 4)
        combos = []
        for item in bondcombos or ():
            try:
                value, terms = item
                terms = tuple((int(a), int(b), float(c)) for a, b, c in terms)
            except (TypeError, ValueError):
                raise ValueError(f"bondcombos entries are (value, ((a, b, coef), ...)), got {item!r}") from None
            if not terms or any(a == b or a < 0 or b < 0 or not math.isfinite(c) for a, b, c in terms):
                raise ValueError(f"bondcombos: invalid terms in {item!r}")
            combos.append((None if value is None else _number("bondcombos value", value), terms))
        self.bondcombos = tuple(combos)
        if not (self.bonds or self.angles_deg or self.dihedrals_deg or self.bondcombos):
            raise ValueError("FixInternals needs at least one bond, angle, dihedral or bond combination")
        self.tolerance = _number("tolerance", tolerance, positive=True)
        self.maxiter = count("maxiter", maxiter)

    @staticmethod
    def _simple(name, items, k):
        out = []
        for item in items or ():
            try:
                value, idx = item
                idx = tuple(int(i) for i in idx)
            except (TypeError, ValueError):
                raise ValueError(f"{name} entries are (value, ({', '.join('abcd'[:k])})), got {item!r}") from None
            if len(idx) != k or min(idx) < 0 or len(set(idx)) != k:
                raise ValueError(f"{name}: {k} distinct non-negative atom indices needed, got {idx!r}")
            out.append((None if value is None else _number(f"{name} value", value), idx))
        return tuple(out)

    def to_dict(self):
        def plain(v):
            return [[val, list(i)] for val, i in v]

        return {"type": "FixInternals", "bonds": plain(self.bonds), "angles_deg": plain(self.angles_deg),
                "dihedrals_deg": plain(self.dihedrals_deg),
                "bondcombos": [[val, [list(t) for t in terms]] for val, terms in self.bondcombos],
                "tolerance": self.tolerance, "maxiter": self.maxiter}

    def __repr__(self):
        d = self.to_dict()
        return f"FixInternals({', '.join(f'{p}={d[p]!r}' for p in self.params)})"

    def n_constraints(self):
        return len(self.bonds) + len(self.angles_deg) + len(self.dihedrals_deg) + len(self.bondcombos)

    def bind(self, atoms):
        """Terms per kind (atom slots, images, coefficient, constraint index) and the target of every constraint."""
        n = len(atoms)
        terms = {k: ([], [], [], []) for k, _, _ in _IC_KINDS}
        target, periodic, joins = [], [], []

        def add(kind, idx, coef, con):
            _check_range("FixInternals", idx, n)
            t = terms[kind]
            t[0].append(idx)
            t[1].append(_chain_images(atoms, list(idx)))
            t[2].append(coef)
            t[3].append(con)

        con = 0
        for value, idx in self.bonds:
            add("bond", idx, 1.0, con)
            target.append(internal_coordinate(atoms, "bond", idx) if value is None else value)
            periodic.append(False)
            con += 1
        for value, idx in self.angles_deg:
            add("angle", idx, 1.0, con)
            target.append(math.radians(internal_coordinate(atoms, "angle", idx) if value is None else value))
            periodic.append(False)
            con += 1
        for value, idx in self.dihedrals_deg:
            add("dihedral", idx, 1.0, con)
            target.append(math.radians(internal_coordinate(atoms, "dihedral", idx) if value is None else value))
            periodic.append(True)
            con += 1
        for value, combo in self.bondcombos:
            v = 0.0
            for a, b, c in combo:
                add("bond", (a, b), c, con)
                v += c * internal_coordinate(atoms, "bond", (a, b))
            target.append(v if value is None else value)
            periodic.append(False)
            joins.extend(_joins(combo))
            con += 1
        joins = np.asarray(joins, dtype=np.int64).reshape(-1, 2)
        out = {"target": np.asarray(target, dtype=np.float64), "periodic": np.asarray(periodic, dtype=bool),
               "joins": (joins, np.array([-_chain_images(atoms, j)[1] for j in joins], np.int64).reshape(-1, 3))}
        for k, s, _ in _IC_KINDS:
            idx, img, coef, cn = terms[k]
            out[k] = (np.asarray(idx, dtype=np.int64).reshape(-1, s), np.asarray(img, dtype=np.int64).reshape(-1, s, 3),
                      np.asarray(coef, dtype=np.float64), np.asarray(cn, dtype=np.int64))
        return out

    def links(self, data):
        """Each coordinate's consecutive atoms, and the nearest images of the separate parts of a bond combination."""
        pairs, image = [data["joins"][0]], [data["joins"][1]]
        for k, s, _ in _IC_KINDS:
            idx, img = data[k][:2]
            for q in range(s - 1):
                pairs.append(idx[:, q:q + 2])
                image.append(img[:, q] - img[:, q + 1])
        return np.concatenate(pairs), np.concatenate(image)

    def removed_dof(self, data):
        return self.n_constraints()

    def touched(self, data):
        return np.concatenate([np.asarray(data[k][0], dtype=np.int64).reshape(-1) for k, _, _ in _IC_KINDS])

    @classmethod
    def pack(cls, entries, ctx):
        tol, maxiter = min(c.tolerance for c, _, _, _ in entries), max(c.maxiter for c, _, _, _ in entries)
        if native_on(ctx.device):
            return PackedGroups([cls._native(entries, ctx, tol, maxiter)])
        dev, f64, i64 = ctx.device, torch.float64, torch.int64
        n_con = 0
        parts = {k: ([], [], [], [], []) for k, _, _ in _IC_KINDS}
        target, periodic = [], []
        keys: Dict[tuple, int] = {}   # (constraint, atom) -> key: an atom's gradient summed over its terms
        con_atoms: List[set] = []
        for c, d, off, j in entries:
            nc = len(d["target"])
            con_atoms.extend(set() for _ in range(nc))
            for k, s, _ in _IC_KINDS:
                idx, img, coef, cn = d[k]
                idx, cn = idx + off, cn + n_con
                kk = np.empty_like(idx)
                for t in range(len(cn)):
                    for q in range(s):
                        kk[t, q] = keys.setdefault((int(cn[t]), int(idx[t, q])), len(keys))
                        con_atoms[cn[t]].add(int(idx[t, q]))
                for lst, v in zip(parts[k], (idx, img, coef, kk, np.full(len(cn), j))):
                    lst.append(v)
            target.append(d["target"])
            periodic.append(d["periodic"])
            n_con += nc
        colour = np.asarray(colouring(con_atoms))
        kinds = {}
        for k, s, _ in _IC_KINDS:
            idx, img, coef, kk, ts = parts[k]
            kinds[k] = (_cat(idx, i64, dev, (0, s)), _cat(img, f64, dev, (0, s, 3)), _cat(coef, f64, dev),
                        _cat(kk, i64, dev, (0, s)), _cat(ts, i64, dev))
        key_con = np.empty(len(keys), dtype=np.int64)
        key_atom = np.empty(len(keys), dtype=np.int64)
        for (cn, a), kid in keys.items():
            key_con[kid], key_atom[kid] = cn, a
        n_colours = int(colour.max()) + 1 if n_con else 0
        return _PackedInternals(kinds, torch.as_tensor(key_con, device=dev), torch.as_tensor(key_atom, device=dev),
                                _cat(target, f64, dev), torch.as_tensor(np.concatenate(periodic), device=dev),
                                [torch.as_tensor(colour == c, device=dev) for c in range(n_colours)], tol, maxiter)

    @staticmethod
    def _native(entries, ctx, tol, maxiter):
        first = np.concatenate([[0], np.cumsum([len(d["target"]) for _, d, _, _ in entries])])
        terms = []
        for k, _, _ in _IC_KINDS:
            idx, img, coef, con = zip(*(d[k] for _, d, _, _ in entries))
            terms.append((np.concatenate([c + n for c, n in zip(con, first)]),
                          np.concatenate([i + off for i, (_, _, off, _) in zip(idx, entries)]),
                          np.concatenate(img), np.concatenate(coef)))
        period = np.where(np.concatenate([d["periodic"] for _, d, _, _ in entries]), 2 * math.pi, 0.0)
        system = np.repeat([j for _, _, _, j in entries], np.diff(first))
        return CoordinateGroups(np.concatenate([d["target"] for _, d, _, _ in entries]), period, np.ones(first[-1]), system,
                                terms, ctx.w_bonds, tol, maxiter, "FixInternals",
                                ("the position correction", "the projection"))


class _PackedInternals(_Packed):
    internal = True  # internal constraint forces: in a barostat's virial

    def __init__(self, kinds, key_con, key_atom, target, periodic, masks, tol, maxiter):
        self.kinds, self.key_con, self.key_atom = kinds, key_con, key_atom
        self.target, self.periodic, self.masks, self.tol, self.maxiter = target, periodic, masks, tol, maxiter
        self.n = len(target)
        self.warned = False
        self.con = {k: key_con[kk[:, 0]] for k, (_, _, _, kk, _) in kinds.items()}  # of each term
        self.keys = {k: kk.reshape(-1) for k, (_, _, _, kk, _) in kinds.items()}

    def _eval(self, ctx, x):
        """Constraint values ``(n,)`` and gradients per (constraint, atom) key ``(n_keys, 3)``."""
        val = x.new_zeros(self.n)
        grad = x.new_zeros((len(self.key_con), 3))
        for k, s, fn in _IC_KINDS:
            idx, img, coef, _, ts = self.kinds[k]
            if len(coef) == 0:
                continue
            p = x[idx] + torch.einsum("tsk,tkl->tsl", img, ctx.cell[ts])
            v, g = fn(p)
            self._add(k, val, self.con[k], coef * v)
            self._add(k + " keys", grad, self.keys[k], (coef[:, None, None] * g).reshape(-1, 3))
        return val, grad

    def _residual(self, val):
        r = self.target - val
        return torch.where(self.periodic, torch.remainder(r + math.pi, 2 * math.pi) - math.pi, r)

    def _dot(self, a, b, w=None):
        """``sum_atoms (w_a) a_a . b_a`` per constraint for per-key vectors ``a``, ``b``."""
        prod = (a * b).sum(-1)
        if w is not None:
            prod = prod * w[self.key_atom]
        return self._add("constraint", prod.new_zeros(self.n), self.key_con, prod)

    def _apply(self, u, grad, lam, w):
        self._add("atom", u, self.key_atom, (lam[self.key_con] * w[self.key_atom])[:, None] * grad)

    def _warn(self, what, err):
        if not self.warned:
            warnings.warn(f"FixInternals: {what} did not converge in {self.maxiter} sweeps (residual {err:.2e}); "
                          "the time step may be too large", RuntimeWarning, stacklevel=4)
            self.warned = True

    def adjust_positions(self, ctx, x_old, x_new):
        """SHAKE for the internal coordinates: ``x_new`` back onto their targets, moving along ``W grad sigma`` of
        ``x_old``."""
        w = ctx.w_bonds
        _, g_old = self._eval(ctx, x_old)
        err = 0.0
        for it in range(self.maxiter):
            for mask in self.masks:
                val, g_new = self._eval(ctx, x_new)
                den = self._dot(g_new, g_old, w)
                ok = mask & (den.abs() > 1e-300)
                lam = torch.where(ok, self._residual(val) / torch.where(ok, den, torch.ones_like(den)),
                                  torch.zeros_like(den))
                self._apply(x_new, g_old, lam, w)
            if (it + 1) % FixBondLengths.CHECK_EVERY == 0 or it + 1 == self.maxiter:
                val, _ = self._eval(ctx, x_new)
                err = float(self._residual(val).abs().max()) if self.n else 0.0
                if err <= self.tol:
                    return
        self._warn("the position correction", err)

    def project(self, ctx, u, pos):
        """Remove the components of ``u`` along ``W grad sigma_k`` (orthogonally in ``W``): afterwards
        ``grad sigma_k . u = 0`` for every constraint."""
        w = ctx.w_bonds
        _, g = self._eval(ctx, pos)
        gg = self._dot(g, g, w)
        ok = gg > 1e-300
        inv = torch.where(ok, 1.0 / torch.where(ok, gg, torch.ones_like(gg)), torch.zeros_like(gg))
        scale = torch.sqrt((u * u).sum() / max(u.shape[0], 1)).clamp_min(1e-300)
        gnorm = self._dot(g, g).sqrt().clamp_min(1e-300)
        err = 0.0
        for it in range(self.maxiter):
            for mask in self.masks:
                gu = self._dot(g, u[self.key_atom])
                self._apply(u, g, torch.where(mask, -gu * inv, torch.zeros_like(gu)), w)
            if (it + 1) % FixBondLengths.CHECK_EVERY == 0 or it + 1 == self.maxiter:
                res = self._dot(g, u[self.key_atom]).abs() * ok / (gnorm * scale)
                err = float(res.max()) if self.n else 0.0
                if err <= self.tol:
                    return
        self._warn("the projection", err)
