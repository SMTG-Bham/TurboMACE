"""Space-group symmetry: the operations of a structure (:func:`find_symmetry`, without spglib) and
:class:`FixSymmetry`.
"""

from __future__ import annotations

import numpy as np
import torch

from .._segsum import index_add_
from .base import Constraint, _Packed, _cat, _number


# ---------------------------------------------------------------- space-group symmetry

def _lattice_rotations(cell, symprec):
    """Cartesian rotations ``Q`` (orthogonalised) that map the lattice of ``cell`` (rows) onto itself."""
    inv = np.linalg.inv(cell)
    lengths = np.linalg.norm(cell, axis=1)
    rmax = lengths.max() + symprec
    nmax = np.ceil(rmax * np.linalg.norm(inv, axis=0)).astype(int)  # |n_k| <= |v| |inv[:, k]|
    grid = np.array(np.meshgrid(*[np.arange(-m, m + 1) for m in nmax], indexing="ij")).reshape(3, -1).T
    vecs = grid @ cell
    vlen = np.linalg.norm(vecs, axis=1)
    cand = [np.flatnonzero(np.abs(vlen - lengths[k]) <= symprec) for k in range(3)]
    metric = cell @ cell.T
    tol_dot = symprec * (lengths[:, None] + lengths[None, :])
    rots = []
    for a in cand[0]:
        va = vecs[a]
        for b in cand[1]:
            vb = vecs[b]
            if abs(va @ vb - metric[0, 1]) > tol_dot[0, 1]:
                continue
            for c in cand[2]:
                vc = vecs[c]
                if abs(va @ vc - metric[0, 2]) > tol_dot[0, 2] or abs(vb @ vc - metric[1, 2]) > tol_dot[1, 2]:
                    continue
                n = np.stack([grid[a], grid[b], grid[c]])
                if abs(round(np.linalg.det(n))) != 1:
                    continue
                q = (inv @ np.stack([va, vb, vc])).T  # Q a_k = v_k (columns)
                u, _, vt = np.linalg.svd(q)
                rots.append(u @ vt)
    return rots


def find_symmetry(cell, positions, numbers, symprec=0.01):
    """The space-group operations of a periodic structure, found directly (no spglib).

    The lattice rotations are the triples of lattice vectors with the lengths and mutual angles of the cell vectors
    (within ``symprec``); for each, the translations are those that bring one atom of the rarest species onto an
    atom of that species, kept if every atom then lands on an atom of its species within ``symprec`` Angstrom
    (minimum image).

    Returns
    -------
    rotations : numpy.ndarray (G, 3, 3)
        Cartesian rotations ``Q`` (orthogonal): the operation maps ``x`` to ``Q x + t``.
    translations : numpy.ndarray (G, 3)
        Cartesian translations ``t``.
    permutations : numpy.ndarray (G, n)
        ``perm[g, i]``: the atom that atom ``i`` is mapped onto by operation ``g``.
    """
    cell = np.asarray(cell, dtype=np.float64)
    x = np.asarray(positions, dtype=np.float64)
    z = np.asarray(numbers)
    n = len(x)
    inv = np.linalg.inv(cell)
    same = z[:, None] == z[None, :]
    species, counts = np.unique(z, return_counts=True)
    i0 = int(np.flatnonzero(z == species[np.argmin(counts)])[0])
    targets = np.flatnonzero(z == z[i0])
    rots, trans, perms = [], [], []
    for q in _lattice_rotations(cell, symprec):
        y = x @ q.T
        for j in targets:
            t = x[j] - y[i0]
            d = (y + t)[:, None, :] - x[None, :, :]
            f = d @ inv
            f -= np.round(f)
            dist = np.linalg.norm(f @ cell, axis=-1)
            dist = np.where(same, dist, np.inf)
            p = dist.argmin(1)
            if dist[np.arange(n), p].max() > symprec or len(np.unique(p)) != n:
                continue
            rots.append(q)
            trans.append(t)
            perms.append(p)
    return np.array(rots).reshape(-1, 3, 3), np.array(trans).reshape(-1, 3), np.array(perms, dtype=np.int64).reshape(-1, n)


class FixSymmetry(Constraint):
    """Keep the space-group symmetry of the starting structure in a relaxation (``relax`` only).

    The operations are found from the starting structure within ``symprec`` (:func:`find_symmetry`). Every step the
    forces are averaged over the group (``f'_i = (1/|G|) sum_g Q_g^T f_{g(i)}``), as are the optimiser's displacements
    (``adjust_positions``) and, with a variable cell, the cell gradient and step (``adjust_cell``:
    ``(1/|G|) sum_g Q_g^T X Q_g``). Starting from a symmetric structure, the relaxation then stays in the symmetric
    subspace: symmetry-breaking distortions, even where they would lower the energy, are not followed. Needs a
    structure periodic in all three directions; a structure that is only nearly symmetric keeps its asymmetric part
    unchanged.

    Parameters
    ----------
    symprec : float
        Tolerance in Angstrom on positions (and cell vector lengths) for an operation (default 0.01).
    adjust_positions : bool
        Symmetrise the displacements of the atoms (default ``True``).
    adjust_cell : bool
        Symmetrise the cell gradient and step (default ``True``).
    """

    params = ("symprec", "adjust_positions", "adjust_cell")
    order = 60
    in_md = False
    variable_cell = True

    def __init__(self, symprec=0.01, adjust_positions=True, adjust_cell=True):
        self.symprec = _number("symprec", symprec, positive=True)
        for name, v in (("adjust_positions", adjust_positions), ("adjust_cell", adjust_cell)):
            if not isinstance(v, bool):
                raise ValueError(f"{name} must be True or False, got {v!r}")
        self.adjust_positions, self.adjust_cell = adjust_positions, adjust_cell

    def bind(self, atoms):
        if not np.asarray(atoms.pbc, dtype=bool).all():
            raise ValueError("FixSymmetry needs a structure periodic in all three directions")
        rots, _, perms = find_symmetry(atoms.cell.array, atoms.positions, atoms.numbers, self.symprec)
        return {"rot": rots, "perm": perms}

    @classmethod
    def pack(cls, entries, ctx):
        dev, f64, i64 = ctx.device, torch.float64, torch.int64
        rot, dst, src, opi, wgt, osys, ow, cover, csys, pos_sys, cell_sys = [], [], [], [], [], [], [], [], [], [], []
        base = 0
        for c, d, off, j in entries:
            g, n = d["perm"].shape
            rot.append(d["rot"])
            dst.append(np.tile(np.arange(n), g) + off)
            src.append(d["perm"].reshape(-1) + off)
            opi.append(np.repeat(np.arange(g), n) + base)
            wgt.append(np.full(g * n, 1.0 / g))
            osys.append(np.full(g, j))
            ow.append(np.full(g, 1.0 / g))
            cover.append(np.arange(n) + off)
            if c.adjust_positions:
                pos_sys.append(np.arange(n) + off)
            if c.adjust_cell:
                cell_sys.append(np.full(1, j))
            base += g
        return _PackedSymmetry(_cat(rot, f64, dev, (0, 3, 3)), _cat(dst, i64, dev), _cat(src, i64, dev),
                               _cat(opi, i64, dev), _cat(wgt, f64, dev), _cat(osys, i64, dev), _cat(ow, f64, dev),
                               _cat(cover, i64, dev), _cat(pos_sys, i64, dev), _cat(cell_sys, i64, dev))


class _PackedSymmetry(_Packed):
    def __init__(self, rot, dst, src, opi, wgt, osys, ow, cover, pos_atoms, cell_sys):
        self.rot, self.dst, self.src, self.opi, self.wgt = rot, dst, src, opi, wgt
        self.osys, self.ow, self.cover, self.pos_atoms, self.cell_sys = osys, ow, cover, pos_atoms, cell_sys

    def _average(self, u):
        out = torch.zeros_like(u)
        # Q^T u in rows is u @ Q
        index_add_(out, self.dst, torch.einsum("kb,kba->ka", u[self.src], self.rot[self.opi]) * self.wgt[:, None])
        return out

    def project(self, ctx, u, pos):
        u[self.cover] = self._average(u)[self.cover]

    def adjust_positions(self, ctx, x_old, x_new):
        if not len(self.pos_atoms):
            return
        delta = x_new - x_old
        x_new[self.pos_atoms] = x_old[self.pos_atoms] + self._average(delta)[self.pos_atoms]

    def cell(self, ctx, g):
        if not len(self.cell_sys):
            return g
        q = self.rot
        avg = index_add_(torch.zeros_like(g), self.osys, q.transpose(1, 2) @ g[self.osys] @ q * self.ow[:, None, None])
        g = g.clone()
        g[self.cell_sys] = avg[self.cell_sys]
        return g
