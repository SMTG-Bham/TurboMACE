"""Constraints on single atoms (:class:`FixAtoms`, :class:`FixCartesian`, :class:`FixedLine`, :class:`FixedPlane`,
:class:`FixCom`) and the restraints :class:`Hookean` and :class:`ExternalForce`.
"""

from __future__ import annotations

import numpy as np
import torch

from .base import Constraint, _Packed, _cat, _check_range, _index, _indices, _mic_image, _number, _vector


# ---------------------------------------------------------------- fixed atoms, components, lines, planes, COM

class FixAtoms(Constraint):
    """Keep the atoms ``indices`` (or ``mask``, a boolean per atom) fixed: their forces and velocities are zero and
    their positions do not change. Removes 3 degrees of freedom per atom.

    With a variable cell (``relax``) a fixed atom keeps its position in the reference frame of the cell, so it moves
    affinely with the cell (as in ASE's cell filters).
    """

    params = ("indices",)
    order = 90  # last: other projections cannot move a fixed atom again
    cell_frame = "reference"

    def __init__(self, indices=None, mask=None):
        if (indices is None) == (mask is None):
            raise ValueError("FixAtoms needs indices or mask (one of them)")
        if mask is not None:
            m = np.asarray(mask)
            if m.dtype != bool:
                raise ValueError(f"mask must be booleans, got {mask!r}")
            indices = np.flatnonzero(m)
        self.indices = _indices("indices", indices, allow_empty=True)

    def anchors(self, data):
        return len(self.indices) > 0

    def bind(self, atoms):
        _check_range("FixAtoms", self.indices, len(atoms))
        return {"idx": np.asarray(self.indices, dtype=np.int64)}

    def removed_dof(self, data):
        return 3 * len(self.indices)

    def atom_rows(self, data):
        return data["idx"], np.broadcast_to(np.eye(3), (len(data["idx"]), 3, 3))

    @classmethod
    def pack(cls, entries, ctx):
        return _PackedFixAtoms(_cat([d["idx"] + off for _, d, off, _ in entries], torch.int64, ctx.device))


class _PackedFixAtoms(_Packed):
    graph_safe = True
    zero_drift = True  # an atom at rest
    linear = True

    def __init__(self, idx):
        self.idx = idx

    def project(self, ctx, u, pos):
        u.index_fill_(0, self.idx, 0.0)

    def project_forces(self, ctx, forces, pos):
        self.project(ctx, forces, pos)

    def adjust_positions(self, ctx, x_old, x_new):
        x_new[self.idx] = x_old[self.idx]


class FixCartesian(Constraint):
    """Fix Cartesian components of the atoms ``indices``: ``mask`` (3 booleans, ``True`` = fixed; default all three)
    applies to every listed atom. Removes one degree of freedom per fixed component.

    With a variable cell (``relax``) the atoms first move with the cell and the fixed components then do not
    change in the rest of the step (ASE's cell filters): a fixed component still follows the strain."""

    params = ("indices", "mask")
    order = 40

    def __init__(self, indices, mask=(True, True, True)):
        self.indices = _indices("indices", indices)
        m = np.asarray(mask)
        if m.shape != (3,) or not (m.dtype == bool or np.isin(m, (0, 1)).all()):
            raise ValueError(f"mask must be 3 booleans (True = fixed), got {mask!r}")
        if not m.astype(bool).any():
            raise ValueError("mask fixes no component")
        self.mask = tuple(bool(x) for x in m)

    def anchors(self, data):
        return True

    def bind(self, atoms):
        _check_range("FixCartesian", self.indices, len(atoms))
        return {"idx": np.asarray(self.indices, dtype=np.int64),
                "keep": np.tile(~np.asarray(self.mask), (len(self.indices), 1)).astype(np.float64)}

    def removed_dof(self, data):
        return int(sum(self.mask)) * len(self.indices)

    def atom_rows(self, data):
        rows = np.eye(3)[list(self.mask)]
        return data["idx"], np.broadcast_to(rows, (len(data["idx"]),) + rows.shape)

    @classmethod
    def pack(cls, entries, ctx):
        return _PackedComponents(_cat([d["idx"] + off for _, d, off, _ in entries], torch.int64, ctx.device),
                                 _cat([d["keep"] for _, d, _, _ in entries], torch.float64, ctx.device, (0, 3)))


class _PackedComponents(_Packed):
    graph_safe = True
    linear = True

    def __init__(self, idx, keep):
        self.idx, self.keep = idx, keep

    def project(self, ctx, u, pos):
        u[self.idx] = u[self.idx] * self.keep


class FixedLine(Constraint):
    """Keep the atoms ``indices`` on lines through their positions along ``direction`` (a 3-vector, normalised).
    Removes 2 degrees of freedom per atom.

    With a variable cell (``relax``) the atoms first move with the cell, then along ``direction`` (a fixed
    Cartesian vector): the line rides the strain with its atom (ASE's cell filters)."""

    params = ("indices", "direction")
    order = 30

    def __init__(self, indices, direction):
        self.indices = _indices("indices", indices)
        self.direction = _vector("direction", direction)

    def anchors(self, data):
        return True

    def bind(self, atoms):
        _check_range("FixedLine", self.indices, len(atoms))
        return {"idx": np.asarray(self.indices, dtype=np.int64),
                "dir": np.tile(np.asarray(self.direction), (len(self.indices), 1))}

    def removed_dof(self, data):
        return 2 * len(self.indices)

    def atom_rows(self, data):
        d = np.asarray(self.direction, dtype=np.float64)
        d = d / np.linalg.norm(d)
        # the removed directions are the two orthogonal to the line: I - d d^T has rank 2
        return data["idx"], np.broadcast_to(np.eye(3) - np.outer(d, d), (len(data["idx"]), 3, 3))

    @classmethod
    def pack(cls, entries, ctx):
        return _PackedLine(_cat([d["idx"] + off for _, d, off, _ in entries], torch.int64, ctx.device),
                           _cat([d["dir"] for _, d, _, _ in entries], torch.float64, ctx.device, (0, 3)))


class _PackedLine(_Packed):
    graph_safe = True
    linear = True

    def __init__(self, idx, d):
        self.idx, self.d = idx, d

    def project(self, ctx, u, pos):
        ui = u[self.idx]
        u[self.idx] = self.d * (ui * self.d).sum(-1, keepdim=True)


class FixedPlane(Constraint):
    """Keep the atoms ``indices`` in planes through their positions with normal ``direction`` (a 3-vector,
    normalised). Removes 1 degree of freedom per atom.

    With a variable cell (``relax``) the atoms first move with the cell, then within the plane of normal
    ``direction`` (a fixed Cartesian vector): the plane rides the strain with its atom (ASE's cell filters)."""

    params = ("indices", "direction")
    order = 30

    def __init__(self, indices, direction):
        self.indices = _indices("indices", indices)
        self.direction = _vector("direction", direction)

    def anchors(self, data):
        return True

    def bind(self, atoms):
        _check_range("FixedPlane", self.indices, len(atoms))
        return {"idx": np.asarray(self.indices, dtype=np.int64),
                "dir": np.tile(np.asarray(self.direction), (len(self.indices), 1))}

    def removed_dof(self, data):
        return len(self.indices)

    def atom_rows(self, data):
        n = np.asarray(self.direction, dtype=np.float64)
        n = n / np.linalg.norm(n)
        return data["idx"], np.broadcast_to(n[None, :], (len(data["idx"]), 1, 3))

    @classmethod
    def pack(cls, entries, ctx):
        return _PackedPlane(_cat([d["idx"] + off for _, d, off, _ in entries], torch.int64, ctx.device),
                            _cat([d["dir"] for _, d, _, _ in entries], torch.float64, ctx.device, (0, 3)))


class _PackedPlane(_Packed):
    graph_safe = True
    linear = True

    def __init__(self, idx, n):
        self.idx, self.n = idx, n

    def project(self, ctx, u, pos):
        ui = u[self.idx]
        u[self.idx] = ui - self.n * (ui * self.n).sum(-1, keepdim=True)


class FixCom(Constraint):
    """Keep the structure's centre of mass fixed (its momentum zero). Removes 3 degrees of freedom.

    In MD this is ``fix_com`` made exact: the centre-of-mass part of the forces is removed every step, so the centre
    of mass stays where it started. In a relaxation the steps keep the mass-weighted centre fixed. With a variable
    cell it holds in the reference frame of the cell.
    """

    order = 10
    cell_frame = "reference"
    fixes_com = True

    def removed_dof(self, data):
        return 3

    @classmethod
    def pack(cls, entries, ctx):
        mask = torch.zeros(ctx.S, dtype=torch.float64, device=ctx.device)
        mask[torch.as_tensor([j for _, _, _, j in entries], dtype=torch.int64, device=ctx.device)] = 1.0
        return _PackedCom(mask, ctx.mass, ctx.w)


class _PackedCom(_Packed):
    graph_safe = True
    linear = True

    def __init__(self, mask, mass, w):
        self.mask, self.mass = mask, mass[:, None]
        self.weight, self.m2w = (w * mass)[:, None], mass * mass * w
        self.scale = None  # mask / sum m^2 w per system

    def project(self, ctx, u, pos):
        # the w-orthogonal projection onto sum_i m_i u_i = 0: u_i -= w_i m_i lambda, lambda = sum m u / sum m^2 w
        if self.scale is None:
            den = self._add("system", torch.zeros_like(self.mask), ctx.system, self.m2w)
            self.scale = (self.mask / den.clamp_min(1e-300))[:, None]
        num = self._add("system", torch.zeros((ctx.S, 3), dtype=u.dtype, device=u.device), ctx.system, self.mass * u)
        u.sub_(self.weight * (num * self.scale)[ctx.system])


# ---------------------------------------------------------------- restraints

class Hookean(Constraint):
    """A spring that pulls atom ``a1`` back towards atom ``a2`` (an index) or a fixed point ``a2`` (a 3-vector in
    Angstrom) once their distance ``d`` exceeds ``rt``: energy ``k (d - rt)^2 / 2`` for ``d > rt``, zero below.

    Parameters
    ----------
    a1 : int
        The atom.
    a2 : int or sequence of 3 floats
        The other atom (minimum-image distance in periodic directions, from the starting structure) or a point.
    k : float
        Spring constant in eV/Angstrom^2 (positive).
    rt : float
        Threshold distance in Angstrom (default 0: a spring of zero rest length).

    It adds a force and energy (included in the reported potential energy) and removes no degree of freedom. A spring
    between two atoms also adds its virial ``-r (x) f`` to the one a barostat reads, so it works with barostats.
    A spring to a point does not: the point is fixed in space while the cell changes, so its virial depends
    on the origin; it is refused with a barostat. Both forms work in a variable-cell relaxation: the spring adds its
    force on the atoms, and the atom-pair form also its virial to the cell force, which ASE's cell filters
    leave out (``TM_RELAX_RESTRAINT_VIRIAL=0`` does the same).
    """

    params = ("a1", "a2", "k", "rt")
    order = 0

    @property
    def to_point(self):
        """Whether ``a2`` is a point (the spring then has no virial: refused with a barostat)."""
        return not isinstance(self.a2, int)

    def __init__(self, a1, a2, k, rt=0.0):
        self.a1 = _index("a1", a1)
        if isinstance(a2, (int, np.integer)) and not isinstance(a2, bool):
            self.a2 = _index("a2", a2)
            if self.a2 == self.a1:
                raise ValueError("a1 and a2 must be different atoms")
        else:
            try:
                n = len(a2)
            except TypeError:
                raise ValueError(f"a2 must be an atom index or a point (3 floats), got {a2!r}") from None
            if n == 4:
                raise ValueError("Hookean to a plane (a2 with 4 entries) is not supported")
            self.a2 = _vector("a2", a2, unit=False)
        self.k = _number("k", k, positive=True)
        self.rt = _number("rt", rt, nonneg=True)

    def anchors(self, data):
        return not isinstance(self.a2, int)

    def bind(self, atoms):
        idx = [self.a1] + ([self.a2] if isinstance(self.a2, int) else [])
        _check_range("Hookean", idx, len(atoms))
        if isinstance(self.a2, int):
            return {"pair": np.array([[self.a1, self.a2]]), "image": _mic_image(atoms, self.a1, self.a2)[None],
                    "k": np.array([self.k]), "rt": np.array([self.rt])}
        return {"point_atom": np.array([self.a1]), "point": np.asarray(self.a2)[None],
                "k": np.array([self.k]), "rt": np.array([self.rt])}

    @classmethod
    def pack(cls, entries, ctx):
        dev, f64, i64 = ctx.device, torch.float64, torch.int64
        pairs = [(d, off, j) for _, d, off, j in entries if "pair" in d]
        points = [(d, off, j) for _, d, off, j in entries if "point" in d]
        return _PackedHookean(
            _cat([d["pair"] + off for d, off, _ in pairs], i64, dev, (0, 2)),
            _cat([d["image"] for d, _, _ in pairs], f64, dev, (0, 3)),
            _cat([d["k"] for d, _, _ in pairs], f64, dev), _cat([d["rt"] for d, _, _ in pairs], f64, dev),
            _cat([np.full(1, j) for _, _, j in pairs], i64, dev),
            _cat([d["point_atom"] + off for d, off, _ in points], i64, dev),
            _cat([d["point"] for d, _, _ in points], f64, dev, (0, 3)),
            _cat([d["k"] for d, _, _ in points], f64, dev), _cat([d["rt"] for d, _, _ in points], f64, dev),
            _cat([np.full(1, j) for _, _, j in points], i64, dev))


class _PackedHookean(_Packed):
    graph_safe = True
    projects = False

    def __init__(self, pair, image, k, rt, psys, patom, point, pk, prt, ptsys):
        self.i, self.j, self.image, self.k, self.rt, self.psys = pair[:, 0], pair[:, 1], image, k, rt, psys
        self.patom, self.point, self.pk, self.prt, self.ptsys = patom, point, pk, prt, ptsys

    @staticmethod
    def _spring(r, k, rt):
        d = torch.linalg.vector_norm(r, dim=-1)
        stretch = (d - rt).clamp_min(0)
        e = 0.5 * k * stretch * stretch
        f = -(k * stretch / d.clamp_min(1e-300))[:, None] * r  # on the first atom (-dE/dr)
        return e, f

    restraint_virial = True  # for the atom pairs (a spring to a point has no virial: see Hookean.to_point)

    def add_forces(self, ctx, pos, forces, energy, virial=None):
        if len(self.i):
            i, j = self.i, self.j
            r = pos[i] - pos[j] + torch.einsum("pk,pkl->pl", self.image, ctx.cell[self.psys])
            e, f = self._spring(r, self.k, self.rt)
            self._add("i", forces, i, f)
            self._add("j", forces, j, -f)
            self._add("psys", energy, self.psys, e)
            if virial is not None:  # dE/d eps_ab = -f_a r_b for a pair energy of r (r -> (1 + eps) r)
                virial.index_add_(0, self.psys, -f[:, :, None] * r[:, None, :])
        if len(self.patom):
            e, f = self._spring(pos[self.patom] - self.point, self.pk, self.prt)
            self._add("patom", forces, self.patom, f)
            self._add("ptsys", energy, self.ptsys, e)

    def restraint_energy(self, ctx, pos, energy):
        if len(self.i):
            i, j = self.i, self.j
            r = pos[i] - pos[j] + torch.einsum("pk,pkl->pl", self.image, ctx.cell[self.psys])
            self._add("psys", energy, self.psys, self._spring(r, self.k, self.rt)[0])
        if len(self.patom):
            self._add("ptsys", energy, self.ptsys, self._spring(pos[self.patom] - self.point, self.pk, self.prt)[0])


class ExternalForce(Constraint):
    """A constant force ``f_ext`` (eV/Angstrom) pulling atoms ``a1`` and ``a2`` apart along the line between them
    (``f_ext < 0`` pushes them together): the potential energy changes by ``-f_ext d`` with ``d`` their distance
    (minimum image in periodic directions, from the starting structure). Removes no degree of freedom. Its virial
    ``-f_ext d u (x) u`` (``u`` the unit vector from ``a1`` to ``a2``) is added to the one a barostat or a
    variable-cell relaxation reads; ASE's cell filters leave it out of the cell force
    (``TM_RELAX_RESTRAINT_VIRIAL=0`` does the same)."""

    params = ("a1", "a2", "f_ext")
    order = 0

    def __init__(self, a1, a2, f_ext):
        self.a1, self.a2 = _index("a1", a1), _index("a2", a2)
        if self.a1 == self.a2:
            raise ValueError("a1 and a2 must be different atoms")
        self.f_ext = _number("f_ext", f_ext)

    def bind(self, atoms):
        _check_range("ExternalForce", (self.a1, self.a2), len(atoms))
        return {"pair": np.array([[self.a1, self.a2]]), "image": _mic_image(atoms, self.a2, self.a1)[None],
                "f": np.array([self.f_ext])}

    @classmethod
    def pack(cls, entries, ctx):
        dev = ctx.device
        return _PackedExternal(_cat([d["pair"] + off for _, d, off, _ in entries], torch.int64, dev, (0, 2)),
                               _cat([d["image"] for _, d, _, _ in entries], torch.float64, dev, (0, 3)),
                               _cat([d["f"] for _, d, _, _ in entries], torch.float64, dev),
                               _cat([np.full(1, j) for _, _, _, j in entries], torch.int64, dev))


class _PackedExternal(_Packed):
    graph_safe = True
    projects = False

    def __init__(self, pair, image, f, sys):
        self.i, self.j, self.image, self.f, self.sys = pair[:, 0], pair[:, 1], image, f, sys

    restraint_virial = True

    def add_forces(self, ctx, pos, forces, energy, virial=None):
        i, j = self.i, self.j
        r = pos[j] - pos[i] + torch.einsum("pk,pkl->pl", self.image, ctx.cell[self.sys])  # from a1 to a2
        d = torch.linalg.vector_norm(r, dim=-1)
        u = r / d.clamp_min(1e-300)[:, None]
        self._add("i", forces, i, -self.f[:, None] * u)
        self._add("j", forces, j, self.f[:, None] * u)
        self._add("sys", energy, self.sys, -self.f * d)
        if virial is not None:  # dE/dstrain = -f_ext d u (x) u (the energy -f_ext |r|, r -> (1 + eps) r)
            virial.index_add_(0, self.sys, (-self.f * d)[:, None, None] * u[:, :, None] * u[:, None, :])

    def restraint_energy(self, ctx, pos, energy):
        i, j = self.i, self.j
        r = pos[j] - pos[i] + torch.einsum("pk,pkl->pl", self.image, ctx.cell[self.sys])
        self._add("sys", energy, self.sys, -self.f * torch.linalg.vector_norm(r, dim=-1))
