"""Constraints and restraints for :func:`turbomace.md.md` and :func:`turbomace.relax.relax` (#45).

A constraint is configuration (its constructor arguments, validated, with a ``repr`` that is the constructor call and
``to_dict`` / :meth:`Constraint.from_dict`); the data it needs from a structure (atom indices checked against its
size, bond lengths, space-group operations) is taken when a run starts (:meth:`Constraint.bind`), and the constraints
of every structure of a batch are packed into device tensors (:class:`BatchConstraints`), so many structures with
different constraint lists run together without host synchronisation (except the convergence checks of the
iterative bond solvers).

Both drivers use the same four operations, all batched over the structures:

* ``add_forces``: restraint forces and energies (:class:`Hookean`, :class:`ExternalForce`);
* ``project``: project a displacement-like field (velocities, steps, forces divided by the metric) onto the
  constraint's tangent space, orthogonally in the metric ``w`` (the inverse masses in MD, so the projection removes
  exactly the constraint forces; ones in a relaxation);
* ``adjust_positions``: move new positions back onto the constraint surface from the old ones (SHAKE for bond
  lengths, a projection of the displacement for the linear constraints);
* ``cell``: symmetrise a cell gradient or step (:class:`FixSymmetry`).

Methods, from the papers:

* holonomic bond constraints in velocity Verlet: RATTLE, H. C. Andersen, J. Comput. Phys. 52, 24 (1983), eqs. 2.4-2.9
  (positions, with the SHAKE iteration of J.-P. Ryckaert, G. Ciccotti and H. J. C. Berendsen, J. Comput. Phys. 23,
  327 (1977), eqs. 11-13 and the iterative scheme of their Sec. 4) and eqs. 2.10-2.12 (velocities). The pairs are
  processed colour by colour (no atom twice in a colour), which is the sequential SHAKE sweep run in parallel;
* constrained Langevin dynamics: the noise step followed by the velocity projection, as in the geodesic BAOAB scheme of
  B. Leimkuhler and C. Matthews, Proc. R. Soc. A 472, 20160138 (2016), Sec. 3;
* :class:`FixSymmetry`: forces, displacements and the cell gradient averaged over the space group,
  ``f'_i = (1/|G|) sum_g Q_g^T f_{g(i)}``, the Reynolds (group-average) projector onto the invariant subspace
  (e.g. M. Hamermesh, Group Theory and its Application to Physical Problems, Addison-Wesley 1962, Sec. 3-4). The
  operations are found here (:func:`find_symmetry`), without spglib.

Units: Angstrom, eV, amu; spring constants in eV/Angstrom^2, external forces in eV/Angstrom, ``symprec`` in Angstrom.
"""

from __future__ import annotations

import math
import warnings
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

__all__ = ["BatchConstraints", "Constraint", "ExternalForce", "FixAtoms", "FixBondLengths", "FixCartesian", "FixInternals",
           "FixCom", "FixSymmetry", "FixedLine", "FixedPlane", "Hookean", "constraints_from_ase", "find_symmetry",
           "internal_coordinate",
           "per_structure"]

_REGISTRY: Dict[str, type] = {}


# ---------------------------------------------------------------- argument checks

def _indices(name, values, allow_empty=False):
    """A tuple of distinct non-negative ints (or a boolean mask, as ASE's ``FixAtoms(mask=...)``)."""
    if isinstance(values, (int, np.integer)) and not isinstance(values, bool):
        values = [values]
    try:
        arr = np.asarray(list(values))
    except TypeError:
        raise ValueError(f"{name} must be a sequence of atom indices, got {values!r}") from None
    if arr.dtype == bool:
        arr = np.flatnonzero(arr)
    if arr.size and not np.issubdtype(arr.dtype, np.integer):
        if not (np.issubdtype(arr.dtype, np.floating) and np.all(np.isfinite(arr)) and np.all(arr == np.round(arr))):
            raise ValueError(f"{name} must be integer atom indices, got {values!r}")
        arr = arr.astype(np.int64)
    arr = arr.astype(np.int64).reshape(-1)
    if arr.size and arr.min() < 0:
        raise ValueError(f"{name} must be non-negative atom indices, got {values!r}")
    if len(np.unique(arr)) != len(arr):
        raise ValueError(f"{name} has repeated atom indices: {values!r}")
    if not allow_empty and arr.size == 0:
        raise ValueError(f"{name} is empty")
    return tuple(int(i) for i in arr)


def _index(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a non-negative atom index, got {value!r}")
    return int(value)


def _vector(name, value, unit=True):
    try:
        v = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a 3-vector, got {value!r}") from None
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise ValueError(f"{name} must be a finite 3-vector, got {value!r}")
    if unit:
        n = float(np.linalg.norm(v))
        if n == 0:
            raise ValueError(f"{name} must not be the zero vector")
        if abs(n - 1.0) > 1e-14:  # a unit vector is kept as it is, so the repr round-trips exactly
            v = v / n
    return tuple(float(x) for x in v)


def _number(name, value, positive=False, nonneg=False):
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if isinstance(value, bool) or not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and not v > 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    if nonneg and v < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return v


def _check_range(cls, idx, n):
    bad = [i for i in idx if i >= n]
    if bad:
        raise ValueError(f"{cls}: atom index {bad[0]} out of range for a structure of {n} atoms")


def _mic_image(atoms, a, b):
    """Integer image ``k`` (3,) such that ``x_a - x_b + k @ cell`` is the minimum-image vector (periodic axes only)."""
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    pbc = np.asarray(atoms.pbc, dtype=bool).reshape(3)
    if not pbc.any():
        return np.zeros(3, dtype=np.int64)
    r = np.asarray(atoms.positions[a] - atoms.positions[b], dtype=np.float64)
    frac = np.linalg.lstsq(cell.T, r, rcond=None)[0]
    k = np.where(pbc, -np.round(frac), 0.0)
    # the rounded fraction is the minimum image for reasonable cells; check the 27 neighbours for skewed ones
    best, best_d = k, np.inf
    for d in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij")).reshape(3, -1).T:
        kk = k + np.where(pbc, d, 0)
        dist = np.linalg.norm(r + kk @ cell)
        if dist < best_d - 1e-12:
            best, best_d = kk, dist
    return best.astype(np.int64)


# ---------------------------------------------------------------- base class

class Constraint:
    """Base of the constraints.

    Subclasses set ``params`` (constructor argument names, also attributes: ``repr``, ``to_dict``), ``order`` (the
    position in the sequence of projections), and the capability flags

    * ``in_md`` / ``in_relax``: usable in :func:`turbomace.md.md` / :func:`turbomace.relax.relax`;
    * ``variable_cell``: usable in a variable-cell relaxation (it then acts in the reference frame of the cell);
    * ``anchors``: the structure's centre of mass is not free (fixed atoms, lines, a spring to a point, ...), so
      ``md(..., fix_com=True)`` does not remove its centre-of-mass motion or count those 3 degrees of freedom.

    and implement :meth:`bind` (per-structure data, validated against the structure), :meth:`removed_dof` and the
    classmethod ``pack`` (a :class:`_Packed` acting on a batch).
    """

    params: tuple = ()
    order = 50
    in_md = True
    in_relax = True
    variable_cell = False
    fixes_com = False

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        _REGISTRY[cls.__name__] = cls

    def anchors(self, data) -> bool:
        return False

    def bind(self, atoms) -> dict:
        """The per-structure data of this constraint for ``atoms`` (``ValueError`` if it does not apply)."""
        return {}

    def removed_dof(self, data) -> int:
        """Degrees of freedom this constraint removes from a structure."""
        return 0

    def atom_rows(self, data):
        """Rows of the linearised constraint that involve a single atom, as ``(idx, rows)`` with ``rows`` of shape
        ``(len(idx), k, 3)`` (each ``(k, 3)`` block spans the directions removed from that atom), or ``None``."""
        return None

    def bond_rows(self, data):
        """Rows coupling two atoms, as ``(pairs, vec)``: the row of ``pairs[j] = (a, b)`` is ``vec[j]`` on atom a and
        ``-vec[j]`` on atom b. ``None`` if the constraint has none. Used to count overlapping constraints once."""
        return None

    @classmethod
    def pack(cls, entries, ctx) -> "_Packed":
        raise NotImplementedError

    def to_dict(self) -> dict:
        return {"type": type(self).__name__, **{p: _plain(getattr(self, p)) for p in self.params}}

    @staticmethod
    def from_dict(d: dict) -> "Constraint":
        d = dict(d)
        name = d.pop("type", None)
        cls = _REGISTRY.get(name)
        if cls is None:
            raise ValueError(f"unknown constraint {name!r}")
        return cls(**d)

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{p}={_plain(getattr(self, p))!r}' for p in self.params)})"

    def __eq__(self, other):
        return type(self) is type(other) and self.to_dict() == other.to_dict()

    def __hash__(self):
        return hash(repr(self))


def _plain(v):
    if isinstance(v, tuple):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


class _Packed:
    """One constraint class acting on a batch: every method works in place on all its structures at once.

    ``ctx`` is the batch (``system`` per atom, ``S``, ``cell`` (S, 3, 3), ``mass`` and the metric ``w`` per atom of
    :class:`BatchConstraints`)."""

    projects = True  # False for restraints, which only add forces

    def add_forces(self, ctx, pos, forces, energy):
        pass

    def project(self, ctx, u, pos):
        pass

    def adjust_positions(self, ctx, x_old, x_new):
        delta = x_new - x_old
        self.project(ctx, delta, x_old)
        x_new.copy_(x_old + delta)

    def cell(self, ctx, g):
        return g


def _cat(parts, dtype, dev, shape=(0,)):
    parts = [np.asarray(p) for p in parts]
    if not parts:
        return torch.zeros(shape, dtype=dtype, device=dev)
    return torch.as_tensor(np.concatenate(parts), dtype=dtype, device=dev)


# ---------------------------------------------------------------- fixed atoms, components, lines, planes, COM

class FixAtoms(Constraint):
    """Keep the atoms ``indices`` (or ``mask``, a boolean per atom) fixed: their forces and velocities are zero and
    their positions do not change. Removes 3 degrees of freedom per atom.

    With a variable cell (``relax``) a fixed atom keeps its position in the reference frame of the cell, so it moves
    affinely with the cell.
    """

    params = ("indices",)
    order = 90  # last: other projections cannot move a fixed atom again
    variable_cell = True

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
    def __init__(self, idx):
        self.idx = idx

    def add_forces(self, ctx, pos, forces, energy):
        pass

    def project(self, ctx, u, pos):
        u[self.idx] = 0.0

    def adjust_positions(self, ctx, x_old, x_new):
        x_new[self.idx] = x_old[self.idx]


class FixCartesian(Constraint):
    """Fix Cartesian components of the atoms ``indices``: ``mask`` (3 booleans, ``True`` = fixed; default all three)
    applies to every listed atom. Removes one degree of freedom per fixed component."""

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
    def __init__(self, idx, keep):
        self.idx, self.keep = idx, keep

    def project(self, ctx, u, pos):
        u[self.idx] = u[self.idx] * self.keep


class FixedLine(Constraint):
    """Keep the atoms ``indices`` on lines through their positions along ``direction`` (a 3-vector, normalised).
    Removes 2 degrees of freedom per atom."""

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
    def __init__(self, idx, d):
        self.idx, self.d = idx, d

    def project(self, ctx, u, pos):
        ui = u[self.idx]
        u[self.idx] = self.d * (ui * self.d).sum(-1, keepdim=True)


class FixedPlane(Constraint):
    """Keep the atoms ``indices`` in planes through their positions with normal ``direction`` (a 3-vector,
    normalised). Removes 1 degree of freedom per atom."""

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
    variable_cell = True
    fixes_com = True

    def removed_dof(self, data):
        return 3

    @classmethod
    def pack(cls, entries, ctx):
        mask = torch.zeros(ctx.S, dtype=torch.float64, device=ctx.device)
        mask[torch.as_tensor([j for _, _, _, j in entries], dtype=torch.int64, device=ctx.device)] = 1.0
        return _PackedCom(mask)


class _PackedCom(_Packed):
    def __init__(self, mask):
        self.mask = mask

    def project(self, ctx, u, pos):
        # the w-orthogonal projection onto sum_i m_i u_i = 0: u_i -= w_i m_i lambda, lambda = sum m u / sum m^2 w
        m, w = ctx.mass, ctx.w
        num = torch.zeros((ctx.S, 3), dtype=u.dtype, device=u.device).index_add_(0, ctx.system, m[:, None] * u)
        den = torch.zeros(ctx.S, dtype=u.dtype, device=u.device).index_add_(0, ctx.system, m * m * w)
        lam = num * (self.mask / den.clamp_min(1e-300))[:, None]
        u.sub_((w * m)[:, None] * lam[ctx.system])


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

    It adds a force and energy (included in the reported potential energy) and removes no degree of freedom; the
    restraint force is not in the virial, so it is not usable with a barostat or a variable cell.
    """

    params = ("a1", "a2", "k", "rt")
    order = 0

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
    projects = False

    def __init__(self, pair, image, k, rt, psys, patom, point, pk, prt, ptsys):
        self.pair, self.image, self.k, self.rt, self.psys = pair, image, k, rt, psys
        self.patom, self.point, self.pk, self.prt, self.ptsys = patom, point, pk, prt, ptsys

    @staticmethod
    def _spring(r, k, rt):
        d = torch.linalg.vector_norm(r, dim=-1)
        stretch = (d - rt).clamp_min(0)
        e = 0.5 * k * stretch * stretch
        f = -(k * stretch / d.clamp_min(1e-300))[:, None] * r  # on the first atom (-dE/dr)
        return e, f

    def add_forces(self, ctx, pos, forces, energy):
        if len(self.pair):
            i, j = self.pair[:, 0], self.pair[:, 1]
            r = pos[i] - pos[j] + torch.einsum("pk,pkl->pl", self.image, ctx.cell[self.psys])
            e, f = self._spring(r, self.k, self.rt)
            forces.index_add_(0, i, f)
            forces.index_add_(0, j, -f)
            energy.index_add_(0, self.psys, e)
        if len(self.patom):
            e, f = self._spring(pos[self.patom] - self.point, self.pk, self.prt)
            forces.index_add_(0, self.patom, f)
            energy.index_add_(0, self.ptsys, e)


class ExternalForce(Constraint):
    """A constant force ``f_ext`` (eV/Angstrom) pulling atoms ``a1`` and ``a2`` apart along the line between them
    (``f_ext < 0`` pushes them together): the potential energy changes by ``-f_ext d`` with ``d`` their distance
    (minimum image in periodic directions, from the starting structure). Removes no degree of freedom; not usable
    with a barostat or a variable cell (the force is not in the virial)."""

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
    projects = False

    def __init__(self, pair, image, f, sys):
        self.pair, self.image, self.f, self.sys = pair, image, f, sys

    def add_forces(self, ctx, pos, forces, energy):
        i, j = self.pair[:, 0], self.pair[:, 1]
        r = pos[j] - pos[i] + torch.einsum("pk,pkl->pl", self.image, ctx.cell[self.sys])  # from a1 to a2
        d = torch.linalg.vector_norm(r, dim=-1)
        u = r / d.clamp_min(1e-300)[:, None]
        forces.index_add_(0, i, -self.f[:, None] * u)
        forces.index_add_(0, j, self.f[:, None] * u)
        energy.index_add_(0, self.sys, -self.f * d)


# ---------------------------------------------------------------- bond lengths (SHAKE / RATTLE)

class FixBondLengths(Constraint):
    """Fix the distances of the atom ``pairs`` (rigid bonds, e.g. rigid water with its three pairs O-H, O-H, H-H).

    In MD the positions and velocities are corrected by RATTLE (Andersen 1983): after each drift the SHAKE iteration
    (Ryckaert, Ciccotti and Berendsen 1977) moves the atoms along the bond vectors of the previous positions, weighted
    by their inverse masses, until every length is within ``tolerance`` (relative), and the velocities take the same
    correction divided by the drift time; after each kick (and each thermostat step) the velocity components along the
    bonds are removed (``r_ij . v_ij = 0``). In a relaxation the forces are projected the same way (unit weights) and
    the step is followed by SHAKE. Atoms fixed by :class:`FixAtoms` take part with zero inverse mass. Removes one
    degree of freedom per pair (the pairs must be independent constraints).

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
        if isinstance(maxiter, bool) or not isinstance(maxiter, (int, np.integer)) or maxiter < 1:
            raise ValueError(f"maxiter must be a positive integer, got {maxiter!r}")
        self.maxiter = int(maxiter)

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
    out = [np.zeros(3, dtype=np.int64)]
    for a, b in zip(idx[1:], idx[:-1]):
        out.append(out[-1] - _mic_image(atoms, b, a))
    return np.stack(out)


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
    relaxation step) the iteration ``x <- x + lambda_k W grad sigma_k(x_old)`` with ``lambda_k = (s_k - sigma_k(x)) /
    (grad sigma_k(x) . W grad sigma_k(x_old))`` runs over the constraints colour by colour (no atom twice in a colour)
    until every residual is within ``tolerance``; velocities, forces and steps lose their components along
    ``W grad sigma_k`` the same way. ``W`` is the metric of the projections (inverse masses in MD, ones in a
    relaxation; zero on :class:`FixAtoms` atoms). Gradients are analytic (angles: the derivative of ``arccos``;
    dihedrals: Blondel and Karplus, J. Comput. Chem. 17, 1132 (1996)). Removes one degree of freedom per constraint
    (they must be independent). Not with a variable cell.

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
        if isinstance(maxiter, bool) or not isinstance(maxiter, (int, np.integer)) or maxiter < 1:
            raise ValueError(f"maxiter must be a positive integer, got {maxiter!r}")
        self.maxiter = int(maxiter)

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
        target, periodic = [], []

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
            con += 1
        out = {"target": np.asarray(target, dtype=np.float64), "periodic": np.asarray(periodic, dtype=bool)}
        for k, s, _ in _IC_KINDS:
            idx, img, coef, cn = terms[k]
            out[k] = (np.asarray(idx, dtype=np.int64).reshape(-1, s), np.asarray(img, dtype=np.int64).reshape(-1, s, 3),
                      np.asarray(coef, dtype=np.float64), np.asarray(cn, dtype=np.int64))
        return out

    def removed_dof(self, data):
        return self.n_constraints()

    @classmethod
    def pack(cls, entries, ctx):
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
        colour = np.zeros(n_con, dtype=np.int64)
        used: Dict[int, set] = {}
        for k, s in enumerate(con_atoms):
            c = 0
            while any(c in used.get(a, ()) for a in s):
                c += 1
            colour[k] = c
            for a in s:
                used.setdefault(a, set()).add(c)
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
                                [torch.as_tensor(colour == c, device=dev) for c in range(n_colours)],
                                min(c.tolerance for c, _, _, _ in entries), max(c.maxiter for c, _, _, _ in entries))


class _PackedInternals(_Packed):
    def __init__(self, kinds, key_con, key_atom, target, periodic, masks, tol, maxiter):
        self.kinds, self.key_con, self.key_atom = kinds, key_con, key_atom
        self.target, self.periodic, self.masks, self.tol, self.maxiter = target, periodic, masks, tol, maxiter
        self.n = len(target)
        self.warned = False

    def _eval(self, ctx, x):
        """Constraint values ``(n,)`` and gradients per (constraint, atom) key ``(n_keys, 3)``."""
        val = x.new_zeros(self.n)
        grad = x.new_zeros((len(self.key_con), 3))
        for k, s, fn in _IC_KINDS:
            idx, img, coef, kk, ts = self.kinds[k]
            if len(coef) == 0:
                continue
            p = x[idx] + torch.einsum("tsk,tkl->tsl", img, ctx.cell[ts])
            v, g = fn(p)
            val.index_add_(0, self.key_con[kk[:, 0]], coef * v)
            grad.index_add_(0, kk.reshape(-1), (coef[:, None, None] * g).reshape(-1, 3))
        return val, grad

    def _residual(self, val):
        r = self.target - val
        return torch.where(self.periodic, torch.remainder(r + math.pi, 2 * math.pi) - math.pi, r)

    def _dot(self, a, b, w=None):
        """``sum_atoms (w_a) a_a . b_a`` per constraint for per-key vectors ``a``, ``b``."""
        prod = (a * b).sum(-1)
        if w is not None:
            prod = prod * w[self.key_atom]
        return prod.new_zeros(self.n).index_add_(0, self.key_con, prod)

    def _apply(self, u, grad, lam, w):
        u.index_add_(0, self.key_atom, (lam[self.key_con] * w[self.key_atom])[:, None] * grad)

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
        out.index_add_(0, self.dst, torch.einsum("kb,kba->ka", u[self.src], self.rot[self.opi]) * self.wgt[:, None])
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
        avg = torch.zeros_like(g).index_add_(0, self.osys, q.transpose(1, 2) @ g[self.osys] @ q * self.ow[:, None, None])
        g = g.clone()
        g[self.cell_sys] = avg[self.cell_sys]
        return g


# ---------------------------------------------------------------- the batch

class BatchConstraints:
    """The constraints of a batch, packed per class (``bound``: one list of ``(constraint, data)`` per system,
    ``offsets``: the first atom of each system).

    ``w`` is the metric of the projections per atom (the inverse masses in MD, ones in a relaxation); ``mass`` the
    atoms' masses (for :class:`FixCom`). The drivers keep ``system``, ``S``, ``cell`` up to date on the batch they
    pass as ``ctx``; this object adds ``w``, ``w_bonds`` (``w`` with zeros at atoms fixed by :class:`FixAtoms`) and
    ``mass``.
    """

    def __init__(self, bound, offsets, S, device, w, mass):
        groups: Dict[type, list] = {}
        for j, cons in enumerate(bound):
            for c, data in cons:
                groups.setdefault(type(c), []).append((c, data, int(offsets[j]), j))
        self.device, self.S = device, S
        self.w, self.mass = w, mass
        free = torch.ones_like(w)
        for c, data, off, _ in groups.get(FixAtoms, []):
            free[torch.as_tensor(data["idx"] + off, dtype=torch.int64, device=device)] = 0.0
        self.w_bonds = w * free
        self.packed = [cls.pack(entries, self) for cls, entries in sorted(groups.items(), key=lambda kv: kv[0].order)]
        self.proj = [p for p in self.packed if p.projects]
        self.has_cell = FixSymmetry in groups

    @staticmethod
    def build(bound, offsets, S, device, w, mass) -> Optional["BatchConstraints"]:
        """A :class:`BatchConstraints`, or ``None`` when no system has a constraint."""
        if not any(bound):
            return None
        return BatchConstraints(bound, offsets, S, device, w, mass)

    class _Ctx:
        __slots__ = ("system", "S", "cell", "w", "w_bonds", "mass", "device")

    def _ctx(self, batch):
        ctx = BatchConstraints._Ctx()
        ctx.system, ctx.S, ctx.cell = batch.system, self.S, batch.cell
        ctx.w, ctx.w_bonds, ctx.mass, ctx.device = self.w, self.w_bonds, self.mass, self.device
        return ctx

    # Several constraint classes in one batch (e.g. a bond whose atom also lies in a fixed plane): the projections
    # are applied in turn until nothing changes (alternating projections, which converge to the projection onto the
    # intersection; J. von Neumann, Functional Operators II, Princeton 1950, Thm. 13.7). One class: a single pass.
    ALTERNATE_TOL = 1e-12  # relative to the field's largest entry (positions: to at least 1 Angstrom)
    ALTERNATE_MAX = 1000

    def _alternate(self, apply, x, floor=1e-300):
        apply()
        if len(self.proj) < 2:
            return
        for _ in range(self.ALTERNATE_MAX):
            prev = x.clone()
            apply()
            change = float((x - prev).abs().max()) if x.numel() else 0.0
            if change <= self.ALTERNATE_TOL * max(float(x.abs().max()) if x.numel() else 0.0, floor):
                return
        warnings.warn("constraints: the alternating projections of several constraints did not converge "
                      f"({self.ALTERNATE_MAX} rounds); are they compatible?", RuntimeWarning, stacklevel=3)

    def forces(self, batch, pos, forces, energy):
        """Add the restraint forces and energies, then project the forces (in place): ``f <- P(w f) / w``."""
        ctx = self._ctx(batch)
        for p in self.packed:
            p.add_forces(ctx, pos, forces, energy)
        if not self.proj:
            return
        a = forces * self.w[:, None]
        self._alternate(lambda: [p.project(ctx, a, pos) for p in self.proj], a)
        forces.copy_(a / self.w[:, None])

    def project(self, batch, u, pos):
        """Project a displacement-like field ``u`` (velocities, steps) in place."""
        ctx = self._ctx(batch)
        self._alternate(lambda: [p.project(ctx, u, pos) for p in self.proj], u)

    def adjust_positions(self, batch, x_old, x_new):
        """Move ``x_new`` back onto the constraints (in place), from ``x_old``."""
        ctx = self._ctx(batch)
        if not self.proj:
            return
        delta = x_new - x_old  # alternate on the displacement (its scale sets the tolerance)

        def apply():
            x_new.copy_(x_old + delta)
            for p in self.proj:
                p.adjust_positions(ctx, x_old, x_new)
            delta.copy_(x_new - x_old)

        self._alternate(apply, delta, floor=1.0)
        x_new.copy_(x_old + delta)

    def cell(self, batch, g):
        """Symmetrise a per-system cell gradient or step ``(S, 3, 3)`` (identity without :class:`FixSymmetry`)."""
        if not self.has_cell:
            return g
        ctx = self._ctx(batch)
        for p in self.packed:
            g = p.cell(ctx, g)
        return g


# ---------------------------------------------------------------- the constraints argument

def constraints_from_ase(atoms, index=0) -> List[Constraint]:
    """The TurboMACE equivalents of ``atoms.constraints`` (read through ASE's public ``todict()``).

    ``FixAtoms``, ``FixCom``, ``FixCartesian``, ``FixedLine``, ``FixedPlane``, ``FixBondLength(s)``, ``FixInternals``, ``Hookean``
    (to an atom or a point, with ``rt``), ``ExternalForce`` and ``FixSymmetry`` are converted; anything else raises
    ``ValueError`` (pass ``constraints=[]`` to ignore the structure's constraints, or the constraints explicitly).
    """
    out = []
    for c in getattr(atoms, "constraints", ()) or ():
        name = type(c).__name__
        try:
            kw = dict(c.todict().get("kwargs", {}))
        except Exception:  # noqa: BLE001 - an ASE constraint without todict
            kw = None
        if kw is None:
            pass
        elif name == "FixAtoms":
            out.append(FixAtoms(indices=kw["indices"]))
            continue
        elif name == "FixCom":
            out.append(FixCom())
            continue
        elif name == "FixCartesian":
            out.append(FixCartesian(kw["a"], kw.get("mask", (True, True, True))))
            continue
        elif name in ("FixedLine", "FixedPlane"):
            out.append((FixedLine if name == "FixedLine" else FixedPlane)(kw["indices"], kw["direction"]))
            continue
        elif name in ("FixBondLengths", "FixBondLength"):
            out.append(FixBondLengths([tuple(p) for p in kw["pairs"]], bondlengths=kw.get("bondlengths")))
            continue
        elif name == "Hookean" and kw.get("rt") is not None and np.size(kw.get("a2")) in (1, 3):
            a2 = kw["a2"]
            a2 = int(a2) if np.size(a2) == 1 else [float(v) for v in np.asarray(a2).reshape(-1)]
            out.append(Hookean(int(kw["a1"]), a2, kw["k"], kw["rt"]))
            continue
        elif name == "ExternalForce":
            out.append(ExternalForce(kw["a1"], kw["a2"], kw["f_ext"]))
            continue
        elif name == "FixSymmetry":
            out.append(FixSymmetry(symprec=kw.get("symprec", 0.01)))
            continue
        elif name == "FixInternals":
            out.append(FixInternals(bonds=kw.get("bonds"), angles_deg=kw.get("angles_deg"),
                                    dihedrals_deg=kw.get("dihedrals_deg"), bondcombos=kw.get("bondcombos")))
            continue
        raise ValueError(f"structure {index}: the ASE constraint {c!r} has no unambiguous TurboMACE equivalent; pass "
                         "constraints=[] to ignore the structures' constraints or give them explicitly "
                         "(turbomace.constraints)")
    return out


def _is_list_of_constraints(x):
    return isinstance(x, (list, tuple)) and all(isinstance(c, Constraint) for c in x)


def is_per_structure(constraints, n) -> bool:
    """Whether ``constraints`` is one list per structure (``n`` of them) rather than one list for all."""
    if constraints is None or isinstance(constraints, (str, Constraint)):
        return False
    seq = list(constraints)
    return (len(seq) == n and len(seq) > 0 and not all(isinstance(c, Constraint) for c in seq)
            and all(x is None or _is_list_of_constraints(x) for x in seq))


def per_structure(constraints, structures) -> List[List[Constraint]]:
    """The constraints of every structure from a driver's ``constraints`` argument.

    ``"auto"`` (the drivers' default): each structure's ``atoms.constraints`` (:func:`constraints_from_ase`);
    ``None`` or ``[]``: none; a :class:`Constraint` or a list of them: the same for every structure (indices refer
    to each structure's atoms); a list with one entry per structure, each a list of constraints or ``None``.
    """
    n = len(structures)
    if isinstance(constraints, str):
        if constraints != "auto":
            raise ValueError(f"constraints must be 'auto', None, a list of constraints or one list per structure, "
                             f"got {constraints!r}")
        return [constraints_from_ase(at, i) for i, at in enumerate(structures)]
    if constraints is None:
        return [[] for _ in range(n)]
    if isinstance(constraints, Constraint):
        return [[constraints] for _ in range(n)]
    try:
        seq = list(constraints)
    except TypeError:
        raise ValueError(f"constraints must be a list of turbomace constraints, got {constraints!r}") from None
    if all(isinstance(c, Constraint) for c in seq):
        return [list(seq) for _ in range(n)]
    if is_per_structure(seq, n):
        return [list(x or []) for x in seq]
    raise ValueError("constraints must be 'auto', None, a list of turbomace constraints (FixAtoms(...), ...) for every "
                     f"structure, or one list per structure ({n}), got {constraints!r}")


def bind_all(per_struct, structures, driver, variable_cell=False):
    """``(constraint, data)`` lists per structure, checked for ``driver`` (``"md"`` or ``"relax"``)."""
    out = []
    for i, (cons, at) in enumerate(zip(per_struct, structures)):
        bound = []
        for c in cons:
            if driver == "md" and not c.in_md:
                raise NotImplementedError(f"{type(c).__name__} is implemented for relax only, not md")
            if driver == "relax" and not c.in_relax:
                raise NotImplementedError(f"{type(c).__name__} is implemented for md only, not relax")
            if variable_cell and not c.variable_cell:
                raise NotImplementedError(f"{type(c).__name__} with a variable cell is not implemented; use "
                                          "cell=NoCell() (structure {i})".replace("{i}", str(i)))
            try:
                bound.append((c, c.bind(at)))
            except ValueError as exc:
                raise ValueError(f"structure {i}: {exc}") from None
        out.append(bound)
    return out


def removed_dof(bound) -> int:
    """Degrees of freedom removed by all constraints of one structure, counting overlapping constraints once.

    The sum of the per-constraint counts is exact unless constraints act on the same atoms (``FixAtoms`` on atoms
    that also sit in ``FixBondLengths`` pairs, ``FixedPlane`` plus ``FixedLine``, ...). Constraints that expose
    ``atom_rows`` / ``bond_rows`` are therefore counted as the rank of their linearised rows, per cluster of atoms
    linked by bonds; the others (``FixCom`` ...) add their own count.
    """
    total = 0
    atom_blocks, bond_blocks = [], []
    for c, d in bound:
        ar, br = c.atom_rows(d), c.bond_rows(d)
        if ar is None and br is None:
            total += c.removed_dof(d)
            continue
        if ar is not None:
            atom_blocks.append(ar)
        if br is not None:
            bond_blocks.append(br)
    per_atom = {}                      # atom -> stacked rows, only for atoms in bonds (the rest is counted at once)
    bonded = set()
    for pairs, _ in bond_blocks:
        bonded.update(int(i) for i in np.asarray(pairs).reshape(-1))
    free_idx, free_rows = [], []
    for idx, rows in atom_blocks:
        idx = np.asarray(idx)
        inb = np.fromiter((int(i) in bonded for i in idx), bool, len(idx)) if bonded else np.zeros(len(idx), bool)
        for i, r in zip(idx[inb], rows[inb]):
            per_atom.setdefault(int(i), []).append(np.asarray(r, dtype=np.float64))
        if (~inb).any():
            free_idx.append(idx[~inb])
            free_rows.append(np.asarray(rows)[~inb])
    if free_idx:                       # atoms outside bonds: rank of the stacked rows of each atom
        order = np.concatenate(free_idx)
        allrows = np.concatenate([r.reshape(len(r), -1, 3) for r in free_rows]) if len({r.shape[1] for r in free_rows}) == 1 else None
        uniq, inv = np.unique(order, return_inverse=True)
        if len(uniq) == len(order) and allrows is not None:
            total += int(np.linalg.matrix_rank(allrows).sum())
        else:
            acc = {}
            for idx, rows in zip(free_idx, free_rows):
                for i, r in zip(idx, rows):
                    acc.setdefault(int(i), []).append(np.asarray(r, dtype=np.float64))
            total += sum(int(np.linalg.matrix_rank(np.concatenate(v))) for v in acc.values())
    if bond_blocks:                    # clusters of bonded atoms: union-find, then the rank of each cluster
        parent = {}

        def find(x):
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        bonds = []
        for pairs, vec in bond_blocks:
            for (a, b), v in zip(np.asarray(pairs), np.asarray(vec)):
                a, b = int(a), int(b)
                parent[find(a)] = find(b)
                bonds.append((a, b, np.asarray(v, dtype=np.float64)))
        clusters = {}
        for a, b, v in bonds:
            clusters.setdefault(find(a), []).append((a, b, v))
        for members in clusters.values():
            atoms_c = sorted({x for a, b, _ in members for x in (a, b)})
            col = {a: j for j, a in enumerate(atoms_c)}
            rows = []
            for a, b, v in members:
                r = np.zeros(3 * len(atoms_c))
                r[3 * col[a]:3 * col[a] + 3] = v
                r[3 * col[b]:3 * col[b] + 3] = -v
                rows.append(r)
            for a in atoms_c:
                for blk in per_atom.get(a, ()):
                    for br in blk:
                        r = np.zeros(3 * len(atoms_c))
                        r[3 * col[a]:3 * col[a] + 3] = br
                        rows.append(r)
            total += int(np.linalg.matrix_rank(np.asarray(rows)))
    return total


def anchors(bound) -> bool:
    return any(c.anchors(d) for c, d in bound)


def fixes_com(bound) -> bool:
    return any(c.fixes_com for c, _ in bound)
