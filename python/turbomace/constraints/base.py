"""The base of the constraints (:class:`Constraint`, its class registry and :class:`_Packed`) and the argument
checks and geometry helpers the constraint classes share.
"""

from __future__ import annotations

from itertools import product
from typing import Dict

import numpy as np
import torch

from .._segsum import Segments
from .._validation import number, plain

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
    v = number(name, value, positive=positive, bool_error="finite")
    if nonneg and v < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return v


def _check_range(cls, idx, n):
    bad = [i for i in idx if i >= n]
    if bad:
        raise ValueError(f"{cls}: atom index {bad[0]} out of range for a structure of {n} atoms")


def _mic_images(atoms, a, b):
    """Integer images ``k`` (n, 3) such that ``x_a - x_b + k @ cell`` are the minimum-image vectors of the atom pairs
    ``a[i], b[i]`` (periodic axes only)."""
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    pbc = np.asarray(atoms.pbc, dtype=bool).reshape(3)
    r = np.asarray(atoms.positions[a] - atoms.positions[b], dtype=np.float64)
    if not pbc.any():
        return np.zeros((len(r), 3), dtype=np.int64)
    basis = np.eye(3)[pbc]  # the periodic lattice vectors, in units of the cell vectors
    inverse = np.linalg.pinv(basis @ cell)
    image = -np.round(r @ inverse) @ basis
    # No other image is as short as one within half the smallest distance between opposite faces of the cell
    half = 0.5 / np.linalg.norm(inverse, axis=0).max()
    far = np.flatnonzero(np.linalg.norm(r + image @ cell, axis=1) >= half)
    if len(far):
        image[far] = _search_images(r[far], cell, pbc, basis)
    return image.astype(np.int64)


def _search_images(r, cell, pbc, basis):
    """The shortest of the 27 images around the rounded one, which is the minimum image if adding or subtracting one
    periodic vector shortens no other. A more skewed cell gets a Minkowski-reduced basis first."""
    metric = basis @ cell @ cell.T @ basis.T
    square = np.diag(metric)
    if np.any(2 * np.abs(metric - np.diag(square)) > (1 + 1e-9) * np.minimum.outer(square, square)):
        from ase.geometry import complete_cell, minkowski_reduce

        full = complete_cell(np.where(pbc[:, None], cell, 0.0))
        if abs(np.linalg.det(full)) > 0:
            basis = minkowski_reduce(full, pbc)[1][pbc].astype(np.float64)
    lattice = basis @ cell
    steps = np.array(list(product((-1.0, 0.0, 1.0), repeat=len(basis))))
    k = steps - np.round(r @ np.linalg.pinv(lattice))[:, None]
    d = np.linalg.norm(r[:, None] + k @ lattice, axis=2)
    first = (d <= d.min(1, keepdims=True) + 1e-12).argmax(1)  # of equal images always the same one
    return np.round(k[np.arange(len(r)), first] @ basis)


def _mic_image(atoms, a, b):
    """The image ``k`` (3,) of one atom pair, as in :func:`_mic_images`."""
    return _mic_images(atoms, [a], [b])[0]


# ---------------------------------------------------------------- base class

class Constraint:
    """Base of the constraints.

    Subclasses set ``params`` (constructor argument names, also attributes: ``repr``, ``to_dict``), ``order`` (the
    position in the sequence of projections), and the capability flags

    * ``in_md`` / ``in_relax``: usable in :class:`turbomace.md.MD` / :class:`turbomace.relax.Relaxation`;
    * ``variable_cell``: usable in a variable-cell relaxation (every constraint is:);
    * ``cell_frame``: how its position correction behaves under a changing cell. ``"cartesian"`` (default): it acts
      on the Cartesian step after the atoms have moved with the cell, as in ASE's cell filters, so a
      variable-cell relaxation applies it there. ``"reference"``: it commutes with moving every atom with the cell
      (fixed atoms, the centre of mass, the symmetrised step), so it can act on the reference-frame step directly,
      which gives the same result without the change of frame;
    * ``anchors``: the structure's centre of mass is not free (fixed atoms, lines, a spring to a point, ...), so
      ``md(..., fix_com=True)`` does not remove its centre-of-mass motion or count those 3 degrees of freedom.

    and implement :meth:`bind` (per-structure data, validated against the structure), :meth:`removed_dof` and the
    classmethod ``pack`` (a :class:`_Packed` acting on a batch).
    """

    params: tuple = ()
    order = 50
    in_md = True
    in_relax = True
    variable_cell = True
    cell_frame = "cartesian"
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

    def free_translations(self, data) -> int:
        """Uniform translations of the structure this constraint leaves free (3 unless it restricts them, e.g.
        :class:`FixSymmetry` with an inversion): what ``md(..., fix_com=True)`` removes from the degrees of freedom."""
        return 3

    def check_md(self, data) -> None:
        """Raise ``ValueError`` if the bound constraint cannot be used in MD (beyond ``in_md``)."""

    def atom_rows(self, data):
        """Rows of the linearised constraint that involve a single atom, as ``(idx, rows)`` with ``rows`` of shape
        ``(len(idx), k, 3)`` (each ``(k, 3)`` block spans the directions removed from that atom), or ``None``."""
        return None

    def touched(self, data):
        """The atoms (indices into the structure) whose positions, velocities or forces this constraint reads or
        changes, as an integer array; ``None`` when it reads every atom (:class:`FixCom`, :class:`FixSymmetry`). The
        sparse ``domains=`` path exchanges only the rows of these atoms. The default reads the bound data's
        ``idx`` (atom constraints), ``pair`` / ``pairs`` (bonds, pair restraints) or ``point_atom`` entries."""
        found = False
        out = []
        for key in ("idx", "pair", "pairs", "point_atom"):
            if key in data:
                found = True
                out.append(np.asarray(data[key], dtype=np.int64).reshape(-1))
        return np.concatenate(out) if found else None

    def bond_rows(self, data):
        """Rows coupling two atoms, as ``(pairs, vec)``: the row of ``pairs[j] = (a, b)`` is ``vec[j]`` on atom a and
        ``-vec[j]`` on atom b. ``None`` if the constraint has none. Used to count overlapping constraints once."""
        return None

    def links(self, data):
        """The atom pairs that hold a cluster together, as ``(pairs, image)``: ``x_a - x_b + image[j] @ cell`` is the
        vector of ``pairs[j] = (a, b)`` that the constraint acts on. ``None`` if the constraint has none."""
        return None

    @classmethod
    def pack(cls, entries, ctx) -> "_Packed":
        raise NotImplementedError

    def to_dict(self) -> dict:
        return {"type": type(self).__name__, **{p: plain(getattr(self, p)) for p in self.params}}

    @staticmethod
    def from_dict(d: dict) -> "Constraint":
        d = dict(d)
        name = d.pop("type", None)
        cls = _REGISTRY.get(name)
        if cls is None:
            raise ValueError(f"unknown constraint {name!r}")
        return cls(**d)

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{p}={plain(getattr(self, p))!r}' for p in self.params)})"

    def __eq__(self, other):
        return type(self) is type(other) and self.to_dict() == other.to_dict()

    def __hash__(self):
        return hash(repr(self))


class _Packed:
    """One constraint class acting on a batch: every method works in place on all its structures at once.

    ``ctx`` is the batch (``system`` per atom, ``S``, ``cell`` (S, 3, 3), ``mass`` and the metric ``w`` per atom of
    :class:`BatchConstraints`)."""

    projects = True  # False for restraints, which only add forces
    internal = False  # True for bond-type constraints, whose forces enter a barostat's virial
    linear = False  # True for a projection that is the same at every position: a step built from forces it has
    # projected needs no projection of its own
    restraint_virial = False  # True for restraints that add their virial ``dE/dstrain`` to ``virial`` in add_forces
    graph_safe = False  # True where the methods are device work only, which CUDA step graphs can replay
    zero_drift = False  # True where projected velocities drift onto the constraint once adjust_velocities changed them

    def _add(self, name, out, index, values):
        """``out[index] += values`` in place, in a fixed order on CUDA. There the plan of a sum costs a sort, so it is kept
        under ``name`` while ``index`` stays the same tensor."""
        plans = self.__dict__.setdefault("_plans", {})
        plan = plans.get(name)
        if plan is None or plan.index is not index or plan.n != out.shape[0]:
            plan = plans[name] = Segments(index, out.shape[0])
        plan.add_(out, values)
        return out

    def add_forces(self, ctx, pos, forces, energy, virial=None):
        pass

    def restraint_energy(self, ctx, pos, energy):
        """Add the restraint energy at ``pos`` and ``ctx.cell`` to ``energy`` (per system), without forces."""

    def project(self, ctx, u, pos):
        pass

    def project_forces(self, ctx, forces, pos):
        """``project`` on the accelerations ``w f``, written back as forces."""
        a = forces * ctx.w[:, None]
        self.project(ctx, a, pos)
        forces.copy_(a / ctx.w[:, None])

    def adjust_velocities(self, ctx, x, v, h):
        """Change the projected velocities ``v`` in place so that ``x + h v`` keeps the constraint: ``adjust_positions``
        for a drift of ``h`` (with :attr:`zero_drift`)."""

    def check(self):
        """Warn about corrections that have missed their tolerance since the last call and could not say so."""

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
