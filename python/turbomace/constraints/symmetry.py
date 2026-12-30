"""Space-group symmetry: the operations of a structure (:func:`find_symmetry`, without spglib) and
:class:`FixSymmetry`.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from .. import _core
from .._segsum import Segments
from .._validation import plain
from .base import Constraint, _Packed, _cat, _number


# ---------------------------------------------------------------- space-group symmetry

# The most lattice points the lattice-rotation search lists: 2^26, about 7 GB at its peak. The box is
# (2 n_k + 1) along each lattice direction k, n_k = ceil((longest cell vector + symprec) / plane spacing k): about
# 3 x 3 x 3 for a compact cell, 669 x 669 x 5 for a 1000 A slab of a 3 A surface cell.
_MAX_LATTICE_POINTS = 1 << 26


def _lattice_rotations(cell, symprec, angle_tolerance=None):
    """Integer fractional rotations and the tolerance each needs, in Angstrom.

    Lengths must match within ``symprec`` (Angstrom). The angles between the vectors are matched through their dot
    products (within ``symprec`` times the lengths) or, with ``angle_tolerance`` (degrees), directly as angles.
    """
    inv = np.linalg.inv(cell)
    lengths = np.linalg.norm(cell, axis=1)
    rmax = lengths.max() + symprec
    reach = np.ceil(rmax * np.linalg.norm(inv, axis=0))  # |n_k| <= |v| |inv[:, k]|
    # the search lists every lattice point of that box (about 100 bytes each at its peak); a thin or skewed
    # cell makes it huge. Counted in floats before anything is allocated.
    points = float(np.prod(2.0 * reach + 1.0))
    if not points <= _MAX_LATTICE_POINTS:
        raise ValueError(f"symmetry search: the cell's longest vector spans {points:.3g} lattice points "
                         f"({' x '.join(f'{2 * r + 1:.0f}' for r in reach)}), more than {_MAX_LATTICE_POINTS}; the "
                         f"cell is too thin or too skewed: reduce it first (ase.geometry.minkowski_reduce)")
    nmax = reach.astype(int)
    grid = np.array(np.meshgrid(*[np.arange(-m, m + 1) for m in nmax], indexing="ij")).reshape(3, -1).T
    vecs = grid @ cell
    vlen = np.linalg.norm(vecs, axis=1)
    cand = [np.flatnonzero(np.abs(vlen - lengths[k]) <= symprec) for k in range(3)]
    metric = cell @ cell.T
    if angle_tolerance is not None:
        cos_ref = metric / np.outer(lengths, lengths)
        tol_rad = np.radians(angle_tolerance)

        def mismatch(u, v, k, m):
            c = np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0)
            return abs(np.arccos(c) - np.arccos(np.clip(cos_ref[k, m], -1.0, 1.0))) * symprec / tol_rad
    else:
        def mismatch(u, v, k, m):
            return abs(u @ v - metric[k, m]) / (lengths[k] + lengths[m])

    for a in cand[0]:
        va = vecs[a]
        for b in cand[1]:
            vb = vecs[b]
            ab = mismatch(va, vb, 0, 1)
            if ab > symprec:
                continue
            for c in cand[2]:
                vc = vecs[c]
                off = max(ab, mismatch(va, vc, 0, 2), mismatch(vb, vc, 1, 2))
                if off > symprec:
                    continue
                n = np.stack([grid[a], grid[b], grid[c]])
                if abs(round(np.linalg.det(n))) != 1:
                    continue
                yield n.T, max(off, np.abs(vlen[[a, b, c]] - lengths).max())


def _is_group(rot, trans, perm):
    """Check closure of fractional operations (modulo lattice translations) and their atom maps.

    A rotation and the image of one atom identify an operation. Checking left multiplication by
    generators suffices, even for a supercell with many translations. After adding a generator,
    mark every product reachable from the identity before choosing another.
    """
    index = {(r.tobytes(), int(p[0])): i for i, (r, p) in enumerate(zip(rot, perm))}
    identity = index.get((np.eye(3, dtype=rot.dtype).tobytes(), 0))
    if len(index) != len(rot) or identity is None or not np.array_equal(perm[identity], np.arange(perm.shape[1])):
        return False
    if np.max(np.abs(trans[identity] - np.rint(trans[identity]))) > 1e-8:
        return False
    reached = {identity}
    generators = []
    for i in range(len(rot)):
        if i in reached:
            continue
        products = [index.get((r.tobytes(), int(j))) for r, j in zip(rot[i] @ rot, perm[i, perm[:, 0]])]
        if None in products or not np.array_equal(perm[products], perm[i, perm]):
            return False
        dt = trans @ rot[i].T + trans[i] - trans[products]
        if np.max(np.abs(dt - np.rint(dt))) > 1e-8:
            return False
        generators.append(products)
        todo = list(reached)
        while todo:
            j = todo.pop()
            for product in generators:
                if product[j] not in reached:
                    reached.add(product[j])
                    todo.append(product[j])
    return True


def find_symmetry(cell, positions, numbers, symprec=0.01, angle_tolerance=None):
    """The space-group operations of a periodic structure, found directly (no spglib).

    The lattice rotations are the triples of lattice vectors with the lengths and mutual angles of the cell vectors
    (within ``symprec``). A match of one atom of the rarest species gives a trial translation, refined over
    all atoms. Every atom must land on one of its species within ``symprec`` Angstrom (minimum image).
    ``angle_tolerance`` (degrees, default ``None``) matches the cell angles directly as angles instead of through
    the dot products. If the operations fail to form a group, the search tightens the tolerances together.
    Matching uses the original lattice. The orthogonal rotations use the nearest cell with the group metric.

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
    w_rot, w_trans, perm = _search(cell, positions, numbers, symprec, angle_tolerance)
    return (*_cart_ops(cell, w_rot, w_trans), perm)


def _search(cell, positions, numbers, symprec, angle_tolerance, *, complete=False):
    symprec = _number("symprec", symprec, positive=True)
    if angle_tolerance is not None:
        angle_tolerance = _number("angle_tolerance", angle_tolerance, positive=True)
    x = (np.asarray(positions, dtype=np.float64) @ np.linalg.inv(cell)) % 1.0
    z = np.asarray(numbers)
    n = len(x)
    if not n:
        raise ValueError("symmetry search needs at least one atom")
    same = z[:, None] == z[None, :]
    species, counts = np.unique(z, return_counts=True)
    i0 = int(np.flatnonzero(z == species[np.argmin(counts)])[0])
    targets = np.flatnonzero(z == z[i0])
    # A cell without symmetry has many candidates, and nearly all fail on the first few atoms. Test those before the
    # n^2 distances of the whole structure.
    probes = [i for i in range(n) if i != i0][:4]
    rots, trans, perms, errors = [], [], [], []
    limit = 1.25 * symprec if complete else symprec
    for w, lattice_error in _lattice_rotations(cell, symprec, angle_tolerance):
        y = x @ w.T
        shifts = x[targets] - y[i0]
        for i in probes:
            f = (y[i] + shifts)[:, None, :] - x[None, same[i]]
            f -= np.round(f)
            # Both the probe and the anchor can be off by the tolerance before refining the shift.
            shifts = shifts[np.linalg.norm(f @ cell, axis=-1).min(1) <= 2 * limit]
        for t in shifts:
            f = (y + t)[:, None, :] - x[None, :, :]
            f -= np.round(f)
            dist = np.linalg.norm(f @ cell, axis=-1)
            dist = np.where(same, dist, np.inf)
            p = dist.argmin(1)
            if len(np.unique(p)) != n:
                continue
            residual = f[np.arange(n), p]
            offset = residual.mean(0)
            error = np.linalg.norm((residual - offset) @ cell, axis=1).max()
            if error > limit:
                continue
            rots.append(w)
            trans.append(t - offset)
            perms.append(p)
            errors.append(max(error, lattice_error))
    # Drop marginal matches until the remaining operations close. Reuse the candidate maps
    # so tightening the tolerances never repeats the distance search.
    groups = np.asarray(rots, dtype=np.int64), np.asarray(trans), np.asarray(perms, dtype=np.int64)
    errors = np.asarray(errors)
    keep = errors <= symprec
    while keep.any():
        subset = tuple(a[keep] for a in groups)
        if _is_group(*subset):
            return subset
        # Only symmetrize() can move the atoms to restore missing products. A proper subgroup
        # has at most half the elements, so a strict majority generates the entire larger group.
        if complete and len(errors) > keep.sum() > len(errors) / 2 and _is_group(*groups):
            return groups
        complete = False
        # Remove the worst match and its ties. For a large group, discard at least 5% per
        # iteration to bound the cost of repeated checks.
        drop = max(1, int(keep.sum()) // 20)
        limit = np.partition(errors[keep], -drop)[-drop]
        keep = errors < limit * (1 - 1e-12)
    raise ValueError("symmetry search could not match the identity, check for coincident atoms")


# ---------------------------------------------------------------- operations in the frame of a cell

def _frac_ops(cell, rots, trans):
    """Integer fractional rotations ``W`` and fractional translations ``w`` of Cartesian operations ``x -> Q x + t``
    in ``cell`` (rows): ``W = A^-T Q A^T``, ``w = A^-T t`` with ``A = cell``."""
    a = np.asarray(cell, dtype=np.float64)
    ainv_t = np.linalg.inv(a).T
    w_rot = np.einsum("ij,gjk,kl->gil", ainv_t, rots, a.T)
    return np.rint(w_rot).astype(np.int64), np.asarray(trans, dtype=np.float64) @ ainv_t.T


def _symmetric_cell(a, w_rot):
    """Fit one cell metric to the whole group. Rounding each rotation independently can break closure."""
    w = w_rot.astype(np.float64)
    metric = a @ a.T
    g_sym = np.mean(np.einsum("gji,jk,gkl->gil", w, metric, w), axis=0)
    g_sym = 0.5 * (g_sym + g_sym.T)
    chol = np.linalg.cholesky(g_sym)  # rows: a lattice with metric g_sym
    u, _, vt = np.linalg.svd(chol.T @ a)
    return chol @ (u @ vt)  # the nearest such lattice to the input


def _cart_ops(cell, w_rot, w_trans):
    """Cartesian rotations in the fitted cell and translations in the original cell."""
    a = _symmetric_cell(cell, w_rot)
    return a.T @ w_rot @ np.linalg.inv(a).T, w_trans @ cell


def _atom_maps(cell, positions, numbers, w_rot, w_trans, tol):
    """``perm[g, i]``, the atom that fractional operation ``g`` carries atom ``i`` onto (same species, minimum image
    within ``tol`` Angstrom), and the largest such distance; ``(None, d)`` if an operation maps no atom or two atoms
    onto one."""
    a = np.asarray(cell, dtype=np.float64)
    frac = np.asarray(positions, dtype=np.float64) @ np.linalg.inv(a)
    z = np.asarray(numbers)
    same = z[:, None] == z[None, :]
    n = len(frac)
    if not n:
        raise ValueError("symmetry operations need at least one atom")
    perms, worst = [], 0.0
    for w_r, w_t in zip(np.asarray(w_rot, dtype=np.float64), np.asarray(w_trans, dtype=np.float64)):
        img = frac @ w_r.T + w_t
        d = img[:, None, :] - frac[None, :, :]
        d -= np.round(d)
        dist = np.where(same, np.linalg.norm(d @ a, axis=-1), np.inf)
        p = dist.argmin(1)
        far = float(dist[np.arange(n), p].max()) if n else 0.0
        worst = max(worst, far)
        if far > tol or len(np.unique(p)) != n:
            return None, worst
        perms.append(p)
    return np.array(perms, dtype=np.int64).reshape(-1, n), worst


def _operations(atoms, symprec, angle_tolerance=None, rotations=None, translations=None, *, complete=False):
    """``(rot, trans, perm, W, w)`` of ``atoms``: found (:func:`find_symmetry`) or from the given fractional
    ``rotations`` / ``translations`` (``ValueError`` if they do not map the atoms within ``symprec``)."""
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    if rotations is None:
        w_rot, w_trans, perm = _search(cell, atoms.positions, atoms.numbers, symprec, angle_tolerance,
                                      complete=complete)
    else:
        w_rot = np.asarray(_rotations("rotations", rotations), dtype=np.int64)
        w_trans = np.asarray(_translations("translations", translations, len(w_rot)), dtype=np.float64)
        perm, worst = _atom_maps(cell, atoms.positions, atoms.numbers, w_rot, w_trans, symprec)
        if perm is None:
            raise ValueError(f"the given symmetry operations do not map the atoms onto each other within symprec "
                             f"({worst:.3g} > {symprec:g} Angstrom). Use symmetrize() first or raise symprec")
        if not np.all(np.abs(np.rint(np.linalg.det(w_rot))) == 1) or not _is_group(w_rot, w_trans, perm):
            raise ValueError("the given symmetry operations must form a group, with every operation listed once")
    rot, trans = _cart_ops(cell, w_rot, w_trans)
    return rot, trans, perm, w_rot, w_trans


def _rotations(name, value):
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be integer 3x3 matrices, got {value!r}") from None
    arr = arr.reshape(-1, 3, 3) if arr.size and arr.size % 9 == 0 else None
    if arr is None or not np.all(np.isfinite(arr)) or not np.all(arr == np.rint(arr)):
        raise ValueError(f"{name} must be a sequence of integer 3x3 matrices (fractional rotations)")
    return tuple(tuple(tuple(int(x) for x in row) for row in m) for m in arr)


def _translations(name, value, g):
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1, 3)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be one fractional 3-vector per rotation, got {value!r}") from None
    if len(arr) != g or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be one finite fractional 3-vector per rotation ({g})")
    return tuple(tuple(float(x) for x in t) for t in arr)


# ---------------------------------------------------------------- the constraint

class FixSymmetry(Constraint):
    """Keep the space-group symmetry of the starting structure, in a relaxation or in MD.

    The operations are found from the starting structure within ``symprec`` (:func:`find_symmetry`), or given as
    fractional ``rotations`` and ``translations`` (for example from spglib or moyopy, in the structure's own cell and
    atom order). Every step the forces are averaged over the group (``f'_i = (1/|G|) sum_g Q_g^T f_{g(i)}``), as are
    the displacements (``adjust_positions``) and, with a variable cell, the cell gradient and step (``adjust_cell``:
    ``(1/|G|) sum_g Q_g^T X Q_g``). Starting from a symmetric structure the run then stays in the symmetric subspace:
    symmetry-breaking distortions, even where they would lower the energy, are not followed. Needs a structure
    periodic in all three directions; a structure that is only nearly symmetric keeps its asymmetric part unchanged
    (:func:`symmetrize` moves it onto the exact symmetric structure first).

    In MD the velocities are averaged too (after every kick and thermostat stage), which is the mass-weighted
    projection when the atoms each operation maps onto each other have equal masses (checked); the temperature is
    counted over the degrees of freedom left, the rank of the group average (with ``fix_com``, less the symmetric
    translations). With a barostat the cell's deformation is averaged over the group, so the cell keeps the symmetry.

    Parameters
    ----------
    symprec : float
        Tolerance in Angstrom on positions (and cell vector lengths) for an operation (default 0.01).
    adjust_positions : bool
        Symmetrise the displacements of the atoms (default ``True``).
    adjust_cell : bool
        Symmetrise the cell gradient and step (default ``True``).
    angle_tolerance : float, optional
        Tolerance in degrees on the cell angles when searching for the operations (default ``None``: matched through
        the dot products within ``symprec``).
    rotations, translations : array-like, optional
        The operations to keep, as integer fractional rotations ``W`` (G, 3, 3) and fractional translations ``w``
        (G, 3) (``x_frac -> W x_frac + w``), instead of searching. They must form a group modulo
        lattice translations and map the atoms within ``symprec``.
    """

    params = ("symprec", "adjust_positions", "adjust_cell", "angle_tolerance", "rotations", "translations")
    _optional = ("angle_tolerance", "rotations", "translations")  # left out of repr and to_dict when not set
    order = 60
    in_md = True
    cell_frame = "reference"

    def __init__(self, symprec=0.01, adjust_positions=True, adjust_cell=True, angle_tolerance=None, rotations=None,
                 translations=None):
        self.symprec = _number("symprec", symprec, positive=True)
        for name, v in (("adjust_positions", adjust_positions), ("adjust_cell", adjust_cell)):
            if not isinstance(v, bool):
                raise ValueError(f"{name} must be True or False, got {v!r}")
        self.adjust_positions, self.adjust_cell = adjust_positions, adjust_cell
        self.angle_tolerance = None if angle_tolerance is None else _number("angle_tolerance", angle_tolerance,
                                                                             positive=True)
        if (rotations is None) != (translations is None):
            raise ValueError("rotations and translations go together (both or neither)")
        self.rotations = _rotations("rotations", rotations)
        self.translations = None if rotations is None else _translations("translations", translations,
                                                                          len(self.rotations))

    def _shown(self):
        return [p for p in self.params if not (p in self._optional and getattr(self, p, None) is None)]

    def to_dict(self) -> dict:
        return {"type": type(self).__name__, **{p: plain(getattr(self, p, None)) for p in self._shown()}}

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{p}={plain(getattr(self, p, None))!r}' for p in self._shown())})"

    __hash__ = Constraint.__hash__

    def bind(self, atoms):
        if not np.asarray(atoms.pbc, dtype=bool).all():
            raise ValueError("FixSymmetry needs a structure periodic in all three directions")
        rots, trans, perms, w_rot, w_trans = _operations(atoms, self.symprec, getattr(self, "angle_tolerance", None),
                                                         getattr(self, "rotations", None),
                                                         getattr(self, "translations", None))
        masses = np.asarray(atoms.get_masses(), dtype=np.float64)
        equal = bool(np.all(np.isclose(masses[perms], masses[None, :], rtol=1e-12, atol=0.0))) if len(perms) else True
        return {"rot": rots, "perm": perms, "trans": trans, "W": w_rot, "w": w_trans, "equal_masses": equal}

    def check_md(self, data):
        if not data.get("equal_masses", True):
            raise ValueError("FixSymmetry in MD needs equal masses on atoms the operations map onto each other "
                             "(the group average is then the mass-weighted projection)")

    def removed_dof(self, data):
        """``3n`` less the rank of the group average: ``(1/|G|) sum_g (atoms g leaves in place) tr Q_g``."""
        rot, perm = data["rot"], data["perm"]
        g, n = perm.shape
        if g == 0:
            return 0
        fixed = (perm == np.arange(n)[None, :]).sum(1)
        rank = float((fixed * np.trace(rot, axis1=1, axis2=2)).sum()) / g
        return 3 * n - max(int(round(rank)), 0)

    def free_translations(self, data):
        """The uniform translations every rotation keeps (``(1/|G|) sum_g tr Q_g``): 3 for P1, 0 with an inversion."""
        rot = data["rot"]
        if len(rot) == 0:
            return 3
        return max(int(round(float(np.trace(rot, axis1=1, axis2=2).sum()) / len(rot))), 0)

    def kept(self, atoms, data) -> Optional[bool]:
        """Whether the operations bound from the starting structure still map ``atoms`` (the end of a run) within
        ``symprec``, in its own cell; ``None`` without the fractional operations (a ``bind`` replaced from outside)."""
        if "W" not in data:
            return None
        perm, _ = _atom_maps(atoms.cell.array, atoms.positions, atoms.numbers, data["W"], data["w"], self.symprec)
        return perm is not None and bool(np.array_equal(perm, data["perm"]))

    @classmethod
    def pack(cls, entries, ctx):
        dev, f64, i64 = ctx.device, torch.float64, torch.int64
        rot, image, first, op, atom, moves, osys, cell_sys, ops = [], [], [], [], [], [], [], [], []
        base = 0
        for c, d, off, j in entries:
            g, n = d["perm"].shape
            rot.append(d["rot"])
            image.append(d["perm"].T.reshape(-1) + off)  # operation g takes atom perm[g, i] to atom i
            first.append(np.full(n, g))
            op.append(np.full(n, base))
            atom.append(np.arange(n) + off)
            moves.append(np.full(n, c.adjust_positions))
            osys.append(np.full(g, j))
            if c.adjust_cell:
                cell_sys.append(np.full(1, j))
                ops.append(np.array([[base, base + g]]))
            base += g
        first = np.concatenate([[0], np.cumsum(np.concatenate(first))])
        return _PackedSymmetry(_cat(rot, f64, dev, (0, 3, 3)), _cat(image, i64, dev), _cat([first], i64, dev),
                               _cat(op, i64, dev), _cat(atom, i64, dev), _cat(moves, i64, dev), _cat(osys, i64, dev),
                               _cat(cell_sys, i64, dev), _cat(ops, i64, dev, (0, 2)))


class _PackedSymmetry(_Packed):
    """The averages over the operations, as one loop on the CPU and one kernel on CUDA (``cpp/include/turbomace/
    symmetry_average.hpp``), or as tensor operations on HIP and Metal."""

    DISPLACEMENTS, FORCES, POSITIONS = range(3)  # SymmetryField

    def __init__(self, rot, image, first, op, atom, moves, osys, cell_sys, ops, native=True):
        self.rot, self.image, self.first, self.op, self.atom, self.moves = rot, image, first, op, atom, moves
        self.osys, self.cell_sys, self.ops = osys, cell_sys, ops
        self.args = None
        if native and (rot.device.type == "cpu" or (rot.is_cuda and torch.version.hip is None
                                                    and hasattr(_core, "_symmetry_mean_cuda"))):
            a = self.args = _core.SymmetryArgs()
            a.n_atoms, a.n_systems = len(atom), len(cell_sys)
            for name, t in dict(atom=atom, first=first, image=image, op=op, rotation=rot, moves=moves,
                                system=cell_sys, ops=ops).items():
                setattr(a, name, t.data_ptr())
            self.scratch = rot.new_empty((len(atom), 3))
        self.graph_safe = self.args is not None
        if self.args is None:
            count = first[1:] - first[:-1]
            self.dst = torch.repeat_interleave(atom, count)
            self.opi = torch.arange(len(image), device=image.device) - torch.repeat_interleave(first[:-1] - op, count)
            self.wgt = torch.repeat_interleave(1.0 / count.to(rot.dtype), count)
            self.osum = torch.zeros(int(osys.max()) + 1 if len(osys) else 0, dtype=rot.dtype,
                                    device=rot.device).index_add_(0, osys, rot.new_ones(len(osys)))

    def without_native(self):
        return _PackedSymmetry(self.rot, self.image, self.first, self.op, self.atom, self.moves, self.osys, self.cell_sys,
                               self.ops, native=False)

    def _mean(self, field, u, x=None, w=None):
        """Take the average of ``u`` in place, natively. ``False`` where the tensor operations have to."""
        arrays = [t for t in (u, x, w) if t is not None]
        if self.args is None or not all(t.dtype == torch.float64 and t.is_contiguous() for t in arrays):
            return False
        a = self.args
        a.weight = 0 if w is None else w.data_ptr()
        at = 0 if x is None else x.data_ptr(), u.data_ptr(), self.scratch.data_ptr()
        if u.is_cuda:
            with torch.cuda.device(u.device):
                _core._symmetry_mean_cuda(a, field, *at, torch.cuda.current_stream().cuda_stream)
        else:
            _core._symmetry_mean_host(a, field, *at)
        return True

    def _average(self, u):
        # Q^T u in rows is u @ Q
        return self._add("atoms", torch.zeros_like(u), self.dst,
                         torch.einsum("kb,kba->ka", u[self.image], self.rot[self.opi]) * self.wgt[:, None])

    def project(self, ctx, u, pos):
        if not self._mean(self.DISPLACEMENTS, u):
            u[self.atom] = self._average(u)[self.atom]

    def project_forces(self, ctx, forces, pos):
        if not self._mean(self.FORCES, forces, w=ctx.w):
            super().project_forces(ctx, forces, pos)

    def adjust_positions(self, ctx, x_old, x_new):
        if not self._mean(self.POSITIONS, x_new, x_old):
            moved = x_old + self._average(x_new - x_old)
            mask = torch.zeros(len(x_new), dtype=torch.bool, device=x_new.device)
            mask[self.atom] = self.moves != 0
            x_new.copy_(torch.where(mask[:, None], moved, x_new))

    def axes_invariant(self, ctx, e, mask, tol=1e-6):
        """Per system ``(S,)`` bool: whether every operation maps each cell axis selected by ``mask`` (three bools)
        onto a selected axis, up to sign. ``e`` ``(S, 3, 3)`` holds the unit vectors of the axes (rows). Then the
        strain subspace spanned by ``e_c e_c^T`` (``c`` selected) is invariant under ``Q^T . Q``, so the group average
        of a deformation inside it is the deformation itself (:class:`turbomace.md.MaskedMTK` keeps its state)."""
        es = e[self.osys]
        # |e_c . Q e_k| = 1 iff Q maps axis k onto +-axis c (the axes in question are orthonormal)
        hit = (torch.einsum("gci,gij,gkj->gck", es, self.rot, es).abs() - 1.0).abs() < tol
        sel = torch.as_tensor(mask, dtype=torch.bool, device=e.device)
        ok = (hit & sel[None, None, :]).any(-1)[:, sel].all(-1)  # every selected c is reached from a selected k
        bad = torch.zeros(e.shape[0], dtype=torch.int64, device=e.device).index_add_(0, self.osys, (~ok).to(torch.int64))
        return bad == 0

    def cell(self, ctx, g):
        if not len(self.cell_sys):
            return g
        out = g.clone(memory_format=torch.contiguous_format)
        if self.args is not None and g.dtype == torch.float64:
            if g.is_cuda:
                with torch.cuda.device(g.device):
                    _core._symmetry_cells_cuda(self.args, out.data_ptr(), torch.cuda.current_stream().cuda_stream)
            else:
                _core._symmetry_cells_host(self.args, out.data_ptr())
            return out
        q = self.rot
        avg = self._add("cells", torch.zeros_like(g), self.osys, q.transpose(1, 2) @ g[self.osys] @ q)
        out[self.cell_sys] = avg[self.cell_sys] / self.osum[self.cell_sys][:, None, None]
        return out


# ---------------------------------------------------------------- symmetrising a structure, space-group numbers

def symmetrize(atoms, symprec=0.01, angle_tolerance=None, rotations=None, translations=None):
    """A copy of ``atoms`` moved onto the exact symmetric structure of its space-group operations.

    The operations are found within ``symprec`` (and ``angle_tolerance``, as in :class:`FixSymmetry`) or given as
    fractional ``rotations`` / ``translations``. For an incomplete set from the search, this function can
    restore missing products that map atoms within ``1.25 * symprec`` if a majority passed the original
    tolerance and the larger set forms a group. The lattice gets the group-averaged metric
    ``G' = (1/|G|) sum_g W^T G W`` (``G = A A^T``); of the lattices with that metric the one nearest the input is taken
    (orthogonal Procrustes), so the cell keeps its orientation. Each atom then moves to the average of the images that
    land on it (the Reynolds average of the configuration), with fractional coordinates kept through the cell change.
    Run it before a relaxation or MD with :class:`FixSymmetry`, which otherwise keeps a nearly symmetric structure's
    asymmetric part. Nothing calls it implicitly.
    """
    if not np.asarray(atoms.pbc, dtype=bool).all():
        raise ValueError("symmetrize needs a structure periodic in all three directions")
    if (rotations is None) != (translations is None):
        raise ValueError("rotations and translations go together (both or neither)")
    _, _, perm, w_rot, w_trans = _operations(atoms, symprec, angle_tolerance, rotations, translations, complete=True)
    a = np.asarray(atoms.cell.array, dtype=np.float64)
    w = w_rot.astype(np.float64)
    a_new = _symmetric_cell(a, w_rot)
    frac = np.asarray(atoms.positions, dtype=np.float64) @ np.linalg.inv(a)
    w_trans = np.asarray(w_trans, dtype=np.float64).copy()
    # Reynolds average of the positions. Refine any rounding in supplied translations until the
    # operations map the structure onto itself to machine precision.
    for _ in range(200):
        shift = np.zeros_like(frac)
        for g in range(len(w)):
            d = frac @ w[g].T + w_trans[g] - frac[perm[g]]
            shift[perm[g]] += d - np.round(d)
        frac = frac + shift / max(len(w), 1)
        worst = 0.0
        for g in range(len(w)):
            d = frac[perm[g]] - frac @ w[g].T - w_trans[g]
            d -= np.round(d)
            w_trans[g] += d.mean(0)
            worst = max(worst, float(np.abs((d - d.mean(0)) @ a_new).max()) if len(d) else 0.0)
        if worst < 1e-12:
            break
    out = atoms.copy()
    out.set_cell(a_new, scale_atoms=False)
    out.positions = frac @ a_new
    return out


def space_group(atoms, symprec=0.01, angle_tolerance=None):
    """``(number, Hermann-Mauguin symbol)`` of the space group of ``atoms``, from moyopy (an optional dependency:
    ``pip install moyopy``, or the ``symmetry`` extra of turbomace)."""
    try:
        import moyopy
    except ImportError:
        raise ImportError("space_group needs moyopy: pip install moyopy (or turbomace[symmetry])") from None
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    frac = np.asarray(atoms.get_scaled_positions(wrap=False), dtype=np.float64)
    ds = moyopy.MoyoDataset(moyopy.Cell(cell.tolist(), frac.tolist(), [int(z) for z in atoms.numbers]),
                            symprec=float(symprec), angle_tolerance=None if angle_tolerance is None
                            else float(np.radians(angle_tolerance)))
    number = int(ds.number)
    try:
        symbol = moyopy.HallSymbolEntry(hall_number=ds.hall_number).hm_short
    except Exception:  # older moyopy: the number only
        symbol = None
    return number, symbol


def annotate(results, structures, bound):
    """Set ``symmetry_kept`` and ``space_group_start`` / ``space_group_end`` on the results of structures that ran
    with a :class:`FixSymmetry` (others keep ``None``). The space groups need moyopy and stay ``None`` without it
    (or, with a warning, when moyopy fails on a structure)."""
    todo = [(r, at, [(c, d) for c, d in cons if isinstance(c, FixSymmetry)])
            for r, at, cons in zip(results, structures, bound)]
    todo = [(r, at, sym) for r, at, sym in todo if r is not None and sym]
    if not todo:
        return
    try:
        import moyopy  # noqa: F401
        have_moyo = True
    except ImportError:
        have_moyo = False
    for r, at, sym in todo:
        c = sym[0][0]
        if not r.failed:
            kept = [ci.kept(r.atoms, di) for ci, di in sym]
            r.symmetry_kept = None if any(k is None for k in kept) else all(kept)
        if have_moyo:
            tol, ang = c.symprec, getattr(c, "angle_tolerance", None)
            try:
                r.space_group_start = space_group(at, tol, ang)
                if not r.failed:
                    r.space_group_end = space_group(r.atoms, tol, ang)
            except Exception as exc:  # the run's results matter more than the label
                import warnings

                warnings.warn(f"space_group: moyopy failed ({exc}); space_group_start/end left None",
                              RuntimeWarning, stacklevel=3)
