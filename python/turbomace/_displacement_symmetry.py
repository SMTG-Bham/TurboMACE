"""Symmetry of finite displacements: which ones to evaluate, and the raw forces of the others.

An operation ``x -> Q x + t`` that maps a molecule or a crystal (including its supercell lattice) onto itself
turns one displaced structure into another and carries its forces along: if atom ``k`` lands on atom ``p(k)``, then
``F'[p(k)] = Q F[k]``. Only displacements that no operation relates need evaluating.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations

import numpy as np

_MIN_SPREAD = 1 / 8  # smallest accepted eigenvalue of the mean d d^T over the directions an atom's forces are known for


def displacement_name(site, axis, sign, step=1):
    """ASE's name for moving atom ``site`` along Cartesian ``axis`` by ``step * sign * delta``."""
    return f"{site}{'xyz'[axis]}" + ("-" if sign < 0 else "+") * step


def _atom_classes(atoms, model):
    """One integer per atom, equal for atoms that an operation may exchange: same species and same per-atom inputs of
    ``model``. ``None`` if an external field or a vector on the atoms picks out a direction, or an array cannot be
    compared."""
    field = atoms.info.get("external_field")
    if field is not None and np.any(np.asarray(field, dtype=float)):
        return None
    from .embedding import _per_atom_parts

    program = getattr(model, "program", None)
    if program is not None:
        spec = program.meta.get("embedding") or {"features": ()}
        inputs = [part for f in spec["features"] if f["per"] != "graph" for part in _per_atom_parts(f, [atoms])]
    else:  # a potential of the user's own may read any array
        inputs = [v for k, v in atoms.arrays.items() if k not in ("numbers", "positions", "masses", "momenta")]
    classes = np.unique(atoms.numbers, return_inverse=True)[1].reshape(-1)
    for values in inputs:
        values = np.asarray(values).reshape(len(atoms), -1)
        if values.dtype.hasobject:
            return None
        if program is None and values.shape[1] > 1 and values.dtype.kind in "biufc" and values.any():
            # Perhaps a vector or a tensor, such as a magnetic moment. An operation has to turn it with the crystal,
            # so equal values on two atoms do not make them equivalent.
            return None
        inverse = np.unique(values, axis=0, return_inverse=True)[1].reshape(-1)
        classes = np.unique(np.stack([classes, inverse], 1), axis=0, return_inverse=True)[1].reshape(-1)
    return classes


@dataclass(frozen=True)
class CrystalOperations:
    """Operations that map a structure onto itself: ``rotations`` (G, 3, 3) are Cartesian and ``integer`` the same in
    fractional coordinates; ``perm[g, i]`` is the atom that ``g`` carries atom ``i`` onto, up to the lattice
    translation ``offsets[g, i]``. For isolated molecules there are no lattice images to transform, so
    ``integer`` is the identity and ``offsets`` zero. Directions closer than ``near`` count as the same."""

    rotations: np.ndarray
    integer: np.ndarray
    perm: np.ndarray
    offsets: np.ndarray
    near: float

    def keeping(self, matrix):
        """The operations that also map the supercell lattice ``matrix`` (rows in input-cell vectors) onto itself."""
        matrix = np.asarray(matrix, dtype=np.int64)
        inside = np.linalg.solve(matrix.T.astype(float), self.integer @ matrix.T)  # in the supercell's coordinates
        keep = np.abs(inside - np.rint(inside)).max(axis=(1, 2)) < 1e-6
        return CrystalOperations(self.rotations[keep], self.integer[keep], self.perm[keep], self.offsets[keep], self.near)

    def distinct(self):
        """For each set of equivalent atoms: its atoms, the operations that leave the first of them in place, and the
        displacements ``(axis, sign)`` of that atom to evaluate."""
        owned = np.zeros(self.perm.shape[1], dtype=bool)
        for site in range(len(owned)):
            if owned[site]:
                continue
            images = np.unique(self.perm[:, site])
            images = images[~owned[images]]
            owned[images] = True
            stabiliser = np.flatnonzero(self.perm[:, site] == site)
            yield images, stabiliser, _axes(self.rotations[stabiliser], self.near)


def crystal_operations(atoms, *, model=None, symprec=1e-5):
    """The :class:`CrystalOperations` of a fully periodic cell, or ``None`` when an input of ``model`` breaks them.

    Every atom must land within ``symprec`` Angstrom of one of its species with the same per-atom inputs.
    """
    from .constraints.symmetry import _cart_ops, _search

    classes = _atom_classes(atoms, model)
    if classes is None:
        return None
    cell = np.asarray(atoms.cell.array, dtype=float)
    try:
        integer, shift, perm = _search(cell, atoms.positions, classes, symprec, None)
    except ValueError:  # a cell too thin or too skewed to search
        return None
    rotations, _ = _cart_ops(cell, integer, shift)
    frac = atoms.positions @ np.linalg.inv(cell)
    offsets = np.rint(np.einsum("gab,ib->gia", integer, frac) + shift[:, None] - frac[perm]).astype(np.int64)
    # a lattice that is symmetric only within symprec turns the axes by about symprec / length
    near = 1e-6 + 2 * symprec / np.linalg.norm(cell, axis=1).min()
    return CrystalOperations(rotations, integer, perm, offsets, near)


def _molecular_rotations(x, classes, symprec):
    """Candidate Cartesian isometries of a centred molecule.

    Two non-collinear radii and their images determine an orthogonal map
    up to the sign of the plane normal. Choose long, well-separated radii.
    """
    lengths = np.linalg.norm(x, axis=1)
    a = lengths.argmax()
    axis = x[a] / lengths[a]
    heights = np.linalg.norm(np.cross(axis, x), axis=1)
    b = heights.argmax()
    if heights[b] <= symprec:
        # A finite subset of the axial group suffices for a linear
        # molecule. Quarter turns relate its two transverse directions.
        axial = np.outer(axis, axis)
        transverse = np.eye(3) - axial
        turn = np.cross(axis, np.eye(3))
        for along in (axial, -axial):
            for across in (transverse, turn, -transverse, -turn):
                yield along + across
        return

    def frame(i, j):
        u = x[i] / lengths[i]
        w = np.cross(u, x[j])
        w /= np.linalg.norm(w)
        return np.stack([u, np.cross(w, u), w])

    def images(index):
        return (classes == classes[index]) & (np.abs(lengths - lengths[index]) <= symprec)

    source = frame(a, b)
    second = images(b)
    distance = np.linalg.norm(x[a] - x[b])
    for i in np.flatnonzero(images(a)):
        if lengths[i] <= symprec:
            continue
        separation = np.linalg.norm(x - x[i], axis=1)
        for j in np.flatnonzero(second & (np.abs(separation - distance) <= 2 * symprec)):
            if np.linalg.norm(np.cross(x[i] / lengths[i], x[j])) <= symprec:
                continue
            target = frame(i, j)
            yield target.T @ source
            target[2] *= -1
            yield target.T @ source


def molecule_operations(atoms, *, model=None, symprec=1e-5):
    """Point operations for an isolated molecule. There are no lattice shifts.

    Retain a map only if every site lands on a matching site. Refuse
    ambiguous neighbours and the open polar convention of issue #386.
    """
    if atoms.pbc.any() or len(atoms) < 2 or getattr(model, "is_polar", False):
        return None
    classes = _atom_classes(atoms, model)
    if classes is None:
        return None
    from scipy.spatial import cKDTree

    x = atoms.positions - atoms.positions.mean(0)
    tree = cKDTree(x)
    # Disjoint tolerance balls make a nearest match unique. Since the
    # transformation is orthogonal, no two sites can share a target.
    if tree.query(x, k=2)[0][:, 1].min() <= 2 * symprec:
        return None
    rotations, perms = [np.eye(3)], [np.arange(len(x))]
    for q in _molecular_rotations(x, classes, symprec):
        if np.max(np.abs(q - np.eye(3))) < 1e-12:
            continue
        d, perm = tree.query(x @ q.T)
        if d.max() <= symprec and np.array_equal(classes[perm], classes):
            rotations.append(q)
            perms.append(perm)
    if len(rotations) == 1:
        return None
    integer = np.broadcast_to(np.eye(3, dtype=np.int64), (len(rotations), 3, 3))
    offsets = np.broadcast_to(np.int64(0), (len(rotations), len(x), 3))
    return CrystalOperations(np.asarray(rotations), integer, np.asarray(perms), offsets, near=1e-7)


def _axes(site_rotations, near):
    """The Cartesian axes to displace an atom along so that its site rotations supply every other direction, with the
    fewest evaluations: one for an axis that a rotation reverses, two otherwise."""
    identity = np.eye(3)
    cost = [1 if (np.linalg.norm(site_rotations[:, :, i] + identity[i], axis=1) <= near).any() else 2
            for i in range(3)]
    ranked = []
    for size in (1, 2, 3):
        for axes in combinations(range(3), size):
            d = site_rotations[:, :, axes].transpose(0, 2, 1).reshape(-1, 3)
            spread = np.linalg.eigvalsh(d.T @ d)[0] / len(d)
            if spread >= _MIN_SPREAD:
                ranked.append((sum(cost[i] for i in axes), -round(spread, 6), axes))
    axes = min(ranked)[-1]
    return [(i, sign) for i in axes for sign in ((1,) if cost[i] == 1 else (-1, 1))]


class DisplacementSymmetry:
    """The distinct ``+-delta`` displacements of a molecule or a crystal in one supercell.

    ``computed`` lists the displacements ``(site, axis, sign)`` to evaluate, in the order of the full set of six per
    atom. :meth:`forces` gives the raw forces of any displacement from those. Where one operation maps an evaluated
    displacement onto the requested one, the two calculations agree to rounding. Where the crystal only offers rotated
    directions (y from x under a threefold axis), the central difference is combined from those, which agrees up to the
    error of the requested finite difference. A four-point stencil combines both radii separately.

    Built by :func:`displacement_symmetry` from operations that also keep the supercell lattice. ``basis`` and
    ``shifts`` give each supercell atom's input-cell atom and lattice translation, ``sites`` the supercell index of the
    atom that is displaced for each input-cell atom.
    """

    def __init__(self, operations, matrix, basis, shifts, sites):
        self.rotations, self.integer = operations.rotations, operations.integer
        self.perm, self.offsets = operations.perm, operations.offsets
        self.basis, self.shifts, self.sites = basis, shifts, sites
        # two lattice translations are the same supercell image when they agree modulo the rows of ``matrix``
        self._size = abs(int(round(np.linalg.det(matrix))))
        self._inverse = np.rint(np.linalg.inv(matrix) * self._size).astype(np.int64)
        codes = self._codes(basis, shifts)
        self._order = np.argsort(codes)
        self._sorted = codes[self._order]
        self._copies, self._sums, self._computed = {}, {}, set()
        for images, stabiliser, sources in operations.distinct():
            source = int(images[0])
            self._computed.update((source, i, sign) for i, sign in sources)
            for site in images.tolist():
                self._derive(site, source, stabiliser, sources, operations.near)
        self.computed = sorted(self._computed)

    def _derive(self, site, source, stabiliser, sources, near):
        """Record how the six displacements of ``site`` follow from those evaluated at ``source``: through each
        operation ``h`` that keeps ``source`` in place, then one ``g`` that carries it onto ``site``."""
        if site == source:
            distance = np.abs(self.rotations[stabiliser] - np.eye(3)).sum(axis=(1, 2))
            g = int(stabiliser[distance.argmin()])
        else:
            g = int(np.flatnonzero(self.perm[:, source] == site)[0])
        columns = self.rotations[g] @ self.rotations[stabiliser]
        for axis in range(3):
            target = np.eye(3)[axis]
            copies = {}
            for sign in (-1, 1):
                for i, s in sources:
                    hit = np.flatnonzero(np.linalg.norm(s * columns[:, :, i] - sign * target, axis=1) <= near)
                    if len(hit):
                        copies[site, axis, sign] = (g, int(stabiliser[hit[0]])), (source, i, s)
                        break
            # A copy keeps the response of second order in delta, which cancels only between two copies
            if len(copies) == 2:
                self._copies.update(copies)
                continue
            directions, terms = [], []
            for h, q in zip(stabiliser.tolist(), columns):
                for i in sorted({i for i, _ in sources}):
                    d = q[:, i]
                    # the odd response to -d is minus that to d: one of each such pair is enough
                    if not any(min(np.linalg.norm(d - e), np.linalg.norm(d + e)) <= near for e in directions):
                        directions.append(d)
                        terms.append(((g, h), source, i))
            d = np.array(directions)
            weights = d @ np.linalg.solve(d.T @ d, target)  # the shortest weights with sum(w d) = target
            self._sums[site, axis] = [(w, *t) for w, t in zip(weights.tolist(), terms) if abs(w) > 1e-12]

    def _codes(self, basis, shifts):
        k = (shifts @ self._inverse) % self._size
        return ((k[:, 0] * self._size + k[:, 1]) * self._size + k[:, 2]) * self.perm.shape[1] + basis

    def _carry(self, operations, site, values):
        """Per-atom vectors ``values`` after operation ``h`` and then ``g`` of ``operations = (g, h)``, translated so
        that the displaced atom of ``site`` lands on the one that is displaced for its image."""
        g, h = operations
        perm = self.perm[g][self.perm[h]]
        offsets = self.offsets[h] @ self.integer[g].T + self.offsets[g][self.perm[h]]
        shifts = self.shifts @ (self.integer[g] @ self.integer[h]).T + offsets[self.basis]
        shifts += self.shifts[self.sites[perm[site]]] - shifts[self.sites[site]]
        codes = self._codes(perm[self.basis], shifts)
        out = np.empty_like(values)
        out[self._order[np.searchsorted(self._sorted, codes)]] = values @ (self.rotations[g] @ self.rotations[h]).T
        return out

    def forces(self, displacement, equilibrium, evaluated):
        """Raw forces of ``displacement`` (site, axis, sign), an array of the supercell's shape.

        ``equilibrium`` holds the forces of the undisplaced supercell and ``evaluated(d)`` returns those of an
        evaluated displacement. Only the difference between the two is rotated: a residual force that is not quite
        symmetric then does not enter the force constants divided by ``2 delta``.
        """
        if displacement in self._computed:
            return evaluated(displacement)
        if displacement in self._copies:
            operations, source = self._copies[displacement]
            return equilibrium + self._carry(operations, source[0], evaluated(source) - equilibrium)
        site, axis, sign = displacement
        odd, total = {}, np.zeros_like(equilibrium)
        for weight, operations, source, i in self._sums[site, axis]:
            if (source, i) not in odd:
                plus, minus = (self.forces((source, i, s), equilibrium, evaluated) for s in (1, -1))
                odd[source, i] = (plus - minus) / 2
            total += weight * self._carry(operations, source, odd[source, i])
        return equilibrium + sign * total


def displacement_symmetry(operations, matrix, basis, shifts, sites):
    """The :class:`DisplacementSymmetry` of a crystal's :class:`CrystalOperations` (or ``None``) in the supercell
    ``matrix`` (rows in input-cell vectors), or ``None`` when it saves nothing."""
    if operations is None or displacement_count(operations, matrix, len(sites)) == 6 * len(sites):
        return None
    return DisplacementSymmetry(operations.keeping(matrix), np.asarray(matrix, dtype=np.int64), np.asarray(basis),
                                np.asarray(shifts), np.asarray(sites))


def displacement_count(operations, matrix, natoms):
    """How many displacements the supercell ``matrix`` of a crystal with ``natoms`` atoms needs: six per atom unless
    its :class:`CrystalOperations` relate them."""
    if operations is None:
        return 6 * natoms
    return sum(len(sources) for _, _, sources in operations.keeping(matrix).distinct())


def repeated_cell(natoms, repeats):
    """``(matrix, basis, shifts, sites)`` of ``atoms.repeat(repeats)`` with the first cell's atoms displaced."""
    cells = np.stack(np.meshgrid(*[np.arange(r) for r in repeats], indexing="ij"), -1).reshape(-1, 3)
    return (np.diag(repeats), np.tile(np.arange(natoms), len(cells)), np.repeat(cells, natoms, axis=0),
            np.arange(natoms))


class SymmetricForces(Mapping):
    """ASE's read-only force cache of all displacements: ``cache`` holds the evaluated ones (and ``"eq"``), the others
    are rebuilt from ``symmetry`` when they are read."""

    writable = False

    def __init__(self, cache, symmetry, nfree=2):
        self._cache, self._symmetry = cache, symmetry
        self.directory = cache.directory
        self._names = {displacement_name(site, axis, sign, step): ((site, axis, sign), step)
                       for site in range(symmetry.perm.shape[1]) for axis in range(3) for sign in (-1, 1)
                       for step in range(1, nfree // 2 + 1)}

    def __getitem__(self, name):
        if name not in self._names or name in self._cache:
            return self._cache[name]
        direction, step = self._names[name]
        return {"forces": self._symmetry.forces(direction, self._cache["eq"]["forces"],
                                                lambda d: self._cache[displacement_name(*d, step)]["forces"])}

    def __iter__(self):
        return iter([*(k for k in self._cache if k not in self._names), *self._names])

    def __len__(self):
        return len(set(self._cache) | set(self._names))
