"""Rigid surface grids under point operations and independent block translations."""

from functools import lru_cache
from itertools import product

import numpy as np


@lru_cache(maxsize=1)
def _planar():
    """Small unimodular actions on a two-dimensional lattice, including triangular nets."""
    w = np.asarray(list(product((-1, 0, 1), repeat=4))).reshape(-1, 2, 2)
    return w[np.abs(np.linalg.det(w)).round() == 1]


def _actions(plane, normal, cell, inverse, tol):
    # The first two rows span the requested sampling period. Fix the normal,
    # and reject maps that fail to preserve distances or the periodic lattice.
    w = _planar()
    frame = np.vstack((plane, normal))
    full = np.broadcast_to(np.eye(3), (len(w), 3, 3)).copy()
    full[:, :2, :2] = w
    q = np.linalg.inv(frame) @ full @ frame
    orthogonal = np.max(np.abs(q @ q.transpose(0, 2, 1) - np.eye(3)), axis=(1, 2)) <= 1.e-11
    w, q = w[orthogonal], q[orthogonal]
    lattice = cell @ q
    integer = np.rint(lattice @ inverse)
    valid = ((np.abs(np.linalg.det(integer)).round() == 1)
             & (np.linalg.norm(lattice - integer @ cell, axis=2).max(axis=1) <= min(tol, 1.e-10)))
    return w[valid], q[valid]


def _maps(original, candidates, classes, cell, inverse, tol):
    """Verify actual positions modulo the periodic cell with a bijective class match."""
    # Sort within each class to propose a permutation. The coarse keys may
    # miss a symmetry at a bin boundary. Only actual distances can accept it.
    x = np.concatenate((original[None], candidates))
    x -= np.floor(x @ inverse + 1.e-6) @ cell
    key = x.round(6)
    order = np.lexsort((key[..., 2], key[..., 1], key[..., 0], np.broadcast_to(classes, x.shape[:-1])))
    aligned = np.take_along_axis(x, order[..., None], axis=1)
    return np.linalg.norm(aligned[1:] - aligned[0], axis=2).max(axis=1) <= tol


def _periods(x, classes, moving, shape, plane, cell, inverse, tol):
    # Translating either block by one of its own periods leaves the
    # relative energy invariant. A period must be a whole grid step.
    periods = []
    for count, vector in zip(shape, plane):
        steps = np.array([i for i in range(1, count + 1) if count % i == 0])
        delta = (steps[:, None] / count) * vector
        found = np.zeros(len(steps), dtype=bool)
        for select in (moving, ~moving):
            part = x[select]
            found |= _maps(part, part + delta[:, None], classes[select], cell, inverse, tol)
        periods.append(steps[found][0] if found.any() else 0)
    return np.asarray(periods)


def representatives(model, atoms, ids, shape, axes, plane, normal, tol):
    """Return flat samples to evaluate and their inverse map, or None for the full grid."""
    from ase.constraints import FixAtoms

    from ._displacement_symmetry import _atom_classes

    moving = np.zeros(len(atoms), dtype=bool)
    moving[ids] = True
    if (not atoms.pbc[list(axes)].all()
            or any(type(c) is not FixAtoms or moving[c.index].any() for c in atoms.constraints)):
        return None
    classes = _atom_classes(atoms, model)
    if classes is None or not np.isfinite(atoms.positions).all():
        return None
    cell = atoms.cell.array[atoms.pbc]
    if np.linalg.matrix_rank(cell) != len(cell):
        return None
    inverse = np.linalg.pinv(cell)
    # Keep the first moving site as the centre. Additional symmetries
    # around other centres are optional, never needed for correctness.
    x = atoms.positions - atoms.positions[ids[0]]
    w, q = _actions(plane, normal, cell, inverse, tol)
    rotations = _maps(x, x @ q, 2 * classes + moving, cell, inverse, tol)
    periods = _periods(x, classes, moving, shape, plane, cell, inverse, tol)

    # Work with a common integer denominator n*m. Even on rectangular
    # grids a rotated site must land exactly on a sampled point.
    steps = np.asarray(shape[::-1])
    points = np.indices(shape).reshape(2, -1).T * steps
    source = np.arange(len(points))
    for action in w[rotations]:
        target, remainder = np.divmod(points @ action, steps)
        valid = ((remainder == 0) & ((periods > 0) | ((target >= 0) & (target < shape)))).all(axis=1)
        target %= np.where(periods > 0, periods, shape)
        np.minimum(source, target[:, 0] * shape[1] + target[:, 1], out=source, where=valid)
    chosen, inverse = np.unique(source, return_inverse=True)
    return (chosen, inverse.ravel()) if len(chosen) < len(source) else None
