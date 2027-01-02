"""Stress conventions shared by the drivers."""

from functools import lru_cache

import numpy as np


def voigt6(s):
    """The Voigt 6-vector ``[xx, yy, zz, yz, xz, xy]`` (ASE's order) of a host 3x3 stress, by plain indexing: the upper
    triangle is taken as it is, with no symmetrisation of the off-diagonal pairs."""
    return np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])


@lru_cache(maxsize=64)
def _volume(cell):
    """The volume of a cell, given as the bytes of its nine float64. In small systems the LAPACK call took as long as
    the rest of a call outside the engine, and most cells are those of the previous call."""
    return abs(float(np.linalg.det(np.frombuffer(cell, dtype=np.float64).reshape(3, 3))))


def stress_volume(cell, pbc, polar=False):
    """The volume a structure's virial is divided by for its stress, or 0 for no stress.

    Any cell with three vectors spanning a positive volume has a stress, ``virial / V_cell``: fully periodic
    structures and also vacuum-padded slabs, wires and molecules in a box. The virial is a sum over edge vectors,
    so this is invariant under a rigid shift of the atoms; along an open axis its components are virial terms, not
    a pressure the structure could hold. mace-torch divides by the volume its neighbour search extends along open
    axes instead. Polar models keep a stress only when periodic in all three directions."""
    vol = _volume(np.asarray(cell, dtype=np.float64).tobytes())
    if vol <= 1e-10 or (polar and not np.asarray(pbc, dtype=bool).all()):
        return 0.0
    return vol


def stress_volumes(cells, pbcs, polar=False):
    """:func:`stress_volume` of every structure, ``(S,)`` from cells ``(S, 3, 3)`` and periodicities ``(S, 3)``."""
    vol = np.abs(np.linalg.det(np.asarray(cells, dtype=np.float64).reshape(-1, 3, 3)))
    none = vol <= 1e-10
    if polar:
        none |= ~np.asarray(pbcs, dtype=bool).reshape(-1, 3).all(axis=1)
    return np.where(none, 0.0, vol)
