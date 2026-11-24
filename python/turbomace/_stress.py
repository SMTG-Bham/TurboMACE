"""Stress conventions shared by the drivers."""

import numpy as np


def voigt6(s):
    """The Voigt 6-vector ``[xx, yy, zz, yz, xz, xy]`` (ASE's order) of a host 3x3 stress, by plain indexing: the upper
    triangle is taken as it is, with no symmetrisation of the off-diagonal pairs."""
    return np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
