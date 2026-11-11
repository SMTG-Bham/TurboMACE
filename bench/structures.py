"""Deterministic structures shared by benchmark protocols."""

import numpy as np


def perovskite(n: int, seed: int = 0):
    from ase import Atoms
    a = 3.905
    unit = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                 cell=np.eye(3) * a, pbc=True)
    at = unit * (n, n, n)
    at.rattle(0.02, seed=seed)
    return at

