"""The structure shared by the domain-decomposition tests on a 2x2x2 grid of ranks."""

import numpy as np


def domain_structure():
    from ase import units
    from support.helpers import sample_structures

    a = sample_structures()[0] * (8, 8, 4)  # a near-cubic cell (about 28.6 A); 8 ranks: choose_grid gives 1x2x4, tests that need 2x2x2 pass it
    a.rattle(0.05, seed=3)
    rng = np.random.default_rng(7)
    m = a.get_masses()
    v = rng.normal(size=(len(a), 3)) * np.sqrt(units.kB * 1500.0 / m)[:, None]
    a.set_velocities(v - (m[:, None] * v).sum(0) / m.sum())
    return a
