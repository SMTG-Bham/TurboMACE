"""Deterministic structures shared by benchmark protocols."""

import numpy as np

from bench.suite import perovskite  # noqa: F401  (rattled SrTiO3 supercells; defined in the suite's worker file)


def mgo(reps, count, seed=0, rng_seed=None):
    """``count`` rattled rocksalt MgO cells (a = 4.21 A) repeated ``reps``, each with a random 2% cell strain.

    The strains come from one generator seeded with ``rng_seed`` (default ``seed``), the rattle of cell ``i`` from
    ``seed + i``.
    """
    from ase.build import bulk

    rng = np.random.default_rng(seed if rng_seed is None else rng_seed)
    out = []
    for i in range(count):
        at = bulk("MgO", "rocksalt", a=4.21, cubic=True) * reps
        at.set_cell(at.cell @ (np.eye(3) + rng.normal(scale=0.02, size=(3, 3))), scale_atoms=True)
        at.rattle(0.05, seed=seed + i)
        out.append(at)
    return out
