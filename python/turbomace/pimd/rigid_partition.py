"""External modes of a free gas-phase instanton and its reactant fragments."""

import numpy as np

from .._rigid import external_modes

__all__ = ["check_external", "external_modes", "fragment_indices"]


def fragment_indices(fragments, n):
    """Check a partition of all atoms into at least two reactants."""
    if fragments is None:
        raise ValueError("reactant='fragments' needs a partition of the reactant atom indices")
    groups = [np.asarray(g) for g in fragments]
    if (len(groups) < 2 or any(g.ndim != 1 or not len(g) or g.dtype.kind not in "iu" for g in groups)
            or not np.array_equal(np.sort(np.concatenate(groups)), np.arange(n))):
        raise ValueError("fragments must partition every atom exactly once into at least two nonempty groups")
    return groups


def check_external(H, mvec, basis, force, label):
    """The declared free translations/rotations must be potential symmetries at a stationary geometry."""
    D = H / np.sqrt(np.outer(mvec, mvec))
    if np.abs(force).max() > 1e-5 or np.linalg.norm(D @ basis) > 1e-5 * max(1., np.linalg.norm(D)):
        raise ValueError(f"{label} must be stationary with independently free translations and rotations")
