"""Shared checks of the constraint tests."""

import numpy as np


def bond_errors(pos, pairs, cell, bond):
    """Relative bond-length errors ``||r_ij| - bond| / bond`` of the ``pairs`` of a periodic frame (minimum image)."""
    p = np.asarray(pairs)
    r = pos[p[:, 0]] - pos[p[:, 1]]
    f = r @ np.linalg.inv(cell)
    r = (f - np.round(f)) @ cell
    return np.abs(np.linalg.norm(r, axis=1) - bond) / bond
