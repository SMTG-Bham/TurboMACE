"""Bonds to hydrogen (#42): the pairs that :class:`FixBondLengths` constrains and that hydrogen mass repartitioning
(:func:`turbomace.md.repartition_masses`) moves mass along.

Each hydrogen is bonded to its nearest non-hydrogen atom within ``scale * (r_H + r_X)`` (ASE covalent radii;
minimum-image distances in periodic directions). Hydrogens without such a neighbour (H2, isolated H atoms) have none.
A hydrogen with several such neighbours (bridging hydrogens as in B2H6, metal hydrides, H on a metal surface) is
paired with the nearest one, with a warning: the pair is then a modelling choice, not a covalent X-H bond.
"""

from __future__ import annotations

import warnings

import numpy as np


def hydrogen_bonds(atoms, scale: float = 1.2):
    """Pairs ``(x, h)`` of each hydrogen ``h`` and the heavy atom ``x`` it is bonded to, sorted by ``h``.

    Parameters
    ----------
    atoms : ase.Atoms
        The structure (positions, cell and periodicity are used; it is not modified).
    scale : float
        Bond cutoff as a multiple of the sum of the covalent radii (default 1.2).

    Use them as rigid bonds with ``FixBondLengths(hydrogen_bonds(atoms))`` (SHAKE/RATTLE in MD), typically together
    with :func:`turbomace.md.repartition_masses`, to run larger time steps.
    """
    from ase.data import covalent_radii
    from ase.neighborlist import neighbor_list

    if not (np.isfinite(scale) and scale > 0):
        raise ValueError("scale must be a positive number")
    numbers = np.asarray(atoms.numbers)
    if len(numbers) == 0 or not (numbers == 1).any():
        return []
    radii = scale * covalent_radii[numbers]
    i, j, d = neighbor_list("ijd", atoms, radii.tolist(), self_interaction=False)
    keep = (numbers[i] == 1) & (numbers[j] != 1)
    i, j, d = i[keep], j[keep], d[keep]
    if len(i) == 0:
        return []
    # per hydrogen the nearest heavy neighbour, ties to the first listed (as argmin): sort by (h, d, listing order)
    order = np.lexsort((np.arange(len(i)), d, i))
    i, j = i[order], j[order]
    first = np.ones(len(i), dtype=bool)
    first[1:] = i[1:] != i[:-1]
    many = np.unique(i[~first])
    if len(many):
        warnings.warn(f"{len(many)} hydrogen(s) have more than one non-hydrogen atom within the bond cutoff "
                      f"(atoms {many[:5].tolist()}{' ...' if len(many) > 5 else ''}): each is paired with the nearest "
                      "one (bridging hydrogens, hydrides and H on metals have no single X-H bond); check the pairs "
                      "or pass your own to FixBondLengths", stacklevel=2)
    return [(int(x), int(h)) for x, h in zip(j[first], i[first])]
