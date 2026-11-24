"""Bonds to hydrogen (#42): the pairs that :class:`FixBondLengths` constrains and that hydrogen mass repartitioning
(:func:`turbomace.md.repartition_masses`) moves mass along.

Each hydrogen is bonded to its nearest non-hydrogen atom within ``scale * (r_H + r_X)`` (ASE covalent radii;
minimum-image distances in periodic directions). Hydrogens without such a neighbour (H2, isolated H atoms) have none.
A hydrogen with several such neighbours (bridging hydrogens as in B2H6, metal hydrides, H on a metal surface) is
paired with the nearest one, with a warning: the pair is then a modelling choice, not a covalent X-H bond.

Default equilibrium X-H lengths (:data:`XH_LENGTHS`, AMBER force field values) are available for rigid bonds without a
relaxed starting geometry (#514).
"""

from __future__ import annotations

import warnings

import numpy as np


#: Default equilibrium X-H bond lengths (Angstrom) by the element X, from the AMBER force field's bond parameters
#: (parm99 / ff99SB; Cornell et al., J. Am. Chem. Soc. 117, 5179 (1995); Wang, Cieplak and
#: Kollman, J. Comput. Chem. 21, 1049 (2000)): CT-HC and CT-H1 (sp3 carbon) 1.090, N-H (amide, amine and
#: ammonium nitrogen) 1.010, OH-HO (hydroxyl) 0.960, SH-HS (thiol) 1.336. One value per element: aromatic C-H
#: (CA-HA, 1.080) and water's O-H (OW-HW in TIP3P, 0.9572) are not told apart from the sp3 C-H and hydroxyl ones.
#: Elements not listed have no default: see ``missing`` of :func:`hydrogen_bond_lengths`.
XH_LENGTHS = {"C": 1.090, "N": 1.010, "O": 0.960, "S": 1.336}


def _length_table(lengths):
    """:data:`XH_LENGTHS` updated by ``lengths`` (element symbols or atomic numbers of X -> length in Angstrom),
    as an array indexed by atomic number (NaN where there is no length)."""
    from ase.data import atomic_numbers

    table = np.full(len(atomic_numbers) + 1, np.nan)
    for sym, v in XH_LENGTHS.items():
        table[atomic_numbers[sym]] = v
    for key, v in (lengths or {}).items():
        z = atomic_numbers[key] if isinstance(key, str) else int(key)
        if not (np.isfinite(v) and v > 0) or not 1 < z < len(table):
            raise ValueError(f"lengths: {key!r} -> {v!r} is not a heavy element with a positive length")
        table[z] = float(v)
    return table


def hydrogen_bond_lengths(atoms, pairs, lengths=None, missing: str = "error"):
    """Equilibrium lengths (Angstrom) of the X-H ``pairs`` ``(x, h)`` of ``atoms`` from the default table
    :data:`XH_LENGTHS` (AMBER force field values, see there), as an array for ``FixBondLengths(pairs, bondlengths=...)``.

    ``lengths`` maps elements of X (symbols or atomic numbers) to lengths and overrides the table (also for
    elements it does not list). For a pair whose X has no length, ``missing="error"`` (default) raises ``ValueError``
    naming the elements, and ``missing="current"`` takes the pair's length in ``atoms`` (minimum image), which is what
    ``FixBondLengths`` does without ``bondlengths``.
    """
    from ase.data import chemical_symbols

    if missing not in ("error", "current"):
        raise ValueError("missing must be 'error' or 'current'")
    table = _length_table(lengths)
    p = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    out = table[np.asarray(atoms.numbers)[p[:, 0]]]
    bad = np.isnan(out)
    if bad.any():
        if missing == "error":
            names = sorted({chemical_symbols[z] for z in np.asarray(atoms.numbers)[p[bad, 0]]})
            raise ValueError(f"no default X-H length for {', '.join(names)}: give lengths={{'{names[0]}': ...}} or "
                             "missing='current'")
        for k in np.flatnonzero(bad):
            out[k] = atoms.get_distance(int(p[k, 0]), int(p[k, 1]), mic=bool(np.any(atoms.pbc)))
    return out


def hydrogen_bonds(atoms, scale: float = 1.2, return_lengths: bool = False, lengths=None, missing: str = "error"):
    """Pairs ``(x, h)`` of each hydrogen ``h`` and the heavy atom ``x`` it is bonded to, sorted by ``h``.

    Parameters
    ----------
    atoms : ase.Atoms
        The structure (positions, cell and periodicity are used; it is not modified).
    scale : float
        Bond cutoff as a multiple of the sum of the covalent radii (default 1.2).
    return_lengths : bool
        Return ``(pairs, bondlengths)`` instead, the bond lengths being the tabulated equilibrium X-H lengths
        (:data:`XH_LENGTHS`, AMBER values: C 1.090, N 1.010, O 0.960, S 1.336 A) so that
        ``FixBondLengths(*hydrogen_bonds(atoms, return_lengths=True))`` needs no relaxed starting geometry. Default
        ``False``: the pairs only, and ``FixBondLengths`` keeps the starting lengths.
    lengths : mapping, optional
        With ``return_lengths``: per-element overrides of the equilibrium-length table, as in
        :func:`hydrogen_bond_lengths`. For individual pairs, pass ``bondlengths=`` to ``FixBondLengths``.
    missing : {"error", "current"}
        With ``return_lengths``: how to handle elements without a tabulated length (default ``"error"``).
        See :func:`hydrogen_bond_lengths`.

    Notes
    -----
    Use the pairs as rigid bonds with ``FixBondLengths(hydrogen_bonds(atoms))`` (SHAKE/RATTLE in MD), typically
    together with :func:`turbomace.md.repartition_masses`, to run larger time steps.
    """
    pairs = _hydrogen_pairs(atoms, scale)
    if return_lengths:
        return pairs, hydrogen_bond_lengths(atoms, pairs, lengths, missing)
    if lengths is not None or missing != "error":
        raise ValueError("lengths and missing need return_lengths=True")
    return pairs


def _hydrogen_pairs(atoms, scale):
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
                      "or pass your own to FixBondLengths", stacklevel=3)
    return [(int(x), int(h)) for x, h in zip(j[first], i[first])]
