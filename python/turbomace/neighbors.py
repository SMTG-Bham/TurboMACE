"""Neighbour lists for ``ase.Atoms``, in the graph convention of the engine.

Lists are built with the native C++ neighbour list or, optionally, with vesin.
"""

from __future__ import annotations

import itertools
from typing import Callable, List, Sequence, Tuple

import numpy as np

_versions = itertools.count(1)


def _single_nl(atoms, cutoff: float, backend: str = "native"):
    """Full neighbour list: (i, j, S) with vec = pos[j] - pos[i] + S @ cell."""
    if backend == "native":
        from . import _core

        pbc = [bool(b) for b in atoms.pbc]
        cell = np.ascontiguousarray(atoms.cell.array, dtype=np.float64)
        i, j, S = _core.neighbor_list(np.ascontiguousarray(atoms.positions, dtype=np.float64),
                                      cell, pbc, float(cutoff))
        return (np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64),
                np.asarray(S, dtype=np.float64).reshape(-1, 3))
    from vesin import NeighborList

    pos = np.asarray(atoms.positions, dtype=np.float64)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    if not pbc.any():
        cell = np.zeros((3, 3))
    nl = NeighborList(cutoff=cutoff, full_list=True)
    i, j, S = nl.compute(points=pos, box=cell, periodic=bool(pbc.all()) if pbc.all() or not pbc.any()
                         else pbc, quantities="ijS")
    return i.astype(np.int64), j.astype(np.int64), S.astype(np.float64)


def build_graph(atoms_list: Sequence, cutoff: float, species_of: Callable, backend: str = "native"):
    """Build one batched engine graph for a list of structures.

    Each structure gets a full neighbour list within ``cutoff``; atoms of later structures are
    offset in the concatenated arrays, so edges never connect different structures. An edge
    runs from sender ``i`` to receiver ``j`` with vector ``pos[j] - pos[i] + shift``.

    Parameters
    ----------
    atoms_list : sequence of ase.Atoms
        Structures to batch.
    cutoff : float
        Neighbour cutoff in Angstrom.
    species_of : callable
        Maps an array of atomic numbers to model element indices, for example
        :meth:`~turbomace.model.TurboMACE.species_of`.
    backend : str, optional
        ``"native"`` (default) for the C++ neighbour list; any other value selects ``vesin``,
        which must then be installed.

    Returns
    -------
    graph : Graph
        Batched graph with float64 positions and shifts (Angstrom), int32 indices and
        ``version=-1`` (so the engine rebuilds its cached metadata on every call).
    cells : list of numpy.ndarray
        Float64 cell matrix of shape ``(3, 3)`` of each structure.
    pbcs : list of numpy.ndarray
        Boolean periodic-boundary flags of shape ``(3,)`` of each structure.
    """
    from .model import Graph

    pos, sp, sysi, snd, rcv, shifts, cells, pbcs = [], [], [], [], [], [], [], []
    off = 0
    for s, at in enumerate(atoms_list):
        n = len(at)
        i, j, S = _single_nl(at, cutoff, backend)
        cell = np.asarray(at.cell.array, dtype=np.float64)
        # vesin: vector = pos[j] - pos[i] + S @ cell; MACE: vec = pos[recv] - pos[send] + shift
        # -> receiver = j, sender = i
        pos.append(np.asarray(at.positions, dtype=np.float64))
        sp.append(species_of(at.numbers))
        sysi.append(np.full(n, s, dtype=np.int32))
        snd.append(i + off)
        rcv.append(j + off)
        shifts.append(S @ cell)
        cells.append(cell)
        pbcs.append(np.asarray(at.pbc, dtype=bool))
        off += n
    g = Graph(
        positions=np.concatenate(pos), species=np.concatenate(sp), system=np.concatenate(sysi),
        sender=np.concatenate(snd).astype(np.int32), receiver=np.concatenate(rcv).astype(np.int32),
        shifts=np.concatenate(shifts), n_systems=len(atoms_list), version=-1)
    return g, cells, pbcs
