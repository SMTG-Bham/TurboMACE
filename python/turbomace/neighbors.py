"""Neighbour lists: vesin for ase.Atoms, plus a Verlet-skin cache."""

from __future__ import annotations

import itertools
from typing import Callable, List, Sequence, Tuple

import numpy as np

_versions = itertools.count(1)


def _single_nl(atoms, cutoff: float):
    """Full neighbour list (i = receiver? no: returns sender, receiver, unit shift)."""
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


def build_graph(atoms_list: Sequence, cutoff: float, species_of: Callable):
    """Batched engine graph for a list of ase.Atoms (edges j -> i within cutoff)."""
    from .model import Graph

    pos, sp, sysi, snd, rcv, shifts, cells, pbcs = [], [], [], [], [], [], [], []
    off = 0
    for s, at in enumerate(atoms_list):
        n = len(at)
        i, j, S = _single_nl(at, cutoff)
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
