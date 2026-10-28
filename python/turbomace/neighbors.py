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


class SkinGraphBuilder:
    """Reuse one neighbour list across calls while no pair can have entered the cutoff (Verlet skin).

    The list is built out to ``cutoff + skin`` and stored as integer image vectors, so the shifts
    are recomputed from the *current* cell and the list survives a changing cell (barostat, cell
    filter). Pairs beyond ``cutoff`` contribute exactly zero, so reuse is exact (up to summation
    order) as long as the rule below holds.

    **Rule.** Let ``C0`` be the cell and ``f0`` the fractional positions at the last rebuild, ``C``
    and ``x`` the current cell and positions, ``u = max_i |x_i - f0_i C|`` the displacement relative
    to the affinely deformed reference positions, and ``eps = ||C0^-1 (C - C0)||_2`` the strain.
    Every pair that was *not* in the list had a length ``>= cutoff + skin`` at the rebuild, and its
    vector changed by at most ``eps`` times its old length plus ``2u``. Its length is therefore
    ``>= (cutoff + skin)(1 - eps) - 2u``, which is ``>= cutoff`` when ``2u + eps (cutoff + skin) <=
    skin``. The list is reused only while that holds (strictly); otherwise it is rebuilt.

    The list is also rebuilt when the number of atoms, the atomic numbers or the periodic flags
    change, when ``skin <= 0``, and (always) when the cell is singular and any direction is
    periodic, because the rule needs ``C0^-1``. Without periodic directions the cell is ignored and
    the rule reduces to ``2 max|x - x0| < skin``.

    Parameters
    ----------
    cutoff : float
        Model cutoff in Angstrom.
    species_of : callable
        Maps atomic numbers to model element indices.
    skin : float, optional
        Skin in Angstrom (default 0.5). ``0`` rebuilds on every call.
    backend : str, optional
        Neighbour-list backend, as in :func:`build_graph`.

    Attributes
    ----------
    n_builds : int
        Number of neighbour-list builds so far.
    version : int
        Graph version of the current list (changes only on a rebuild; ``-1`` if ``skin <= 0``).
    """

    def __init__(self, cutoff: float, species_of: Callable, skin: float = 0.5,
                 backend: str = "native"):
        if not np.isfinite(skin) or skin < 0:
            raise ValueError("skin must be finite and non-negative")
        self.cutoff = float(cutoff)
        self.skin = float(skin)
        self.species_of = species_of
        self.backend = backend
        self.n_builds = 0
        self.version = -1
        self._ref = None

    def reusable(self, atoms) -> bool:
        """Whether the stored list is still valid for ``atoms`` under the rule in the class docstring."""
        ref = self._ref
        if ref is None or self.skin <= 0:
            return False
        if (len(atoms) != ref["n"] or not np.array_equal(atoms.numbers, ref["numbers"])
                or not np.array_equal(atoms.pbc, ref["pbc"])):
            return False
        pos = np.asarray(atoms.positions, dtype=np.float64)
        if ref["cinv"] is None:  # nothing periodic: the cell does not matter
            disp, eps = pos - ref["pos"], 0.0
        elif ref["cinv"] is False:  # periodic with a singular cell: no bound available
            return False
        else:
            cell = np.asarray(atoms.cell.array, dtype=np.float64)
            disp = pos - ref["frac"] @ cell
            eps = float(np.linalg.norm(ref["cinv"] @ (cell - ref["cell"]), 2))
        bound = 2.0 * np.sqrt((disp ** 2).sum(axis=1).max(initial=0.0)) + eps * (self.cutoff + self.skin)
        return bool(bound < self.skin)  # False for NaN, so a non-finite state always rebuilds

    def __call__(self, atoms):
        """Return ``(graph, cell, pbc)`` for one structure, like :func:`build_graph`.

        Parameters
        ----------
        atoms : ase.Atoms
            The structure.

        Returns
        -------
        graph : Graph
            Single-system graph with the current positions and shifts. Its ``version`` is unchanged
            while the list is reused, so the engine keeps its cached graph metadata.
        cell : list of numpy.ndarray
            One float64 ``(3, 3)`` cell matrix, in a list for compatibility with :func:`build_graph`.
        pbc : list of numpy.ndarray
            One boolean ``(3,)`` array of periodic flags.
        """
        from .model import Graph

        cell = np.asarray(atoms.cell.array, dtype=np.float64)
        pbc = np.asarray(atoms.pbc, dtype=bool)
        pos = np.asarray(atoms.positions, dtype=np.float64)
        if not self.reusable(atoms):
            i, j, S = _single_nl(atoms, self.cutoff + self.skin, self.backend)
            if not pbc.any():
                cinv = None
            elif abs(np.linalg.det(cell)) > 1e-12 and np.isfinite(cell).all():
                cinv = np.linalg.inv(cell)
            else:
                cinv = False
            self._ref = {"n": len(atoms), "numbers": np.array(atoms.numbers), "pbc": pbc.copy(),
                         "pos": pos.copy(), "cell": cell.copy(), "cinv": cinv,
                         "frac": pos @ cinv if cinv is not None and cinv is not False else None,
                         "i": i, "j": j, "S": S,
                         "species": np.asarray(self.species_of(atoms.numbers), dtype=np.int32)}
            self.n_builds += 1
            self.version = next(_versions) if self.skin > 0 else -1
        ref = self._ref
        g = Graph(positions=pos, species=ref["species"], system=np.zeros(len(atoms), dtype=np.int32),
                  sender=ref["i"].astype(np.int32), receiver=ref["j"].astype(np.int32),
                  shifts=ref["S"] @ cell, n_systems=1, version=self.version)
        return g, [cell], [pbc]
