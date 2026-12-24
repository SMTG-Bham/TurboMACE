"""Ring-polymer state of a path-integral run.

All walkers of a run share the bead count ``P``. Positions ``q`` and momenta ``p`` are ``[P, A, 3]`` float64 on the
model's device, bead-major, where ``A`` counts the atoms of all walkers concatenated (walkers may differ in size;
walker ``w`` owns atoms ``offsets[w]:offsets[w+1]``). Flattened, ``q.view(P * A, 3)`` lists bead 0 of every walker,
then bead 1, and so on: the system of row ``s A + a`` is ``s W + walker[a]``, so every (bead, walker) pair is one
graph of the engine and no edge joins two beads or two walkers.

Bead paths are kept continuous: positions are never wrapped bead by bead, so springs and centroids need no minimum
image. The force adapter derives wrapped model inputs from them (:class:`turbomace.pimd.forces.BeadForces`).

Momenta are those of the ring-polymer Hamiltonian ``H_P`` sampled at ``exp(-beta H_P / P)``: each Cartesian
component has variance ``m P kB T``. Masses may be isotope masses; the atomic numbers (and so the potential) are
unchanged. The momenta can have masses of their own (``sampling_masses``), which change no average of positions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .. import units
from .noise import MAX_ATOMS, MAX_BEADS, MAX_WALKER_ID

__all__ = ["RingPolymerState", "resolve_masses"]


@dataclass
class RingPolymerState:
    """Positions, momenta and per-atom/per-walker data of ``W`` ring polymers of ``P`` beads.

    Attributes
    ----------
    q, p : torch.Tensor
        Bead positions (Angstrom) and momenta (amu Angstrom per internal time unit), ``[P, A, 3]`` float64.
    masses : torch.Tensor
        ``[A]`` amu (isotope masses where set): those of the springs and of the estimators.
    numbers : numpy.ndarray
        ``[A]`` atomic numbers.
    walker, local : torch.Tensor
        ``[A]`` int64: the atom's walker (``0 .. W-1``) and its index inside the walker.
    offsets : numpy.ndarray
        ``[W + 1]`` atom offsets of the walkers.
    cells : torch.Tensor
        ``[W, 3, 3]`` lattice vectors as rows (fixed during a run).
    pbc : numpy.ndarray
        ``[W]`` bool: fully periodic (``True``) or isolated (``False``).
    walker_ids : numpy.ndarray
        ``[W]`` int64 stable ids (the noise is keyed by them, not by the walker's position in the run).
    temperature : torch.Tensor
        ``[W]`` physical temperature (K).
    step : int
        Steps completed.
    image : torch.Tensor
        ``[A, 3]`` int64 lattice translation subtracted from every bead of an atom for the model input (chosen
        when neighbour lists are rebuilt; zero for isolated walkers).
    sampling_masses : torch.Tensor or None
        ``[A]`` amu: the masses of the momenta of a run with ``sampling_masses``; ``None`` for ``masses``.
    """

    q: object
    p: object
    masses: object
    numbers: np.ndarray
    walker: object
    local: object
    offsets: np.ndarray
    cells: object
    pbc: np.ndarray
    walker_ids: np.ndarray
    temperature: object
    step: int = 0
    image: Optional[object] = None
    extra: dict = field(default_factory=dict)
    sampling_masses: Optional[object] = None

    @property
    def momentum_masses(self):
        """``[A]`` amu: the masses of the momenta (``sampling_masses`` if set, else ``masses``)."""
        return self.masses if self.sampling_masses is None else self.sampling_masses

    @property
    def P(self) -> int:
        return int(self.q.shape[0])

    @property
    def A(self) -> int:
        return int(self.q.shape[1])

    @property
    def W(self) -> int:
        return len(self.offsets) - 1

    @property
    def device(self):
        return self.q.device

    def counts(self) -> np.ndarray:
        return np.diff(self.offsets)

    def centroid(self, x=None):
        """Centroid ``[A, 3]`` of bead values ``x`` (default the positions)."""
        return (self.q if x is None else x).mean(0)

    def kt(self):
        """``kB T`` per walker ``[W]`` (eV)."""
        return units.kB * self.temperature

    def kt_atom(self):
        """``kB T`` of every atom's walker ``[A]`` (eV)."""
        return self.kt()[self.walker]

    def walker_sum(self, values):
        """Sum of per-atom values ``[A, ...]`` over the atoms of each walker: ``[W, ...]``."""
        import torch

        # A single ring-polymer system needs no atomic scatter. CUDA index_add_
        # can otherwise change the last bits of logged estimators between runs.
        if self.W == 1 and values.is_cuda:
            return values.sum(0, keepdim=True, dtype=values.dtype)
        out = torch.zeros((self.W,) + tuple(values.shape[1:]), dtype=values.dtype, device=values.device)
        return out.index_add_(0, self.walker, values)

    def select(self, walkers):
        """A new state holding only ``walkers`` (indices into this run's walkers, in order)."""
        import torch

        walkers = [int(w) for w in walkers]
        atoms = np.concatenate([np.arange(self.offsets[w], self.offsets[w + 1]) for w in walkers]) if walkers \
            else np.zeros(0, dtype=np.int64)
        idx = torch.as_tensor(atoms, dtype=torch.int64, device=self.device)
        counts = self.counts()[walkers]
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        widx = torch.as_tensor(walkers, dtype=torch.int64, device=self.device)
        walker = torch.as_tensor(np.repeat(np.arange(len(walkers)), counts), dtype=torch.int64, device=self.device)
        return RingPolymerState(
            q=self.q[:, idx].contiguous(), p=self.p[:, idx].contiguous(), masses=self.masses[idx],
            numbers=self.numbers[atoms], walker=walker, local=self.local[idx], offsets=offsets,
            cells=self.cells[widx], pbc=self.pbc[walkers], walker_ids=self.walker_ids[walkers],
            temperature=self.temperature[widx], step=self.step, image=self.image[idx],
            sampling_masses=None if self.sampling_masses is None else self.sampling_masses[idx])

    @classmethod
    def build(cls, positions, numbers, masses, cells, pbc, walker_ids, temperature, P: int, device):
        """A state with every bead of atom ``i`` at ``positions[w][i]`` and zero momenta.

        ``positions``, ``numbers``, ``masses``: one array per walker; ``cells`` ``[W, 3, 3]``; ``pbc`` ``[W]``;
        ``walker_ids`` ``[W]``; ``temperature`` ``[W]`` (K)."""
        import torch

        if not 1 <= P < MAX_BEADS:
            raise ValueError(f"beads must be between 1 and {MAX_BEADS - 1}, got {P}")
        counts = np.array([len(x) for x in positions], dtype=np.int64)
        if (counts == 0).any():
            raise ValueError("every structure needs at least one atom")
        if counts.max() >= MAX_ATOMS:
            raise ValueError(f"a walker may have at most {MAX_ATOMS - 1} atoms")
        ids = np.asarray(walker_ids, dtype=np.int64)
        if ids.shape != (len(positions),) or (ids < 0).any() or (ids >= MAX_WALKER_ID).any():
            raise ValueError(f"structure_ids must be one integer in [0, {MAX_WALKER_ID}) per structure")
        if len(set(ids.tolist())) != len(ids):
            raise ValueError("structure_ids must be distinct")
        offsets = np.concatenate([[0], np.cumsum(counts)])
        f64 = dict(dtype=torch.float64, device=device)
        x = torch.as_tensor(np.concatenate([np.asarray(a, dtype=np.float64) for a in positions]), **f64)
        q = x[None].repeat(P, 1, 1).contiguous()
        walker = torch.as_tensor(np.repeat(np.arange(len(counts)), counts), dtype=torch.int64, device=device)
        local = torch.as_tensor(np.concatenate([np.arange(n) for n in counts]), dtype=torch.int64, device=device)
        return cls(q=q, p=torch.zeros_like(q), masses=torch.as_tensor(np.concatenate(masses), **f64),
                   numbers=np.concatenate([np.asarray(z, dtype=np.int64) for z in numbers]), walker=walker,
                   local=local, offsets=offsets, cells=torch.as_tensor(np.asarray(cells, dtype=np.float64), **f64),
                   pbc=np.asarray(pbc, dtype=bool), walker_ids=ids,
                   temperature=torch.as_tensor(np.asarray(temperature, dtype=np.float64), **f64),
                   image=torch.zeros((int(offsets[-1]), 3), dtype=torch.int64, device=device))


def resolve_pbc(atoms, label="structure") -> bool:
    """Return the ring polymer's single periodicity flag for an ASE structure."""
    periodic = bool(atoms.pbc.all())
    if not periodic and atoms.pbc.any():
        raise ValueError(f"{label} is periodic along some directions only; path-integral runs support "
                         "isolated or fully periodic structures")
    if periodic:
        if not np.isfinite(atoms.cell.array).all():
            raise ValueError(f"{label} is periodic with non-finite cell vectors")
        volume = abs(np.linalg.det(atoms.cell.array))
        if not np.isfinite(volume) or volume < 1e-12:
            raise ValueError(f"{label} is periodic with a singular cell or non-finite volume")
    return periodic


def mass_key(key, name="masses") -> int:
    """Atomic number of a ``masses`` dict key: an element symbol or an atomic number (``ValueError`` otherwise)."""
    from ase.data import atomic_numbers, chemical_symbols

    if isinstance(key, str):
        if key not in atomic_numbers or key == "X":
            raise ValueError(f"{name} keys are element symbols or atomic numbers ({{'H': 2.014}} for deuterium), "
                             f"got {key!r}")
        return atomic_numbers[key]
    if isinstance(key, (bool, np.bool_)) or not isinstance(key, (int, np.integer)) or \
            not 0 < int(key) < len(chemical_symbols):
        raise ValueError(f"{name} keys are element symbols or atomic numbers ({{'H': 2.014}} for deuterium), "
                         f"got {key!r}")
    return int(key)


def check_mass_elements(masses: dict, structures, name="masses"):
    """``ValueError`` if an isotope-mass dict names an element that none of ``structures`` contains (a typo would
    silently keep the light isotope)."""
    present = set(np.concatenate([np.asarray(at.numbers) for at in structures]).tolist())
    for key in masses:
        if mass_key(key, name) not in present:
            raise ValueError(f"{name} has an entry for {key!r}, an element no structure contains")


def resolve_masses(atoms, masses, base=None, name="masses"):
    """Masses (amu) of one structure: ``None`` takes ``atoms.get_masses()`` (which honours ``atoms.set_masses``), a
    ``{symbol or atomic number: mass}`` dict replaces the masses of those elements (isotope substitution), and an
    array gives every atom's mass. ``base`` replaces ``atoms.get_masses()``, and errors call the argument ``name``."""
    base = np.asarray(atoms.get_masses() if base is None else base, dtype=np.float64)
    if masses is None:
        out = base
    elif isinstance(masses, dict):
        out = base.copy()
        z = atoms.numbers
        for key, m in masses.items():
            out[z == mass_key(key, name)] = float(m)
    else:
        out = np.asarray(masses, dtype=np.float64)
        if out.shape != base.shape:
            raise ValueError(f"{name} must have one entry per atom ({len(base)}), got shape {out.shape}")
    if not (np.isfinite(out).all() and (out > 0).all()):
        raise ValueError(f"{name} must be positive and finite")
    return out
