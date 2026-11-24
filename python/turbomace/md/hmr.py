"""Hydrogen mass repartitioning (#42): heavier hydrogens for larger MD time steps.

The fastest motions of organic and biological systems are the X-H bond stretches and the hydrogens' bends. Moving
mass from each heavy atom onto the hydrogens bonded to it (Feenstra, Hess and Berendsen, J. Comput. Chem. 20, 786
(1999); Hopkins et al., J. Chem. Theory Comput. 11, 1864 (2015)) slows them while keeping each molecule's total mass,
so its translational dynamics. The centre of mass moves slightly within the molecule and the moments of inertia
change, so rotations and slow conformational motions are close to, not exactly, the unmodified ones. With the X-H
bonds also constrained
(``FixBondLengths(hydrogen_bonds(atoms))``) time steps up to 4 fs become usable where 0.5-1 fs were needed (pure water
to 5 fs; with organic molecules 5 fs blew up, their repartitioned heavy atoms being light).
Equilibrium (static) properties do not depend on the masses; dynamical ones (diffusion, vibrational spectra) do.
"""

from __future__ import annotations

import numpy as np


def repartition_masses(atoms, hydrogen_mass: float = 3.024, scale: float = 1.2):
    """A copy of ``atoms`` whose hydrogens weigh ``hydrogen_mass`` (amu), the difference taken from the heavy atom each
    is bonded to (:func:`turbomace.constraints.hydrogen_bonds`), so the total mass is unchanged.

    Parameters
    ----------
    atoms : ase.Atoms
        The structure; its current masses (``atoms.get_masses()``, e.g. deuterium already set) are the starting point.
    hydrogen_mass : float
        Mass of every bonded hydrogen after repartitioning (default 3.024 amu, three times the standard mass).
    scale : float
        Bond cutoff as a multiple of the sum of the covalent radii (default 1.2).

    Notes
    -----
    Velocities are kept: when ``atoms`` has momenta (e.g. the result of an earlier run), the copy's momenta are the
    new masses times the old velocities, so the run starts from the same velocities (the kinetic energy changes with
    the masses).

    Hydrogens with no heavy neighbour (H2, isolated H atoms) keep their mass. ``ValueError`` if a heavy atom would be
    left lighter than ``hydrogen_mass`` (e.g. a light atom carrying many hydrogens). The returned structure works with
    ``MD(...).run`` and ``MD(..., domains=...)``, which take ``atoms.get_masses()``. Structures read out of core for ``domains=``
    (``turbomace.domain_decomposition.io.convert``, ``read_gro``, ``read_pdb``) take per-element masses by default
    or per-atom ones: pass ``masses=repartitioned.get_masses()`` (an array in file order, or a ``.npy`` path) to
    ``read_gro``, ``read_pdb`` or ``convert``. Repartitioning itself needs the structure in memory.
    """
    from ..constraints.hydrogens import hydrogen_bonds

    if not (np.isfinite(hydrogen_mass) and hydrogen_mass > 0):
        raise ValueError("hydrogen_mass must be a positive mass in amu")
    out = atoms.copy()
    masses = np.array(atoms.get_masses(), dtype=np.float64)
    pairs = hydrogen_bonds(atoms, scale)
    xs = np.array([x for x, _ in pairs], dtype=np.int64)
    hs = np.array([h for _, h in pairs], dtype=np.int64)  # each hydrogen once
    np.subtract.at(masses, xs, hydrogen_mass - masses[hs])
    masses[hs] = hydrogen_mass
    heavy = np.unique(xs)
    light = heavy[masses[heavy] < hydrogen_mass].tolist()
    if light:
        raise ValueError(f"repartitioning would leave atom(s) {light[:5]} lighter than hydrogen_mass "
                         f"({hydrogen_mass} amu): choose a smaller hydrogen_mass")
    # ASE stores momenta, so set_masses alone would change the velocities (v = p / m): keep v, not p
    vel = np.array(atoms.get_velocities(), dtype=np.float64) if atoms.has("momenta") else None
    out.set_masses(masses)
    if vel is not None:
        out.set_velocities(vel)
    return out
