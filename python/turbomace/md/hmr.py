"""Mass repartitioning for classical MD of molecules and solids.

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

from dataclasses import dataclass

import numpy as np


def repartition_masses(atoms, hydrogen_mass: float = 3.024, scale: float = 1.2):
    """A copy of ``atoms`` whose hydrogens weigh ``hydrogen_mass`` (amu), the difference taken from the heavy atom each
    is bonded to (:func:`turbomace.constraints.hydrogen_bonds`), so the total mass is unchanged.

    Velocities are kept: when ``atoms`` has momenta (e.g. the result of an earlier run), the copy's momenta are the
    new masses times the old velocities, so the run starts from the same velocities (the kinetic energy changes with
    the masses).

    Hydrogens with no heavy neighbour (H2, isolated H atoms) keep their mass. ``ValueError`` if a heavy atom would be
    left lighter than ``hydrogen_mass`` (e.g. a light atom carrying many hydrogens). The returned structure works with
    ``MD(...).run`` and ``MD(..., domains=...)``, which take ``atoms.get_masses()``. Structures read out of core for ``domains=``
    (``turbomace.domain_decomposition.io.convert``, ``read_gro``, ``read_pdb``) take per-element masses by default
    or per-atom ones: pass ``masses=repartitioned.get_masses()`` (an array in file order, or a ``.npy`` path) to
    ``read_gro``/``read_pdb``/``convert``. Repartitioning itself needs the structure in memory.

    Parameters
    ----------
    atoms : ase.Atoms
        The structure; its current masses (``atoms.get_masses()``, e.g. deuterium already set) are the starting point.
    hydrogen_mass : float
        Mass of every bonded hydrogen after repartitioning (default 3.024 amu, three times the standard mass).
    scale : float
        Bond cutoff as a multiple of the sum of the covalent radii (default 1.2).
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


@dataclass
class StiffnessMasses:
    """A mass-modified copy and local velocity-Verlet stability estimates.

    ``old_limit_fs`` and ``new_limit_fs`` are estimates of 2/ω_max in fs at the input geometry.
    ``stiffness`` contains the estimated element mean curvature per Cartesian component
    (eV/Å²) for every atom. ``relative_residuals`` gives the relative Lanczos residual for
    each squared frequency, in the same order. ``evaluations`` counts force geometries.
    """

    atoms: object
    old_limit_fs: float
    new_limit_fs: float
    stiffness: np.ndarray
    relative_residuals: tuple[float, float]
    evaluations: int

    @property
    def gain(self):
        """Ratio of the estimated stability limits."""
        return self.new_limit_fs / self.old_limit_fs

    @property
    def worthwhile(self):
        """Whether the estimated gain reaches 1.2, a rule of thumb for testing the change in MD."""
        return self.gain >= 1.2


def _verlet_limit(products, masses, start, steps):
    """Largest Ritz value of M^(-1/2) H M^(-1/2) by fully reorthogonalized Lanczos."""
    from ase.units import fs

    scale = np.repeat(masses**-0.5, 3)
    n = min(steps, len(scale))
    vectors = np.empty((n, len(scale)))
    tri = np.zeros((n, n))
    v = start / np.linalg.norm(start)
    for i in range(n):
        vectors[i] = v
        hv = scale * products((scale * v)[None, :])[0]
        tri[i, i] = v @ hv
        Q = vectors[:i + 1]
        for _ in range(2):
            hv -= (Q @ hv) @ Q
        beta = np.linalg.norm(hv)
        if i + 1 == n or beta <= 1.e-10 * np.max(np.abs(tri[:i + 1, :i + 1])):
            break
        tri[i, i + 1] = tri[i + 1, i] = beta
        v = hv / beta
    values, modes = np.linalg.eigh(tri[:i + 1, :i + 1])
    if values[-1] <= 0:
        raise ValueError("no positive vibrational curvature found at the input geometry")
    limit = 2. / (fs * np.sqrt(values[-1]))
    residual = beta * abs(modes[-1, -1]) / values[-1]
    return float(limit), float(residual)


def stiffness_masses(atoms, model, *, probes=32, lanczos_steps=16, delta=1.e-3, seed=0,
                     max_atoms=None, max_batch=None):
    """Estimate masses for sampling classical equilibrium positions in a relaxed solid.

    Return a :class:`StiffnessMasses` report. Its copy of ``atoms`` has one mass per
    element, proportional to the element's mean local stiffness, preserving total mass.
    Use an unconstrained structure. Existing velocities are preserved as in
    :func:`repartition_masses`. Rethermalize before sampling. Changed masses give
    unphysical dynamics, including diffusion and spectra, and change quantum averages.

    Estimate the diagonal of the Cartesian Hessian from up to ``probes`` randomized
    sign vectors. Two Lanczos runs of up to ``lanczos_steps`` products each
    estimate the highest frequencies with the two sets of masses. Each product uses
    two native force evaluations at opposite displacements of maximum Cartesian
    component ``delta`` (Å). No full Hessian is formed. ``max_atoms`` and ``max_batch``
    bound native force batches as for Vibrations. Use fp64 for small displacements.

    These local harmonic limits can overestimate a stable timestep. Compare seeds,
    increase the iteration count for a large relative residual, and check convergence
    of the intended averages at a substantially smaller timestep.
    """
    from .._displacement_evaluation import DisplacementJob, DisplacementStats, evaluate_displacements
    from .._validation import count, number
    from ..model import resolve_potential

    probes = count("probes", probes)
    lanczos_steps = count("lanczos_steps", lanczos_steps)
    delta = number("delta", delta)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if len(atoms) == 0 or atoms.constraints:
        raise ValueError("stiffness_masses needs a nonempty, unconstrained structure")
    masses = atoms.get_masses()
    if not np.all(np.isfinite(masses) & (masses > 0)):
        raise ValueError("all starting masses must be positive and finite")
    potential = resolve_potential(model, "stiffness_masses", needs=("compute",))
    stats = DisplacementStats()
    rng = np.random.default_rng(seed)
    size = 3 * len(atoms)

    def products(directions):
        step = delta / np.abs(directions).max(1)

        def jobs():
            for i, (vector, h) in enumerate(zip(directions, step)):
                for sign in (1, -1):
                    displaced = atoms.copy()
                    displaced.positions += (sign * h) * vector.reshape(-1, 3)
                    yield DisplacementJob(0, f"{i}-{sign}", displaced)

        evaluated = evaluate_displacements(potential, jobs(), max_atoms=max_atoms, max_batch=max_batch, stats=stats)
        forces = np.array([f.ravel() for _, _, f in evaluated])
        if not np.isfinite(forces).all():
            raise ValueError("non-finite force or energy while estimating stiffness")
        return (forces[1::2] - forces[::2]) / (2 * step[:, None])

    # Hutchinson diagonal estimator. Sample rows of a randomly signed Hadamard
    # matrix without replacement. A complete set cancels all off-diagonal terms.
    order = 1 << (size - 1).bit_length()
    rows = rng.choice(order, size=min(order, probes), replace=False)
    signs = rng.choice([-1., 1.], size=size)
    columns = np.arange(size)
    diagonal = np.zeros(size)
    for start in range(0, len(rows), 16):
        bits = np.bitwise_count(rows[start:start + 16, None] & columns)
        vectors = signs * (1. - 2. * (bits % 2))
        diagonal += (vectors * products(vectors)).sum(0)
    species, labels = np.unique(atoms.numbers, return_inverse=True)
    per_atom = diagonal.reshape(-1, 3).mean(1) / len(rows)
    stiffness = np.bincount(labels, weights=per_atom) / np.bincount(labels)
    bad = species[(stiffness <= 0) | ~np.isfinite(stiffness)]
    if len(bad):
        raise ValueError(f"nonpositive or non-finite stiffness for atomic numbers {bad.tolist()}. "
                         "Check relaxation and increase probes.")
    stiffness = stiffness[labels]
    scaled = stiffness * (masses.sum() / stiffness.sum())
    start = rng.standard_normal(size)
    old, before = _verlet_limit(products, masses, start, lanczos_steps)
    if np.array_equal(scaled, masses):
        new, after = old, before
    else:
        new, after = _verlet_limit(products, scaled, start, lanczos_steps)
    out = atoms.copy()
    out.set_masses(scaled)
    if atoms.has("momenta"):
        out.set_velocities(atoms.get_velocities())
    return StiffnessMasses(out, old, new, stiffness, (before, after), stats.evaluations)
