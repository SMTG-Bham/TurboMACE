"""Kinetic isotope effects by path-integral free-energy perturbation (#536).

PI-FEP (Major and Gao, J. Chem. Theory Comput. 3, 949 (2007)): the heavy isotope is a mass perturbation of the
light isotope's ring polymers, sampled with the centroid reaction coordinate held at a point. Scaling the changed
atoms' internal modes about their centroids by ``sqrt(m0/m1)`` maps the ring polymer at ``m1`` onto the one at
``m0`` and keeps the centroid, so at a fixed centroid coordinate ``x``

``dF(x) = F_m1(x) - F_m0(x) = c - kB T ln <exp(-beta dV)>_{m0, x}``,

with ``dV`` the bead-averaged potential change of the scaled paths and ``c`` the classical kinetic term
(``isotope_fep``'s, the same at every ``x``). The centroid quantum transition-state rate of an unbound reactant
along a Cartesian coordinate of atom ``a`` is ``k = (2 pi beta m_a)^(-1/2) exp(-beta (F(x_b) - F(x_r)))``
(:func:`turbomace.pimd.rpmd_rate`), so the kinetic isotope effect is

``k_m0 / k_m1 = sqrt(m1_a / m0_a) exp(-beta (dF(x_r) - dF(x_b)))``,

in which ``c`` cancels. Classically (one bead) ``dV = 0`` and only the prefactor remains. The RPMD rates' ratio is
this times ``kappa_m0 / kappa_m1``, the transmission coefficients of :func:`turbomace.pimd.rpmd_rate` for each
isotope (near 1 above the crossover temperature).

The coordinate is held as :func:`~turbomace.pimd.rpmd_rate` holds it, by removing its centroid momentum
(``pimd(..., freeze_centroid=...)``). Two sets of replicas, at ``x_r`` and ``x_b``, run as walkers of one batched
call; each keeps its beads (``beads_in_trajectory``), which are evaluated scaled and unscaled after ``discard``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import units

__all__ = ["KineticIsotopeEffect", "kinetic_isotope_effect"]


@dataclass
class KineticIsotopeEffect:
    """Result of :func:`kinetic_isotope_effect` (energies in eV).

    Attributes
    ----------
    ratio, error : float
        ``k(m0) / k(m1)``, the ratio of the centroid quantum transition-state rates, and its standard error.
    delta_f_reactant, delta_f_reactant_error, delta_f_barrier, delta_f_barrier_error : float
        ``F_m1 - F_m0`` with the coordinate held at ``x_reactant`` and at ``x_barrier``, less the classical kinetic
        term common to both, and their standard errors.
    prefactor : float
        ``sqrt(m1_a / m0_a)`` of the coordinate's atom: the classical kinetic isotope effect.
    m0, m1 : numpy.ndarray
        The masses ``[n]``.
    results : list of PIMDResult
        The walkers at ``m0``: ``replicas`` at ``x_reactant``, then ``replicas`` at ``x_barrier``.
    """

    ratio: float
    error: float
    delta_f_reactant: float
    delta_f_reactant_error: float
    delta_f_barrier: float
    delta_f_barrier_error: float
    prefactor: float
    m0: np.ndarray
    m1: np.ndarray
    results: list


def kinetic_isotope_effect(atoms, model, masses, beads: int, x_reactant: float, x_barrier: float, atom: int,
                           axis: int, temperature: float = 300.0, replicas: int = 8, steps: int = 10000,
                           discard: float = 500.0, trajectory_interval: int = 10, initial_masses=None,
                           init: str = "classical", seed: int = 0, run_dir=None,
                           **pimd_kwargs) -> KineticIsotopeEffect:
    """The kinetic isotope effect ``k(m0) / k(m1)`` of the centroid quantum transition-state rate along
    ``xi = q_c[atom, axis]`` for a reactant unbound along ``xi`` (module docstring), from one batched run at ``m0``.

    Parameters
    ----------
    atoms : ase.Atoms
        The system, isolated.
    model : TurboMACE or path
        The potential.
    masses : dict or array_like
        The target masses ``m1``, as :func:`turbomace.pimd.isotope_fep` takes them (``{"H": 2.01410178}``).
    beads : int
        ``P``.
    x_reactant, x_barrier : float
        The coordinate's reactant point (where the reactant is free along ``xi``) and the dividing surface (A).
    atom, axis : int
        The coordinate: one Cartesian component of one atom's centroid.
    temperature : float
        K.
    replicas : int
        Walkers at each of the two points.
    steps, discard, trajectory_interval :
        The run's length (steps), the equilibration left out (fs) and the frame interval (steps).
    initial_masses : dict or array_like, optional
        ``m0`` (default: the structure's masses).
    init, seed, run_dir :
        As for :func:`turbomace.pimd.isotope_fep`; ``run_dir`` checkpoints the sampling under
        ``run_dir/sampling`` and resumes it.
    **pimd_kwargs
        Passed to :func:`~turbomace.pimd.pimd` (``timestep``, ``thermostat``, ``max_atoms``, ``path_integral``,
        ...). ``bias``, ``checkpoint_dir``, ``freeze_centroid``, ``constrain_centroid``, ``initial_beads``,
        ``structure_ids``, ``beads_in_trajectory`` and ``masses`` are not accepted.

    Raises
    ------
    ValueError
        For refused keyword arguments, a periodic or constrained structure, a bad ``atom`` or ``axis``,
        ``x_barrier == x_reactant``, non-positive ``replicas`` or a ``discard`` outside the run.
    """
    import inspect

    from .driver import pimd
    from .isotopes import bead_energies, exponential_average
    from .rates import _set_coordinate
    from .rpmd import _stages
    from .state import check_mass_elements, resolve_masses

    for key in ("bias", "checkpoint_dir", "freeze_centroid", "constrain_centroid", "initial_beads", "structure_ids",
                "beads_in_trajectory", "masses", "barostat", "exchange"):
        if key in pimd_kwargs:
            raise ValueError(f"kinetic_isotope_effect does not accept {key!r}")
    if atoms.pbc.any():
        raise ValueError("kinetic_isotope_effect needs an isolated structure")
    if atoms.constraints:
        raise ValueError("kinetic_isotope_effect does not support constraints (atoms.constraints)")
    if not (0 <= int(atom) < len(atoms) and int(axis) in (0, 1, 2)):
        raise ValueError("atom must index the structure and axis must be 0, 1 or 2")
    if x_barrier == x_reactant:
        raise ValueError("x_barrier must differ from x_reactant")
    timestep = float(pimd_kwargs.get("timestep", inspect.signature(pimd).parameters["timestep"].default))
    if int(replicas) < 1 or int(trajectory_interval) < 1 or not 0 <= discard < steps * timestep:
        raise ValueError("replicas and trajectory_interval must be positive and 0 <= discard < steps * timestep (fs)")
    temperature = float(temperature)
    for m in (masses, initial_masses):
        if isinstance(m, dict):
            check_mass_elements(m, [atoms])
    m0 = resolve_masses(atoms, initial_masses)
    m1 = resolve_masses(atoms, masses)
    atom, axis, R = int(atom), int(axis), int(replicas)
    stage = _stages(run_dir, "kinetic_isotope_effect",
                    dict(atoms=atoms, masses=masses, beads=beads, x_reactant=x_reactant, x_barrier=x_barrier,
                         atom=atom, axis=axis, temperature=temperature, replicas=R, steps=steps,
                         trajectory_interval=trajectory_interval, initial_masses=initial_masses, init=init, seed=seed,
                         **pimd_kwargs))
    walkers = [_set_coordinate(atoms, atom, axis, x) for x in (x_reactant, x_barrier) for _ in range(R)]
    mask = np.zeros((len(atoms), 3), dtype=bool)
    mask[atom, axis] = True
    results = pimd(walkers, model, beads=beads, temperature=temperature, steps=steps, masses=[m0] * (2 * R),
                   trajectory_interval=trajectory_interval, beads_in_trajectory=True, init=init, seed=seed,
                   freeze_centroid=[mask] * (2 * R), checkpoint_dir=stage("sampling"), **pimd_kwargs)
    if any(r.failed for r in results):
        raise RuntimeError("a walker stopped on a non-finite energy or force")
    ratio = np.sqrt(m0 / m1)
    beta = 1.0 / (units.kB * temperature)
    max_atoms = pimd_kwargs.get("max_atoms")
    dvs = []
    for r in results:
        q = r.trajectory[r.trajectory_steps * timestep >= discard]  # [F, P, n, 3]
        qc = q.mean(1, keepdims=True)
        e0 = bead_energies(model, atoms, q, max_atoms).mean(1)
        dvs.append(bead_energies(model, atoms, qc + ratio[None, None, :, None] * (q - qc), max_atoms).mean(1) - e0)
    f_r, e_r = exponential_average(dvs[:R], beta)
    f_b, e_b = exponential_average(dvs[R:], beta)
    prefactor = float(np.sqrt(m1[atom] / m0[atom]))
    kie = prefactor * float(np.exp(-beta * (f_r - f_b)))
    return KineticIsotopeEffect(ratio=kie, error=kie * beta * float(np.hypot(e_r, e_b)), delta_f_reactant=f_r,
                                delta_f_reactant_error=e_r, delta_f_barrier=f_b, delta_f_barrier_error=e_b,
                                prefactor=prefactor, m0=m0, m1=m1, results=results)
