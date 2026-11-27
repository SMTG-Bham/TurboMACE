"""Isotope free energies by mass thermodynamic integration (#64).

The free energy of the quantum canonical ensemble depends on the nuclear masses through
``dF/dm_i = -<K_i>/m_i``, with ``K_i`` the centroid-virial kinetic energy of atom ``i`` (Ceriotti and Markland,
J. Chem. Phys. 138, 014112 (2013)). :func:`isotope_free_energy` integrates it from the initial masses ``m0`` to the
target masses ``m1`` along the path

    ``m_i(lambda)^(-1/2) = (1 - lambda) m0_i^(-1/2) + lambda m1_i^(-1/2)``,

on which ``dF/dlambda = sum_i 2 <K_i> sqrt(m_i) (m1_i^(-1/2) - m0_i^(-1/2))``. Quantum kinetic energies scale
roughly as ``m^(-1/2)``, so the integrand is nearly constant where nuclear quantum effects are large and stays smooth
in the classical limit (``K_i = 3/(2 beta)``); a few Gauss-Legendre points converge it. Every (point, replica) is
one walker of a single batched :func:`~turbomace.pimd.pimd` call.

**Target.** The result is the substitution free energy ``F(m1) - F(m0)`` of one system at fixed temperature,
including the classical kinetic part ``-(3/2) kB T sum_i ln(m1_i/m0_i)`` (which depends only on the masses and is
reported separately as ``delta_f_classical``; an atom with fixed Cartesian components, ``FixAtoms`` or
``FixCartesian``, counts ``kB T/2`` per free one, #527). The quantum part is ``quantum_excess``. An exchange or
fractionation equilibrium is a difference of two substitutions, for example D in site A versus site B:
``Delta Delta F = Delta F_A - Delta F_B`` (the classical parts cancel when the same atoms change), and the
fractionation factor is ``alpha = exp(-Delta Delta F / (kB T))``. Each substitution is one call.

**Free-energy perturbation** (:func:`isotope_fep`, #142). Scaling the internal-mode displacements of the changed
atoms, ``q_j -> q_c + sqrt(m0/m1) (q_j - q_c)``, maps the ring polymer at ``m1`` onto the one at ``m0`` with the
same spring energy; the Jacobian and the kinetic prefactor leave the classical factor ``(m1/m0)^(3/2)`` per atom, so

    ``F(m1) - F(m0) = -(3/2) kB T sum_i ln(m1_i/m0_i) - kB T ln <exp(-beta dV)>_m0``,

with ``dV = (1/P) sum_j [V(scaled q_j) - V(q_j)]`` (Ceriotti and Markland 2013). One run at ``m0`` gives the
substitution free energy, with the same target as :func:`isotope_free_energy`. The exponential average converges
well for small mass changes; for large ones, or many substituted atoms, its variance grows (compare with TI, or
chain several small changes).
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Optional

import numpy as np

from .. import units
from .._validation import count
from .state import check_mass_elements, resolve_masses, resolve_pbc
from .normal_modes import transform
from .statistics import mean_and_error

__all__ = ["IsotopeFEP", "IsotopeFEPComparison", "IsotopeTI", "QuantumExcess", "isotope_fep", "isotope_free_energy", "mass_path",
           "quantum_excess_free_energy"]


def _classical(atoms, m0, m1, temperature):
    """The classical substitution free energy of every atom, ``-(d_i/2) kB T ln(m1_i/m0_i)`` with ``d_i`` its free
    Cartesian components (3, less those fixed by ``FixAtoms`` or ``FixCartesian``, #527) (eV)."""
    from .driver import fixed_coordinates

    kt = units.kB * float(temperature)
    fixed = fixed_coordinates([atoms])
    if fixed is None:
        return -1.5 * kt * np.log(m1 / m0)
    return -0.5 * (3 - fixed[0].sum(1)) * kt * np.log(m1 / m0)


def _check_frames(steps, timestep, trajectory_interval, discard):
    if trajectory_interval < 1 or not 0 <= discard < steps * timestep:
        raise ValueError("need trajectory_interval >= 1 and 0 <= discard < steps * timestep (fs)")
    if (steps // trajectory_interval) * trajectory_interval * timestep < discard:
        raise ValueError("no saved bead frames remain after discard")


def _refuse_com(atoms, name):
    """The isotope drivers' estimators and classical parts count every atom's centre-of-mass motion: not with
    ``FixCom`` (#527)."""
    from .driver import com_fixed

    if com_fixed([atoms]) is not None:
        raise ValueError(f"{name} does not support FixCom (a fixed centre of mass); remove it with "
                         "atoms.set_constraint() or keep only FixAtoms and FixCartesian")


def _mode_frequencies(config, P: int, temperature: float):
    """The free ring-polymer frequencies ``omega_k`` ``[P]`` (internal units) of a run's configuration: Trotter, or
    the Eco table it recorded for ``temperature`` (#373)."""
    from .normal_modes import frequencies

    wP = P * units.kB * float(temperature) / units.hbar
    if config.get("path_integral", "trotter") == "trotter":
        return frequencies(P) * wP
    table = [e for e in config["frequencies"] if e["temperature"] == float(temperature)]
    return np.asarray(table[0]["ratios"], dtype=np.float64) * wP


def mass_path(m0, m1, lam):
    """Masses at ``lambda`` (linear in ``m^(-1/2)``); ``m0``, ``m1`` arrays of amu, ``lambda`` in ``[0, 1]``."""
    m0, m1 = np.asarray(m0, dtype=np.float64), np.asarray(m1, dtype=np.float64)
    return ((1.0 - lam) / np.sqrt(m0) + lam / np.sqrt(m1)) ** -2


def gauss_legendre(points: int):
    """Nodes and weights of ``points``-point Gauss-Legendre quadrature on ``[0, 1]``."""
    x, w = np.polynomial.legendre.leggauss(int(points))
    return 0.5 * (x + 1.0), 0.5 * w


@dataclass
class IsotopeTI:
    """Result of :func:`isotope_free_energy` (energies in eV).

    Attributes
    ----------
    delta_f, error : float
        ``F(m1) - F(m0)`` and its standard error (sampling only; the quadrature error is not included).
    delta_f_classical : float
        The exact classical value ``-(3/2) kB T sum_i ln(m1_i/m0_i)`` (``kB T/2`` per free component of an
        atom with fixed components).
    lambdas, weights : numpy.ndarray
        Quadrature nodes and weights on ``[0, 1]``.
    integrand, integrand_error : numpy.ndarray
        ``dF/dlambda`` at each node and its standard error (replicas combined).
    masses : numpy.ndarray
        Masses along the path ``[points, n]`` (amu).
    m0, m1 : numpy.ndarray
        Initial and target masses ``[n]``.
    results : list of PIMDResult
        The walkers, point-major (``points x replicas``).
    """

    delta_f: float
    error: float
    delta_f_classical: float
    lambdas: np.ndarray
    weights: np.ndarray
    integrand: np.ndarray
    integrand_error: np.ndarray
    masses: np.ndarray
    m0: np.ndarray
    m1: np.ndarray
    results: list

    @property
    def quantum_excess(self) -> float:
        """``delta_f - delta_f_classical``: the nuclear quantum contribution (eV)."""
        return self.delta_f - self.delta_f_classical


def isotope_free_energy(atoms, model, masses, beads: int, temperature: float = 300.0, points: int = 4,
                        replicas: int = 1, steps: int = 20000, discard: float = 1000.0, trajectory_interval: int = 10,
                        initial_masses=None, init: str = "free", run_dir=None, **pimd_kwargs) -> IsotopeTI:
    """Isotope substitution free energy ``F(m1) - F(m0)`` of ``atoms`` by mass thermodynamic integration.

    Parameters
    ----------
    atoms : ase.Atoms
        The system (isolated or fully periodic, fixed cell).
    model : TurboMACE, str or os.PathLike
        The potential.
    masses : dict or array
        Target masses ``m1``, as in :func:`~turbomace.pimd.pimd` (``{"H": 2.01410178}`` or one mass per atom).
    beads : int
        ``P``; converge the result in it (the quantum free energy is the ``P -> infinity`` limit).
    temperature : float
        K.
    points : int
        Gauss-Legendre points on the mass path.
    replicas : int
        Independent walkers per point (different noise), averaged.
    steps : int
        Steps per walker.
    discard : float
        Equilibration time (fs) left out of the averages.
    trajectory_interval : int
        Steps between the samples of the per-atom kinetic energy.
    initial_masses : None, dict or array
        ``m0`` (default: ``atoms.get_masses()``).
    init : str
        Initial bead positions, as in :func:`~turbomace.pimd.pimd` (default ``"free"``).
    run_dir : str or os.PathLike, optional
        Checkpoint the batched run under ``run_dir/sampling`` (#144); called again with the same arguments, the
        run resumes and gives the uninterrupted result. ``run_dir/driver.json`` refuses other arguments
        (``discard`` may change). Pass ``checkpoint_interval`` for checkpoints within the run.
    **pimd_kwargs
        Passed to :func:`~turbomace.pimd.pimd` (``timestep``, ``thermostat``, ``seed``, ``max_atoms``,
        ``checkpoint_interval``, ``path_integral`` and ``omega_max``, ...). ``bias`` (it changes the ensemble) and
        ``checkpoint_dir`` (use ``run_dir``) are not accepted. Eco springs (``path_integral="eco"``) do not depend on
        the masses, so the integrand is unchanged; take ``omega_max`` for the lightest isotope.
    """
    import inspect

    from .driver import pimd

    for key in ("bias", "checkpoint_dir", "structure_ids", "structures", "barostat", "exchange"):
        if key in pimd_kwargs:
            raise ValueError(f"isotope_free_energy does not accept {key!r}")
    from .gle import require_canonical

    require_canonical(pimd_kwargs.get("thermostat"), "isotope_free_energy")
    _refuse_com(atoms, "isotope_free_energy")
    if int(points) < 1 or int(replicas) < 1:
        raise ValueError("points and replicas must be positive")
    timestep = float(pimd_kwargs.get("timestep", inspect.signature(pimd).parameters["timestep"].default))
    _check_frames(steps, timestep, trajectory_interval, discard)
    try:
        temperature = float(temperature)
    except TypeError:
        raise ValueError("isotope_free_energy takes one temperature") from None
    for m in (masses, initial_masses):
        if isinstance(m, dict):
            check_mass_elements(m, [atoms])
    m0 = resolve_masses(atoms, initial_masses)
    m1 = resolve_masses(atoms, masses)
    lam, wts = gauss_legendre(points)
    path = np.stack([mass_path(m0, m1, x) for x in lam])  # [points, n]
    dmu = 1.0 / np.sqrt(m1) - 1.0 / np.sqrt(m0)  # d(m^-1/2)/dlambda, zero for unchanged atoms
    walkers = [atoms.copy() for _ in range(points * replicas)]
    walker_masses = [path[j] for j in range(points) for _ in range(replicas)]
    from .rpmd import _stages

    stage = _stages(run_dir, "isotope_free_energy", dict(atoms=atoms, masses=masses, beads=beads,
                                                         temperature=temperature, points=points, replicas=replicas,
                                                         steps=steps, trajectory_interval=trajectory_interval,
                                                         initial_masses=initial_masses, init=init, **pimd_kwargs),
                    mutable=("checkpoint_interval",))
    results = pimd(walkers, model, beads=beads, temperature=temperature, steps=steps, masses=walker_masses,
                   trajectory_interval=trajectory_interval, init=init, checkpoint_dir=stage("sampling"),
                   **pimd_kwargs)
    if any(r.failed for r in results):
        raise RuntimeError("a walker stopped on a non-finite energy or force; the integrand is incomplete")
    integrand, error = np.zeros(points), np.zeros(points)
    for j in range(points):
        coeff = 2.0 * np.sqrt(path[j]) * dmu  # [n]
        means, errs = [], []
        for r in results[j * replicas:(j + 1) * replicas]:
            mean, err, _ = mean_and_error((r.kinetic_cv_atoms @ coeff)[r.trajectory_steps * timestep >= discard])
            means.append(mean)
            errs.append(err)
        integrand[j] = np.mean(means)
        error[j] = np.sqrt(np.sum(np.square(errs))) / replicas
    return IsotopeTI(delta_f=float(wts @ integrand), error=float(np.sqrt(wts ** 2 @ error ** 2)),
                     delta_f_classical=float(_classical(atoms, m0, m1, temperature).sum()), lambdas=lam, weights=wts,
                     integrand=integrand, integrand_error=error, masses=path, m0=m0, m1=m1, results=results)


@dataclass
class IsotopeFEP:
    """Result of :func:`isotope_fep` (energies in eV).

    Attributes
    ----------
    delta_f, error : float
        ``F(m1) - F(m0)`` and its standard error.
    delta_f_classical : float
        ``-(3/2) kB T sum_i ln(m1_i/m0_i)`` (``kB T/2`` per free component of an atom with fixed components).
    delta_v : list of numpy.ndarray
        ``dV`` at every frame after ``discard``, one array per replica (eV): the bead-averaged potential change of the
        scaled paths (``method="sc"``), or ``(1/P) sum_i (m1_i/m0_i - 1) U_i`` with ``U_i`` atom ``i``'s spring
        energy (``method="td"``).
    m0, m1 : numpy.ndarray
        Initial and target masses ``[n]``.
    results : list of PIMDResult
        The sampling walkers at ``m0`` (their frames hold every bead).
    delta_f_atoms, error_atoms : numpy.ndarray or None
        With ``per_atom=True``: ``F`` of substituting each changed atom alone (the others at ``m0``) minus
        ``F(m0)``, and its standard error, ``[n]`` (NaN for unchanged atoms). Site-resolved values for
        fractionation; their errors are correlated (the same frames).
    delta_v_atoms : list of numpy.ndarray or None
        With ``per_atom=True``: ``dV`` of each changed atom alone, one ``[frames, changed atoms]`` array per replica
        (for errors of site averages from the spread over replicas).
    method : str
        ``"sc"`` (scaled coordinates) or ``"td"`` (thermodynamic, #528).
    temperature : float or None
        The temperature (K).
    ti_reference : list of numpy.ndarray or None
        For reweight="ti", the sampling-mass TI force-squared correction per retained frame in eV.
        In this case delta_v and delta_v_atoms include the change in that correction on substitution.
    analysis_seconds, bead_evaluations : float, int
        Wall time spent on the estimator after sampling and number of full-bead geometries evaluated
        by the analysis. In a paired estimate each method includes its shareable original-path work,
        so it can be compared with the cost of running that method alone. A batched model call can
        evaluate many geometries. A contracted correction,
        when present, adds work on its reduced bead set.
    """

    delta_f: float
    error: float
    delta_f_classical: float
    delta_v: list
    m0: np.ndarray
    m1: np.ndarray
    results: list
    delta_f_atoms: Optional[np.ndarray] = None
    error_atoms: Optional[np.ndarray] = None
    delta_v_atoms: Optional[list] = None
    method: str = "sc"
    temperature: Optional[float] = None
    ti_reference: Optional[list] = None  # sampling-mass TI potential per frame, eV (#528)
    analysis_seconds: float = 0.0
    bead_evaluations: int = 0

    @property
    def quantum_excess(self) -> float:
        """``delta_f - delta_f_classical``: the nuclear quantum contribution (eV)."""
        return self.delta_f - self.delta_f_classical

    def fractionation(self, a, b):
        """Free-energy difference (eV) and correlated error for two substituted sites or site groups.

        A site group is a sequence of interchangeable atomic indices. Its partition ratio is the
        arithmetic mean of the individual substitution ratios. The heavy-isotope fractionation
        factor between b and a is exp(value / kBT). Supply per_atom=True to isotope_fep.
        """
        if np.intersect1d(a, b).size:
            raise ValueError("the two substituted site groups must be disjoint")
        fa, wa = self._group(a)
        fb, wb = self._group(b)
        return fa - fb, _log_ratio_error(wa, wb, units.kB * self.temperature)

    def site_substitution(self, sites):
        """Substitution free energy and correlated error (eV) for a group of interchangeable sites."""
        free, weights = self._group(sites)
        kt = units.kB * self.temperature
        ref = ([np.ones_like(w) for w in weights] if self.ti_reference is None else
               _normalised_weights(self.ti_reference, 1 / kt)[1])
        return free, _log_ratio_error(weights, ref, kt)

    def site_effective_samples(self, sites):
        """Kish count of retained frames from the pooled site's numerator weights (before autocorrelation)."""
        _, weights = self._group(sites)
        w = np.concatenate(weights)
        return float(w.sum() ** 2 / (w @ w))

    def swap_acceptance(self):
        """Mean Metropolis acceptance from m0 to m1 and its correlation-aware standard error.

        Exchange the masses of two atoms of the same element. SC scales both internal paths about
        their centroids; TD keeps the paths fixed. The average uses the perturbations already evaluated
        on the equilibrium frames at m0. With fourth-order reweighting it uses the sampling-mass TI
        weights too. The reverse direction requires equilibrium frames at m1.
        """
        from .statistics import _pooled

        changed = np.flatnonzero(self.m0 != self.m1)
        if len(changed) != 2 or not np.array_equal(self.m0[changed], self.m1[changed][::-1]):
            raise ValueError("swap_acceptance requires the exchange of two distinct isotope masses")
        run = self.results[0]
        if run.atoms.numbers[changed[0]] != run.atoms.numbers[changed[1]]:
            raise ValueError("the two isotope swap sites must have the same element")
        if any(run.config.get(key) is not None for key in ("freeze_centroid", "constrain_centroid")):
            raise ValueError("swap_acceptance requires unconstrained centroids")
        kt = units.kB * self.temperature
        # Integrate out the momenta and include the proposal's Jacobian. The residual mass
        # prefactor cancels for sites with equal numbers of free Cartesian components.
        prefactor = self.delta_f_classical if run.atoms.constraints else 0.
        if self.method == "td":
            prefactor *= run.config["beads"]
        accept = [np.exp(-np.maximum(dv + prefactor, 0.) / kt) for dv in self.delta_v]
        if self.ti_reference is None:
            return _pooled([mean_and_error(a) for a in accept])
        _, weights = _normalised_weights(self.ti_reference, 1 / kt)
        mean = np.mean([np.mean(w * a) for w, a in zip(weights, accept)])
        _, error = _pooled([mean_and_error(w * (a - mean)) for w, a in zip(weights, accept)])
        return float(mean), error

    def _group(self, sites):
        if self.delta_v_atoms is None:
            raise ValueError("site analysis needs the per-atom perturbations of isotope_fep(..., per_atom=True)")
        changed = list(np.flatnonzero(self.m1 != self.m0))
        g = np.atleast_1d(sites)
        if (g.ndim != 1 or not len(g) or g.dtype.kind not in "iu" or len(np.unique(g)) != len(g)
                or any(i not in changed for i in g)):
            raise ValueError(f"each group must contain distinct substituted atom indices (changed: {changed})")
        kt = units.kB * float(self.temperature)
        energies = self.delta_f_atoms[g]
        shift = energies.min()
        mix = np.exp(-(energies - shift) / kt)
        free = shift - kt * np.log(mix.mean())
        total = [np.zeros(len(d)) for d in self.delta_v_atoms]
        for atom, part in zip(g, mix / mix.sum()):
            col = changed.index(atom)
            d = [dv[:, col] for dv in self.delta_v_atoms]
            if self.ti_reference is not None:
                d = [v + ref for v, ref in zip(d, self.ti_reference)]
            _, normalised = _normalised_weights(d, 1 / kt)
            for sample, w in zip(total, normalised):
                sample += part * w
        return float(free), total


@dataclass
class IsotopeFEPComparison:
    """Scaled-coordinate and thermodynamic estimates on the same saved paths.

    analysis_seconds is the measured wall time for both analyses after sampling. Each method's
    bead_evaluations includes the original-path geometries it needs. shared_bead_evaluations
    counts geometries used by both methods, and bead_evaluations counts the actual total once.
    """

    sc: IsotopeFEP
    td: IsotopeFEP
    shared_bead_evaluations: int = 0
    analysis_seconds: float = 0.0

    @property
    def bead_evaluations(self) -> int:
        """Full-bead geometries evaluated in the combined analysis."""
        return self.sc.bead_evaluations + self.td.bead_evaluations - self.shared_bead_evaluations

    def site_difference(self, sites):
        """TD minus SC site substitution energy and paired, correlation-aware standard error (eV)."""
        td, wtd = self.td._group(sites)
        sc, wsc = self.sc._group(sites)
        # The same sampled-mass TI denominator appears in both log ratios and cancels.
        return td - sc, _log_ratio_error(wtd, wsc, units.kB * self.td.temperature)


def _normalised_weights(series, beta):
    """Free-energy perturbation and weights divided by their pooled replica mean."""
    shift = min(float(d.min()) for d in series)
    weights = [np.exp(-beta * (d - shift)) for d in series]
    mean = np.mean([w.mean() for w in weights])
    return shift - np.log(mean) / beta, [w / mean for w in weights]


def _log_ratio_error(numerator, denominator, kt):
    errors = [mean_and_error(kt * (n - d))[1] for n, d in zip(numerator, denominator)]
    return float(np.linalg.norm(errors) / len(errors))


def exponential_average(series, beta: float):
    """``(-kB T ln <exp(-beta dV)>, error)`` (eV) over the replicas' series ``dV`` (a list of arrays, eV): the mean of
    the replicas' correlation-aware means of ``exp(-beta (dV - shift))``, its error propagated to the logarithm."""
    kt = 1.0 / beta
    shift = min(float(d.min()) for d in series)
    stats = [mean_and_error(np.exp(-beta * (d - shift))) for d in series]
    mean = float(np.mean([m for m, _, _ in stats]))
    err = float(np.sqrt(np.sum([e * e for _, e, _ in stats])) / len(stats))
    return shift - kt * np.log(mean), kt * err / mean


@dataclass
class QuantumExcess:
    """Result of :func:`quantum_excess_free_energy` (energies in eV).

    Attributes
    ----------
    delta_f, error : float
        ``F_quantum - F_classical`` at the masses ``m``, and its standard error (sampling only).
    lambdas, weights : numpy.ndarray
        Gauss-Legendre nodes on ``(0, 1]`` (the masses are ``m / lambda^2``) and weights.
    integrand, integrand_error : numpy.ndarray
        ``d (F - F_classical) / d lambda`` at each node and its standard error (replicas combined).
    masses : numpy.ndarray
        Masses at the nodes ``[points, n]`` (amu).
    m : numpy.ndarray
        The masses ``[n]``.
    results : list of PIMDResult
        The walkers, point-major (``points x replicas``).
    """

    delta_f: float
    error: float
    lambdas: np.ndarray
    weights: np.ndarray
    integrand: np.ndarray
    integrand_error: np.ndarray
    masses: np.ndarray
    m: np.ndarray
    results: list


def quantum_excess_free_energy(atoms, model, beads: int, temperature: float = 300.0, points: int = 6,
                               replicas: int = 1, steps: int = 20000, discard: float = 1000.0,
                               trajectory_interval: int = 10, masses=None, init: str = "free", run_dir=None,
                               **pimd_kwargs) -> QuantumExcess:
    """The nuclear quantum part of the free energy, ``F_quantum - F_classical``, of ``atoms`` at the masses
    ``masses`` by mass thermodynamic integration from the classical limit (#535).

    :func:`isotope_free_energy` starts from finite masses; its classical term ``-(3/2) kB T ln(m1/m0)`` diverges for
    an infinite starting mass. Integrating the excess instead converges: along ``m_i(lambda) = m_i / lambda^2``
    (``lambda`` = 0 is infinitely heavy, that is classical, and 1 the given masses),
    ``dF/dlambda = sum_i 2 <K_i> / lambda`` with ``K_i`` the centroid-virial kinetic energy, and the classical part
    ``sum_i (d_i/2) kB T`` (``d_i`` free Cartesian components) gives

    ``F_q - F_cl = int_0^1 sum_i 2 (<K_i> - (d_i/2) kB T) / lambda d lambda``,

    whose integrand vanishes like ``lambda`` at ``lambda = 0`` (the excess kinetic energy falls as ``1/m``). Gauss-
    Legendre nodes avoid ``lambda = 0``; every (node, replica) is a walker of one batched run. One bead gives zero
    exactly. This is the quantum step of a crystal free energy (harmonic reference, classical anharmonic
    integration, then this), with the classical free energy from elsewhere.

    Parameters are those of :func:`isotope_free_energy`, with ``masses`` the masses at which the excess is wanted
    (``None``: the structure's) and no target or initial masses.
    """
    import inspect

    from .driver import pimd

    for key in ("bias", "checkpoint_dir", "structure_ids", "structures", "barostat", "initial_masses", "exchange"):
        if key in pimd_kwargs:
            raise ValueError(f"quantum_excess_free_energy does not accept {key!r}")
    from .gle import require_canonical

    require_canonical(pimd_kwargs.get("thermostat"), "quantum_excess_free_energy")
    _refuse_com(atoms, "quantum_excess_free_energy")
    if int(points) < 1 or int(replicas) < 1:
        raise ValueError("points and replicas must be positive")
    timestep = float(pimd_kwargs.get("timestep", inspect.signature(pimd).parameters["timestep"].default))
    _check_frames(steps, timestep, trajectory_interval, discard)
    try:
        temperature = float(temperature)
    except TypeError:
        raise ValueError("quantum_excess_free_energy takes one temperature") from None
    if isinstance(masses, dict):
        check_mass_elements(masses, [atoms])
    m = resolve_masses(atoms, masses)
    lam, wts = gauss_legendre(points)
    path = np.stack([m / (x * x) for x in lam])  # [points, n]
    from .driver import fixed_coordinates
    from .rpmd import _stages

    fixed = fixed_coordinates([atoms])
    dof = np.full(len(m), 3.0) if fixed is None else 3.0 - fixed[0].sum(1)
    kt = units.kB * temperature
    stage = _stages(run_dir, "quantum_excess_free_energy", dict(atoms=atoms, beads=beads, temperature=temperature,
                                                                points=points, replicas=replicas, steps=steps,
                                                                trajectory_interval=trajectory_interval,
                                                                masses=masses, init=init, **pimd_kwargs))
    walker_masses = [path[j] for j in range(int(points)) for _ in range(int(replicas))]
    results = pimd([atoms.copy() for _ in walker_masses], model, beads=beads, temperature=temperature, steps=steps,
                   masses=walker_masses, trajectory_interval=trajectory_interval, init=init,
                   checkpoint_dir=stage("sampling"), **pimd_kwargs)
    if any(r.failed for r in results):
        raise RuntimeError("a walker stopped on a non-finite energy or force; the integrand is incomplete")
    integrand, error = np.zeros(int(points)), np.zeros(int(points))
    for j in range(int(points)):
        means, errs = [], []
        for r in results[j * int(replicas):(j + 1) * int(replicas)]:
            excess = (r.kinetic_cv_atoms - 0.5 * dof * kt).sum(1) * (2.0 / lam[j])
            mean, err, _ = mean_and_error(excess[r.trajectory_steps * timestep >= discard])
            means.append(mean)
            errs.append(err)
        integrand[j] = np.mean(means)
        error[j] = np.sqrt(np.sum(np.square(errs))) / int(replicas)
    return QuantumExcess(delta_f=float(wts @ integrand), error=float(np.sqrt(wts ** 2 @ error ** 2)), lambdas=lam,
                         weights=wts, integrand=integrand, integrand_error=error, masses=path, m=m, results=results)


def bead_energies(model, atoms, beads, max_atoms=None, chunk: int = 256, *, contraction=None):
    """Energy of each bead of each frame ([F, P, n, 3] to [F, P], in eV).

    With contraction, a bead includes the mean correction on the contracted path,
    matching the potential used by the sampler. Frames are evaluated in batches of chunk.
    """
    evaluate = _bead_evaluator(model, atoms, np.shape(beads)[1], max_atoms, contraction)
    return evaluate(beads, chunk=chunk)[0]


def _bead_evaluator(model, atoms, beads, max_atoms, contraction):
    """Load both sides of the sampled Hamiltonian once across all perturbations."""
    from functools import partial

    from ..model import resolve_potential
    from ..multi_gpu import MultiGPU
    from .forces import resolve_contraction

    # Pool models are replicas of the same potential. Re-evaluate stored frames on its first device.
    model = model.models[0] if isinstance(model, MultiGPU) else model
    tm = resolve_potential(model, "bead_energies", needs=(("compute_torch", "engine"),))
    correction = resolve_contraction(tm, contraction, beads)
    return partial(_bead_observables, tm, atoms, max_atoms, correction)


def _bead_observables(tm, atoms, max_atoms, correction, beads, chunk=256, *, force_square=False):
    """Per-bead energies and optionally the bead-averaged squared force per atom and frame."""
    import torch

    from .forces import path_forces
    from .state import RingPolymerState

    chunk = count("chunk", chunk)
    periodic = resolve_pbc(atoms)
    dev = torch.device(tm.device) if tm.is_cuda else torch.device("cpu")
    beads = np.asarray(beads, dtype=np.float64)
    F, P, n = beads.shape[:3]
    out = np.zeros((F, P))
    f2 = np.empty((F, n)) if force_square else None
    for f0 in range(0, F, chunk):
        f1 = min(F, f0 + chunk)
        W = f1 - f0
        st = RingPolymerState.build([atoms.positions] * W, [atoms.numbers] * W, [atoms.get_masses()] * W,
                                    np.repeat(atoms.cell.array[None], W, 0), [periodic] * W,
                                    np.arange(W), np.full(W, 300.0), P, dev)
        st.q.copy_(torch.as_tensor(beads[f0:f1].transpose(1, 0, 2, 3).reshape(P, W * n, 3), device=dev))
        adapter = path_forces(tm, st, [atoms] * W, correction, max_atoms=max_atoms)
        energy, force, _ = adapter(st, rebuild=True)
        out[f0:f1] = energy.detach().cpu().numpy().T
        if force_square:
            f2[f0:f1] = force.square().sum(-1).mean(0).reshape(W, n).detach().cpu().numpy()
    return out, f2


def _td_delta_v_atoms(q, m0, m1, temperature, config):
    """Per-frame per-atom change in the spring action divided by beta, at fixed bead coordinates."""
    beads = q.shape[1]
    omega2 = _mode_frequencies(config, beads, temperature) ** 2
    modes = np.einsum("sk,fsia->fkia", transform(beads), q)
    return 0.5 * (m1 - m0) / beads * np.einsum("k,fki->fi", omega2, (modes * modes).sum(-1))


def isotope_fep(atoms, model, masses, beads: int, temperature: float = 300.0, replicas: int = 1,
                steps: int = 20000, discard: float = 1000.0, trajectory_interval: int = 10, initial_masses=None,
                init: str = "free", run_dir=None, per_atom: bool = False, method: str = "sc", reweight=None,
                **pimd_kwargs) -> IsotopeFEP | IsotopeFEPComparison:
    """Isotope substitution free energy ``F(m1) - F(m0)`` of ``atoms`` by free-energy perturbation from one
    run at ``m0`` (see the module docstring).

    Parameters are those of :func:`isotope_free_energy` without ``points``: ``replicas`` independent walkers at
    ``m0``; every ``trajectory_interval`` steps after ``discard`` (fs) a frame's beads are scaled and evaluated.
    ``run_dir`` checkpoints the sampling under ``run_dir/sampling`` and resumes it (#144 conventions).
    With ``per_atom=True``, the estimator substitutes each changed atom individually and records
    its free energy in ``delta_f_atoms``. Use :meth:`IsotopeFEP.fractionation` to compare two sites.

    ``method="td"`` uses the thermodynamic perturbation instead (#528; Ceriotti and Markland, J. Chem. Phys. 138,
    014112 (2013)): at fixed bead positions the mass enters only through the spring energy, linear in it for Trotter
    and Eco springs, and the kinetic prefactor ``(m1/m0)^(d P/2)`` (``d`` free Cartesian components), so
    ``F(m1) - F(m0) = -(d P/2) kB T ln(m1/m0) - kB T ln <exp(-(beta/P) sum_i (m1_i/m0_i - 1) U_i)>``. It needs no
    potential evaluations (``per_atom`` is free), but its variance grows with ``P`` and the mass ratio, since the
    large prefactor term is cancelled by the average; prefer ``"sc"`` for large ``P`` or mass ratios.
    With reweight="ti", both methods target the fourth-order Takahashi–Imada partition function
    (Cheng and Ceriotti 2014, Appendix B). The mass-dependent force-squared potential is evaluated on
    original and, for SC, scaled paths. The sample is reweighted at its original masses as well.
    A single substituted atom shares the joint and per-site SC evaluation. With ``method="both"``,
    the two estimators share the original-path TI force squares on each walker's retained bead frames
    and return an :class:`IsotopeFEPComparison`. Its ``site_difference`` includes the covariance
    of the estimators when calculating the uncertainty. Each estimate reports its analysis time and
    extra bead evaluations independently of sampling.
    """
    import inspect

    from .driver import pimd

    for key in ("bias", "checkpoint_dir", "structure_ids", "structures", "beads_in_trajectory", "masses",
                "barostat", "exchange"):
        if key in pimd_kwargs:
            raise ValueError(f"isotope_fep does not accept {key!r}")
    if reweight not in (None, "ti"):
        raise ValueError("reweight must be None or 'ti' for fourth-order Takahashi-Imada isotope estimators")
    if reweight and (pimd_kwargs.get("path_integral", "trotter") != "trotter" or atoms.constraints
                     or any(pimd_kwargs.get(k) is not None for k in ("contraction", "freeze_centroid",
                                                                     "constrain_centroid"))):
        raise ValueError("fourth-order isotope estimators require unconstrained, full-bead Trotter sampling")
    if pimd_kwargs.get("path_integral") == "suzuki-chin":
        raise ValueError("isotope_fep does not include the Suzuki-Chin force-squared perturbation")
    from .gle import require_canonical

    require_canonical(pimd_kwargs.get("thermostat"), "isotope_fep")
    _refuse_com(atoms, "isotope_fep")
    if int(replicas) < 1:
        raise ValueError("replicas must be positive")
    if method not in ("sc", "td", "both"):
        raise ValueError(f"method must be 'sc' (scaled coordinates), 'td' (thermodynamic), or 'both', got {method!r}")
    timestep = float(pimd_kwargs.get("timestep", inspect.signature(pimd).parameters["timestep"].default))
    _check_frames(steps, timestep, trajectory_interval, discard)
    try:
        temperature = float(temperature)
    except TypeError:
        raise ValueError("isotope_fep takes one temperature") from None
    for m in (masses, initial_masses):
        if isinstance(m, dict):
            check_mass_elements(m, [atoms])
    m0 = resolve_masses(atoms, initial_masses)
    m1 = resolve_masses(atoms, masses)
    from .rpmd import _stages

    stage = _stages(run_dir, "isotope_fep", dict(atoms=atoms, masses=masses, beads=beads, temperature=temperature,
                                                 replicas=replicas, steps=steps,
                                                 trajectory_interval=trajectory_interval,
                                                 initial_masses=initial_masses, init=init, **pimd_kwargs),
                    mutable=("checkpoint_interval",))
    results = pimd([atoms.copy() for _ in range(int(replicas))], model, beads=beads, temperature=temperature,
                   steps=steps, masses=[m0] * int(replicas), trajectory_interval=trajectory_interval,
                   beads_in_trajectory=True, init=init, checkpoint_dir=stage("sampling"), **pimd_kwargs)
    if any(r.failed for r in results):
        raise RuntimeError("a walker stopped on a non-finite energy or force")
    options = dict(atoms=atoms, model=model, results=results, m0=m0, m1=m1, beads=beads, temperature=temperature,
                   timestep=timestep, discard=discard, per_atom=per_atom, reweight=reweight,
                   max_atoms=pimd_kwargs.get("max_atoms"), contraction=pimd_kwargs.get("contraction"))
    return _estimate_fep(method, **options)


def _estimate_fep(method, *, atoms, model, results, m0, m1, beads, temperature, timestep, discard, per_atom,
                  reweight, max_atoms, contraction):
    start = perf_counter()
    use_sc, use_td = method != "td", method != "sc"
    changed = np.flatnonzero(m1 != m0)
    beta = 1.0 / (units.kB * temperature)
    ti_scale = (beta * units.hbar / int(beads)) ** 2 / 24
    needs_reference = reweight is not None or (use_sc and changed.size > 0 and beads > 1)
    if needs_reference:
        evaluate = _bead_evaluator(model, atoms, beads, max_atoms, contraction)
    reference_seconds = perf_counter() - start if needs_reference else 0.
    reference_beads = scaled_beads = 0
    sc_seconds = td_seconds = 0.
    sc_samples, td_samples, refs = [], [], []
    ratio = np.sqrt(m0 / m1)
    for r in results:
        q = r.trajectory[r.trajectory_steps * timestep >= discard]
        if not len(q):
            raise ValueError("no saved bead frames remain after discard")
        base = f2 = ref = None
        if needs_reference:
            tick = perf_counter()
            energies, f2 = evaluate(q, force_square=bool(reweight))
            base = energies.mean(1)
            if reweight:
                ref = ti_scale * (f2 / m0).sum(1)
                refs.append(ref)
            reference_beads += len(q) * beads
            reference_seconds += perf_counter() - tick
        if use_td:
            tick = perf_counter()
            dv = _td_delta_v_atoms(q, m0, m1, temperature, r.config)
            if reweight:
                dv += ti_scale * f2 * (1 / m1 - 1 / m0)
            td_samples.append((dv.sum(1), dv[:, changed] if per_atom else None))
            td_seconds += perf_counter() - tick
        if use_sc:
            tick = perf_counter()
            qc = q.mean(1, keepdims=True)

            def scaled_perturbation(sites):
                nonlocal scaled_beads
                difference = np.zeros(len(q))
                if not len(sites):
                    return difference
                scaled_f2 = f2
                if beads > 1:
                    scaled = q.copy()
                    centre = qc[:, :, sites]
                    scaled[:, :, sites] = centre + ratio[sites, None] * (q[:, :, sites] - centre)
                    energy, scaled_f2 = evaluate(scaled, force_square=bool(reweight))
                    scaled_beads += len(q) * beads
                    difference = energy.mean(1) - base
                if reweight:
                    target = m0.copy()
                    target[sites] = m1[sites]
                    difference += ti_scale * (scaled_f2 / target).sum(1) - ref
                return difference

            joint = scaled_perturbation(changed)
            sites = None
            if per_atom:
                sites = np.empty((len(q), len(changed)))
                for col, atom in enumerate(changed):
                    sites[:, col] = joint if len(changed) == 1 else scaled_perturbation([atom])
            sc_samples.append((joint, sites))
            sc_seconds += perf_counter() - tick

    settings = dict(atoms=atoms, m0=m0, m1=m1, changed=changed, beads=beads, temperature=temperature,
                    beta=beta, per_atom=per_atom, results=results, refs=refs if reweight else None)
    if use_sc:
        sc = _fep_result("sc", sc_samples, reference_seconds + sc_seconds, reference_beads + scaled_beads, **settings)
    if use_td:
        td = _fep_result("td", td_samples, (reference_seconds if reweight else 0.) + td_seconds,
                         reference_beads if reweight else 0, **settings)
    if method == "both":
        return IsotopeFEPComparison(sc, td, td.bead_evaluations, perf_counter() - start)
    result = sc if use_sc else td
    result.analysis_seconds = perf_counter() - start
    return result


def _fep_result(method, samples, analysis_seconds, bead_evaluations, *, atoms, m0, m1, changed, beads,
                temperature, beta, per_atom, results, refs):
    start = perf_counter()
    dvs = [v for v, _ in samples]
    dv_atoms = [site for _, site in samples] if per_atom else None

    def perturb(series):
        if refs is None:
            return exponential_average(series, beta)
        # Divide out the TI partition factor at the sampling masses. Fluctuations
        # of this denominator are correlated with those of the numerator.
        num, wn = _normalised_weights([dv + ref for dv, ref in zip(series, refs)], beta)
        den, wd = _normalised_weights(refs, beta)
        return num - den, _log_ratio_error(wn, wd, 1 / beta)

    classical_atoms = _classical(atoms, m0, m1, temperature)
    prefactor = classical_atoms * (int(beads) if method == "td" else 1)  # td: the kinetic prefactor of P beads
    excess, error = perturb(dvs)
    f_atoms = e_atoms = None
    if per_atom:
        f_atoms, e_atoms = np.full(len(m0), np.nan), np.full(len(m0), np.nan)
        for k, i in enumerate(changed):
            f, e = perturb([d[:, k] for d in dv_atoms])
            f_atoms[i], e_atoms[i] = prefactor[i] + f, e
    classical = float(classical_atoms.sum())
    return IsotopeFEP(delta_f=float(prefactor.sum()) + excess, error=error, delta_f_classical=classical, delta_v=dvs,
                      m0=m0, m1=m1, results=results, delta_f_atoms=f_atoms, error_atoms=e_atoms,
                      delta_v_atoms=dv_atoms if per_atom else None, method=method, temperature=temperature,
                      ti_reference=refs, analysis_seconds=analysis_seconds + (perf_counter() - start),
                      bead_evaluations=bead_evaluations)
