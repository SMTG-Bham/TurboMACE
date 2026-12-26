"""Kinetic isotope effects by path-integral free-energy perturbation.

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

For a reactant bound in a well (``reactant="bound"``) the rate is ``(2 pi beta m_a)^(-1/2) / int exp(-beta (F(x) -
F(x_b))) dx``: the light isotope's profile comes from the mean centroid force on a grid (trapezoid), the heavy one's
from it plus ``dF`` at every node, and the ratio of the two integrals replaces the exponential above.

For a general collective variable ``xi(q_c)`` (``cv=DistanceCV(...)``, for example a bond-distance difference of a
proton transfer) the reactant and barrier ensembles are held by RATTLE on the centroid, as in
:func:`~turbomace.pimd.rpmd_rate`, which samples the surface with the blue-moon weight ``Z^(1/2)``,
``Z = sum_i |grad_i xi|^2 / m_i`` at ``m0`` (or at the ``sampling_masses``, which then replace ``m0`` in the weight
``Z_m0^(-1/2)`` below). Every average is then reweighted by ``Z_m0^(-1/2)``: the exponential
averages of ``dF``, the mean force of a bound reactant's profile (with the Jacobian term), and the flux factor. The
mass-scaled paths keep their centroids, so the heavy isotope's averages at fixed ``xi`` are the light isotope's
weighted by ``exp(-beta dV)``. The prefactor ``sqrt(m1_a / m0_a)`` becomes the ratio of the flux factors
``<Z^(1/2)>`` on the dividing surface, each in its isotope's ensemble:

``<Z_m0^(1/2)>_m0 / <Z_m1^(1/2)>_m1``, with ``<Z_m0^(1/2)>_m0 = <Z_m0^(-1/2) Z_m0^(1/2)>_c / <Z_m0^(-1/2)>_c`` and
``<Z_m1^(1/2)>_m1 = <Z_m0^(-1/2) Z_m1^(1/2) exp(-beta dV)>_c / <Z_m0^(-1/2) exp(-beta dV)>_c``

(``<>_c`` the constrained runs' averages). For one distance ``Z = 1/m_i + 1/m_j`` is constant and the prefactor is
``sqrt(mu_1 / mu_0)`` of the reduced masses. The error is then a bootstrap over the replicas at every point.

A Cartesian coordinate is held as :func:`~turbomace.pimd.rpmd_rate` holds it, by removing its centroid momentum
(``pimd(..., freeze_centroid=...)``). Two sets of replicas, at ``x_r`` and ``x_b``, run as walkers of one batched
call; each keeps its beads (``beads_in_trajectory``), which are evaluated scaled and unscaled after ``discard``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import units

__all__ = ["KineticIsotopeEffect", "kinetic_isotope_effect"]


@dataclass
class IsotopeTransmission:
    """Flux-side transmission coefficients and the uncertainty of their paired ratio over shooting time."""

    times: np.ndarray
    light: np.ndarray
    heavy: np.ndarray
    ratio: np.ndarray
    ratio_error: np.ndarray
    heavy_effective_samples: float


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
        The flux factors' ratio: ``sqrt(m1_a / m0_a)`` of a Cartesian coordinate's atom, or for a collective
        variable ``<Z_m0^(1/2)>_m0 / <Z_m1^(1/2)>_m1`` on the dividing surface (module docstring). With one bead it
        is the classical kinetic isotope effect.
    m0, m1 : numpy.ndarray
        The masses ``[n]``.
    results : list of PIMDResult
        The walkers at ``m0``: ``replicas`` at each point (``x_reactant`` then ``x_barrier``, or the nodes of a
        bound reactant's grid in order).
    nodes, profile, delta_f_profile : numpy.ndarray or None
        For a bound reactant: the grid from ``x_reactant`` to ``x_barrier``, the light isotope's centroid free
        energy on it relative to the barrier (``F_m0(x) - F_m0(x_b)``, eV) and ``F_m1(x) - F_m0(x)`` relative to
        its barrier value (``None`` for an unbound reactant).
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
    nodes: object = None
    profile: object = None
    delta_f_profile: object = None
    transmission: IsotopeTransmission | None = None

    @property
    def rpmd_ratio(self):
        """Time-dependent RPMD KIE; read it where the transmission coefficients have reached a plateau."""
        return None if self.transmission is None else self.ratio * self.transmission.ratio


def kinetic_isotope_effect(atoms, model, masses, beads: int, x_reactant: float, x_barrier: float, atom: int = None,
                           axis: int = None, temperature: float = 300.0, replicas: int = 8, steps: int = 10000,
                           discard: float = 500.0, trajectory_interval: int = 10, initial_masses=None,
                           init: str = "classical", seed: int = 0, run_dir=None, reactant: str = "unbound",
                           points: int = 12, cv=None, shooting_steps=None,
                           **pimd_kwargs) -> KineticIsotopeEffect:
    """The kinetic isotope effect ``k(m0) / k(m1)`` of the centroid quantum transition-state rate along
    ``xi = q_c[atom, axis]`` (or ``cv``) for a reactant unbound or bound along ``xi`` (module docstring), from one
    batched run at ``m0``.

    Parameters
    ----------
    atoms : ase.Atoms
        The system, isolated.
    model : TurboMACE, str or os.PathLike
        The potential.
    masses : dict or array_like
        The target masses ``m1``, as :func:`turbomace.pimd.isotope_fep` takes them (``{"H": 2.01410178}``).
    beads : int
        ``P``.
    x_reactant, x_barrier : float
        The coordinate's reactant point (where the reactant is free along ``xi``) and the dividing surface (A, or
        the unit of ``cv``).
    atom, axis : int
        The coordinate: one Cartesian component of one atom's centroid. Left out with ``cv``.
    temperature : float
        K.
    replicas : int
        Independent walkers at each node. For a bound reactant or a distance CV the ratio error uses a
        bootstrap of whole walkers at each node, with the finite-sample correction
        ``sqrt(replicas / (replicas - 1))``. With one walker, bootstrap errors are NaN.
    steps, discard, trajectory_interval :
        The run's length (steps), the equilibration left out (fs) and the frame interval (steps).
    initial_masses : dict or array_like, optional
        ``m0`` (default: the structure's masses).
    shooting_steps : int, optional
        With Trotter springs, launch one paired unthermostatted trajectory per isotope and independent
        barrier replica from its last retained frame. The heavy starting paths carry PI-FEP weights.
        ``transmission`` contains both coefficients versus time and the paired sampling error of their ratio.
        ``rpmd_ratio`` multiplies that ratio by the QTST KIE. Use enough replicas for positive flux and overlap.
    init, seed, run_dir :
        As for :func:`turbomace.pimd.isotope_fep`; ``run_dir`` checkpoints the sampling under
        ``run_dir/sampling`` and resumes it.
    reactant : str
        ``"unbound"`` (a reactant free along the coordinate; the two points above) or ``"bound"`` (a reactant in a
        well: ``points`` nodes from ``x_reactant``, inside the reactant's wall where the centroid density is
        negligible, to ``x_barrier``). For a bound reactant ``k = (2 pi beta m_a)^(-1/2) / int exp(-beta (F(x) -
        F(x_b))) dx`` (:func:`turbomace.pimd.rpmd_rate`), with the light isotope's ``F`` from the mean centroid
        force at the nodes (trapezoid) and the heavy one's from it plus ``dF`` at every node, so
        ``k_m0 / k_m1 = sqrt(m1_a/m0_a) int exp(-beta G_m1) / int exp(-beta G_m0)``; the error is a bootstrap
        over the replicas at every node.
    points : int
        Nodes of a bound reactant's grid (at least 3).
    cv : CartesianCV or DistanceCV, optional
        A collective variable of the centroid instead of ``atom`` and ``axis``, held by RATTLE with the blue-moon
        reweighting (module docstring). A ``CartesianCV`` is the same as its ``atom`` and ``axis``.
    **pimd_kwargs
        Passed to :func:`~turbomace.pimd.pimd` (``timestep``, ``thermostat``, ``max_atoms``, ``path_integral``,
        ...). ``bias``, ``checkpoint_dir``, ``freeze_centroid``, ``constrain_centroid``, ``initial_beads``,
        ``structure_ids``, ``beads_in_trajectory`` and ``masses`` are not accepted. ``sampling_masses`` act on the
        sampling only, not on ``shooting_steps``.

    Raises
    ------
    ValueError
        For refused keyword arguments, a periodic or constrained structure, a bad ``atom`` or ``axis``, both or
        neither of ``atom``/``axis`` and ``cv``, ``x_barrier == x_reactant``, non-positive ``replicas`` or a
        ``discard`` outside the run.
    TypeError
        For a ``cv`` that is not a :class:`~turbomace.pimd.CartesianCV` or :class:`~turbomace.pimd.DistanceCV`.
    """
    import inspect

    from .cv import CartesianCV, CentroidCV
    from .driver import _per_structure_masses, pimd
    from .gle import require_canonical
    from .isotopes import _bead_evaluator, _check_frames, _normalised_weights, exponential_average
    from .rates import _set_coordinate
    from .rpmd import _stages
    from .state import check_mass_elements, resolve_masses

    for key in ("bias", "checkpoint_dir", "freeze_centroid", "constrain_centroid", "initial_beads", "structure_ids",
                "beads_in_trajectory", "masses", "barostat", "exchange"):
        if key in pimd_kwargs:
            raise ValueError(f"kinetic_isotope_effect does not accept {key!r}")
    require_canonical(pimd_kwargs.get("thermostat"), "kinetic_isotope_effect")
    if pimd_kwargs.get("path_integral") == "suzuki-chin":
        raise ValueError("kinetic_isotope_effect does not include the Suzuki-Chin force-squared perturbation")
    if atoms.pbc.any():
        raise ValueError("kinetic_isotope_effect needs an isolated structure")
    if atoms.constraints:
        raise ValueError("kinetic_isotope_effect does not support constraints (atoms.constraints)")
    general = None  # the collective variable, unless the coordinate is Cartesian
    if cv is not None:
        if atom is not None or axis is not None:
            raise ValueError("give either atom and axis or cv, not both")
        if not isinstance(cv, CentroidCV):
            raise TypeError(f"cv must be a turbomace.pimd CartesianCV or DistanceCV, got {cv!r}")
        cv.check(len(atoms))
        if isinstance(cv, CartesianCV):
            atom, axis = cv.atom, cv.axis
        else:
            general = cv
    elif atom is None or axis is None:
        raise ValueError("kinetic_isotope_effect needs atom and axis, or cv")
    if general is None and not (0 <= int(atom) < len(atoms) and int(axis) in (0, 1, 2)):
        raise ValueError("atom must index the structure and axis must be 0, 1 or 2")
    if x_barrier == x_reactant:
        raise ValueError("x_barrier must differ from x_reactant")
    if reactant not in ("unbound", "bound"):
        raise ValueError(f"reactant must be 'unbound' or 'bound', got {reactant!r}")
    if reactant == "bound" and int(points) < 3:
        raise ValueError("a bound reactant needs at least 3 points")
    timestep = float(pimd_kwargs.get("timestep", inspect.signature(pimd).parameters["timestep"].default))
    if int(replicas) < 1:
        raise ValueError("replicas must be positive")
    _check_frames(steps, timestep, trajectory_interval, discard)
    if shooting_steps is not None:
        from .._validation import count
        from .rpmd import check_trotter

        shooting_steps = count("shooting_steps", shooting_steps)
        check_trotter("isotope transmission coefficients", pimd_kwargs)
        if int(replicas) < 2:
            raise ValueError("shooting needs at least two independent dividing-surface replicas")
    temperature = float(temperature)
    for m in (masses, initial_masses):
        if isinstance(m, dict):
            check_mass_elements(m, [atoms])
    m0 = resolve_masses(atoms, initial_masses)
    m1 = resolve_masses(atoms, masses)
    moving = m0  # the masses of the momenta during the sampling, which enter the blue-moon weight
    if pimd_kwargs.get("sampling_masses") is not None:
        given, = _per_structure_masses(pimd_kwargs["sampling_masses"], [atoms], True, "sampling_masses")
        moving = resolve_masses(atoms, given, base=m0, name="sampling_masses")
    R = int(replicas)
    record = dict(atoms=atoms, masses=masses, beads=beads, x_reactant=x_reactant, x_barrier=x_barrier)
    if general is None:
        atom, axis = int(atom), int(axis)
        record.update(atom=atom, axis=axis)
    else:
        record.update(cv=general)
    record.update(temperature=temperature, replicas=R, steps=steps, trajectory_interval=trajectory_interval,
                  initial_masses=initial_masses, init=init, seed=seed, reactant=reactant, points=points, **pimd_kwargs)
    stage = _stages(run_dir, "kinetic_isotope_effect", record)
    nodes = np.array([x_reactant, x_barrier]) if reactant == "unbound" else np.linspace(x_reactant, x_barrier,
                                                                                         int(points))
    if general is None:
        walkers = [_set_coordinate(atoms, atom, axis, x) for x in nodes for _ in range(R)]
        mask = np.zeros((len(atoms), 3), dtype=bool)
        mask[atom, axis] = True
        hold = dict(freeze_centroid=[mask] * len(walkers))
    else:
        placed = [general.place(atoms.positions, m0, x) for x in nodes]
        walkers = []
        for x in placed:
            for _ in range(R):
                a = atoms.copy()
                a.positions = x
                walkers.append(a)
        hold = dict(constrain_centroid=(general, [x for x in nodes for _ in range(R)]))
    results = pimd(walkers, model, beads=beads, temperature=temperature, steps=steps, masses=[m0] * len(walkers),
                   trajectory_interval=trajectory_interval, beads_in_trajectory=True, init=init, seed=seed,
                   checkpoint_dir=stage("sampling"), **hold, **pimd_kwargs)
    if any(r.failed for r in results):
        raise RuntimeError("a walker stopped on a non-finite energy or force")
    ratio = np.sqrt(m0 / m1)
    beta = 1.0 / (units.kB * temperature)
    evaluate = _bead_evaluator(model, atoms, beads, pimd_kwargs.get("max_atoms"), pimd_kwargs.get("contraction"))
    dvs = []
    for r in results:
        q = r.trajectory[r.trajectory_steps * timestep >= discard]  # [F, P, n, 3]
        if not len(q):
            raise ValueError("no saved bead frames remain after discard")
        qc = q.mean(1, keepdims=True)
        e0 = evaluate(q)[0].mean(1)
        dvs.append(evaluate(qc + ratio[None, None, :, None] * (q - qc))[0].mean(1) - e0)
    transmission = None
    if shooting_steps is not None:
        surface_cv = general if general is not None else CartesianCV(atom, axis)
        transmission = _shoot_isotopes(model, walkers[-R:], results[-R:], [v[-1] for v in dvs[-R:]],
                                       surface_cv, x_barrier, np.sign(x_barrier - x_reactant), m0, m1, moving,
                                       temperature, beads, timestep, shooting_steps, seed, stage, pimd_kwargs)
    if general is not None:
        result = _general(general, results, dvs, nodes, R, m0, m1, moving, beta, timestep, discard, reactant, seed)
        result.transmission = transmission
        return result
    prefactor = float(np.sqrt(m1[atom] / m0[atom]))
    if reactant == "unbound":
        f_r, e_r = exponential_average(dvs[:R], beta)
        f_b, e_b = exponential_average(dvs[R:], beta)
        kie = prefactor * float(np.exp(-beta * (f_r - f_b)))
        return KineticIsotopeEffect(ratio=kie, error=kie * beta * float(np.hypot(e_r, e_b)), delta_f_reactant=f_r,
                                    delta_f_reactant_error=e_r, delta_f_barrier=f_b, delta_f_barrier_error=e_b,
                                    prefactor=prefactor, m0=m0, m1=m1, results=results, transmission=transmission)
    # bound: the light profile from the mean centroid force, the heavy one shifted by dF at every node
    forces = [[float(np.mean(r.centroid_forces[r.trajectory_steps * timestep >= discard, atom, axis]))
               for r in results[j * R:(j + 1) * R]] for j in range(len(nodes))]
    series = [dvs[j * R:(j + 1) * R] for j in range(len(nodes))]

    def ratio_of(pick):
        force = np.array([np.mean([forces[j][i] for i in pick[j]]) for j in range(len(nodes))])
        df = np.array([_normalised_weights([series[j][i] for i in pick[j]], beta)[0] for j in range(len(nodes))])
        g0 = _barrier_profile(nodes, force)
        g1 = g0 + df - df[-1]
        ratio = prefactor * _boltzmann_integral(nodes, g1, beta) / _boltzmann_integral(nodes, g0, beta)
        return ratio, prefactor, df, g0

    kie, _, df, g0 = ratio_of([range(R)] * len(nodes))
    err, _, _ = _replica_errors(ratio_of, len(nodes), R, seed)
    f_r = float(df[0])
    f_b = float(df[-1])
    e_r = exponential_average(series[0], beta)[1]
    e_b = exponential_average(series[-1], beta)[1]
    return KineticIsotopeEffect(ratio=float(kie), error=err, delta_f_reactant=f_r,
                                delta_f_reactant_error=e_r, delta_f_barrier=f_b, delta_f_barrier_error=e_b,
                                prefactor=prefactor, m0=m0, m1=m1, results=results, nodes=nodes, profile=g0,
                                delta_f_profile=df - df[-1], transmission=transmission)


def _replica_errors(estimate, points, replicas, seed):
    """Bootstrap the ratio and endpoint free energies, keeping each walker's observables together.

    Resampling from R replicas uses their population variance (denominator R). Correct this to the
    sample variance (R - 1), independently of the ddof of the bootstrap draws. Exact for a linear
    statistic in the limit of many draws, first-order for a smooth ratio.
    """
    if replicas == 1:
        return (float("nan"),) * 3
    rng = np.random.default_rng(int(seed))
    draws = np.empty((200, 3))
    for row in draws:
        ratio, _, df, _ = estimate(rng.integers(replicas, size=(points, replicas)))
        row[:] = ratio, df[0], df[-1]
    return tuple(map(float, draws.std(axis=0, ddof=1) * np.sqrt(replicas / (replicas - 1))))


def _shoot_isotopes(model, atoms, surface, dv, cv, barrier, sign, m0, m1, moving, temperature, beads, timestep,
                   steps, seed, stage, options):
    from .driver import pimd
    from .noise import stage_seed

    # Use the last *saved* paths, whose potential perturbations were evaluated above.
    q = np.stack([r.trajectory[-1] for r in surface])
    centre = q.mean(1, keepdims=True)
    scaled = centre + np.sqrt(m0 / m1)[None, None, :, None] * (q - centre)
    log_w = -np.asarray(dv) / (units.kB * temperature)
    reweight = np.exp(log_w - log_w.max())
    # RATTLE sampled delta(xi-barrier) sqrt(Z), with Z of the light isotope or of its sampling masses. Both ensembles
    # originate in that same measure.
    blue_moon = cv.metric(centre[:, 0], moving) ** -0.5
    options = {k: v for k, v in options.items() if k != "sampling_masses"}  # physical dynamics
    opts = dict(options, timestep=timestep, thermostat=None, steps=steps, trajectory_interval=1,
                log_interval=steps, seed=stage_seed(seed, 3), beads=beads, temperature=temperature)
    coefficients, influences = [], []
    for name, paths, masses, weights in (("light", q, m0, blue_moon), ("heavy", scaled, m1, blue_moon * reweight)):
        runs = pimd(atoms, model, initial_beads=paths, masses=[masses] * len(surface),
                    checkpoint_dir=stage("shooting_" + name), **opts)
        if any(r.failed for r in runs):
            raise RuntimeError(f"a {name} isotope shooting trajectory stopped on a non-finite energy or force")
        gradients = cv.gradient(np.stack([r.trajectory[0] for r in runs]))
        velocities = np.stack([r.centroid_momenta[0] for r in runs]) / masses[:, None]
        flux = weights * sign * np.einsum("ria,ria->r", gradients, velocities)
        positive = np.maximum(flux, 0)
        if positive.sum() <= 0:
            raise ValueError(f"no positive {name} isotope flux in the shooting sample; use more replicas")
        product = sign * (np.stack([cv.value(r.trajectory[1:]) for r in runs]) - barrier) > 0
        samples = flux[:, None] * product
        kappa = samples.sum(0) / positive.sum()
        coefficients.append(kappa)
        influences.append((samples - kappa * positive[:, None]) / positive.mean())
    light, heavy = coefficients
    valid = heavy != 0
    ratio = np.divide(light, heavy, out=np.full(steps, np.nan), where=valid)
    influence = influences[0] - ratio * influences[1]
    se = np.divide(influence.std(axis=0, ddof=1), np.abs(heavy) * np.sqrt(len(surface)),
                   out=np.full(steps, np.nan), where=valid)
    heavy_weights = blue_moon * reweight
    ess = float(heavy_weights.sum() ** 2 / (heavy_weights @ heavy_weights))
    return IsotopeTransmission(timestep * np.arange(1, steps + 1), light, heavy, ratio, se, ess)


def _general(cv, results, dvs, nodes, R, m0, m1, moving, beta, timestep, discard, reactant, seed):
    """:func:`kinetic_isotope_effect` along a collective variable held by RATTLE (module docstring): the
    exponential averages, mean forces and flux factors reweighted by ``Z^(-1/2)`` with the masses ``moving`` of the
    sampled momenta (``m0`` without ``sampling_masses``), with a bootstrap over the replicas at every point."""
    from .rates import _cv_force_and_weight

    kt = 1.0 / beta
    frames = []  # per walker: dV, the weight Z^(-1/2), Z_m0^(1/2), Z_m1^(1/2), and the mean-force term
    for r, dv in zip(results, dvs):
        keep = r.trajectory_steps * timestep >= discard
        qc = r.trajectory[keep].mean(1)  # the centroids [F, n, 3]
        y, w = _cv_force_and_weight(cv, qc, r.centroid_forces[keep], moving, kt)
        frames.append((dv, w, cv.metric(qc, m0) ** 0.5, cv.metric(qc, m1) ** 0.5, y))
    J = len(nodes)

    def estimate(pick):
        """``(ratio, prefactor, dF at every point, profile)`` from the replicas ``pick[j]`` of every point."""
        df, force = np.zeros(J), np.zeros(J)
        for j in range(J):
            dv, w, z0, z1, y = (np.concatenate([frames[j * R + i][k] for i in pick[j]]) for k in range(5))
            a = -beta * dv
            e = np.exp(a - a.max())
            df[j] = -(np.log((w * e).sum() / w.sum()) + a.max()) / beta
            force[j] = (w * y).sum() / w.sum()
            if j == J - 1:  # the dividing surface: the flux factors' ratio
                prefactor = ((w * z0).sum() / w.sum()) / ((w * z1 * e).sum() / (w * e).sum())
        if reactant == "unbound":
            return prefactor * float(np.exp(-beta * (df[0] - df[-1]))), prefactor, df, None
        g0 = _barrier_profile(nodes, force)
        g1 = g0 + df - df[-1]
        return prefactor * _boltzmann_integral(nodes, g1, beta) / _boltzmann_integral(nodes, g0, beta), prefactor, \
            df, g0

    kie, prefactor, df, g0 = estimate([range(R)] * J)
    err, e_r, e_b = _replica_errors(estimate, J, R, seed)
    bound = reactant == "bound"
    return KineticIsotopeEffect(ratio=float(kie), error=err, delta_f_reactant=float(df[0]), delta_f_reactant_error=e_r,
                                delta_f_barrier=float(df[-1]), delta_f_barrier_error=e_b, prefactor=float(prefactor),
                                m0=m0, m1=m1, results=results, nodes=nodes if bound else None,
                                profile=g0 if bound else None, delta_f_profile=df - df[-1] if bound else None)


def _barrier_profile(nodes, force):
    """``F(x_i) - F(x_b)`` at the nodes from the mean force ``-dF/dx`` along the coordinate (trapezoid)."""
    g = np.zeros(len(nodes))
    for i in range(len(nodes) - 2, -1, -1):
        g[i] = g[i + 1] + 0.5 * (force[i] + force[i + 1]) * (nodes[i + 1] - nodes[i])
    return g


def _boltzmann_integral(nodes, g, beta):
    """``int exp(-beta g) dx`` over the nodes (trapezoid), in absolute value."""
    w = np.exp(-beta * (g - g.min()))
    return float(abs(np.trapezoid(w, nodes))) * float(np.exp(-beta * g.min()))
