"""RPMD rate constants by the Bennett-Chandler factorisation.

Craig and Manolopoulos, J. Chem. Phys. 122, 084106 (2005); 123, 034102 (2005). The reaction coordinate is one
Cartesian component of one atom's centroid, ``xi = q_c[atom, axis]``, or a collective variable of the centroid
(``cv=``, :mod:`turbomace.pimd.cv`), with the dividing surface at ``xi = x_b``. The rate is ``k = k_QTST kappa``:

* **QTST** from the centroid free-energy profile, by thermodynamic integration of the mean centroid force with
  the coordinate frozen (``pimd(..., freeze_centroid=...)``): ``F(x_b) - F(x_r) = -int <f_c> d xi`` over
  Gauss-Legendre nodes between the reactant point ``x_r`` and ``x_b`` (no Jacobian term for a Cartesian
  coordinate). For a reactant that is unbound along ``xi`` (scattering, flux per unit reactant density at ``x_r``),
  ``k_QTST = (2 pi beta m)^(-1/2) exp(-beta (F(x_b) - F(x_r)))``, a velocity (A/fs). A sampling thermostat on the
  frozen coordinate's centroid would be wrong, so the coordinate's centroid momentum is removed instead (the issue's
  "a stiff umbrella alone is not the constrained ensemble"). For a reactant bound in a well
  (``reactant="bound"``), the nodes are a uniform grid from ``x_r`` (inside the reactant's wall, where the centroid
  density is negligible) to ``x_b``, the profile ``F(x)`` is the cumulative trapezoid integral, and
  ``k_QTST = (2 pi beta m)^(-1/2) / int_{x_r}^{x_b} exp(-beta (F(x) - F(x_b))) dx``, a rate (1/fs).
* **Transmission coefficient** from shooting trajectories: ring polymers sampled with the centroid on the dividing
  surface (the internal modes and every other coordinate thermostatted), then released with fresh Maxwell-Boltzmann
  momenta at ``P T`` and run as RPMD (constant ``H_P``). ``kappa(t) = <v0 h(xi(t) - x_b)> / <v0 h(v0)>`` (signs taken
  towards the product side), and its plateau is ``kappa`` at the last time.
* **A general collective variable** ``xi(q_c)`` (``cv=DistanceCV(...)``, for example a bond-distance difference) is
  held by RATTLE on the centroid (``pimd(..., constrain_centroid=...)``), which samples the surface with the
  blue-moon weight ``Z^(1/2)``, ``Z = sum_i |grad_i xi|^2 / m_i``. Every average is reweighted by ``Z^(-1/2)``: the
  mean force is ``-dF/ds = <Z^(-1/2) (f_c . b + kB T div b)>_c / <Z^(-1/2)>_c`` with ``b = grad xi / |grad xi|^2``
  (den Otter 2000; the divergence is the Jacobian term, ``2 kB T / r`` for a distance), the flux factor
  ``(2 pi beta m)^(-1/2)`` becomes ``(2 pi beta)^(-1/2) <Z^(1/2)> = (2 pi beta)^(-1/2) / <Z^(-1/2)>_c`` on the
  dividing surface, ``v0`` is ``d xi / dt = grad xi . v_c`` and the shooting averages carry the weight ``Z^(-1/2)``
  of their starting configuration. A Cartesian ``cv`` reduces to the coordinate path above.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .. import units
from .statistics import mean_and_error, pooled_mean

__all__ = ["RPMDRate", "rpmd_rate"]


@dataclass
class RPMDRate:
    """Result of :func:`rpmd_rate` (A, fs, eV).

    Attributes
    ----------
    k, k_error : float
        ``k_QTST kappa`` and its standard error: A/fs (flux per unit reactant density along the coordinate) for an
        unbound reactant, 1/fs for a bound one.
    k_qtst, k_qtst_error : float
        The centroid QTST rate and its error.
    delta_f, delta_f_error : float
        ``F(x_b) - F(x_r)`` of the centroid for an unbound reactant, ``F(x_b) - min F`` for a bound one (eV).
    profile : numpy.ndarray or None
        For a bound reactant, the centroid free energy at the nodes relative to its minimum (eV).
    nodes, mean_force, mean_force_error : numpy.ndarray
        The integration nodes (A) and the mean centroid force along the coordinate there (eV/A): ``-dF/ds``, which
        for a collective variable includes the Jacobian term and the blue-moon reweighting.
    times, kappa, kappa_error : numpy.ndarray
        The transmission coefficient against time (fs), from the first step (``kappa -> 1`` as ``t -> 0+``).
    kappa_plateau, kappa_plateau_error : float
        ``kappa`` at the last time.
    """

    k: float
    k_error: float
    k_qtst: float
    k_qtst_error: float
    delta_f: float
    delta_f_error: float
    nodes: np.ndarray
    mean_force: np.ndarray
    mean_force_error: np.ndarray
    times: np.ndarray
    kappa: np.ndarray
    kappa_error: np.ndarray
    kappa_plateau: float
    kappa_plateau_error: float
    profile: Optional[np.ndarray] = None


def _cv_force_and_weight(cv, x, f, masses, kt):
    """Per frame of a run constrained by RATTLE on ``cv`` (centroids ``x`` and centroid forces ``f``, ``[F, n, 3]``):
    ``f_c . b + kB T div b`` with ``b = grad xi / |grad xi|^2``, whose ``Z^(-1/2)``-weighted mean is ``-dF/ds``,
    and that blue-moon weight ``Z^(-1/2)`` (module docstring)."""
    g = cv.gradient(x)
    y = np.einsum("tia,tia->t", f, g) / np.einsum("tia,tia->t", g, g) + kt * cv.divergence(x)
    return y, cv.metric(x, masses) ** -0.5


def _set_coordinate(atoms, atom, axis, value):
    a = atoms.copy()
    pos = a.positions
    pos[atom, axis] = value
    a.positions = pos
    return a


def rpmd_rate(atoms, model, atom=None, axis=None, x_reactant: float = None, x_barrier: float = None,
              beads: int = None, temperature: float = 300.0, points: int = 12, replicas: int = 4,
              sampling_steps: int = 4000, discard: float = 250.0, shooting: int = 256, shooting_steps: int = 400,
              timestep: float = 0.25, thermostat=None, seed: int = 0, reactant: str = "unbound", run_dir=None,
              cv=None, **pimd_kwargs) -> RPMDRate:
    """RPMD rate along ``xi = q_c[atom, axis]`` (or ``cv``) from ``x_reactant`` over the dividing surface
    ``x_barrier``.

    Parameters
    ----------
    atoms : ase.Atoms
        The system (isolated); the coordinate of ``atom`` along ``axis`` is replaced by each node's value.
    model : TurboMACE, str or os.PathLike
        The potential.
    atom, axis : int
        The reaction coordinate: Cartesian component ``axis`` (0, 1, 2) of atom ``atom``'s centroid. Leave both
        out with ``cv``.
    x_reactant, x_barrier : float
        The reactant point and the dividing surface (A, or the unit of ``cv``). For an unbound reactant, where the
        reactant's density is taken; for a bound one, the far end of the profile, inside the reactant's wall.
    beads : int
        ``P``. ``x_reactant``, ``x_barrier`` and ``beads`` are required.
    temperature : float
        K.
    points, replicas : int
        Nodes between ``x_reactant`` and ``x_barrier`` (Gauss-Legendre for an unbound reactant, a uniform grid
        including both ends for a bound one), and walkers per node.
    sampling_steps : int
        Steps of every constrained sampling run (nodes and dividing surface).
    discard : float
        Equilibration time (fs) left out of the averages of every sampling run.
    shooting, shooting_steps : int
        Shooting trajectories from the dividing surface and their length.
    timestep : float
        fs.
    thermostat : PILE, optional
        Sampling thermostat (default ``PILE(tau=50)``).
    seed : int
        Seed of the profile; the dividing surface and the shooting use seeds hashed from it
        (:func:`turbomace.pimd.noise.stage_seed`).
    reactant : str
        ``"unbound"`` (scattering along the coordinate) or ``"bound"`` (a well; see the module docstring).
    run_dir : str or os.PathLike, optional
        Checkpoint the three stages under ``run_dir/profile``, ``run_dir/surface`` and ``run_dir/shooting``.
        Called again with the same arguments, ``rpmd_rate`` restores finished stages, resumes an
        unfinished one and gives the uninterrupted result; ``run_dir/driver.json`` refuses other arguments
        (``discard`` may change). Pass ``checkpoint_interval`` for checkpoints within a stage.
    cv : CartesianCV or DistanceCV, optional
        A collective variable of the centroid as the reaction coordinate instead of ``atom`` and ``axis`` (see the
        module docstring). The structure is moved onto each node along ``M^-1 grad xi``; ``k`` is the flux per unit
        reactant density along ``xi`` for an unbound reactant.
    **pimd_kwargs
        Passed to every :func:`~turbomace.pimd.pimd` call (``masses``, ``max_atoms``, ``checkpoint_interval``,
        ...). ``path_integral="eco"`` is not accepted: RPMD with Eco springs is not validated. Nor are
        fixed atoms (``atoms.constraints``).
    """
    from .driver import pimd
    from .state import resolve_masses
    from .thermostats import PILE

    from .noise import stage_seed

    from .cv import CartesianCV, CentroidCV

    for key in ("bias", "checkpoint_dir", "thermostat", "initial_beads", "init", "structure_ids", "freeze_centroid",
                "constrain_centroid", "log_interval", "barostat", "exchange", "sampling_masses"):
        if key in pimd_kwargs:
            raise ValueError(f"rpmd_rate does not accept {key!r}")
    from .rpmd import check_trotter

    from .gle import require_canonical

    require_canonical(thermostat, "rpmd_rate")
    check_trotter("rpmd_rate", pimd_kwargs)
    if atoms.constraints:
        raise ValueError("rpmd_rate does not support fixed atoms or other constraints (atoms.constraints); remove them "
                         "with atoms.set_constraint()")
    if x_reactant is None or x_barrier is None or beads is None:
        raise ValueError("rpmd_rate needs x_reactant, x_barrier and beads")
    if atoms.pbc.any():
        raise ValueError("rpmd_rate needs an isolated structure")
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
        raise ValueError("rpmd_rate needs atom and axis, or cv")
    if general is None and not (0 <= int(atom) < len(atoms) and int(axis) in (0, 1, 2)):
        raise ValueError("atom must index the structure and axis must be 0, 1 or 2")
    if reactant not in ("unbound", "bound"):
        raise ValueError(f"reactant must be 'unbound' or 'bound', got {reactant!r}")
    if reactant == "bound" and int(points) < 3:
        raise ValueError("a bound reactant needs at least 3 grid points")
    if x_barrier == x_reactant:
        raise ValueError("x_barrier must differ from x_reactant")
    if min(int(points), int(replicas), int(shooting), int(shooting_steps)) < 1 or \
            not 0 <= discard < sampling_steps * timestep:
        raise ValueError("points, replicas, shooting and shooting_steps must be positive and 0 <= discard < "
                         "sampling_steps * timestep (fs)")
    try:
        temperature = float(temperature)
    except TypeError:
        raise ValueError("rpmd_rate takes one temperature") from None
    sign = 1.0 if x_barrier > x_reactant else -1.0
    masses = resolve_masses(atoms, pimd_kwargs.get("masses"))
    beta = 1.0 / (units.kB * temperature)
    kt = units.kB * temperature
    therm = PILE(tau=50.0) if thermostat is None else thermostat
    from .rpmd import _stages

    record = dict(atoms=atoms, x_reactant=x_reactant, x_barrier=x_barrier, beads=beads, temperature=temperature,
                  points=points, replicas=replicas, sampling_steps=sampling_steps, shooting=shooting,
                  shooting_steps=shooting_steps, timestep=timestep, thermostat=thermostat, seed=seed,
                  reactant=reactant, **pimd_kwargs)
    if general is None:
        atom, axis = int(atom), int(axis)
        mass = masses[atom]
        mask = np.zeros((len(atoms), 3), dtype=bool)
        mask[atom, axis] = True
        record.update(atom=atom, axis=axis)
    else:
        record.update(cv=general)
    stage = _stages(run_dir, "rpmd_rate", record)
    common = dict(beads=beads, temperature=temperature, timestep=timestep, **pimd_kwargs)

    def on_surface(v):
        if general is None:
            return _set_coordinate(atoms, atom, axis, v)
        a = atoms.copy()
        a.positions = general.place(a.positions, masses, v)
        return a

    def constrained(values, n_each, seed_, name):
        structures = [on_surface(v) for v in values for _ in range(n_each)]
        starts = [np.repeat(a.positions[None], beads, 0) for a in structures]
        hold = dict(freeze_centroid=[mask] * len(structures)) if general is None else \
            dict(constrain_centroid=(general, [v for v in values for _ in range(n_each)]))
        res = pimd(structures, model, steps=int(sampling_steps), thermostat=therm, seed=seed_, initial_beads=starts,
                   trajectory_interval=10, log_interval=int(sampling_steps), checkpoint_dir=stage(name), **hold,
                   **common)
        if any(r.failed for r in res):
            raise RuntimeError("a constrained walker stopped on a non-finite energy or force")
        return res

    def node_force(r):
        """Mean of minus dF/ds over one constrained run after ``discard``, and its error."""
        keep = r.trajectory_steps * timestep >= discard
        if general is None:
            m, e, _ = mean_and_error(r.centroid_forces[keep, atom, axis])
            return m, e
        y, w = _cv_force_and_weight(general, r.trajectory[keep], r.centroid_forces[keep], masses, kt)
        ratio = float((w * y).mean() / w.mean())
        _, e, _ = mean_and_error(w * (y - ratio) / w.mean())  # the ratio's error (linearised)
        return ratio, e

    # QTST: thermodynamic integration of the mean centroid force
    if reactant == "unbound":
        x, w = np.polynomial.legendre.leggauss(int(points))
        nodes = x_reactant + 0.5 * (x + 1.0) * (x_barrier - x_reactant)
        wts = 0.5 * w * (x_barrier - x_reactant)
    else:
        nodes = np.linspace(x_reactant, x_barrier, int(points))
    prof = constrained(nodes, int(replicas), int(seed), "profile")
    force, force_err = np.zeros(len(nodes)), np.zeros(len(nodes))
    for j in range(len(nodes)):
        force[j], force_err[j] = pooled_mean([node_force(r) for r in prof[j * replicas:(j + 1) * replicas]],
                                             f"mean force at {nodes[j]:.4g}")
    profile = None
    surface = constrained([x_barrier], int(shooting), stage_seed(seed, 1), "surface")
    if general is None:
        prefactor = np.sqrt(1.0 / (2 * np.pi * beta * mass)) * units.fs  # A/fs
        flux_rel_err = 0.0
    else:  # (2 pi beta)^(-1/2) <Z^(1/2)> on the surface = (2 pi beta)^(-1/2) / <Z^(-1/2)> in the constrained runs
        zs = [general.metric(r.trajectory[r.trajectory_steps * timestep >= discard], masses) ** -0.5 for r in surface]
        zinv = float(np.mean(np.concatenate(zs)))
        zerr = pooled_mean([mean_and_error(z) for z in zs], "flux factor")[1]
        prefactor = np.sqrt(1.0 / (2 * np.pi * beta)) / zinv * units.fs
        flux_rel_err = zerr / zinv
    if reactant == "unbound":
        delta_f = float(-(wts @ force))
        delta_f_err = float(np.sqrt((wts ** 2) @ force_err ** 2))
        k_qtst = float(prefactor * np.exp(-beta * delta_f))
        k_qtst_err = k_qtst * float(np.hypot(beta * delta_f_err, flux_rel_err))
    else:
        # G_i = F(x_i) - F(x_b) = int_{x_i}^{x_b} <f> dx (trapezoid): G = T @ force with T[i, j] the weight of node j
        n_nodes = len(nodes)
        h = (x_barrier - x_reactant) / (n_nodes - 1)
        T = np.zeros((n_nodes, n_nodes))
        for i in range(n_nodes - 1):
            T[i, i:] = h
            T[i, i] = T[i, -1] = 0.5 * h
        G = T @ force
        boltz = np.exp(-beta * (G - G.min()))
        c = np.full(n_nodes, abs(h))
        c[0] = c[-1] = 0.5 * abs(h)
        Z = c @ boltz  # int exp(-beta (F - F_b)) dx, scaled by exp(beta G.min())
        k_qtst = float(prefactor / Z * np.exp(beta * G.min()))  # 1/int exp(-beta G) = exp(beta G.min()) / Z
        dlnk = beta * (c * boltz) @ T / Z  # d ln k / d force_j
        k_qtst_err = k_qtst * float(np.sqrt(dlnk ** 2 @ force_err ** 2 + flux_rel_err ** 2))
        profile = G - G.min()
        delta_f = float(profile[-1])
        jmin = int(np.argmin(G))
        delta_f_err = float(np.sqrt(((T[jmin] - T[-1]) ** 2) @ force_err ** 2))

    # transmission coefficient: shooting from the dividing surface
    runs = pimd([on_surface(x_barrier) for _ in surface], model, steps=int(shooting_steps),
                thermostat=None, seed=stage_seed(seed, 2), initial_beads=[r.beads for r in surface],
                trajectory_interval=1, log_interval=int(shooting_steps), checkpoint_dir=stage("shooting"), **common)
    if any(r.failed for r in runs):
        raise RuntimeError("a shooting trajectory stopped on a non-finite energy or force")
    if general is None:
        xi = np.array([r.trajectory[1:, atom, axis] for r in runs])  # [N, steps]: t = dt .. (frame 0 on the surface)
        v0 = sign * np.array([r.centroid_momenta[0, atom, axis] for r in runs]) / mass
        w = np.ones(len(runs))
    else:
        x0 = np.array([r.trajectory[0] for r in runs])
        xi = np.array([general.value(r.trajectory[1:]) for r in runs])
        v0 = sign * np.einsum("nia,nia->n", general.gradient(x0),
                              np.array([r.centroid_momenta[0] for r in runs]) / masses[:, None])
        w = general.metric(x0, masses) ** -0.5  # surface configurations from the constrained ensemble
    side = (sign * (xi - x_barrier) > 0).astype(np.float64)
    a = (w * v0)[:, None] * side
    b = w * v0 * (v0 > 0)
    kappa = a.sum(0) / b.sum()
    n = len(runs)
    kappa_err = np.sqrt(((a - kappa[None] * b[:, None]) ** 2).sum(0) / (n * (n - 1))) / b.mean() if n > 1 else \
        np.full(len(kappa), np.nan)
    kp, kp_err = float(kappa[-1]), float(kappa_err[-1])
    k = k_qtst * kp
    k_err = abs(k) * float(np.hypot(k_qtst_err / k_qtst, kp_err / kp)) if kp != 0 else float("nan")
    return RPMDRate(k=k, k_error=k_err, k_qtst=k_qtst, k_qtst_error=k_qtst_err, delta_f=delta_f,
                    delta_f_error=delta_f_err, nodes=nodes, mean_force=force, mean_force_error=force_err,
                    times=np.arange(1, xi.shape[1] + 1) * float(timestep), kappa=kappa, kappa_error=kappa_err,
                    kappa_plateau=kp, kappa_plateau_error=kp_err, profile=profile)
