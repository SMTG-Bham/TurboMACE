"""Ring-polymer molecular dynamics: RPMD and thermostatted RPMD (#63).

RPMD (Craig and Manolopoulos, J. Chem. Phys. 121, 3368 (2004)) approximates the Kubo-transformed quantum
correlation function of position-dependent operators by classical correlation functions of the ring-polymer
centroid, ``C(t) ~ <A(q_c(0)) B(q_c(t))>``, sampled from the canonical ring-polymer distribution and propagated with
``H_P`` and the physical masses. It is exact at ``t = 0``, exact for all ``t`` in a harmonic potential (for linear
operators) and exact in the classical limit. TRPMD (Rossi, Ceriotti and Manolopoulos, J. Chem. Phys. 140, 234116
(2014)) adds the PILE friction ``gamma_k = 2 lambda omega_k`` to the internal modes only (the centroid stays
unthermostatted), which damps the spurious internal-mode resonances of RPMD spectra; ``lambda = 0.5`` is their
choice.

:func:`rpmd` prepares the ensemble and runs the dynamics in two batched :func:`~turbomace.pimd.pimd` calls:

1. **Starting points.** Every trajectory is one walker, equilibrated in the canonical ensemble at ``P T`` with
   PILE-L from free ring-polymer paths. Walkers have independent noise, so their final paths are independent
   samples. Switching a sampling thermostat or a bias off does not by itself give this ensemble; the run must be
   unbiased and thermostatted.
2. **Dynamics.** From those paths, with momenta drawn fresh from the Maxwell-Boltzmann distribution at ``P T`` with
   the physical masses: constant ``H_P`` (RPMD) or ``PILE(tau=None, pile_lambda)`` (TRPMD).

The dynamics is stationary, so each trajectory's correlation functions average over all time origins; the errors are
the standard errors over trajectories. The time is approximate quantum dynamics, unlike the fictitious time of a PIMD
sampling run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import units

__all__ = ["RPMDCorrelation", "autocorrelation", "rpmd"]


def autocorrelation(series, max_lag: int):
    """Time-origin averaged autocorrelation ``c[k] = <a(t) . a(t+k)>`` of ``series`` ``[frames, ...]`` for
    ``k = 0 .. max_lag``, averaged over the trailing components (FFT, zero-padded)."""
    a = np.asarray(series, dtype=np.float64)
    nf = a.shape[0]
    if not 0 <= max_lag < nf:
        raise ValueError(f"max_lag must be in [0, {nf - 1}], got {max_lag}")
    a = a.reshape(nf, -1)
    size = 1 << int(np.ceil(np.log2(2 * nf)))
    f = np.fft.rfft(a, n=size, axis=0)
    acf = np.fft.irfft(f * np.conj(f), n=size, axis=0)[: max_lag + 1].mean(1)
    return acf / (nf - np.arange(max_lag + 1))


@dataclass
class RPMDCorrelation:
    """Centroid correlation functions of :func:`rpmd`, per Cartesian component of the selected atoms.

    Attributes
    ----------
    times : numpy.ndarray
        Lag times (fs).
    position, position_error : numpy.ndarray
        Kubo-transformed position autocorrelation ``<dq_c(0) dq_c(t)>`` (A^2), with ``dq_c`` the centroid's deviation
        from its average over all trajectories, and its standard error.
    velocity, velocity_error : numpy.ndarray
        Kubo-transformed velocity autocorrelation ``<v_c(0) v_c(t)>`` ((A/fs)^2); ``velocity[0]`` is ``kB T/m`` on
        average.
    method : str
        ``"rpmd"`` or ``"trpmd"``.
    starts, runs : list of PIMDResult
        The equilibration walkers (the starting paths) and the dynamics.
    """

    times: np.ndarray
    position: np.ndarray
    position_error: np.ndarray
    velocity: np.ndarray
    velocity_error: np.ndarray
    method: str
    starts: list
    runs: list


def _stages(run_dir, driver, args):
    """``stage(name)``: the checkpoint directory of a stage under ``run_dir`` (``None`` without one), after
    recording or checking the driver's arguments (#144)."""
    if run_dir is None:
        return lambda name: None
    from .checkpoint import driver_record

    root = driver_record(run_dir, driver, args)
    return lambda name: root / name


def rpmd(atoms, model, beads: int, temperature: float = 300.0, trajectories: int = 16, steps: int = 2000,
         timestep: float = 0.5, method: str = "rpmd", trpmd_lambda: float = 0.5, sample_interval: int = 1,
         max_lag=None, equilibration: int = 2000, prep_thermostat=None, select=None, seed: int = 0,
         run_dir=None, **pimd_kwargs) -> RPMDCorrelation:
    """RPMD or TRPMD centroid correlation functions of ``atoms``, batched over ``trajectories`` walkers.

    Parameters
    ----------
    atoms : ase.Atoms
        The system (isolated or fully periodic, fixed cell).
    model : TurboMACE or path
        The potential.
    beads : int
        ``P``.
    temperature : float
        K.
    trajectories : int
        Independent trajectories, one walker each.
    steps, timestep : int, float
        Length (steps) and timestep (fs) of every trajectory.
    method : str
        ``"rpmd"`` (constant ``H_P``) or ``"trpmd"`` (internal modes thermostatted, centroid free).
    trpmd_lambda : float
        TRPMD friction scale ``lambda`` (``gamma_k = 2 lambda omega_k``).
    sample_interval : int
        Steps between the frames used for the correlation functions.
    max_lag : int, optional
        Longest lag in frames (default half the frames).
    equilibration : int
        Steps of the thermostatted run that prepares the starting paths.
    prep_thermostat : PILE, optional
        Thermostat of that run (default ``PILE(tau=100)``).
    select : sequence of int, optional
        Atoms whose correlation functions are averaged (default all).
    seed : int
        Seed of the equilibration; the dynamics uses a seed hashed from it
        (:func:`turbomace.pimd.noise.stage_seed`).
    run_dir : path, optional
        Checkpoint the two stages under ``run_dir/equilibration`` and ``run_dir/dynamics`` (#144). Called again
        with the same arguments, ``rpmd`` restores a finished stage, resumes an unfinished one and gives the
        uninterrupted result; ``run_dir/driver.json`` refuses other arguments (``max_lag`` and ``select`` may
        change, since they only shape the analysis). Pass ``checkpoint_interval`` for checkpoints within a stage.
    **pimd_kwargs
        Passed to both :func:`~turbomace.pimd.pimd` calls (``masses``, ``max_atoms``, ``skin``,
        ``checkpoint_interval``, ...). ``bias``, ``checkpoint_dir`` (use ``run_dir``) and ``thermostat`` are not
        accepted.
    """
    from .driver import pimd
    from .state import resolve_masses
    from .thermostats import PILE

    from .noise import stage_seed

    for key in ("bias", "checkpoint_dir", "thermostat", "initial_beads", "init", "structure_ids", "log_interval"):
        if key in pimd_kwargs:
            raise ValueError(f"rpmd does not accept {key!r}")
    if method not in ("rpmd", "trpmd"):
        raise ValueError(f"method must be 'rpmd' or 'trpmd', got {method!r}")
    if int(trajectories) < 1 or int(steps) < 1 or int(sample_interval) < 1 or int(equilibration) < 0:
        raise ValueError("trajectories, steps and sample_interval must be positive and equilibration >= 0")
    if steps % sample_interval:
        raise ValueError("steps must be a multiple of sample_interval")
    try:
        temperature = float(temperature)
    except TypeError:
        raise ValueError("rpmd takes one temperature") from None
    frames = steps // sample_interval + 1
    lag = frames // 2 if max_lag is None else int(max_lag)
    if not 0 <= lag < frames:
        raise ValueError(f"max_lag must be in [0, {frames - 1}]")
    idx = np.arange(len(atoms)) if select is None else np.asarray(select, dtype=np.int64)
    masses = resolve_masses(atoms, pimd_kwargs.get("masses"))[idx]

    walkers = [atoms.copy() for _ in range(int(trajectories))]
    stage = _stages(run_dir, "rpmd", dict(atoms=atoms, beads=beads, temperature=temperature,
                                          trajectories=trajectories, steps=steps, timestep=timestep, method=method,
                                          trpmd_lambda=trpmd_lambda, sample_interval=sample_interval,
                                          equilibration=equilibration, prep_thermostat=prep_thermostat, seed=seed,
                                          **pimd_kwargs))
    common = dict(beads=beads, temperature=temperature, timestep=timestep, **pimd_kwargs)
    starts = pimd(walkers, model, steps=int(equilibration), seed=int(seed), init="free",
                  checkpoint_dir=stage("equilibration"),
                  log_interval=max(1, int(equilibration)),
                  thermostat=PILE(tau=100.0) if prep_thermostat is None else prep_thermostat, **common)
    if any(r.failed for r in starts):
        raise RuntimeError("an equilibration walker stopped on a non-finite energy or force")
    dynamics = None if method == "rpmd" else PILE(tau=None, pile_lambda=trpmd_lambda)
    runs = pimd(walkers, model, steps=int(steps), seed=stage_seed(seed, 1), thermostat=dynamics,
                log_interval=int(steps), checkpoint_dir=stage("dynamics"),
                initial_beads=[r.beads for r in starts], trajectory_interval=int(sample_interval), **common)
    if any(r.failed for r in runs):
        raise RuntimeError("a trajectory stopped on a non-finite energy or force")

    x = np.stack([r.trajectory[:, idx] for r in runs])  # [R, frames, n, 3]
    v = np.stack([r.centroid_momenta[:, idx] for r in runs]) / masses[None, None, :, None] * units.fs  # A/fs
    x = x - x.mean(axis=(0, 1), keepdims=True)
    cx = np.array([autocorrelation(a, lag) for a in x])
    cv = np.array([autocorrelation(a, lag) for a in v])
    R = len(runs)
    err = (lambda c: c.std(0, ddof=1) / np.sqrt(R)) if R > 1 else (lambda c: np.full(c.shape[1], np.nan))
    return RPMDCorrelation(times=np.arange(lag + 1) * sample_interval * float(timestep), position=cx.mean(0),
                           position_error=err(cx), velocity=cv.mean(0), velocity_error=err(cv), method=method,
                           starts=starts, runs=runs)
