"""Ring-polymer molecular dynamics: RPMD and thermostatted RPMD.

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
from .._validation import number

__all__ = ["RPMDCorrelation", "autocorrelation", "deconvolve", "langevin_kernel", "rpmd", "spectrum"]

C_CM_PER_FS = 2.99792458e-5  # speed of light, cm/fs


def autocorrelation(series, max_lag: int):
    """Time-origin averaged autocorrelation of ``series`` (FFT, zero-padded).

    ``c[k] = <a(t) . a(t+k)>`` of ``series`` ``[frames, ...]`` for ``k = 0 .. max_lag``, averaged over the trailing
    components."""
    a = np.asarray(series, dtype=np.float64)
    nf = a.shape[0]
    if not 0 <= max_lag < nf:
        raise ValueError(f"max_lag must be in [0, {nf - 1}], got {max_lag}")
    a = a.reshape(nf, -1)
    size = 1 << int(np.ceil(np.log2(2 * nf)))
    f = np.fft.rfft(a, n=size, axis=0)
    acf = np.fft.irfft(f * np.conj(f), n=size, axis=0)[: max_lag + 1].mean(1)
    return acf / (nf - np.arange(max_lag + 1))


def spectrum(times, correlation, temperature=None, window: str = "hann", padding: int = 4):
    """Spectrum of a Kubo-transformed autocorrelation, such as :attr:`RPMDCorrelation.velocity`.

    ``I(w) = int C(t) W(t) exp(-i w t) dt`` over ``-t_max .. t_max`` for an even ``C``, that is
    ``2 int_0^t_max C(t) W(t) cos(w t) dt`` (trapezoid rule), with the window ``W`` falling from 1 at ``t = 0`` to 0
    at ``t_max``. Because ``W(0) = 1``, ``int_0^inf I(w) dw / pi = C(0)`` for any window: the area is kept and only the
    line width (resolution about ``2 pi / t_max``) depends on the window and the length of the correlation. The
    velocity autocorrelation gives the power spectrum (vibrational density of states).

    Parameters
    ----------
    times : array_like
        Uniform lag times from 0 (fs), as :attr:`RPMDCorrelation.times`.
    correlation : array_like
        ``C(t)`` at ``times`` ``[lags, ...]``; trailing axes are transformed independently.
    temperature : float, optional
        K. With it, the Kubo-transformed spectrum is converted to the standard quantum line shape by the factor
        ``beta hbar w / (1 - exp(-beta hbar w))`` (1 at ``w = 0``).
    window : str
        ``"hann"`` (``cos^2(pi t / (2 t_max))``) or ``"none"``.
    padding : int
        Zero padding, as a multiple of the correlation's length (a finer frequency grid, not a better resolution).

    Returns
    -------
    wavenumbers, intensity : numpy.ndarray
        Frequencies ``w / (2 pi c)`` from 0 (cm^-1), and ``I`` in the correlation's units times fs.
    """
    t = np.asarray(times, dtype=np.float64)
    c = np.asarray(correlation, dtype=np.float64)
    if t.ndim != 1 or len(t) < 2 or c.shape[:1] != t.shape or t[0] != 0.0:
        raise ValueError("times must be uniform lags from 0 and correlation must have one row per lag")
    dt = t[1] - t[0]
    if not dt > 0 or not np.allclose(np.diff(t), dt, rtol=1e-9, atol=0.0):
        raise ValueError("times must be uniformly spaced and increasing")
    if window not in ("hann", "none"):
        raise ValueError(f"window must be 'hann' or 'none', got {window!r}")
    if int(padding) < 1:
        raise ValueError("padding must be at least 1")
    n = len(t)
    w = np.cos(0.5 * np.pi * t / t[-1]) ** 2 if window == "hann" else np.ones(n)
    cw = (c.reshape(n, -1) * w[:, None])
    cw[-1] *= 0.5  # trapezoid end weight (the c[0] weight is in the even extension below)
    size = int(padding) * 2 * n
    even = np.zeros((size, cw.shape[1]))
    even[:n] = cw
    even[size - n + 1:] = cw[:0:-1]  # c(-t) = c(t)
    spec = np.fft.rfft(even, axis=0).real * dt  # sum_k c_k w_k cos(2 pi j k / size) over the even extension
    omega = 2 * np.pi * np.fft.rfftfreq(size, d=dt)  # rad/fs
    if temperature is not None:
        x = (units.hbar / units.fs) * omega / (units.kB * float(temperature))  # beta hbar omega
        factor = np.ones_like(x)
        nz = x > 0
        factor[nz] = x[nz] / -np.expm1(-x[nz])
        spec = spec * factor[:, None]
    return omega / (2 * np.pi * C_CM_PER_FS), spec.reshape((len(omega),) + c.shape[1:])


def langevin_kernel(wavenumbers, friction: float):
    """The broadening of a Langevin thermostat on a power spectrum, as a matrix ``K`` ``[n, n]`` on a uniform
    grid of ``wavenumbers`` from 0 (cm^-1): ``y = K f`` is the spectrum (in :func:`spectrum`'s normalisation) of a
    system whose unthermostatted spectrum is ``f``, when every degree of freedom feels the friction ``friction``
    (1/fs).

    From the Langevin equation of a harmonic mode of frequency ``w0``, ``dv = -w0^2 x dt - gamma v dt + noise``, its
    velocity autocorrelation has the spectrum ``(kB T/m) 2 gamma w^2 / ((w0^2 - w^2)^2 + gamma^2 w^2)``, which keeps
    the area (``int_0^inf dw/pi`` is ``kB T/m``) and turns a line at ``w0`` (``w0 = 0`` for diffusion: the Lorentzian
    ``2 gamma/(w^2 + gamma^2)``) into a resonance of width ``gamma``. Friction that is the same for every degree of
    freedom (in mass-weighted coordinates, as for :class:`turbomace.md.Langevin` and the centroid of
    :class:`turbomace.pimd.PILE`, ``gamma = 1/tau``) leaves the normal modes of a harmonic system uncoupled, so
    ``K`` is exact for harmonic systems and an approximation otherwise."""
    nu = np.asarray(wavenumbers, dtype=np.float64)
    if nu.ndim != 1 or len(nu) < 3 or nu[0] != 0.0 or not np.allclose(np.diff(nu), nu[1], rtol=1e-9, atol=0.0):
        raise ValueError("wavenumbers must be a uniform grid from 0 (cm^-1), as spectrum returns")
    gamma = float(friction)
    if not (np.isfinite(gamma) and gamma > 0):
        raise ValueError(f"friction must be positive and finite (1/fs), got {friction!r}")
    w = 2.0 * np.pi * C_CM_PER_FS * nu  # rad/fs
    dw = w[1] - w[0]
    wi, wj = w[:, None], w[None, :]
    with np.errstate(invalid="ignore"):  # 0/0 at w = w0 = 0, set below
        k = 2.0 * gamma * wi * wi / ((wj * wj - wi * wi) ** 2 + gamma * gamma * wi * wi)
    k[0] = 0.0  # w = 0: a velocity spectrum vanishes there unless the mode diffuses, which the w0 = 0 column holds
    k[0, 0] = 2.0 / gamma
    weights = np.full(len(w), dw / np.pi)
    weights[0] *= 0.5  # trapezoid: the half-line w0 >= 0
    return k * weights[None, :]


def deconvolve(wavenumbers, intensity, friction: float, iterations: int = 2000, *, noise: float | None = None):
    """The unthermostatted spectrum behind a Langevin-thermostatted one: ``(intensity, residuals)``.

    Solves ``y = K f`` for ``f >= 0`` with ``K`` = :func:`langevin_kernel` by the image space reconstruction
    algorithm, ``f <- f (K^T y) / (K^T K f)`` from ``f = y`` (Daube-Witherspoon and Muehllehner, IEEE Trans. Med.
    Imaging 5, 61 (1986); applied to thermostatted spectra by Rossi, Kapil and Ceriotti, J. Chem. Phys. 148, 102301
    (2018)), which keeps ``f`` non-negative. ``residuals`` contains the relative Euclidean misfit
    ``|K f - y| / |y|`` after each iteration. It keeps falling even as the reconstruction fits the noise.

    Set ``noise`` to the **absolute** Euclidean norm of the noise in the clipped spectrum. Stop at the
    first ``|K f - y| <= noise`` or after ``iterations`` updates, whichever comes first. If the initial
    spectrum is already within the noise, return it with an empty residual history. For two independent
    half-sample spectra, estimate the noise in their mean as half the norm of their difference.
    Without ``noise``, run the specified number of iterations. The input window and length limit the
    resolution even with noise-free data.

    ``wavenumbers`` and ``intensity`` as :func:`spectrum` returns them (one spectrum; negative values from the
    window are set to zero), ``friction`` the thermostat's (1/fs; ``1/tau`` for :class:`turbomace.md.Langevin` and
    the PILE-L centroid). It applies to classical Langevin MD and to the centroid of a PILE-L run; not to TRPMD,
    whose friction acts on the internal modes and reaches the centroid only through their anharmonic coupling, nor
    to PILE-G or Bussi, which rescale globally."""
    y = np.clip(np.asarray(intensity, dtype=np.float64), 0.0, None)
    nu = np.asarray(wavenumbers, dtype=np.float64)
    if y.shape != nu.shape:
        raise ValueError(f"intensity must have one value per wavenumber, got {y.shape} and {nu.shape}")
    if int(iterations) < 1:
        raise ValueError("iterations must be at least 1")
    if noise is not None:
        noise = number("noise", noise, positive=False, minimum=0.)
    K = langevin_kernel(nu, friction)
    norm = float(np.linalg.norm(y))
    if noise is not None and np.linalg.norm(K @ y - y) <= noise:
        return y.copy(), np.empty(0)
    if norm == 0.0:
        return y.copy(), np.zeros(int(iterations))
    kty = K.T @ y
    f = y + 1e-12 * norm / np.sqrt(len(y))  # strictly positive start
    prediction = K @ f
    residuals = np.empty(int(iterations))
    tiny = np.finfo(np.float64).tiny
    for it in range(int(iterations)):
        # Reuse the prediction from the misfit, avoiding a dense K.T @ K.
        f *= kty / np.maximum(K.T @ prediction, tiny)
        prediction = K @ f
        misfit = np.linalg.norm(prediction - y)
        residuals[it] = misfit / norm
        if noise is not None and misfit <= noise:
            return f, residuals[:it + 1].copy()
    return f, residuals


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

    def infrared_spectrum(self, window: str = "hann", padding: int = 4):
        """Relative IR absorption from the centroid total dipole, averaged over trajectories.

        Returns wavenumbers (cm^-1) and omega^2 times the Kubo dipole spectrum per Cartesian axis.
        Volume, temperature and electromagnetic prefactors for absolute absorption are omitted.
        """
        if not self.runs or any(run.centroid_dipole is None for run in self.runs):
            raise ValueError("an infrared spectrum needs trajectories from a polar model")
        dipoles = np.stack([run.centroid_dipole for run in self.runs])
        dipoles -= dipoles.mean(axis=(0, 1))
        acf = np.mean([autocorrelation(d, len(self.times) - 1) for d in dipoles], axis=0)
        wn, intensity = spectrum(self.times, acf, window=window, padding=padding)
        return wn, (2 * np.pi * C_CM_PER_FS * wn) ** 2 * intensity


def check_trotter(driver: str, pimd_kwargs):
    """Refuse Eco springs in a dynamics driver: the paper validates Eco for static sampling (and
    elevated-temperature centroid dynamics), not for RPMD, TRPMD or their rates."""
    if pimd_kwargs.get("path_integral", "trotter") != "trotter" or pimd_kwargs.get("omega_max") is not None:
        raise ValueError(f"{driver} runs Trotter springs only: RPMD and TRPMD require the Trotter action")


def _stages(run_dir, driver, args, *, mutable=()):
    """``stage(name)``: the checkpoint directory of a stage under ``run_dir`` (``None`` without one), after
    recording or checking the driver's arguments."""
    if run_dir is None:
        return lambda name: None
    from .checkpoint import driver_record

    root = driver_record(run_dir, driver, args, mutable=mutable)
    return lambda name: root / name


def rpmd(atoms, model, beads: int, temperature: float = 300.0, trajectories: int = 16, steps: int = 2000,
         timestep: float = 0.5, method: str = "rpmd", trpmd_lambda: float = 0.5, sample_interval: int = 1,
         max_lag=None, equilibration: int = 2000, prep_thermostat=None, select=None, seed: int = 0,
         run_dir=None, init: str = "free", **pimd_kwargs) -> RPMDCorrelation:
    """RPMD or TRPMD centroid correlation functions of ``atoms``, batched over ``trajectories`` walkers.

    Parameters
    ----------
    atoms : ase.Atoms
        The system (isolated or fully periodic, fixed cell).
    model : TurboMACE, str or os.PathLike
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
    run_dir : str or os.PathLike, optional
        Checkpoint the two stages under ``run_dir/equilibration`` and ``run_dir/dynamics``. Called again
        with the same arguments, ``rpmd`` restores a finished stage, resumes an unfinished one and gives the
        uninterrupted result; ``run_dir/driver.json`` refuses other arguments (``max_lag`` and ``select`` may
        change, since they only shape the analysis). Pass ``checkpoint_interval`` for checkpoints within a stage.
    init : str
        Starting paths of the equilibration, as in :func:`~turbomace.pimd.pimd`: ``"free"`` (default; free
        ring-polymer internal modes) or ``"classical"`` (every bead on the input positions). Use ``"classical"`` for
        dense systems with an ML potential, where a free-ring bead of a light atom can land on another atom.
    **pimd_kwargs
        Passed to both :func:`~turbomace.pimd.pimd` calls (``masses``, ``max_atoms``, ``skin``,
        ``checkpoint_interval``, ...). ``bias``, ``checkpoint_dir`` (use ``run_dir``) and ``thermostat`` are not
        accepted, nor ``sampling_masses``, which would change the dynamics, nor ``path_integral="eco"``: RPMD and
        TRPMD with Eco springs are not validated.
    """
    from .driver import pimd
    from .state import resolve_masses
    from .thermostats import PILE

    from .noise import stage_seed

    for key in ("bias", "checkpoint_dir", "thermostat", "initial_beads", "init", "structure_ids", "log_interval",
                "barostat", "exchange", "sampling_masses"):
        if key in pimd_kwargs:
            raise ValueError(f"rpmd does not accept {key!r}")
    from .gle import require_canonical

    require_canonical(prep_thermostat, "rpmd")
    check_trotter("rpmd", pimd_kwargs)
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
                                          **({} if init == "free" else {"init": init}), **pimd_kwargs))
    common = dict(beads=beads, temperature=temperature, timestep=timestep, **pimd_kwargs)
    starts = pimd(walkers, model, steps=int(equilibration), seed=int(seed), init=init,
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

    # The saved full-bead trajectory has an extra axis before the atom index.
    x = np.stack([(r.trajectory.mean(axis=1) if r.trajectory.ndim == 4 else r.trajectory)[:, idx]
                  for r in runs])  # [R, frames, n, 3]
    v = np.stack([r.centroid_momenta[:, idx] for r in runs]) / masses[None, None, :, None] * units.fs  # A/fs
    x = x - x.mean(axis=(0, 1), keepdims=True)
    cx = np.array([autocorrelation(a, lag) for a in x])
    cv = np.array([autocorrelation(a, lag) for a in v])
    R = len(runs)
    err = (lambda c: c.std(0, ddof=1) / np.sqrt(R)) if R > 1 else (lambda c: np.full(c.shape[1], np.nan))
    return RPMDCorrelation(times=np.arange(lag + 1) * sample_interval * float(timestep), position=cx.mean(0),
                           position_error=err(cx), velocity=cv.mean(0), velocity_error=err(cv), method=method,
                           starts=starts, runs=runs)
