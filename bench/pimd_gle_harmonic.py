"""Exact finite-timestep harmonic check of a fitted GLE or PILE, with no trajectory.

python -m bench.pimd_gle_harmonic fit.xml --temperature 300 --frequencies 100 1000 3600
python -m bench.pimd_gle_harmonic fit.xml --temperature 300 --timestep 0.5 --splitting bcocb --interval 4 --correction .1
python -m bench.pimd_gle_harmonic --beads 16 --temperature 300 --eco 4000 --splitting bcocb --free-ring cayley
"""

import argparse

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from turbomace import units
from turbomace.pimd.eco import eco_fit, reduced_cutoff
from turbomace.pimd.gle import PIGLET
from turbomace.pimd.normal_modes import frequencies
from turbomace.pimd.rpmd import C_CM_PER_FS


def _coefficients(bath, delta, beads, temperature, eco):
    """Frequencies in inverse ASE time, OU drift and noise factor in mass-weighted coordinates."""
    if bath is not None:
        if beads is not None or temperature is not None or eco is not None:
            raise ValueError("a fitted bath already specifies the beads, temperature and Trotter springs")
        kt = bath.temperature * units.kB
        p = len(bath.A)
        return kt, frequencies(p) * p * kt / units.hbar, *bath.propagator(delta)
    if not isinstance(beads, (int, np.integer)) or isinstance(beads, bool) or beads < 1:
        raise ValueError("PILE needs a positive integer bead count")
    if temperature is None or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("PILE needs a positive finite temperature")
    kt = temperature * units.kB
    ratios = frequencies(beads) if eco is None else eco_fit(beads, reduced_cutoff(eco, temperature)).ratios
    springs = ratios * beads * kt / units.hbar
    gamma = 2 * springs * units.fs  # default PILE-L, in 1/fs
    gamma[0] = 1 / 100
    drift = np.exp(-gamma * delta)
    noise = np.sqrt(-np.expm1(-2 * gamma * delta) * beads * kt)
    return kt, springs, drift[:, None, None], noise[:, None, None]


def _period(A, B, spring, w, dt, bcocb, cayley, interval, correction):
    """One linear map and its integrated noise covariance between successive full-force calls."""
    I = np.eye(len(A) + 1)  # one mass-weighted coordinate, its momentum and auxiliaries
    kick, outer = I.copy(), I.copy()
    kick[1, 0] = -0.5 * dt * w**2 * (1 - correction)
    outer[1, 0] = -0.5 * dt * w**2 * (1 + (interval - 1) * correction)
    free = I.copy()
    turn = 2 * np.arctan(spring * dt / 2) if cayley else spring * dt
    if bcocb:  # each of the two is the square root of the step
        turn /= 2
    drift_time = np.sin(turn) / spring if spring else (dt / 2 if bcocb else dt)
    free[:2, :2] = [[np.cos(turn), drift_time], [-spring * np.sin(turn), np.cos(turn)]]
    ou = I.copy()
    ou[1:, 1:] = A
    cov = np.zeros_like(I)
    cov[1:, 1:] = B @ B.T
    total, noise = I, np.zeros_like(I)
    for i in range(interval):
        left = outer if i == 0 else kick
        right = outer if i == interval - 1 else kick
        if bcocb:
            after = right @ free
            step, added = after @ ou @ free @ left, after @ cov @ after.T
        else:
            after = ou @ right @ free @ left
            step, added = after @ ou, after @ cov @ after.T + cov
        total, noise = step @ total, step @ noise @ step.T + added
    return total, noise


def harmonic(bath, wavenumber, dt_fs, splitting="obabo", free_ring="exact", *, interval=1, correction=0.,
             beads=None, temperature=None, eco=None):
    """Bead-mean position variance and K_cv relative to the quantum oscillator, at full-force calls.

    Pass a fitted bath, or None with beads and temperature for PILE-L. The signed fraction ``correction`` of
    the physical stiffness acts on every bead every ``interval`` steps. At one bead with a fitted quantum
    thermostat the second result uses the momentum variance instead of K_cv.
    """
    if not np.isfinite(wavenumber) or wavenumber <= 0 or not np.isfinite(dt_fs) or dt_fs <= 0:
        raise ValueError("wavenumber and timestep must be positive and finite")
    if not isinstance(interval, (int, np.integer)) or isinstance(interval, bool) or interval < 1:
        raise ValueError("interval must be a positive integer")
    if not np.isfinite(correction):
        raise ValueError("correction must be finite")
    if splitting not in ("bcocb", "obabo") or free_ring not in ("exact", "cayley"):
        raise ValueError("need bcocb or obabo and an exact or cayley free ring")
    bcocb = splitting == "bcocb"
    kt, springs, drift, noise = _coefficients(bath, dt_fs if bcocb else dt_fs / 2, beads, temperature, eco)
    P = len(springs)
    dt = dt_fs * units.fs
    w = 2 * np.pi * C_CM_PER_FS * wavenumber / units.fs
    variances, momentum = [], None
    for i, (spring, A, B) in enumerate(zip(springs, drift, noise)):
        step, added = _period(A, B, spring, w, dt, bcocb, free_ring == "cayley", interval, correction)
        if np.max(np.abs(np.linalg.eigvals(step))) >= 1:
            raise ValueError(f"no stable stationary covariance at this timestep (mode {i}, interval {interval})")
        stationary = solve_discrete_lyapunov(step, added)
        if not np.isfinite(stationary).all() or stationary[0, 0] <= 0:
            raise ValueError(f"invalid stationary variance for mode {i}")
        variances.append(stationary[0, 0])
        if momentum is None:
            momentum = stationary[1, 1]
    q2 = np.mean(variances)
    kinetic = kt / 2 + w**2 * sum(variances[1:]) / (2 * P)
    q2_quantum = units.hbar / (2 * w * np.tanh(units.hbar * w / (2 * kt)))
    if P == 1 and bath is not None:
        return q2 / q2_quantum, momentum / (w**2 * q2_quantum)
    return q2 / q2_quantum, kinetic / (0.5 * w**2 * q2_quantum)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("fit", nargs="?", help="GLE4MD/i-PI XML")
    source.add_argument("--beads", type=int, help="ordinary PILE-L without an XML fit")
    p.add_argument("--temperature", type=float, help="K, required for PILE or if absent from the XML")
    p.add_argument("--eco", type=float, metavar="CM-1", help="Eco cutoff wavenumber (PILE only)")
    p.add_argument("--timestep", type=float, default=0.1, help="fs")
    p.add_argument("--splitting", choices=("obabo", "bcocb"), default="obabo", help="order of the parts of a step")
    p.add_argument("--free-ring", choices=("exact", "cayley"), default="exact", help="free ring-polymer step")
    p.add_argument("--interval", type=int, default=1, help="steps per full-force call on all beads")
    p.add_argument("--correction", type=float, default=0., help="signed fraction of stiffness in the correction")
    p.add_argument("--frequencies", type=float, nargs="+", default=[100, 500, 1000, 2000, 3600])
    args = p.parse_args(argv)
    if args.fit and args.eco is not None:
        p.error("Eco changes the frequencies of the fitted bath, use --beads with PILE")
    if args.fit is None and args.temperature is None:
        p.error("supply --temperature for PILE")
    fit = PIGLET.from_xml(args.fit, temperature=args.temperature) if args.fit else None
    momentum = fit is not None and len(fit.A) == 1
    print("wavenumber_cm-1 q2/exact " + ("p2/exact" if momentum else "K_cv/exact"))
    for wn in args.frequencies:
        q2, k = harmonic(fit, wn, args.timestep, args.splitting, args.free_ring,
                         interval=args.interval, correction=args.correction, beads=args.beads,
                         temperature=None if fit else args.temperature, eco=args.eco)
        print(f"{wn:g} {q2:.6f} {k:.6f}")


if __name__ == "__main__":
    main()
