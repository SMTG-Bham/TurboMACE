"""Exact finite-timestep harmonic check of a GLE4MD/i-PI thermostat XML, with no trajectory.

python -m bench.pimd_gle_harmonic fit.xml --temperature 300 --frequencies 100 1000 3600
python -m bench.pimd_gle_harmonic fit.xml --temperature 300 --timestep 0.5 --splitting bcocb
"""

import argparse

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from turbomace import units
from turbomace.pimd.gle import PIGLET
from turbomace.pimd.normal_modes import frequencies
from turbomace.pimd.rpmd import C_CM_PER_FS


def harmonic(bath, wavenumber, dt_fs, splitting="obabo", free_ring="exact"):
    """Bead-mean position variance and K_cv relative to the quantum oscillator, for the ``splitting`` and ``free_ring``
    of :func:`turbomace.pimd.pimd` (at one bead, a quantum thermostat, the momentum variance instead of K_cv)."""
    P, dim, _ = bath.A.shape
    kt = bath.temperature * units.kB
    dt = dt_fs * units.fs
    w = 2 * np.pi * C_CM_PER_FS * wavenumber / units.fs
    springs = frequencies(P) * P * kt / units.hbar
    bcocb = splitting == "bcocb"
    drift, noise = bath.propagator(dt_fs if bcocb else dt_fs / 2)
    variances, momentum = [], None
    for spring, A, B in zip(springs, drift, noise):
        I = np.eye(dim + 1)  # one mass-weighted coordinate, its momentum and auxiliaries
        kick = I.copy()
        kick[1, 0] = -0.5 * dt * w**2
        free = I.copy()
        turn = 2 * np.arctan(spring * dt / 2) if free_ring == "cayley" else spring * dt
        if bcocb:  # each of the two is the square root of the step
            turn /= 2
        drift_time = np.sin(turn) / spring if spring else (dt / 2 if bcocb else dt)
        free[:2, :2] = [[np.cos(turn), drift_time], [-spring * np.sin(turn), np.cos(turn)]]
        ou = I.copy()
        ou[1:, 1:] = A
        cov = np.zeros_like(I)
        cov[1:, 1:] = B @ B.T
        if bcocb:
            right = kick @ free
            step, added = right @ ou @ free @ kick, right @ cov @ right.T
        else:
            right = ou @ kick @ free @ kick
            step, added = right @ ou, right @ cov @ right.T + cov
        if np.max(np.abs(np.linalg.eigvals(step))) >= 1:
            raise ValueError("no stable stationary covariance at this timestep")
        stationary = solve_discrete_lyapunov(step, added)
        variances.append(stationary[0, 0])
        if momentum is None:
            momentum = stationary[1, 1]  # the centroid's (at P = 1 the physical) momentum variance
    q2 = np.mean(variances)
    kinetic = kt / 2 + w**2 * sum(variances[1:]) / (2 * P)
    q2_quantum = units.hbar / (2 * w * np.tanh(units.hbar * w / (2 * kt)))
    if P == 1:  # a quantum thermostat: the kinetic energy comes from the momenta, as w^2 <q^2> in these units
        return q2 / q2_quantum, momentum / (w**2 * q2_quantum)
    return q2 / q2_quantum, kinetic / (0.5 * w**2 * q2_quantum)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit")
    p.add_argument("--temperature", type=float, help="K, if absent from the XML")
    p.add_argument("--timestep", type=float, default=0.1, help="fs")
    p.add_argument("--splitting", choices=("obabo", "bcocb"), default="obabo", help="order of the parts of a step")
    p.add_argument("--free-ring", choices=("exact", "cayley"), default="exact", help="free ring-polymer step")
    p.add_argument("--frequencies", type=float, nargs="+", default=[100, 500, 1000, 2000, 3600])
    args = p.parse_args()
    fit = PIGLET.from_xml(args.fit, temperature=args.temperature)
    print("wavenumber_cm-1 q2/exact " + ("p2/exact" if fit.A.shape[0] == 1 else "K_cv/exact"))
    for wn in args.frequencies:
        q2, k = harmonic(fit, wn, args.timestep, args.splitting, args.free_ring)
        print(f"{wn:g} {q2:.6f} {k:.6f}")
