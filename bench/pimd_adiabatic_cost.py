"""Harmonic timestep and force-count study for on-the-fly Te-PIGS (#539).

One exact, two-dimensional covariance solve per internal mode; no trajectories or GPU.
python -m bench.pimd_adiabatic_cost
"""

import argparse

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from turbomace import units
from turbomace.pimd.eco import eco_fit, reduced_cutoff
from turbomace.pimd.normal_modes import frequencies
from turbomace.pimd.rpmd import C_CM_PER_FS


def variance_error(springs, physical, omega, dt, scheme, splitting):
    """Largest absolute relative internal-mode position variance error, infinity if unstable.

    Coordinates (Q, p), physical mass one and P kBT one, with frequencies in rad/fs.
    The reference variance of Q is 1 / (spring**2 + physical**2).
    """
    delta = dt / 2 if splitting == "bcocb" else dt
    theta = omega * delta if scheme == "exact" else 2 * np.arctan(omega * delta / 2)
    c, s = np.cos(theta), np.sin(theta)
    kick = np.array([[1, 0], [-physical**2 * dt / 2, 1]])
    decay = np.exp(-omega * (dt if splitting == "bcocb" else dt / 2))
    thermostat = np.diag([1, decay])
    errors = []
    for spring in springs:
        mass = (spring / omega)**2
        rotation = np.array([[c, s / (mass * omega)], [-mass * omega * s, c]])
        ou_noise = np.diag([0, mass * (1 - decay**2)])
        if splitting == "bcocb":
            right = kick @ rotation
            step = right @ thermostat @ rotation @ kick
            noise = right @ ou_noise @ right.T
        else:
            right = thermostat @ kick @ rotation @ kick
            step = right @ thermostat
            noise = right @ ou_noise @ right.T + ou_noise
        if np.abs(np.linalg.eigvals(step)).max() >= 1:
            return np.inf
        cov = solve_discrete_lyapunov(step, noise)
        errors.append(abs(cov[0, 0] * (spring**2 + physical**2) - 1))
    return max(errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--temperature", type=float, default=100)
    p.add_argument("--elevated", type=float, default=600)
    p.add_argument("--beads", type=int, nargs="+", default=[32])
    p.add_argument("--stretch", type=float, default=3600, help="harmonic wavenumber (cm^-1)")
    p.add_argument("--omega", type=float, nargs="+", default=[10000, 20000, 40000], help="adiabatic wavenumbers")
    p.add_argument("--dt", type=float, nargs="+", default=[.01, .025, .05, .1, .25])
    p.add_argument("--springs", choices=["eco", "trotter"], default="eco")
    args = p.parse_args()
    if min(args.beads) < 2 or not all(np.isfinite(x) and x > 0 for x in
                                      (args.temperature, args.elevated, args.stretch, *args.omega, *args.dt)):
        p.error("need at least two beads and positive temperatures, frequencies and timesteps")
    conversion = 2 * np.pi * C_CM_PER_FS
    physical = conversion * args.stretch
    print("P Omega_cm-1 dt_fs batched_calls/ps bead_evals/ps centroid_shift_cm-1 "
          "obabo_exact_% obabo_cayley_% bcocb_exact_% bcocb_cayley_%")
    for P in args.beads:
        ratios = (eco_fit(P, reduced_cutoff(args.stretch, args.elevated)).ratios
                  if args.springs == "eco" else frequencies(P))
        wp = P * units.kB * args.elevated / units.hbar * units.fs
        springs = ratios[1:] * wp * np.sqrt(args.temperature / args.elevated)
        for omega in args.omega:
            for dt in args.dt:
                # The unthermostatted centroid is velocity Verlet on the physical potential.
                # Its position ACF at n steps is C(0) cos(n theta), cos(theta) = 1 - (omega dt)^2/2.
                x = physical * dt / 2
                shift = (2 * np.arcsin(x) / (dt * conversion) - args.stretch) if x < 1 else np.inf
                errors = [variance_error(springs, physical, conversion * omega, dt, scheme, splitting)
                          for splitting in ("obabo", "bcocb") for scheme in ("exact", "cayley")]
                print(f"{P} {omega:g} {dt:g} {1000 / dt:.0f} {P * 1000 / dt:.0f} {shift:.5g} "
                      + " ".join(f"{100 * e:.4g}" for e in errors))


if __name__ == "__main__":
    main()
