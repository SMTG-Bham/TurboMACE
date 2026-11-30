"""#537 Done-when 2: SSCHA against pimd + TI (#535) and exact quantum mechanics on an anharmonic crystal.

The PairCrystal of tests/support/crystal_helpers.py: two atoms (1 and 2 amu) in a 10 A box, relative coordinate d with
V = -1 + |d|^2/2 + q d_x^4 (eV, A), free translation. Its relative x mode is a quartic oscillator of reduced mass 2/3,
so the exact quantum free energy follows from a finite-difference diagonalisation; y and z stay harmonic.
Compared: exact; the exact Gaussian variational optimum (what SSCHA converges to); stochastic `sscha`; and
`crystal_free_energy` (harmonic reference + classical TI + quantum mass TI, PIMD).
"""
import json
import sys
import time

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

sys.path.insert(0, "tests")
from support.crystal_helpers import PairCrystal, crystal  # noqa: E402
from turbomace import units  # noqa: E402
from turbomace.pimd import PILE, crystal_free_energy  # noqa: E402
from turbomace.sscha import sscha  # noqa: E402

MU = 2 / 3


def translation(ref, kt):
    return -kt * np.log(1000. * (3 * kt / (2 * np.pi * units.hbar**2))**1.5)


def harmonic_quantum(spring, kt):
    x = units.hbar * np.sqrt(spring / MU) / kt
    return kt * (0.5 * x + np.log(-np.expm1(-x)))


def exact_quantum(ref, kt, q, L=2.5, n=6000):
    x = np.linspace(-L, L, n)
    h = x[1] - x[0]
    t = units.hbar**2 / (2 * MU * h * h)
    e = eigh_tridiagonal(2 * t + 0.5 * x * x + q * x**4, -t * np.ones(n - 1), select="i", select_range=(0, 60))[0]
    fx = e[0] - kt * np.log(np.exp(-(e - e[0]) / kt).sum())
    return ref.energy + translation(ref, kt) + 2 * harmonic_quantum(1.0, kt) + fx


def exact_classical(ref, kt, q):
    from scipy.integrate import quad
    z = quad(lambda d: np.exp(-(0.5 * d * d + q * d**4) / kt), -3., 3.)[0]
    # classical relative coordinate (configurational) + kinetic: Z = (2 pi mu kT / h^2)^(1/2) * int
    lam = np.sqrt(2 * np.pi * units.hbar**2 / (MU * kt))
    fx = -kt * np.log(z / lam)
    fyz = 2 * kt * np.log(units.hbar * np.sqrt(1.0 / MU) / kt)
    return ref.energy + translation(ref, kt) + fyz + fx


def gaussian_variational(ref, kt, q):
    def variance(spring):
        w = np.sqrt(spring / MU)
        return units.hbar / (2 * MU * w * np.tanh(units.hbar * w / (2 * kt)))
    k = brentq(lambda k: k - 1 - 12 * q * variance(k), 0.01, 50.)
    s2 = variance(k)
    return (ref.energy + translation(ref, kt) + 2 * harmonic_quantum(1.0, kt) + harmonic_quantum(k, kt)
            + 0.5 * (1 - k) * s2 + 3 * q * s2**2), k


def main(out):
    ref = crystal()
    rows = []
    for T, q in ((300., 0.1), (300., 1.0)):
        kt = units.kB * T
        f_ex, f_cl = exact_quantum(ref, kt, q), exact_classical(ref, kt, q)
        f_var, k = gaussian_variational(ref, kt, q)
        t0 = time.perf_counter()
        s = sscha(ref, PairCrystal(quartic=q), T, seed=3, population=1400, iterations=15, mixing=0.55,
                  curvature_tol=0.002, centroid_tol=0.0004)
        t_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        c = crystal_free_energy(ref, PairCrystal(quartic=q), beads=32, temperature=T, points=6, mass_points=6,
                                replicas=8, steps=6000, sample_interval=4, timestep=0.25, discard=250.,
                                thermostat=PILE(tau=10.), seed=7)
        t_c = time.perf_counter() - t0
        row = dict(T=T, quartic=q, exact=f_ex, exact_classical=f_cl, exact_quantum_excess=f_ex - f_cl,
                   gaussian_variational=f_var, variational_spring=k, sscha=s.free_energy, sscha_error=s.error,
                   sscha_converged=bool(s.converged), sscha_iterations=int(s.iterations), sscha_s=t_s,
                   sscha_population=1400, sscha_evaluations=int(1400 * s.iterations),
                   pimd_ti=c.free_energy, pimd_ti_error=c.error, pimd_classical=c.harmonic + c.anharmonic,
                   pimd_classical_error=c.anharmonic_error, pimd_quantum_excess=c.quantum.delta_f,
                   pimd_quantum_error=c.quantum.error, pimd_s=t_c)
        rows.append(row)
        print(f"T={T:g} K q={q:g}: exact {f_ex:.5f}  classical {f_cl:.5f}  Gaussian-variational {f_var:.5f} "
              f"(+{1e3*(f_var-f_ex):.2f} meV)  SSCHA {s.free_energy:.5f} +- {s.error:.5f} "
              f"[{s.iterations} it, {t_s:.0f} s]  pimd+TI {c.free_energy:.5f} +- {c.error:.5f} [{t_c:.0f} s]; "
              f"classical part {c.harmonic + c.anharmonic:.5f} +- {c.anharmonic_error:.5f}, "
              f"quantum excess {c.quantum.delta_f:.5f} +- {c.quantum.error:.5f} (exact {f_ex - f_cl:.5f})",
              flush=True)
        json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
