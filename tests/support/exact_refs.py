"""Exact references that several MD and PIMD statistical tests check against (#741, one home per physics check).

* The ideal gas under a barostat: ``p(V) ~ V^N exp(-P V/kT)``, a Gamma law of shape ``N + 1`` (``N`` = free
  positional degrees of freedom over three), so ``<V> = shape kT/P`` and ``var V = shape (kT/P)^2``.
* A harmonic trap ``k/2 |q|^2`` on a ring polymer of ``P`` beads at finite ``P``: the normal mode ``j`` of frequency
  ``omega_j`` (Trotter springs ``omega_P 2 sin(pi j/P)``, or ``omega_P`` times the frequency ratios of Eco springs) adds
  ``1/(beta m (k/m + omega_j^2))`` to a bead's ``<q^2>`` per Cartesian component. The potential, and with it the
  centroid-virial kinetic energy, is ``k/2`` times that.
* The H -> D substitution free energy of that trap, the ``P``-bead quantum excess and their ``P -> infinity`` limits.

Each test keeps its own runs, statistic and tolerance; only the closed forms, the Gamma-law starts and the walker
averages live here.
"""

import math

import numpy as np
from ase import Atoms

from turbomace import units
from turbomace.pimd import mean_and_error
from turbomace.pimd.normal_modes import frequencies


# ------------------------------------------------------------------------------------------------ Gamma volume law
def gamma_law(shape, kt, pressure):
    """Mean and variance of the volume (A^3, A^6) for a Gamma law of ``shape`` at ``kt`` (eV) and ``pressure``
    (eV/A^3)."""
    scale = kt / pressure
    return shape * scale, shape * scale ** 2


def gamma_gas(n_atoms, scales, shape, rng, symbol="H", pair=False):
    """Ideal-gas walkers in cubic boxes whose volumes are drawn from their exact Gamma law (shape ``shape``, scale
    ``scales``: one number, or one per walker), so the runs need no equilibration and the walkers are independent
    replicates. Per walker: the volume, then the uniform fractional positions, then with ``pair`` the direction that
    puts atom 1 one Angstrom from atom 0."""
    rng = np.random.default_rng(rng) if not isinstance(rng, np.random.Generator) else rng
    out = []
    for scale in scales:
        edge = rng.gamma(shape, scale) ** (1 / 3)
        pos = rng.random((n_atoms, 3)) * edge
        if pair:
            u = rng.normal(size=3)
            pos[1] = pos[0] + u / np.linalg.norm(u)
        out.append(Atoms(symbol * n_atoms, positions=pos, cell=np.eye(3) * edge, pbc=True))
    return out


# -------------------------------------------------------------------------------------------------- walker averages
def replicate_mean(series):
    """Mean over walkers of each walker's mean, with the standard error from the spread of the walkers' means."""
    means = np.array([np.mean(s) for s in series])
    return means.mean(), means.std(ddof=1) / np.sqrt(len(means))


def walker_mean(series, skip=0):
    """Mean over walkers of each walker's mean, with the standard error from each walker's own blocked error
    (``mean_and_error``) combined in quadrature."""
    stats = [mean_and_error(s, skip=skip) for s in series]
    return np.mean([s[0] for s in stats]), np.sqrt(np.sum([s[1] ** 2 for s in stats])) / len(stats)


# -------------------------------------------------------------------------------------- harmonic trap, finite P
def ring_frequencies(P, T, ratios=None):
    """``omega_j`` of the ring polymer's normal modes (1/ASE time): Trotter springs, or Eco frequency ``ratios``."""
    beta = 1.0 / (units.kB * T)
    return (frequencies(P) if ratios is None else np.asarray(ratios)) * P / (beta * units.hbar)


def trap_q2(P, m, k, T, ratios=None):
    """Exact ``<q^2>`` per Cartesian component of a bead (A^2), its centroid part and its internal part."""
    beta = 1.0 / (units.kB * T)
    terms = 1.0 / (beta * m * (k / m + ring_frequencies(P, T, ratios) ** 2))
    return terms.sum(), terms[0], terms[1:].sum()


def trap_potential(P, m, k, T, ratios=None):
    """Exact potential per Cartesian component (eV), equal to the centroid-virial kinetic energy."""
    return 0.5 * k * trap_q2(P, m, k, T, ratios)[0]


def quantum_q2(m, k, T):
    """``<q^2>`` per Cartesian component of the quantum oscillator (the ``P -> infinity`` limit)."""
    w = math.sqrt(k / m)
    beta = 1.0 / (units.kB * T)
    return units.hbar / (2 * m * w) / math.tanh(beta * units.hbar * w / 2)


# ----------------------------------------------------------------------------------------- isotope substitution
def substitution_free_energy(P, T, m0, m1, k, ratios=None):
    """Exact finite-P free energy of changing the mass ``m0 -> m1`` of one trapped Cartesian component (eV)."""
    wk2 = ring_frequencies(P, T, ratios) ** 2
    return 0.5 * units.kB * T * np.sum(np.log((k / m1 + wk2) / (k / m0 + wk2)))


def quantum_substitution_free_energy(m0, m1, k, T):
    """``kB T ln(sinh(beta hbar omega1/2) / sinh(beta hbar omega0/2))``, the ``P -> infinity`` limit (eV)."""
    beta = 1.0 / (units.kB * T)
    hw = lambda m: beta * units.hbar * np.sqrt(k / m) / 2  # noqa: E731
    return np.log(np.sinh(hw(m1)) / np.sinh(hw(m0))) / beta


def quantum_excess(P, T, m, k):
    """``F_q - F_cl`` of one trapped Cartesian component at ``P`` beads (eV)."""
    beta = 1.0 / (units.kB * T)
    wk2 = ring_frequencies(P, T)[1:] ** 2
    return -units.kB * T * np.log(P) + 0.5 * units.kB * T * np.sum(np.log((k / m + wk2) * (beta * units.hbar / P) ** 2))
