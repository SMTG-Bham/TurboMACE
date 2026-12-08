"""The nuclear quantum part of the free energy from the classical limit (#535, the quantum step).

For a trapped atom the finite-P partition function is ``prod_k P / (beta hbar sqrt(omega^2 + omega_k^2))`` per
component and the classical one ``1 / (beta hbar omega)``, so
``F_q - F_cl = -kB T ln P + (kB T/2) sum_{k>=1} ln((omega^2 + omega_k^2) (beta hbar/P)^2)`` per component: zero at
one bead and for an infinite mass.
"""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms

from support.pimd_helpers import HarmonicTrap
from turbomace import units
from turbomace.pimd import PILE, quantum_excess_free_energy
from turbomace.pimd.normal_modes import frequencies

torch.set_default_dtype(torch.float64)

MH, MD, K = 1.008, 2.01410178, 1.0


def exact_excess(P, T, m, k=K):
    """``F_q - F_cl`` of one trapped Cartesian component at ``P`` beads (eV)."""
    beta = 1.0 / (units.kB * T)
    w2 = k / m
    wk2 = (frequencies(P)[1:] * P / (beta * units.hbar)) ** 2
    return -units.kB * T * np.log(P) + 0.5 * units.kB * T * np.sum(np.log((w2 + wk2) * (beta * units.hbar / P) ** 2))


def hydrogens(n):
    return Atoms("H" * n, positions=0.3 * np.arange(n)[:, None] * np.ones(3))


def test_harmonic_excess_matches_the_closed_form():
    """Four trapped hydrogens (P = 8, 300 K), at the hydrogen and at the deuterium mass: the integrated excess matches
    the exact finite-P value within its error, is positive (zero-point energy) and smaller for the heavier isotope;
    the exact excess falls to zero as the mass grows."""
    T, P, n = 300.0, 8, 4
    kw = dict(beads=P, temperature=T, points=6, replicas=4, steps=6000, discard=500.0, timestep=0.5,
              thermostat=PILE(tau=20.0), seed=3)
    h = quantum_excess_free_energy(hydrogens(n), HarmonicTrap(K), **kw)
    d = quantum_excess_free_energy(hydrogens(n), HarmonicTrap(K), masses={"H": MD}, **kw)
    for r, m in ((h, MH), (d, MD)):
        exact = 3 * n * exact_excess(P, T, m)
        assert abs(r.delta_f - exact) < 4 * r.error and r.error < 0.03 * exact, (r.delta_f, exact, r.error)
    assert 0 < d.delta_f < h.delta_f
    assert exact_excess(P, T, 1e6) < 1e-5 * exact_excess(P, T, MH)  # it falls as 1/m
    np.testing.assert_allclose(h.masses[:, 0], MH / h.lambdas ** 2)
    assert np.all(np.diff(h.integrand) > 0)  # the excess kinetic energy grows towards the light end


def test_one_bead_is_exactly_classical_and_fixed_atoms_count_nothing():
    """At one bead the centroid-virial kinetic energy is ``(d/2) kB T`` exactly, so the excess is zero; a fixed atom
    adds nothing to it (its components are not counted, its kinetic energy is zero)."""
    one = quantum_excess_free_energy(hydrogens(2), HarmonicTrap(K), beads=1, temperature=300.0, points=3, steps=200,
                                     discard=10.0, trajectory_interval=5, timestep=0.5)
    assert one.delta_f == 0.0 and one.error == 0.0
    a = Atoms("H3", positions=[[0, 0, 0], [0.3, 0, 0], [0.6, 0.2, 0.1]])
    a.set_constraint(FixAtoms([2]))
    kw = dict(beads=4, temperature=300.0, points=3, replicas=2, steps=3000, discard=200.0, timestep=0.5,
              thermostat=PILE(tau=20.0), seed=1)
    fixed = quantum_excess_free_energy(a, HarmonicTrap(K), **kw)
    exact = 6 * exact_excess(4, 300.0, MH)
    assert abs(fixed.delta_f - exact) < 4 * fixed.error


def test_argument_checks():
    with pytest.raises(ValueError, match="initial_masses"):
        quantum_excess_free_energy(hydrogens(1), HarmonicTrap(K), beads=2, initial_masses={"H": MD})
    with pytest.raises(ValueError, match="points"):
        quantum_excess_free_energy(hydrogens(1), HarmonicTrap(K), beads=2, points=0)
    with pytest.raises(ValueError, match="discard"):
        quantum_excess_free_energy(hydrogens(1), HarmonicTrap(K), beads=2, steps=10, discard=100.0)
