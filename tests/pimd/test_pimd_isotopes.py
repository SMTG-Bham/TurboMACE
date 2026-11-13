"""Isotope free energies by mass thermodynamic integration (#64).

Per Cartesian component, a P-bead ring polymer in a harmonic trap ``k`` has ``Z_P = prod_k omega_P /
sqrt(omega^2 + omega_k^2)`` with ``omega^2 = k/m``; ``omega_P`` and ``omega_k`` do not depend on the mass, so the
substitution free energy is ``(kB T/2) sum_k ln((k/m1 + omega_k^2) / (k/m0 + omega_k^2))``. Its mass derivative is
``-<K>/m`` with ``K = k <q^2>/2``; at P = 1 it is the classical ``-(kB T/2) ln(m1/m0)``, and as P grows it tends to
``kB T ln(sinh(beta hbar omega1/2) / sinh(beta hbar omega0/2))``.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import Crash, HarmonicTrap, crash_after
from turbomace import units
from turbomace.pimd import PILE, isotope_fep, isotope_free_energy
from turbomace.pimd.isotopes import gauss_legendre, mass_path

torch.set_default_dtype(torch.float64)

K_TRAP, T, MH, MD = 1.0, 300.0, 1.008, 2.01410178
BETA = 1.0 / (units.kB * T)


def _wk(P):
    wP = P / (BETA * units.hbar)
    return 2 * wP * np.sin(np.pi * np.arange(P) / P)


def exact_delta_f(P, m0, m1):
    """Substitution free energy per Cartesian component (eV)."""
    wk2 = _wk(P) ** 2
    return 0.5 / BETA * np.sum(np.log((K_TRAP / m1 + wk2) / (K_TRAP / m0 + wk2)))


def exact_integrand(P, m0, m1, lam):
    """``dF/dlambda`` per Cartesian component on the m^(-1/2) path (eV)."""
    m = mass_path(m0, m1, lam)
    kin = 0.5 * K_TRAP * np.sum(1.0 / (BETA * m * (K_TRAP / m + _wk(P) ** 2)))
    return 2 * kin * np.sqrt(m) * (m1 ** -0.5 - m0 ** -0.5)


def quantum_delta_f(m0, m1):
    hw = lambda m: BETA * units.hbar * np.sqrt(K_TRAP / m) / 2  # noqa: E731
    return np.log(np.sinh(hw(m1)) / np.sinh(hw(m0))) / BETA


def test_exact_values_path_and_quadrature():
    """The analytic reference: classical at P = 1, the quantum limit as P grows, ``dF/dm = -<K>/m``, and the
    Gauss-Legendre rule on the m^(-1/2) path converging fast (the sampled runs use 3 points)."""
    assert exact_delta_f(1, MH, MD) == pytest.approx(-0.5 / BETA * np.log(MD / MH), rel=1e-12)
    vals = [exact_delta_f(P, MH, MD) for P in (1, 4, 16, 64, 512)]
    assert all(b < a for a, b in zip(vals, vals[1:]))
    assert vals[-1] == pytest.approx(quantum_delta_f(MH, MD), rel=1e-5)
    h = 1e-6  # dF/dm by central difference against -<K>/m
    m, P = 1.5, 8
    kin = 0.5 * K_TRAP * np.sum(1.0 / (BETA * m * (K_TRAP / m + _wk(P) ** 2)))
    fd = (exact_delta_f(P, 1.0, m + h) - exact_delta_f(P, 1.0, m - h)) / (2 * h)
    assert fd == pytest.approx(-kin / m, rel=1e-7)
    np.testing.assert_allclose(mass_path(MH, MD, np.array([0.0, 1.0])), [MH, MD], rtol=1e-14)
    for P in (8, 512):
        exact = exact_delta_f(P, MH, MD)
        err = []
        for n in (1, 2, 3, 4):
            x, w = gauss_legendre(n)
            err.append(abs(w @ [exact_integrand(P, MH, MD, s) for s in x] / exact - 1))
        assert err[1] < 1e-4 and err[2] < 1e-6 and err[3] < 1e-8
        assert all(b < a for a, b in zip(err, err[1:]))


@pytest.mark.parametrize("P", [8, 16])
def test_harmonic_trap_isotope_free_energy(P):
    """H -> D for half the atoms of each walker in a harmonic trap: the integrand at each node and the free energy
    match the exact finite-P values within their errors (so the sampled result follows the exact one as P grows); the
    unchanged atoms contribute nothing; the classical part and the quantum excess are reported."""
    n = 8
    atoms = Atoms("H" * n, positions=0.3 * np.arange(n)[:, None] * np.ones(3))
    target = np.where(np.arange(n) % 2 == 0, MD, MH)  # atoms 0, 2, 4, 6 become D
    nd = int((target == MD).sum())
    res = isotope_free_energy(atoms, HarmonicTrap(K_TRAP), target, beads=P, temperature=T, points=3, replicas=6,
                              steps=8000, discard=500.0, timestep=0.5, thermostat=PILE(tau=20.0), seed=4)
    assert len(res.results) == 18 and res.masses.shape == (3, n)
    np.testing.assert_allclose(res.masses[:, 1::2], MH)  # unchanged atoms stay at their mass
    exact_nodes = [3 * nd * exact_integrand(P, MH, MD, s) for s in res.lambdas]
    for got, err, want in zip(res.integrand, res.integrand_error, exact_nodes):
        assert abs(got - want) < 4 * err
    exact = 3 * nd * exact_delta_f(P, MH, MD)
    assert res.error < 0.015 * abs(exact)
    assert abs(res.delta_f - exact) < 4 * res.error
    assert res.delta_f_classical == pytest.approx(-1.5 * nd / BETA * np.log(MD / MH), rel=1e-12)
    assert res.quantum_excess < 0  # zero-point energy: D lowers F more than the classical kinetic term alone
    assert res.quantum_excess == pytest.approx(exact - res.delta_f_classical, abs=4 * res.error)


def test_classical_limit():
    """At P = 1 the centroid-virial kinetic energy is exactly 3 kB T/2, so the result is the classical kinetic term
    (to the quadrature error) with no sampling error and no quantum excess."""
    atoms = Atoms("H3", positions=[[0, 0, 0], [0.7, 0, 0], [1.4, 0, 0]])
    res = isotope_free_energy(atoms, HarmonicTrap(K_TRAP), {"H": MD}, beads=1, temperature=T, points=3, steps=200,
                              discard=25.0, seed=1)
    assert res.error == 0.0
    assert res.delta_f == pytest.approx(res.delta_f_classical, rel=1e-5)
    assert res.delta_f_classical == pytest.approx(-4.5 / BETA * np.log(MD / MH), rel=1e-12)


def test_argument_checks():
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
    model = HarmonicTrap(K_TRAP)
    for kw in ({"bias": object()}, {"checkpoint_dir": "x"}, {"points": 0}, {"replicas": 0},
               {"discard": 50.0, "steps": 100}, {"temperature": [300.0, 310.0]}):
        args = dict(beads=2, steps=10, discard=0)
        args.update(kw)
        with pytest.raises(ValueError):
            isotope_free_energy(atoms, model, {"H": MD}, **args)


def test_isotope_free_energy_resumes_from_its_run_directory(tmp_path):
    """Interrupted and called again, isotope_free_energy gives the uninterrupted result bit for bit (#144)."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
    kw = dict(beads=4, temperature=T, points=2, replicas=2, steps=60, discard=5.0, trajectory_interval=5, seed=3)
    ref = isotope_free_energy(atoms, HarmonicTrap(K_TRAP), {"H": MD}, **kw)
    with pytest.raises(Crash):
        isotope_free_energy(atoms, crash_after(HarmonicTrap(K_TRAP), 33), {"H": MD}, run_dir=tmp_path,
                            checkpoint_interval=10, **kw)
    again = isotope_free_energy(atoms, HarmonicTrap(K_TRAP), {"H": MD}, run_dir=tmp_path, checkpoint_interval=10,
                                **kw)
    assert again.delta_f == ref.delta_f and again.error == ref.error
    np.testing.assert_array_equal(again.integrand, ref.integrand)



def test_isotope_fep_matches_the_exact_harmonic_result_and_ti():
    """Free-energy perturbation (#142): at P = 1 there are no internal modes, so ``dV = 0`` and FEP is the classical
    value exactly; at P = 8 one run at the H mass gives the H -> D substitution of two trapped atoms within four
    standard errors of the exact finite-P value, and agrees with mass TI; ``per_atom`` gives each atom's own
    substitution (half of it, the traps being independent)."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
    kw = dict(temperature=T, replicas=8, steps=4000, discard=200.0, trajectory_interval=5, timestep=0.5, seed=1)
    one = isotope_fep(atoms, HarmonicTrap(K_TRAP), {"H": MD}, beads=1, **kw)
    assert one.delta_f == pytest.approx(6 * exact_delta_f(1, MH, MD), rel=1e-12)
    assert one.delta_f == one.delta_f_classical and one.error == 0.0
    fep = isotope_fep(atoms, HarmonicTrap(K_TRAP), {"H": MD}, beads=8, per_atom=True, **kw)
    exact = 6 * exact_delta_f(8, MH, MD)
    # each atom alone: half of the joint value in independent traps
    assert np.all(np.abs(fep.delta_f_atoms - exact / 2) < 4 * fep.error_atoms)
    assert 0 < fep.error < 0.01 * abs(fep.quantum_excess)
    assert abs(fep.delta_f - exact) < 4 * fep.error
    ti = isotope_free_energy(atoms, HarmonicTrap(K_TRAP), {"H": MD}, beads=8, points=3, replicas=4, steps=4000,
                             discard=200.0, trajectory_interval=5, timestep=0.5, temperature=T, seed=2)
    assert abs(fep.delta_f - ti.delta_f) < 4 * np.hypot(fep.error, ti.error)


def test_isotope_fep_resumes_and_checks_arguments(tmp_path):
    """Interrupted and called again with the same ``run_dir``, ``isotope_fep`` gives the uninterrupted result bit for
    bit; arguments that would change the sampled ensemble are refused."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
    kw = dict(beads=4, temperature=T, replicas=2, steps=60, discard=5.0, trajectory_interval=5, seed=3)
    ref = isotope_fep(atoms, HarmonicTrap(K_TRAP), {"H": MD}, **kw)
    with pytest.raises(Crash):
        isotope_fep(atoms, crash_after(HarmonicTrap(K_TRAP), 33), {"H": MD}, run_dir=tmp_path,
                    checkpoint_interval=10, **kw)
    again = isotope_fep(atoms, HarmonicTrap(K_TRAP), {"H": MD}, run_dir=tmp_path, checkpoint_interval=10, **kw)
    assert again.delta_f == ref.delta_f and again.error == ref.error
    for bad in ({"replicas": 0}, {"discard": 1e6}, {"bias": object()}, {"beads_in_trajectory": False},
                {"temperature": [300.0, 310.0]}):
        with pytest.raises(ValueError):
            isotope_fep(atoms, HarmonicTrap(K_TRAP), {"H": MD}, **{**kw, **bad})
