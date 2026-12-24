"""Isotope free energies by mass thermodynamic integration.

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
from ase.constraints import FixAtoms

from support.exact_refs import (quantum_excess, quantum_substitution_free_energy, substitution_free_energy,
                                trap_potential)
from support.pimd_helpers import Crash, HarmonicTrap, crash_after
from turbomace import units
from turbomace.pimd import (PILE, isotope_fep, isotope_free_energy, mean_and_error, pooled_mean,
                            quantum_excess_free_energy)
from turbomace.pimd.isotopes import _log_ratio_error, exponential_average, gauss_legendre, mass_path

torch.set_default_dtype(torch.float64)

K_TRAP, T, MH, MD = 1.0, 300.0, 1.008, 2.01410178
BETA = 1.0 / (units.kB * T)


def exact_delta_f(P, m0, m1):
    """Substitution free energy per Cartesian component (eV)."""
    return substitution_free_energy(P, T, m0, m1, K_TRAP)


def exact_integrand(P, m0, m1, lam):
    """``dF/dlambda`` per Cartesian component on the m^(-1/2) path (eV): twice the centroid-virial kinetic energy,
    which equals the potential."""
    m = mass_path(m0, m1, lam)
    return 2 * trap_potential(P, m, K_TRAP, T) * np.sqrt(m) * (m1 ** -0.5 - m0 ** -0.5)


def quantum_delta_f(m0, m1):
    return quantum_substitution_free_energy(m0, m1, K_TRAP, T)


def test_exact_values_path_and_quadrature():
    """The analytic reference: classical at P = 1, the quantum limit as P grows, ``dF/dm = -<K>/m``, and the
    Gauss-Legendre rule on the m^(-1/2) path converging fast (the sampled runs use 3 points)."""
    assert exact_delta_f(1, MH, MD) == pytest.approx(-0.5 / BETA * np.log(MD / MH), rel=1e-12)
    vals = [exact_delta_f(P, MH, MD) for P in (1, 4, 16, 64, 512)]
    assert all(b < a for a, b in zip(vals, vals[1:]))
    assert vals[-1] == pytest.approx(quantum_delta_f(MH, MD), rel=1e-5)
    h = 1e-6  # dF/dm by central difference against -<K>/m
    m, P = 1.5, 8
    kin = trap_potential(P, m, K_TRAP, T)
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


def test_harmonic_trap_isotope_free_energy():
    """H -> D for half the atoms of each walker in a harmonic trap: the integrand at each node and the free energy
    match the exact finite-P values within their errors; the unchanged atoms contribute nothing; the classical part
    and the quantum excess are reported."""
    n, P = 8, 8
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
    """Interrupted and called again, isotope_free_energy gives the uninterrupted result bit for bit."""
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
    """Free-energy perturbation: at P = 1 there are no internal modes, so ``dV = 0`` and FEP is the classical
    value exactly; at P = 8 one run at the H mass gives the H -> D substitution of two trapped atoms within four
    standard errors of the exact finite-P value (as mass TI does above); ``per_atom`` gives each atom's own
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


# ----------------------------------------------------------------------------------------------------
# The nuclear quantum part of the free energy from the classical limit (the quantum step).
#
# For a trapped atom the finite-P partition function is ``prod_k P / (beta hbar sqrt(omega^2 + omega_k^2))`` per
# component and the classical one ``1 / (beta hbar omega)``, so
# ``F_q - F_cl = -kB T ln P + (kB T/2) sum_{k>=1} ln((omega^2 + omega_k^2) (beta hbar/P)^2)`` per component: zero at
# one bead and for an infinite mass.
# (was test_pimd_quantum_excess.py)

K = 1.0  # MH and MD as above


def exact_excess(P, T, m, k=K):
    """``F_q - F_cl`` of one trapped Cartesian component at ``P`` beads (eV)."""
    return quantum_excess(P, T, m, k)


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


def test_free_energy_errors_include_the_scatter_between_walkers():
    """The errors of both integrands, of an exponential average and of a log ratio of weights are those of
    :func:`~turbomace.pimd.pooled_mean`, not only the walkers' own errors."""
    atoms, model = hydrogens(2), HarmonicTrap(K)
    kw = dict(beads=4, temperature=T, points=2, replicas=3, steps=80, discard=5.0, trajectory_interval=2, seed=3)
    ti = isotope_free_energy(atoms, model, {"H": MD}, **kw)
    excess = quantum_excess_free_energy(atoms, model, **kw)
    larger = 0
    for out, series in (
            (ti, lambda r, j: r.kinetic_cv_atoms @ (2 * np.sqrt(ti.masses[j]) * (ti.m1 ** -0.5 - ti.m0 ** -0.5))),
            (excess, lambda r, j: (r.kinetic_cv_atoms - 1.5 * units.kB * T).sum(1) * 2 / excess.lambdas[j])):
        for j in range(2):
            stats = [mean_and_error(series(r, j)[r.trajectory_steps * 0.5 >= 5.0])
                     for r in out.results[3 * j:3 * j + 3]]
            assert (out.integrand[j], out.integrand_error[j]) == pytest.approx(pooled_mean(stats), rel=1e-12)
            larger += out.integrand_error[j] > 1.01 * np.linalg.norm([s[1] for s in stats]) / 3
        assert out.error == pytest.approx(np.linalg.norm(out.weights * out.integrand_error))
    assert larger >= 2

    kt = units.kB * T
    dv = [np.array([0.01, 0.012, 0.011, 0.013]), np.array([0.03, 0.032, 0.031, 0.033])]
    free, error = exponential_average(dv, 1 / kt)
    mean, scatter = pooled_mean([mean_and_error(np.exp(-d / kt)) for d in dv])
    assert (free, error) == pytest.approx((-kt * np.log(mean), kt * scatter / mean))
    weights = [np.exp(-d / kt) / mean for d in dv]
    expected = kt * np.std([w.mean() for w in weights], ddof=1) / np.sqrt(2)
    assert _log_ratio_error(weights, [np.ones(4)] * 2, kt) == pytest.approx(expected)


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


def test_quantum_excess_argument_checks():
    with pytest.raises(ValueError, match="initial_masses"):
        quantum_excess_free_energy(hydrogens(1), HarmonicTrap(K), beads=2, initial_masses={"H": MD})
    with pytest.raises(ValueError, match="points"):
        quantum_excess_free_energy(hydrogens(1), HarmonicTrap(K), beads=2, points=0)
    with pytest.raises(ValueError, match="discard"):
        quantum_excess_free_energy(hydrogens(1), HarmonicTrap(K), beads=2, steps=10, discard=100.0)
