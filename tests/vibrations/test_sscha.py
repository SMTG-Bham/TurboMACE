"""Finite harmonic and anharmonic quantum Gaussian variational problems (#537)."""

import numpy as np
import pytest
from scipy.optimize import brentq

from support.crystal_helpers import PairCrystal, crystal
from turbomace import units
from turbomace.sscha import sscha


def exact(ref, temperature, quartic):
    kt = units.kB * temperature
    reduced_mass = 2 / 3

    def variance(spring):
        w = np.sqrt(spring / reduced_mass)
        return units.hbar / (2 * reduced_mass * w * np.tanh(units.hbar * w / (2 * kt)))

    k = brentq(lambda k: k - 1 - 12 * quartic * variance(k), 0.01, 50.)
    x = units.hbar / kt * np.sqrt(np.array([1., 1., k]) / reduced_mass)
    sigma2 = variance(k)
    f = (ref.energy + kt * (0.5 * x + np.log(-np.expm1(-x))).sum()
         - kt * np.log(1000. * (3 * kt / (2*np.pi*units.hbar**2))**1.5)
         + 0.5 * (1-k) * sigma2 + 3 * quartic * sigma2**2)
    return f, k


def test_harmonic_sscha_is_exact_in_one_iteration_and_resumes(tmp_path, monkeypatch):
    ref, tm = crystal(), PairCrystal()
    f, _ = exact(ref, 200., 0.)
    r = sscha(ref, tm, 200., seed=123, population=8, run_dir=tmp_path)
    assert r.converged and r.iterations == 1 and r.error < 1e-14
    assert r.free_energy == pytest.approx(f, abs=5e-14)
    np.testing.assert_allclose(r.auxiliary.omega2, ref.omega2, atol=5e-14)
    np.testing.assert_array_equal(r.auxiliary.atoms.positions, ref.atoms.positions)
    monkeypatch.setattr(tm, "compute_torch", lambda *a, **kw: pytest.fail("repeat model evaluation on resume"))
    assert sscha(ref, tm, 200., seed=123, population=8, run_dir=tmp_path).free_energy == r.free_energy
    with pytest.raises(ValueError, match="model"):
        sscha(ref, PairCrystal(0.2), 200., seed=123, population=8, run_dir=tmp_path)


def test_quartic_variational_minimum_and_sample_reuse():
    ref, tm = crystal(), PairCrystal(quartic=1.0)
    f, k = exact(ref, 300., tm.quartic)
    r = sscha(ref, tm, 300., seed=3, population=1400, iterations=15, mixing=0.55, curvature_tol=0.002,
              centroid_tol=0.0004)
    assert r.converged and r.iterations > 1
    assert np.any(r.effective_samples[1:] < 1400)
    np.testing.assert_allclose(r.auxiliary.omega2[-1], k / (2/3), rtol=0.04)
    assert abs(r.free_energy - f) < 4 * r.error
    assert r.error < 0.0005


def test_one_iteration_flags_an_unconverged_trial():
    r = sscha(crystal(), PairCrystal(quartic=5.), population=32, iterations=1)
    assert not r.converged
    assert r.iterations == 1


def test_requested_crystal_symmetry_projects_the_update(monkeypatch):
    from ase.spacegroup import symmetrize
    ref = crystal()
    reflection = np.diag([1., -1., 1.])
    monkeypatch.setattr(symmetrize, "prep_symmetry", lambda atoms, symprec:
                        ([np.eye(3), reflection], [np.zeros(3)]*2, [[0, 1], [0, 1]]))
    r = sscha(ref, PairCrystal(1.), population=32, iterations=2, symprec=1e-5)
    np.testing.assert_allclose(r.auxiliary.atoms.positions[:, 1], ref.atoms.positions[:, 1], atol=5e-14)
    operation = np.kron(np.eye(2), reflection)
    np.testing.assert_allclose(operation @ r.auxiliary.hessian @ operation.T, r.auxiliary.hessian, atol=5e-14)
