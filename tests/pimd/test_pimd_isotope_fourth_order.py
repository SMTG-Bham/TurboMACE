"""Fourth-order direct isotope estimators for a finite-P isotropic oscillator (#528)."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from support.pimd_helpers import HarmonicTrap
from turbomace import units
from turbomace.pimd import isotope_fep
from turbomace.pimd.normal_modes import frequencies, transform
from turbomace.pimd.statistics import mean_and_error


@pytest.mark.parametrize("method", ["td", "sc"])
def test_ti_isotope_perturbation_and_harmonic_partition(monkeypatch, method):
    # Probe every normal-mode curvature separately, then integrate the resulting
    # sampled quadratic forms exactly over the original Gaussian path distribution.
    P, temperature = 4, 300
    k = np.array([2., 5., 1.])
    m0, m1 = np.array([1., 1., 1.]), np.array([1.4, 1.4, 1.4])
    atoms = Atoms("HLiHe", masses=m0, positions=np.zeros((3, 3)))
    model = HarmonicTrap(dict(zip(atoms.numbers, k)))
    # Distinct centres prevent coincident positions even when only one mode is
    # excited. HarmonicTrap is centred at the origin, so choose different y,z offsets
    # and subtract the resulting constant from each recovered curvature below.
    P0 = np.zeros((P, 3, 3))
    P0[:, :, 1] = [0, 0.5, 1.]
    q = [P0.copy()]
    for atom in range(len(k)):
        for mode in transform(P).T:
            path = P0.copy()
            path[:, atom, 0] = mode
            q.append(path)
    q = np.array(q)
    run = SimpleNamespace(failed=False, trajectory=q, trajectory_steps=np.arange(len(q)), config={})
    monkeypatch.setattr("turbomace.pimd.driver.pimd", lambda *args, timestep=0.5, **kwargs: [run])
    out = isotope_fep(atoms, model, m1, beads=P, temperature=temperature, reweight="ti", method=method,
                      per_atom=True, steps=len(q), discard=0)
    beta = 1 / (units.kB * temperature)
    ref, delta = out.ti_reference[0], out.delta_v[0]
    wk = frequencies(P) * P / (beta * units.hbar)
    variance = P / beta / (k[:, None] + m0[:, None] * wk**2)
    def log_average(values):
        curvature = 2 * (values[1:] - values[0]).reshape(3, P)
        # Every Cartesian axis has identical normal-mode curvatures.
        return -1.5 * np.log1p(beta * variance * curvature).sum()
    prefix = out.delta_f_classical * (P if method == "td" else 1)
    integrated = prefix - (log_average(delta + ref) - log_average(ref)) / beta
    def log_z(m):
        kt = k + (beta * units.hbar / P)**2 * k**2 / (12 * m)
        return 1.5 * (P * np.log(m).sum() - np.log(kt[:, None] + m[:, None] * wk**2).sum())
    np.testing.assert_allclose(integrated, -(log_z(m1) - log_z(m0)) / beta, atol=5e-13)
    a = np.exp(-beta * (delta + ref))
    b = np.exp(-beta * ref)
    np.testing.assert_allclose(out.delta_f, prefix - np.log(a.mean() / b.mean()) / beta)
    np.testing.assert_allclose(out.error, mean_and_error((a / a.mean() - b / b.mean()) / beta)[1])
    site_ratio = np.exp(-beta * out.delta_f_atoms)
    f, error = out.fractionation([0, 2], [1])
    np.testing.assert_allclose(f, -np.log(site_ratio[[0, 2]].mean() / site_ratio[1]) / beta)
    assert error > 0
    site_f, site_error = out.site_substitution([0, 2])
    np.testing.assert_allclose(site_f, -np.log(site_ratio[[0, 2]].mean()) / beta)
    assert site_error > 0
    with pytest.raises(ValueError, match="disjoint"):
        out.fractionation([0, 1], [1, 2])
