"""Saved-window PI-FEP/UM (#536), against finite-bead integration and a resumed PLUMED run."""

import numpy as np
import pytest
from ase import Atoms

from support.pimd_helpers import HarmonicTrap
from turbomace import units
from turbomace.pimd import PILE, UmbrellaWindows, umbrella, umbrella_isotope_effect


def test_two_bead_double_well_against_quadrature(tmp_path):
    """Two beads x±d. Integrate each mass independently over x,d and sample the light windows exactly."""
    temperature = 300.
    kt = units.kB * temperature
    x = np.linspace(-1.3, 1.3, 261)
    d = np.linspace(-0.6, 0.6, 121)
    xx, dd = x[:, None], d[None, :]
    v = lambda q: 0.08 * ((q / 0.68) ** 2 - 1) ** 2
    potential = (v(xx + dd) + v(xx - dd)) / 2
    frequency = 2 * kt / units.hbar
    w = lambda m: np.exp(-(potential + 2 * m * frequency**2 * dd**2) / kt)
    m0, m1 = 1.008, 2.014
    light, heavy = w(m0), w(m1)
    edges = np.arange(-1.025, 1.026, 0.05)
    barrier = 0.0
    centres = np.linspace(-0.9, 0.9, 9)
    windows = UmbrellaWindows.proton_transfer(0, 1, 2, centres, 0.25, tmp_path)
    windows.write()
    rng = np.random.default_rng(34)
    frames = []
    for c in centres:
        prob = light * np.exp(-0.5 * 0.25 * (xx - c)**2 / kt)
        i, j = np.unravel_index(rng.choice(prob.size, size=3000, p=prob.ravel()/prob.sum()), prob.shape)
        scaled = d[j] * np.sqrt(m0/m1)
        dv = (v(x[i] + scaled) + v(x[i] - scaled)) / 2 - potential[i, j]
        frames.append(np.column_stack((x[i], dv, np.full(len(i), m0**-0.5), np.full(len(i), m1**-0.5))))
    np.savez(tmp_path / "isotope_windows.npz", times=np.arange(len(i)), temperature=temperature, centres=centres,
             kappa=windows.kappa, m0=[m0], m1=[m1], frames=frames, exchange=False)
    r = umbrella_isotope_effect(tmp_path, bins=edges, barrier=barrier, n_bootstrap=8, seed=48)
    density = [np.histogram(x, bins=edges, weights=weights.sum(axis=1))[0]/np.diff(edges) for weights in (light, heavy)]
    masses = [weights[(x >= edges[0]) & (x < barrier)].sum() for weights in (light, heavy)]
    b = np.searchsorted(edges, barrier) - 1
    for profile, p in zip((r.light_pmf, r.heavy_pmf), density):
        assert np.max(np.abs(profile[1:-1] + kt * np.log(p[1:-1]/p[b]))) < 0.009
    exact = np.sqrt(m1/m0) * (density[0][b]/masses[0]) / (density[1][b]/masses[1])
    assert abs(r.ratio - exact) < 3 * r.error
    assert r.ratio == pytest.approx(exact, rel=0.035)
    assert r.prefactor == pytest.approx(np.sqrt(m1/m0))
    assert r.prefactor * np.exp(r.barrier_shift / kt) == pytest.approx(r.ratio)
    assert np.all(np.diag(r.overlap, 1) > .03)


@pytest.mark.parametrize("beads", [1, 4])
def test_one_window_from_plumed_restart(tmp_path, beads):
    from pathlib import Path
    from turbomace.pimd.plumed import plumed_kernel

    pytest.importorskip("plumed")
    if not plumed_kernel() or not Path(plumed_kernel()).is_file():
        pytest.skip("needs PLUMED kernel")
    atoms = Atoms("OHO", positions=[[-1, 0, 0], [0.05, .1, 0], [1, 0, 0]])
    opts = dict(beads=beads, thermostat=PILE(tau=2), timestep=.25, checkpoint_interval=8,
                isotope_masses={"H": 2.014}, log_interval=4)
    windows = UmbrellaWindows.proton_transfer(0, 1, 2, [0.], .25, tmp_path / "resumed", stride=2)
    model = HarmonicTrap(0.4)
    umbrella(atoms, model, windows, steps=16, **opts)
    umbrella(atoms, model, UmbrellaWindows.load(windows.run_dir), steps=40, **opts)
    whole = UmbrellaWindows.proton_transfer(0, 1, 2, [0.], .25, tmp_path / "whole", stride=2)
    trajectory = umbrella(atoms, model, whole, steps=40, **opts)[0].trajectory
    with np.load(windows.run_dir / "isotope_windows.npz") as a, np.load(whole.run_dir / "isotope_windows.npz") as b:
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
        n = len(a["times"])
        np.testing.assert_array_equal(a["times"], np.arange(0, 41, 2)*.25)
        # Only the proton's internal coordinates change. The resulting harmonic energy
        # difference follows directly from its squared bead spread.
        h = trajectory[:, :, 1]
        exact = .2 * (atoms.get_masses()[1] / 2.014 - 1) * np.mean(np.sum((h-h.mean(1)[:,None])**2, axis=2), axis=1)
        np.testing.assert_allclose(a["frames"][0, :, 1], exact, atol=2e-15)
        np.testing.assert_array_equal(a["m1"], [atoms.get_masses()[0], 2.014, atoms.get_masses()[2]])
        assert int(a["completed_step"]) == 40
        x = a["frames"][0, :, 0]
        barrier = np.median(x)
    result = umbrella_isotope_effect(windows.run_dir, [x.min()-.01, x.max()+.01], barrier=barrier, n_bootstrap=3)
    if beads == 1:
        assert result.ratio == pytest.approx(result.prefactor)
        assert result.barrier_shift == pytest.approx(0)
    assert 1 < result.prefactor < 2**.5
    assert result.last_time == 10.0
    assert 0 < result.heavy_effective_samples[0] <= n

    if beads == 1:
        # An extension that did not calculate isotope weights, or an interrupted
        # replacement calculation, must never silently serve the earlier archive.
        plain = {key: val for key, val in opts.items() if key != "isotope_masses"}
        umbrella(atoms, model, windows, steps=48, beads_in_trajectory=True, trajectory_interval=2, **plain)
        with pytest.raises(ValueError, match="stale or incomplete"):
            umbrella_isotope_effect(windows, [-1., 1.], barrier=0)
        from turbomace.pimd import CartesianCV
        with pytest.raises(ValueError, match="differs from the restrained"):
            umbrella(atoms, model, windows, steps=48, isotope_cv=CartesianCV(1, 0), **opts)
        with pytest.raises(ValueError, match="pending isotope masses"):
            umbrella_isotope_effect(windows, [-1., 1.], barrier=0)
        umbrella(atoms, model, windows, steps=48, **opts)
        assert umbrella_isotope_effect(windows, [-1., 1.], barrier=barrier, n_bootstrap=0).last_time == 12.


def test_guard_mass_perturbation_inputs(tmp_path):
    from turbomace.pimd import CartesianCV
    from turbomace.pimd.umbrella_isotopes import _prepare_isotopes

    atoms = Atoms("OHO", positions=[[0,0,0], [.5,0,0], [1,0,0]])
    windows = UmbrellaWindows.proton_transfer(0, 1, 2, [0], 1, tmp_path, stride=4)
    for opts, message in ((dict(trajectory_interval=3), "COLVAR stride"),
                          (dict(beads_in_trajectory=False), "beads_in_trajectory"),
                          (dict(path_integral="suzuki-chin"), "Trotter or Eco")):
        with pytest.raises(ValueError, match=message):
            _prepare_isotopes(windows, [atoms], HarmonicTrap(1.), 4, {"H": 2.014}, CartesianCV(1, 0), opts)
