"""Saved-window PI-FEP/UM, against finite-bead integration and a resumed PLUMED run."""

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from support.pimd_helpers import HarmonicTrap, PairDoubleWell
from turbomace import units
from turbomace.pimd import DistanceCV, PILE, UmbrellaWindows, rpmd_rate, umbrella, umbrella_isotope_effect
from turbomace.pimd.plumed import plumed_kernel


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
    assert (r.bootstrap_draws, r.bootstrap_disconnected) == (8, 0)


def test_bootstrap_blocks_span_vibrational_energy_correlations(tmp_path):
    """An energy with a slowly varying amplitude has deep minima in its autocorrelation."""
    from turbomace.pimd import statistical_inefficiency

    windows = UmbrellaWindows.proton_transfer(0, 1, 2, [0.], .2, tmp_path)
    windows.write()
    t = np.arange(5000)
    x = np.where(t % 2, -.5, 0.)
    dv = .001 * (1 + np.cos(2 * np.pi * t / 400)) * np.cos(np.pi * t / 10) ** 2
    frames = np.stack([x, dv, np.ones_like(x), np.ones_like(x)], axis=-1)[None]
    np.savez(tmp_path / "isotope_windows.npz", times=t, frames=frames, centres=windows.centres,
             kappa=windows.kappa, temperature=300., exchange=False, m0=[1.], m1=[2.])
    r = umbrella_isotope_effect(windows, [-1., -.1, .1], barrier=0., n_bootstrap=0)
    assert r.block_lengths[0] == np.ceil(statistical_inefficiency(dv))
    assert r.block_lengths[0] > 10


def test_bootstrap_draws_losing_overlap_preserve_full_data_estimate(tmp_path):
    # The two windows share just the first frame at x=0. Exchange resamples them together,
    # so dropping that frame from a draw leaves the two groups entirely disconnected.
    windows = UmbrellaWindows.proton_transfer(0, 1, 2, [-1., 1.], 2., tmp_path)
    windows.write()
    x = np.repeat(np.array([[-1.], [1.]]), 8, axis=1)
    x[:, 0] = 0.
    frames = np.stack((x, np.zeros_like(x), np.ones_like(x), np.ones_like(x)), axis=-1)
    np.savez(tmp_path / "isotope_windows.npz", times=np.arange(8), frames=frames, centres=windows.centres,
             kappa=windows.kappa, temperature=300., exchange=True, m0=[1.], m1=[1.])
    edges = [-1.1, -.5, .5, 1.1]
    point = umbrella_isotope_effect(tmp_path, edges, barrier=0., n_bootstrap=0)
    result = umbrella_isotope_effect(tmp_path, edges, barrier=0., n_bootstrap=12, seed=33)
    assert (point.bootstrap_draws, point.bootstrap_disconnected) == (0, 0)
    assert (result.bootstrap_draws, result.bootstrap_disconnected) == (12, 5)
    assert result.ratio == point.ratio == 1.
    for key in ("light_pmf", "heavy_pmf", "overlap", "heavy_effective_samples"):
        np.testing.assert_array_equal(getattr(result, key), getattr(point, key))
    assert np.isnan(result.error)
    assert np.isnan(result.light_error).all() and np.isnan(result.heavy_error).all()
    # Without that bridging frame in the original data, even the point estimate is unidentified.
    with pytest.raises(ValueError, match="windows do not overlap"):
        umbrella_isotope_effect(tmp_path, edges, barrier=0., discard=1., n_bootstrap=0)


def test_saved_window_analysis_uses_only_requested_times(tmp_path, monkeypatch, capsys):
    import sys

    windows = UmbrellaWindows.proton_transfer(0, 1, 2, [-.6], .2, tmp_path)
    windows.write()
    times = np.arange(8.)
    x = np.array([-.6, -.6, 0., -.6, 0., 0., -.6, 0.])
    frames = np.stack([x, times**2 * .001, np.ones_like(x), np.ones_like(x)], axis=-1)[None]
    archive = dict(centres=windows.centres, kappa=windows.kappa, temperature=300., exchange=False, m0=[1.], m1=[2.])
    path = tmp_path / "isotope_windows.npz"
    np.savez(path, times=times, frames=frames, **archive)
    options = dict(bins=[-1., -.1, .1], barrier=0., n_bootstrap=4, seed=18)
    prefix = umbrella_isotope_effect(windows, discard=1., until=5.6, **options)
    assert prefix.last_time == 5.
    with pytest.raises(ValueError, match="until"):
        umbrella_isotope_effect(windows, discard=2., until=1., **options)
    with pytest.raises(ValueError, match="no saved isotope frames"):
        umbrella_isotope_effect(windows, discard=.1, until=.9, **options)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/pimd"))
    import malonaldehyde_kie

    argv = ["malonaldehyde_kie", "--method", "saved-umbrella", "--run-dir", str(tmp_path),
            "--discard", "1", "--until", "5.6", "--bootstrap", "0", "--basin-bins", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(malonaldehyde_kie, "load_model", lambda _: pytest.fail("loaded a model for saved windows"))
    malonaldehyde_kie.main()
    report = capsys.readouterr().out
    assert "Analysed through 5 fs" in report
    assert "Dividing bin spans -0.12 to 0.12 A" in report  # archived reactant limit -0.6 A
    monkeypatch.setattr(sys, "argv", argv + ["--x-reactant", "-1.2"])
    malonaldehyde_kie.main()
    assert "Dividing bin spans -0.24 to 0.24 A" in capsys.readouterr().out
    np.savez(path, times=times[1:6], frames=frames[:, 1:6], **archive)
    trimmed = umbrella_isotope_effect(windows, **options)
    for key in ("ratio", "error", "heavy_pmf", "heavy_effective_samples", "block_lengths"):
        np.testing.assert_equal(getattr(prefix, key), getattr(trimmed, key))


def test_live_time_range_checked_before_model_loading(tmp_path, monkeypatch, capsys):
    import sys

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/pimd"))
    import malonaldehyde_kie as example

    # Frames would be saved at 0, 2.5 and 5 fs.
    argv = ["malonaldehyde_kie", "--method", "umbrella", "--run-dir", str(tmp_path), "--steps", "20",
            "--discard", "1", "--until"]

    def stop_at_model(args):
        raise RuntimeError("reached model loading")

    monkeypatch.setattr(example, "load_model", stop_at_model)
    for until, message in (("0.5", "at least --discard"), ("nan", "finite"), ("1.5", "no saved umbrella frames")):
        monkeypatch.setattr(sys, "argv", argv + [until])
        with pytest.raises(SystemExit) as caught:
            example.main()
        assert caught.value.code == 2 and message in capsys.readouterr().err
    for until in ("2.5", "9"):
        monkeypatch.setattr(sys, "argv", argv + [until])
        with pytest.raises(RuntimeError, match="reached model loading"):
            example.main()


@pytest.mark.parametrize("beads", [1, 4])
def test_one_window_from_plumed_restart(tmp_path, beads):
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


@pytest.mark.slow
def test_saved_windows_against_independent_bound_rates(tmp_path):
    """H/D in a two-bead radial double well. Compare mass-perturbed PLUMED windows with separately sampled
    constrained QTST profiles, using the same dividing distance and reactant integral for both methods."""
    pytest.importorskip("plumed")
    if not plumed_kernel() or not Path(plumed_kernel()).is_file():
        pytest.skip("needs PLUMED kernel")
    cv = DistanceCV([(0, 1)])
    atoms = Atoms("OH", positions=[[0., 0., 0.], [1., 0., 0.]])
    model = PairDoubleWell(v0=.08, r0=1.5, w=.45)
    # Four independent walkers per centre reduce sensitivity to rare isotope weights.
    centres = np.tile(np.linspace(.92, 1.76, 7), 4)
    template = """UNITS LENGTH=A ENERGY=eV TIME=fs
r: DISTANCE ATOMS=1,2 NOPBC
b: RESTRAINT ARG=r AT={AT} KAPPA={KAPPA}
PRINT ARG=r,b.bias STRIDE={STRIDE} FILE={DIR}/COLVAR
"""
    windows = UmbrellaWindows(template, centres, 3., tmp_path, cv="r", stride=4)
    structures = [Atoms("OH", positions=[[0., 0., 0.], [c, 0., 0.]]) for c in centres]
    common = dict(beads=2, temperature=300., timestep=.25, thermostat=PILE(tau=8.))
    umbrella(structures, model, windows, steps=1200, seed=45, isotope_masses={"H": 2.014}, isotope_cv=cv, **common)
    # The surface bin is centred on 1.5 A. Retain the identical lower basin edge for the reference.
    edges = np.linspace(.775, 1.875, 23)
    saved = umbrella_isotope_effect(windows, edges, barrier=1.5, discard=80., n_bootstrap=24, seed=20)
    reference = dict(cv=cv, x_reactant=edges[0], x_barrier=1.5, reactant="bound", points=21, replicas=12,
                     sampling_steps=900, discard=60., shooting=4, shooting_steps=2, **common)
    light = rpmd_rate(atoms, model, seed=51, **reference)
    heavy = rpmd_rate(atoms, model, masses={"H": 2.014}, seed=52, **reference)
    ratio = light.k_qtst / heavy.k_qtst
    error = ratio * np.hypot(light.k_qtst_error / light.k_qtst, heavy.k_qtst_error / heavy.k_qtst)
    assert np.hypot(saved.error, error) < .10 * ratio
    assert abs(saved.ratio - ratio) < 4 * np.hypot(saved.error, error)
    # Absolute reference for each isotope. At fixed relative centroid distance r, the two bead
    # vectors are r ± d. Integrate d_parallel with Gauss-Hermite and d_perpendicular² with
    # Gauss-Laguerre in the free spring Gaussian, then include the radial measure r².
    r = np.linspace(edges[0], 1.5, 301)
    z, wz = np.polynomial.hermite.hermgauss(40)
    t, wt = np.polynomial.laguerre.laggauss(40)
    kt = units.kB * common["temperature"]
    exact = []
    for mh, measured in ((atoms.get_masses()[1], light), (2.014, heavy)):
        mu = 1 / (1/mh + 1/atoms.get_masses()[0])
        scale = units.hbar / np.sqrt(8 * mu * kt)
        v = 0.
        for sign in (-1, 1):
            bead = np.sqrt((r[:, None, None] + sign * scale * z[None, :, None])**2 + scale**2 * t[None, None, :])
            v += .5 * model.v0 * (((bead - model.r0) / model.w)**2 - 1)**2
        density = r**2 * np.einsum("rzt,t,z->r", np.exp(-v / kt), wt, wz)
        k = np.sqrt(kt / (2*np.pi*mu)) * units.fs * density[-1] / np.trapezoid(density, r)
        exact.append(k)
        assert abs(k - measured.k_qtst) < 4 * measured.k_qtst_error
    assert abs(saved.ratio - exact[0]/exact[1]) < 4 * saved.error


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
