"""Classical crystal free energies including free translation, coupling integration and restart."""

import numpy as np
import pytest

from support.crystal_helpers import PairCrystal, crystal
from turbomace import units
from turbomace.pimd.crystal import HarmonicCrystal, crystal_free_energy


def test_translating_crystal_partition_function_and_restart(tmp_path):
    ref = crystal()
    kt = units.kB * 300.0
    # Direct separation into centre of mass M=3 and relative oscillator with reduced mass 2/3.
    exact = -1 + kt * (3 * np.log(units.hbar * np.sqrt(1.5) / kt)
                        - np.log(1000 * (3 * kt / (2 * np.pi * units.hbar**2))**1.5))
    assert ref.classical_free_energy(300.) == pytest.approx(exact)
    options = dict(beads=1, points=2, mass_points=2, steps=12, sample_interval=2, timestep=0.5,
                   discard=1., run_dir=tmp_path, checkpoint_interval=4)
    result = crystal_free_energy(ref, PairCrystal(offset=-0.8), **options)
    np.testing.assert_allclose(result.integrand, 0.2, atol=2e-15)
    assert result.quantum.delta_f == 0.
    assert result.free_energy == pytest.approx(exact + 0.2)
    resumed = crystal_free_energy(ref, PairCrystal(offset=-0.8), **options)
    assert resumed.free_energy == result.free_energy
    assert resumed.error == result.error
    with pytest.raises(ValueError, match="mix"):
        crystal_free_energy(HarmonicCrystal(ref.atoms, 2 * ref.hessian, -1.), PairCrystal(), **options)


def test_piglet_is_rejected_before_writing_crystal_checkpoints(tmp_path):
    from turbomace.pimd.crystal import crystal_gibbs_free_energy
    from turbomace.pimd.gle import PIGLET

    bath = PIGLET([[[.1]]], [[[300.]]], 300.)
    with pytest.raises(ValueError, match="crystal_free_energy requires canonically sampled paths"):
        crystal_free_energy(crystal(), PairCrystal(), beads=2, thermostat=bath,
                            steps=4, discard=0., sample_interval=2, run_dir=tmp_path)
    assert not list(tmp_path.iterdir())

    ref = crystal()
    larger = ref.atoms.copy()
    larger.set_cell([11.] * 3)
    refs = [ref, HarmonicCrystal(larger, ref.hessian, ref.energy)]
    with pytest.raises(ValueError, match="crystal_gibbs_free_energy requires canonically sampled paths"):
        crystal_gibbs_free_energy(refs, PairCrystal(), beads=2, temperature=300., pressure=0.,
                                  thermostat=bath, steps=4, discard=0., sample_interval=2, run_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_classical_and_quantum_stages_use_the_same_sample_grid(tmp_path):
    # A run ending between samples retains its last log row for inspection.
    # It must not enter a uniform-grid estimate, on the first run or after a restart.
    options = dict(beads=2, points=1, mass_points=1, sample_interval=4, timestep=.5, discard=0.)
    ref, model = crystal(), PairCrystal(quartic=5.)
    expected = crystal_free_energy(ref, model, steps=8, **options)
    for _ in range(2):
        result = crystal_free_energy(ref, model, steps=11, run_dir=tmp_path, **options)
        np.testing.assert_array_equal(result.classical_results[0].log["step"], [0, 4, 8, 11])
        np.testing.assert_array_equal(result.integrand, expected.integrand)
        np.testing.assert_array_equal(result.integrand_error, expected.integrand_error)
        assert result.quantum.delta_f == expected.quantum.delta_f
        assert result.free_energy == expected.free_energy and result.error == expected.error


def test_reference_refuses_unstable_or_pinned_crystals():
    ref = crystal()
    with pytest.raises(ValueError, match="translations"):
        HarmonicCrystal(ref.atoms, np.eye(6), 0.)
    with pytest.raises(ValueError, match="unstable"):
        HarmonicCrystal(ref.atoms, -ref.hessian, 0.)


@pytest.mark.parametrize("cell, message", [
    ([[1, 0, 0], [0, 1, 0], [1, 1, 0]], "singular cell"),
    (np.diag([1, 1, np.nan]), "non-finite cell"),
    (np.diag([1, 1, np.inf]), "non-finite cell"),
])
def test_reference_refuses_invalid_volume(cell, message):
    ref = crystal()
    ref.atoms.set_cell(cell)
    with pytest.raises(ValueError, match=message):
        HarmonicCrystal(ref.atoms, ref.hessian, ref.energy)


def test_anharmonic_free_energy_matches_quadrature():
    from scipy.integrate import quad
    from turbomace.pimd import PILE

    ref = crystal()
    kt, quartic = units.kB * 300., 5.0
    exact = -kt * np.log(quad(lambda x: np.exp(-(0.5*x*x + quartic*x**4) / kt), -3., 3.)[0]
                         / np.sqrt(2 * np.pi * kt))
    result = crystal_free_energy(ref, PairCrystal(quartic), beads=1, points=4, mass_points=1, replicas=12,
                                 steps=450, sample_interval=3, timestep=1., discard=60., thermostat=PILE(tau=10.),
                                 seed=21)
    assert abs(result.anharmonic - exact) < 4 * result.anharmonic_error
    assert result.anharmonic_error < 0.15 * exact


def test_harmonic_quantum_crystal_at_finite_p():
    from turbomace.pimd import PILE
    from turbomace.pimd.normal_modes import frequencies

    ref = crystal()
    beads, kt = 4, 300.0 * units.kB
    spring = (frequencies(beads)[1:] * beads * kt / units.hbar)**2
    exact_excess = 1.5 * kt * np.log1p(1.5 / spring).sum()
    result = crystal_free_energy(ref, PairCrystal(), beads=beads, points=1, mass_points=3, replicas=8,
                                 steps=400, sample_interval=2, timestep=0.8, discard=40., thermostat=PILE(tau=10.))
    assert result.anharmonic == pytest.approx(0., abs=2e-15)
    assert abs(result.quantum.delta_f - exact_excess) < 4 * result.quantum.error
    assert result.quantum.error < 0.12 * exact_excess


def test_gibbs_grid_exact_pressure_conversion_reference_measure_and_errors():
    from turbomace.pimd.crystal import integrate_gibbs

    kt, p = units.kB * 300., 1.23
    volumes = [50., 51., 54., 57.]
    # Choosing F = offset - pV leaves a uniform density on the finite integration interval.
    F = -5.e4 - np.array(volumes) * p * units.GPa
    se = np.array([0.1, 0.2, 0.05, 0.11])
    r = integrate_gibbs(volumes, F, se, 300., p, reference_volume=2.)
    assert r.free_energy == pytest.approx(-5.e4 - kt*np.log(7./2), abs=1e-10)
    assert r.mean_volume == pytest.approx(53.5)
    np.testing.assert_allclose(r.volume_weights, np.array([.5, 2., 3., 1.5])/7)
    assert r.error == pytest.approx(np.linalg.norm(r.volume_weights*se))
    with pytest.raises(ValueError, match="increasing"):
        integrate_gibbs(volumes[::-1], F, se, 300., p)


def test_gibbs_workflow_resumes_per_volume_and_reweights_pressure(tmp_path):
    from turbomace.pimd.crystal import crystal_gibbs_free_energy, integrate_gibbs

    ref = crystal()
    refs = []
    for side in [9., 10., 11.]:
        at = ref.atoms.copy()
        at.set_cell([side]*3)
        refs.append(HarmonicCrystal(at, ref.hessian, ref.energy))
    kw = dict(beads=1, temperature=300., points=1, mass_points=1, steps=8, discard=1., sample_interval=2,
              run_dir=tmp_path)
    g = crystal_gibbs_free_energy(refs, PairCrystal(), pressure=0., **kw)
    assert len(g.results) == 3
    np.testing.assert_allclose(g.helmholtz, [r.classical_free_energy(300.) for r in refs], atol=1e-12)
    # Each local free translational partition is proportional to V. Its linear V density integrates exactly.
    const = refs[0].classical_free_energy(300.) + units.kB*300.*np.log(g.volumes[0])
    assert g.free_energy == pytest.approx(const - units.kB*300.*np.log(0.5*(g.volumes[-1]**2-g.volumes[0]**2)))
    resumed = crystal_gibbs_free_energy(refs, PairCrystal(), pressure=.04, **kw)
    cooked = integrate_gibbs(g.volumes, g.helmholtz, g.helmholtz_errors, 300., .04)
    assert resumed.free_energy == cooked.free_energy
    assert resumed.mean_volume < g.mean_volume


def test_two_phase_gibbs_comparison_uses_each_cell_size_and_volume_grid():
    from scipy.special import erf
    from turbomace.pimd.crystal import compare_crystal_phases, integrate_gibbs

    kt, p = units.kB * 300., .25
    # F+pV is constant for A and quadratic for B, so both finite-domain integrals are analytic.
    va = np.array([30., 35.])
    a = integrate_gibbs(va, -1. - p * units.GPa * va, [.02, .03], 300., p)
    vb = np.linspace(60., 80., 42)
    width, centre = 2., 70.
    fb = -2.1 + .5 * kt * ((vb - centre) / width)**2 - p * units.GPa * vb
    b = integrate_gibbs(vb, fb, np.full_like(vb, .04), 300., p)
    diff = compare_crystal_phases(a, b, molecules_a=2, molecules_b=4)
    zb = np.sqrt(2 * np.pi) * width * erf(10. / (np.sqrt(2.) * width))
    expected = (-2.1 - kt * np.log(zb)) / 4 - (-1. - kt * np.log(5.)) / 2
    assert diff.delta_g == pytest.approx(expected, abs=1e-9)
    assert diff.error == pytest.approx(np.hypot(a.error / 2, b.error / 4))
    np.testing.assert_allclose(diff.endpoint_density_ratios[0], 1.)
    assert np.max(diff.endpoint_density_ratios[1]) < 4e-6
    assert diff.coarsening_shifts[0] is None
    # Even-sized grids retain the upper limit on coarsening.
    keep = list(range(0, 42, 2)) + [41]
    coarse = integrate_gibbs(vb[keep], fb[keep], np.zeros(len(keep)), 300., p)
    assert diff.coarsening_shifts[1] == pytest.approx((coarse.free_energy - b.free_energy) / 4)
    with pytest.raises(ValueError, match="molecules_b"):
        compare_crystal_phases(a, b, molecules_a=2, molecules_b=0)
    with pytest.raises(ValueError, match="share temperature, pressure"):
        compare_crystal_phases(a, integrate_gibbs(vb, fb, np.zeros_like(fb), 300., .1),
                               molecules_a=2, molecules_b=4)
