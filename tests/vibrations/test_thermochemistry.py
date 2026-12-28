"""Public ASE thermochemistry oracles and limits outside the useful range of exp(x)."""

import numpy as np
import pytest
from ase import units
from ase.thermochemistry import HarmonicThermo
from support.vibration_helpers import HarmonicModel, molecule
from turbomace.thermochemistry import harmonic_thermo
from turbomace.vibrations import Vibrations


def test_harmonic_grid_and_result_without_new_forces():
    m = HarmonicModel()
    vib = Vibrations(m).run(molecule(), indices=[1])
    calls = m.evaluations
    grid = np.array([[100., 200.], [298.15, 1750.]])
    values = vib.harmonic_thermo(grid)
    assert m.evaluations == calls and values.mode_weight == 3
    np.testing.assert_array_equal(values.temperature, grid)
    ase = HarmonicThermo(vib.get_energies(), potentialenergy=vib.energy)
    for index, t in np.ndenumerate(grid):
        assert values.internal_energy[index] == pytest.approx(ase.get_internal_energy(t, verbose=False), abs=2.e-12)
        assert values.entropy[index] == pytest.approx(ase.get_entropy(t, verbose=False), abs=2.e-14)
        assert values.helmholtz_energy[index] == pytest.approx(ase.get_helmholtz_energy(t, verbose=False), abs=2.e-12)
    np.testing.assert_allclose(values.helmholtz_energy, values.internal_energy - grid * values.entropy, atol=2.e-13)


def test_limits_and_heat_capacity_from_derivative():
    with np.errstate(all="raise"):
        r = harmonic_thermo([1.e-22, .01, 2.], [0., 1.e-8, 100., 1.e15])
    assert r.internal_energy[0] == r.zero_point_energy == r.helmholtz_energy[0]
    assert r.cv[0] == r.entropy[0] == 0
    assert r.cv[-1] == pytest.approx(3 * units.kB, abs=1.e-17)
    assert np.isfinite(r.entropy).all() and np.all(r.cv >= 0.)
    assert harmonic_thermo([2.], 1.).entropy == 0.
    assert isinstance(harmonic_thermo([], 0., potentialenergy=-2.).internal_energy, float)
    t, h = 218., .002
    a = harmonic_thermo([.001, .05, .1, .205], [t - h, t, t + h])
    assert (a.internal_energy[2] - a.internal_energy[0]) / (2 * h) == pytest.approx(a.cv[1], rel=2.e-9)
    assert (a.helmholtz_energy[0] - a.helmholtz_energy[2]) / (2 * h) == pytest.approx(a.entropy[1], rel=2.e-9)


def test_mode_policy_never_hides_an_instability():
    x = np.array([0., 2.e-8j, -.004, .011j, .001, .2])
    saved = x.copy()
    with pytest.raises(ValueError, match="2 imaginary"):
        harmonic_thermo(x, 300., zero_cutoff=1.e-7)
    r = harmonic_thermo(x, 300., imaginary="ignore", zero_cutoff=1.e-7, raise_to=.01)
    assert (r.zero_modes, r.imaginary_modes, r.raised_modes) == (2, 2, 1)
    assert r.mode_weight == 2 and r.zero_point_energy == pytest.approx(.105)
    assert r.cv == harmonic_thermo([.01, .2], 300.).cv
    np.testing.assert_array_equal(x, saved)
    for bad in ([-1.], [np.nan], [np.inf], [3j], [[.01]]):
        with pytest.raises(ValueError):
            harmonic_thermo(bad, 200.)
    for bad in (-1., np.nan, [], True, 3j):
        with pytest.raises(ValueError):
            harmonic_thermo([.02], bad)
    for opts in ({"imaginary": "abs"}, {"zero_cutoff": -1.}, {"raise_to": np.nan}, {"potentialenergy": np.inf}):
        with pytest.raises(ValueError):
            harmonic_thermo([.02], 200., **opts)


def test_small_work_blocks_match_whole_spectrum(monkeypatch):
    from turbomace import thermochemistry

    eps = np.geomspace(1.e-6, 2., 49)
    ts = np.array([10., 20., 30., 1000., 0., 400., 10000.])
    expected = harmonic_thermo(eps, ts)
    for n in (3, 100):
        monkeypatch.setattr(thermochemistry, "_BLOCK", n)
        small = harmonic_thermo(eps, ts)
        for attr in ("internal_energy", "helmholtz_energy", "cv", "entropy"):
            np.testing.assert_allclose(getattr(small, attr), getattr(expected, attr), rtol=2.e-14)
