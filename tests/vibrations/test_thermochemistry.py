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


@pytest.mark.parametrize("symbol,kind,eps,sigma,spin", [
    ("He", "monatomic", [], 1, 0.),
    ("O2", "linear", [.195], 2, 1.),
    ("CO2", "linear", [.09, .09, .17, .32], 2, .5),
    ("H2O", "nonlinear", [.075, .251, .282], 2, 0.),
    ("CH4", "nonlinear", [.08, .09, .1, .16, .17, .17, .35, .35, .36], 12, 0.),
])
def test_ideal_gas_pressure_grid_against_ase(symbol, kind, eps, sigma, spin):
    from ase import Atoms
    from ase.build import molecule as gas
    from ase.thermochemistry import IdealGasThermo
    from turbomace.thermochemistry import ideal_gas_thermo

    a = Atoms("He") if kind == "monatomic" else gas(symbol)
    if symbol == "H2O":
        a.set_masses([15.99, 2., 1.])
    temp = np.array([218., 298.15, 900.])[:, None]
    press = np.array([1.e4, 101325., 1.e6, 1.e7])
    opts = {"symmetrynumber": sigma, "spin": spin, "potentialenergy": -1.8}
    r = ideal_gas_thermo(a, eps, temp, pressure=press, **opts)
    ref = IdealGasThermo(eps, kind, atoms=a, **opts)
    assert r.geometry == kind and r.pressure.shape == (3, 4)
    for (i, j), g in np.ndenumerate(r.gibbs_energy):
        t, p = temp[i, 0], press[j]
        assert g == pytest.approx(ref.get_gibbs_energy(t, p, verbose=False), abs=1.e-12)
        assert r.enthalpy[i, j] == pytest.approx(ref.get_enthalpy(t, verbose=False), abs=1.e-12)
        assert r.entropy[i, j] == pytest.approx(ref.get_entropy(t, p, verbose=False), abs=1.e-14)
    np.testing.assert_allclose(r.gibbs_energy, r.enthalpy - temp * r.entropy, atol=1.e-14)
    np.testing.assert_allclose(r.helmholtz_energy, r.internal_energy - temp * r.entropy, atol=1.e-14)
    np.testing.assert_allclose(r.cp - r.cv, units.kB, atol=1.e-16)
    np.testing.assert_allclose(r.gibbs_energy[:, 2] - r.gibbs_energy[:, 0],
                               units.kB * temp.ravel() * np.log(100.), atol=1.e-15)


@pytest.mark.parametrize("sign", [1, -1])
def test_projected_internal_spectrum_preserves_unstable_stretch(sign):
    from support.vibration_helpers import PHONON_ENERGY, BatchPotential

    class Spring(BatchPotential):
        def evaluate(self, atoms):
            vec = atoms.positions[1] - atoms.positions[0]
            r = np.linalg.norm(vec)
            f = sign * 4. * (r - 1.) * vec / r
            return -2. + sign * 2. * (r - 1.)**2, np.array([f, -f])

    a = molecule()
    a.positions[:] = [[0., 0., 0.], [1., 0., 0.]]
    a.rotate(47., [1., 2., 3.])
    a.translate([5., -1., .5])
    model = Spring()
    vib = Vibrations(model, delta=.001, nfree=4).run(a, indices=[1, 0])
    calls = model.evaluations
    expected = sign * PHONON_ENERGY * np.sqrt(4 * (1 / 2. + 1 / 5.))
    np.testing.assert_allclose(vib.get_internal_energies(), [expected], rtol=1.e-9)
    if sign < 0:
        with pytest.raises(ValueError, match="imaginary"):
            vib.ideal_gas_thermo(300.)
    else:
        r = vib.ideal_gas_thermo(300.)
        assert r.geometry == "linear" and r.mode_weight == 1.
        assert r.zero_point_energy == pytest.approx(.5 * expected)
    assert calls == model.evaluations


def test_ideal_gas_refuses_wrong_geometry_and_partial_data():
    from ase import Atoms
    from ase.constraints import FixAtoms
    from turbomace.thermochemistry import ideal_gas_thermo

    a = molecule()
    for kw in ({"pressure": 0}, {"spin": .1}, {"symmetrynumber": 0}, {"geometry": "nonlinear"}):
        with pytest.raises(ValueError):
            ideal_gas_thermo(a, [.2], 300., **kw)
    with pytest.raises(ValueError, match="internal mode"):
        ideal_gas_thermo(a, [.1, .2], 300.)
    with pytest.raises(ValueError, match="positive temperature"):
        ideal_gas_thermo(a, [.2], 0.)
    with pytest.raises(ValueError, match="all atoms"):
        Vibrations(HarmonicModel()).run(a, indices=[0]).get_internal_energies()
    a.set_constraint(FixAtoms([0]))
    with pytest.raises(ValueError, match="unconstrained"):
        Vibrations(HarmonicModel()).run(a).ideal_gas_thermo(300.)
    with pytest.raises(ValueError, match="isolated"):
        ideal_gas_thermo(Atoms("He", cell=np.eye(3), pbc=True), [], 300.)
    with pytest.raises(ValueError, match="field-free"):
        ideal_gas_thermo(Atoms("He", info={"external_field": [1., 0., 0.]}), [], 300.)
