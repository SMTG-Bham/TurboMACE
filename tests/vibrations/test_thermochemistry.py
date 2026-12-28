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


@pytest.mark.parametrize("free_only", [False, True])
def test_repeated_temperatures_keep_order_and_tiny_ratios(monkeypatch, free_only):
    from turbomace import thermochemistry as thermal

    # The smallest positive double divided by a large kBT rounds to zero.
    # Its logarithm and classical heat capacity are still finite.
    tiny = np.nextafter(0., 1.)
    eps = np.array([tiny, 1.e-17, .01, .9, 3.])
    weights = np.array([.25, 1., .5, 2., .125])
    t = np.tile([1.e7, 0., 1.e-7, 300.], (13, 1)).ravel()
    expected = thermal._sum_modes(eps, weights, t[:4], free_only=free_only)
    assert np.isfinite(expected).all()
    high = thermal._sum_modes(eps[:1], np.ones(1), t[:1])
    assert high[1, 0] == pytest.approx(np.log(tiny) - np.log(units.kB * t[0]))
    assert high[0, 0] == high[2, 0] == 1.
    seen = []
    evaluate = thermal._mode_blocks

    def record(eps, weights, temperatures, free_only):
        seen.append(temperatures.copy())
        return evaluate(eps, weights, temperatures, free_only)

    monkeypatch.setattr(thermal, "_mode_blocks", record)
    monkeypatch.setattr(thermal, "_BLOCK", 3)
    actual = thermal._sum_modes(eps, weights, t, free_only=free_only)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], np.unique(t))
    np.testing.assert_allclose(actual, np.tile(expected, (1, 13)), atol=1.e-14)
    np.testing.assert_array_equal(t[:4], [1.e7, 0., 1.e-7, 300.])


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


@pytest.mark.parametrize("origin", [0., .0002])
def test_crystal_sampled_nonuniform_dos_and_formula_units(origin):
    from ase.thermochemistry import CrystalThermo
    from turbomace.thermochemistry import crystal_thermo

    eps = np.geomspace(.001, .24, 223)
    eps[0] = origin
    dos = 3.e4 * eps**2 * np.exp(-11 * eps)
    temperatures = np.array([75., 298., 1500.])
    actual = crystal_thermo(eps, temperatures, dos=dos, formula_units=3, potentialenergy=-15.)
    ref = CrystalThermo(dos, eps, formula_units=3, potentialenergy=-15.)
    for i, t in enumerate(temperatures):
        assert actual.internal_energy[i] == pytest.approx(ref.get_internal_energy(t, verbose=False), abs=2.e-12)
        assert actual.entropy[i] == pytest.approx(ref.get_entropy(t, verbose=False), abs=2.e-14)
        assert actual.helmholtz_energy[i] == pytest.approx(ref.get_helmholtz_energy(t, verbose=False), abs=2.e-12)


def test_mesh_weights_multiplicities_and_signed_modes():
    from turbomace.thermochemistry import crystal_thermo

    x = np.array([[0., 1.e-8, .08], [-.01, .03, .07]])
    with pytest.raises(ValueError, match="imaginary"):
        crystal_thermo(x, 300.)
    ts = np.linspace(0., 1200., 81)
    r = crystal_thermo(x, ts, weights=[3., 2.], imaginary="ignore", potentialenergy=-7., formula_units=2)
    s = crystal_thermo(np.repeat(x, [150, 100], axis=0), ts, imaginary="ignore", potentialenergy=-7., formula_units=2)
    a = harmonic_thermo([.08], ts, potentialenergy=-7.)
    b = harmonic_thermo([.03, .07], ts, potentialenergy=-7.)
    assert (r.zero_modes, r.imaginary_modes, r.mode_weight) == (2, 1, .7)
    assert s.imaginary_modes == 100 and s.zero_modes == 300
    for prop in ("internal_energy", "helmholtz_energy", "cv", "entropy", "zero_point_energy"):
        expected = (.6 * getattr(a, prop) + .4 * getattr(b, prop)) / 2
        np.testing.assert_allclose(getattr(r, prop), expected, atol=1.e-14)
        np.testing.assert_allclose(getattr(s, prop), expected, atol=1.e-14)
    assert crystal_thermo(x, 300., weights=[1., 0.]).imaginary_modes == 0


def test_crystal_result_matches_direct_mesh_without_new_forces():
    from ase.dft.kpoints import monkhorst_pack
    from support.vibration_helpers import SpringLatticeModel, lattice_cell
    from turbomace.phonons import CommensuratePhonons, Phonons
    from turbomace.thermochemistry import crystal_thermo

    model = SpringLatticeModel()
    a = lattice_cell(model)
    r = Phonons(model, supercell=(3, 3, 3)).run(a)
    before = model.evaluations
    ts = np.array([0., 200., 400., 800.])
    k = (4, 4, 4)
    direct = crystal_thermo(r.band_structure(monkhorst_pack(k)), ts, potentialenergy=r.energy)
    props = r.thermochemistry(ts, kpts=k)
    assert model.evaluations == before and props.mode_weight == pytest.approx(3.)
    np.testing.assert_allclose(props.helmholtz_energy, direct.helmholtz_energy, atol=1.e-12)
    modes = CommensuratePhonons(model, symmetry=False).run(a, [[0., 0., 0.], [.5, 0., 0.]])
    count = model.evaluations
    sub = modes.thermochemistry(ts, weights=[1., 3.], potentialenergy=r.energy)
    assert model.evaluations == count
    expected = crystal_thermo(modes.energies[1], ts, potentialenergy=r.energy, weights=[.75] * 3)
    assert sub.zero_modes == 3
    np.testing.assert_allclose(sub.internal_energy, expected.internal_energy, atol=1.e-12)


def test_crystal_rejects_ambiguous_or_invalid_weights():
    from turbomace.thermochemistry import crystal_thermo

    for kwargs in ({"weights": [1.]}, {"weights": [-1., 2.]}, {"weights": [0., 0.]},
                   {"dos": [1., -2.]}, {"dos": [1., 2.], "weights": [1., 2.]}, {"formula_units": 0}):
        with pytest.raises(ValueError):
            crystal_thermo([.01, .02], 200., **kwargs)
    for bad in ([.02, .01], [.02, .02], [0., .01], [-.02, .04]):
        with pytest.raises(ValueError):
            crystal_thermo(bad, 300., dos=[1., 1.])
    with pytest.raises(ValueError, match="nonempty"):
        crystal_thermo([], 100.)


@pytest.mark.parametrize("repeats", [(3, 2, 2), (3, 3, 3)])
def test_native_mesh_skew_cell_under_sampling_and_opposite_points(repeats, monkeypatch):
    from ase import Atoms
    from ase.dft.kpoints import monkhorst_pack
    from support.vibration_helpers import MorsePairs
    from turbomace import _phonon_mesh
    from turbomace.phonons import Phonons

    atoms = Atoms("ArKr", scaled_positions=[[.03, .04, .12], [.47, .52, .55]], masses=[20., 33.],
                  cell=[[2.5, 0., 0.], [.7, 2.625, 0.], [.4, -.5, 2.75]], pbc=True)
    model = MorsePairs(cutoff=4.245)
    ph = Phonons(model, supercell=repeats).run(atoms)
    count = model.evaluations
    for k in ((1, 1, 1), (1, 2, 3), (3, 3, 3), (4, 5, 6), (7, 3, 1)):
        expected = ph.band_structure(monkhorst_pack(k))
        for method in ("direct", "fft", "auto", "ase"):
            mesh = ph.mesh_energies(k, method=method)
            # At Gamma a near-zero squared frequency loses half its significant digits.
            np.testing.assert_allclose(mesh, expected, atol=5.e-9, rtol=1.e-12)
            mask = np.abs(expected) > 1.e-6
            np.testing.assert_allclose(mesh[mask], expected[mask], atol=3.e-13, rtol=1.e-11)
        if k == (4, 5, 6):
            groups = [[0], [1], [0, 1]]
            reference = ph.get_projected_dos(groups, kpts=k, method="ase")
            for method in ("fft", "direct", "auto"):
                a, b, total = ph.get_projected_dos(groups, kpts=k, method=method)
                for got, ref in zip((a, b, total), reference, strict=True):
                    np.testing.assert_allclose(got.get_energies(), ref.get_energies(), atol=3.e-13, rtol=1.e-11)
                    np.testing.assert_allclose(got.get_weights(), ref.get_weights(), atol=2.e-12, rtol=1.e-9)
                np.testing.assert_allclose(a.get_weights() + b.get_weights(), 1 / np.prod(k), atol=2.e-14)
            with monkeypatch.context() as ctx:
                ctx.setattr(_phonon_mesh, "_WORK_BYTES", 128)
                blocked = ph.mesh_energies(k)
                np.testing.assert_allclose(blocked, expected, atol=3.e-13, rtol=1.e-11)
                blocked = ph.get_dos(k, indices=[0])
                np.testing.assert_allclose(blocked.get_weights(), reference[0].get_weights(), atol=2.e-12, rtol=1.e-9)
        if k == (1, 2, 3):
            # Several lattice sites alias the same FFT index. Accumulate
            # their shifted coefficients even across panel boundaries.
            with monkeypatch.context() as ctx:
                ctx.setattr(_phonon_mesh, "_WORK_BYTES", 128)
                blocked = ph.mesh_energies(k, method="fft")
                np.testing.assert_allclose(blocked, expected, atol=3.e-13, rtol=1.e-11)
        if k in ((1, 1, 1), (3, 3, 3)):
            a, b = ph.get_projected_dos([[0], [1]], kpts=k)
            np.testing.assert_allclose(a.get_weights() + b.get_weights(), 1 / np.prod(k), atol=2.e-14)
            np.testing.assert_allclose(a.get_energies(), expected.ravel(), atol=5.e-9, rtol=1.e-12)
    assert model.evaluations == count
    with pytest.raises(ValueError, match="mesh method"):
        ph.mesh_energies(method="fake")
    for bad in ((1, -1, 1), (2, 2), (False, 1, 1)):
        with pytest.raises(ValueError, match="kpts"):
            ph.mesh_energies(bad)


@pytest.mark.parametrize("eos", ["sj", "birchmurnaghan"])
def test_quasiharmonic_shared_fit_and_temperature_derivatives(eos):
    from scipy.optimize import brentq
    from turbomace.scans import fit_eos
    from turbomace.thermochemistry import fit_quasiharmonic

    v = np.linspace(13., 17., 11)
    dt = .01
    ts = np.array([0., 300. - dt, 300., 300. + dt])[:, None]
    p = np.array([-.5, 0., 1.5])
    curves = [harmonic_thermo(np.array([.021, .034, .069]) * (15 / x)**1.4, ts,
                              potentialenergy=-4. + .035 * (x - 15)**2) for x in v]
    fit = fit_quasiharmonic(v, curves, pressure_gpa=p, eos=eos)
    assert fit.volume.shape == (4, 3)
    assert (np.diff(fit.volume, axis=1) < 0.).all()
    assert (fit.thermal_expansion[0] == 0.).all() and (fit.cp[0] == 0.).all()
    for i, j in np.ndindex(fit.volume.shape):
        e = np.array([r.helmholtz_energy[i, 0] for r in curves])
        ref = fit_eos(v, e, eos=eos)
        pressure = p[j] * units.GPa
        x = brentq(lambda x, ref=ref, pressure=pressure: ref.pressure(x) - pressure, v.min(), v.max())
        assert fit.volume[i, j] == pytest.approx(x, abs=1.e-12)
        assert fit.gibbs_energy[i, j] == pytest.approx(ref.energy(x) + pressure * x, abs=1.e-13)
        assert fit.bulk_modulus[i, j] == pytest.approx(ref.modulus(x), abs=1.e-12)
    np.testing.assert_allclose((fit.volume[3] - fit.volume[1]) / (2 * dt * fit.volume[2]),
                               fit.thermal_expansion[2], rtol=2.e-7)
    np.testing.assert_allclose((fit.enthalpy[3] - fit.enthalpy[1]) / (2 * dt), fit.cp[2], rtol=2.e-7)
    np.testing.assert_allclose((fit.gibbs_energy[1] - fit.gibbs_energy[3]) / (2 * dt), fit.entropy[2], rtol=2.e-7)
    assert np.all(fit.cp[2] > fit.cv[2])
    np.testing.assert_allclose(fit.gibbs_energy, fit.helmholtz_energy + units.GPa * p * fit.volume)
    # Along an equilibrium isotherm, dG/dP = V and -V dP/dV = B.
    step = 1.e-4
    left = fit_quasiharmonic(v, curves, pressure_gpa=p - step, eos=eos)
    right = fit_quasiharmonic(v, curves, pressure_gpa=p + step, eos=eos)
    np.testing.assert_allclose((right.gibbs_energy - left.gibbs_energy) / (2 * step * units.GPa),
                               fit.volume, rtol=2.e-9)
    np.testing.assert_allclose(-2 * step * units.GPa * fit.volume / (right.volume - left.volume),
                               fit.bulk_modulus, rtol=2.e-8)


def test_quasiharmonic_phonon_results_and_checks():
    from dataclasses import replace

    from support.vibration_helpers import SpringLatticeModel, lattice_cell
    from turbomace.phonons import Phonons
    from turbomace.thermochemistry import fit_quasiharmonic, quasiharmonic_thermo

    results = []
    for v in np.linspace(24., 30., 7):
        m = SpringLatticeModel(lattice=np.eye(3) * v**(1 / 3), stiffness=50 / v)
        r = Phonons(m, supercell=(3, 3, 3)).run(lattice_cell(m))
        # Add a known static well independently of the volume-dependent springs.
        results.append(replace(r, energy=r.energy + .04 * (v - 27.)**2))
    fit = quasiharmonic_thermo(results, 300., kpts=(4, 4, 4))
    assert 27. < fit.volume < 28. and fit.thermal_expansion > 0.
    half = quasiharmonic_thermo(results, 300., kpts=(4, 4, 4), formula_units=2)
    assert 2 * half.volume == pytest.approx(fit.volume)
    assert 2 * half.gibbs_energy == pytest.approx(fit.gibbs_energy)
    assert half.bulk_modulus == pytest.approx(fit.bulk_modulus)
    assert half.thermal_expansion == pytest.approx(fit.thermal_expansion)
    with pytest.raises(ValueError, match="flat index 1"):
        quasiharmonic_thermo(results, 300., kpts=(4, 4, 4), pressure_gpa=[0., 200.])
    with pytest.raises(ValueError, match="phonon result 0 at volume"):
        quasiharmonic_thermo(results, 300., kpts=(4, 0, 4))
    results[-1].atoms.set_masses([42.])
    with pytest.raises(ValueError, match="species and masses"):
        quasiharmonic_thermo(results, 300.)
    with pytest.raises(ValueError, match="four"):
        quasiharmonic_thermo(results[:2], 300.)
    with pytest.raises(ValueError, match="same temperature"):
        fit_quasiharmonic([1., 2., 3., 4.], [harmonic_thermo([.1], t) for t in (1., 2., 1., 1.)])


@pytest.mark.parametrize("partial", [False, True])
def test_double_well_transition_rate_uses_only_the_positive_modes(partial):
    from ase import Atoms
    from ase.constraints import FixCartesian
    from support.vibration_helpers import PHONON_ENERGY

    model = HarmonicModel(stiffness=(-4., 2., 4.), quartic=4.)
    a = Atoms("H", positions=[[-1., 0., 0.]], masses=[1.])
    if partial:
        a.set_constraint(FixCartesian(0, mask=(False, True, True)))
    transition = a.copy()
    transition.positions[:] = 0.
    minimum, saddle = Vibrations(model, nfree=4).run([a, transition])
    count = model.evaluations
    t = np.array([[10., 150.], [300., 1000.]])
    rate = minimum.harmonic_tst(saddle, t)
    energy = np.sqrt(8.) * PHONON_ENERGY
    planck = units._hplanck / units._e
    assert rate.barrier == pytest.approx(1.)
    assert rate.zero_point_barrier == pytest.approx(1. - .5 * energy)
    assert rate.prefactor == pytest.approx(energy / planck)
    assert rate.rate[0, 0] == rate.classical_rate[0, 0] == 0.
    assert np.isfinite(rate.log_rate).all() and np.isfinite(rate.log_classical_rate).all()
    kt = units.kB * t
    expected = 1. - (.5 * energy + kt * np.log(-np.expm1(-energy / kt)))
    np.testing.assert_allclose(rate.free_energy_barrier, expected, rtol=2.e-13)
    np.testing.assert_allclose(rate.log_rate, np.log(kt / planck) - expected / kt, atol=1.e-11)
    np.testing.assert_allclose(rate.log_classical_rate, np.log(energy / planck) - 1. / kt, atol=1.e-11)
    assert model.evaluations == count
    if partial:
        transition.set_constraint(FixCartesian(0, mask=(True, False, True)))
    else:
        transition.set_masses([2.])
    other = Vibrations(model).run(transition)
    with pytest.raises(ValueError, match="matching"):
        minimum.harmonic_tst(other, 300.)


def test_transition_balance_and_cancellation_without_products():
    from turbomace.thermochemistry import harmonic_tst

    a, b, s = [.11, .035, .028], [.07, .014, .036], [0.03j, .06, .015]
    t = np.array([75., 300., 1000.])
    fwd = harmonic_tst(a, s, t, barrier=.5)
    rev = harmonic_tst(b, s, t, barrier=.35)
    fa = harmonic_thermo(a, t).helmholtz_energy
    fb = harmonic_thermo(b, t, potentialenergy=.15).helmholtz_energy
    fs = harmonic_thermo(s, t, potentialenergy=.5, imaginary="ignore").helmholtz_energy
    np.testing.assert_allclose(fwd.free_energy_barrier, fs - fa, atol=2.e-14)
    np.testing.assert_allclose(fwd.log_rate - rev.log_rate, (fa - fb) / (units.kB * t), atol=1.e-12)
    extra = np.r_[0., 1.e-10, np.linspace(.01, .1, 2048)]
    shared = harmonic_tst(np.r_[extra, a], np.r_[extra, s], t, barrier=.5, multiplicity=3, zero_cutoff=1.e-8)
    assert shared.zero_modes == 2
    np.testing.assert_array_equal(shared.free_energy_barrier, fwd.free_energy_barrier)
    np.testing.assert_allclose(shared.rate, 3 * fwd.rate, rtol=2.e-13)
    assert shared.prefactor == pytest.approx(3 * fwd.prefactor)
    assert harmonic_tst(a, [-.03, .06, .015], 300., barrier=.5).rate == pytest.approx(fwd.rate[1])
    hot = harmonic_tst(a, s, 1.e8, barrier=.5)
    assert hot.rate == pytest.approx(hot.classical_rate, rel=1.e-9)


def test_transition_state_counts_and_invalid_modes():
    from turbomace.thermochemistry import harmonic_tst

    for a, b, error in [([-.1], [-.1], "minimum"), ([.1], [.1], "exactly one"),
                        ([.1, .1], [-.1, -.2], "exactly one"), ([.1, .2], [-.1], "matching"),
                        ([.1, 0.], [-.1, .2], "matching"), ([np.nan], [-.1], "finite")]:
        with pytest.raises(ValueError, match=error):
            harmonic_tst(a, b, 300., barrier=.5)
    with pytest.raises(ValueError, match="temperature"):
        harmonic_tst([.1], [-.12], 0., barrier=.1)
    with pytest.raises(ValueError, match="barrier"):
        harmonic_tst([.1], [-.12], 75., barrier=-.1)
    with pytest.raises(ValueError, match="multiplicity"):
        harmonic_tst([.1], [-.12], 75., barrier=.1, multiplicity=0)
    with pytest.raises(ValueError, match="imaginary"):
        harmonic_thermo(np.array([np.iinfo(np.int64).min]), 300.)


def test_pressure_solver_selects_lower_of_two_stable_branches():
    from scipy.optimize import brentq
    from turbomace.thermochemistry import fit_quasiharmonic

    z = np.linspace(-1., 1., 13)
    v = (1 + z / 2)**-3
    curves = [harmonic_thermo([], 0., potentialenergy=x**3 - x**2 + .5 * x) for x in z]
    pressures = np.array([.3, .46])
    result = fit_quasiharmonic(v, curves, pressure_gpa=pressures / units.GPa, eos="sj")
    for i, p in enumerate(pressures):
        def slope(x, p=p):
            return 3 * x**2 - 2 * x + .5 - 1.5 * p / (1 + x / 2)**4

        roots = np.array([brentq(slope, -1., -.4), brentq(slope, .3, 1.)])
        g = roots**3 - roots**2 + .5 * roots + p / (1 + roots / 2)**3
        assert result.gibbs_energy[i] == pytest.approx(g.min(), abs=1.e-13)
        assert g.argmin() == i
        assert result.bulk_modulus[i] > 0
