"""Finite harmonic and anharmonic quantum Gaussian variational problems."""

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


def test_zero_temperature_harmonic_ground_state():
    ref = crystal()
    ground = ref.energy + 0.5 * units.hbar * np.sqrt(ref.omega2[3:]).sum()
    zero = sscha(ref, PairCrystal(), 0., population=8)
    assert zero.converged and zero.iterations == 1
    assert zero.free_energy == pytest.approx(ground, abs=5e-14)
    np.testing.assert_allclose(zero.auxiliary.omega2, ref.omega2, atol=5e-14)
    cold = sscha(ref, PairCrystal(), 1e-12, population=8)
    assert cold.free_energy == pytest.approx(zero.free_energy, abs=5e-14)
    with pytest.raises(ValueError, match="temperature"):
        sscha(ref, PairCrystal(), -1., population=8)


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


@pytest.mark.parametrize("gruneisen, temperature", [(0., 100.), (1.2, 100.), (1.2, 0.)])
@pytest.mark.parametrize("average", [False, True])
def test_stress_matches_free_translation_and_quantum_free_energy_strain(gruneisen, temperature, average,
                                                                       tmp_path, monkeypatch):
    import torch
    from turbomace.pimd.crystal import HarmonicCrystal

    ref = crystal()
    at = ref.atoms.copy()
    cell = np.array([[10., 2., 0.], [0., 10., 0.], [0., 0., 10.]])
    at.set_cell(cell, scale_atoms=True)
    kt = units.kB * temperature

    def parameters(c):
        rest = 0.1 * c[0]
        k = (np.linalg.det(c) / 1000.)**(-gruneisen)
        site_energy = 0.2 * (rest @ rest)
        return rest, k, site_energy

    class Lattice(PairCrystal):
        def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems,
                          version=-1, forces=True, virial=True, **kw):
            rest, k, energy = parameters(cell)
            q = positions.reshape(n_systems, 2, 3)
            d = q[:, 1] - q[:, 0] - q.new_tensor(rest)
            vibration = 0.5 * k * d.square().sum(1)
            out = dict(energy=energy + vibration, forces=torch.stack((k*d, -k*d), dim=1).reshape(-1, 3))
            if virial:
                # Affine derivative of E0(cell) + k(V)|r1-r0-rest(cell)|²/2.
                out["dE_dstrain"] = (q.new_tensor(.4 * np.outer(rest, rest)) + k * d[:, :, None] * d[:, None, :]
                                     - gruneisen * vibration[:, None, None] * torch.eye(3))
            return out

    def free_energy(c):
        _, k, energy = parameters(c)
        if temperature == 0.:
            return energy + 1.5 * units.hbar * np.sqrt(1.5 * k)
        x = units.hbar * np.sqrt(1.5 * k) / kt
        return energy + 3 * kt * (0.5 * x + np.log(-np.expm1(-x))) - kt * np.log(np.linalg.det(c))

    rest, _, E0 = parameters(cell)
    harmonic = HarmonicCrystal(at, ref.hessian, E0)
    tm = Lattice()
    opts = dict(temperature=temperature, population=512, seed=3, run_dir=tmp_path, average=average)
    assert sscha(harmonic, tm, **opts).stress is None  # an earlier energy-only cache can be upgraded
    result = sscha(harmonic, tm, stress=True, **opts)
    h = 1e-5
    target = np.zeros((3, 3))
    for i, j in np.ndindex(3, 3):
        strain = np.zeros((3, 3))
        strain[i, j] = h
        target[i, j] = (free_energy(cell @ (np.eye(3) + strain)) - free_energy(cell @ (np.eye(3) - strain))) / (
            2 * h * at.get_volume())
    assert np.all(abs(result.stress - target) < 4 * result.stress_error + 1e-13)
    if gruneisen == 0.:
        expected = (0.4 * np.outer(rest, rest) - kt * np.eye(3)) / at.get_volume()
        np.testing.assert_allclose(result.stress, expected, atol=2e-17, rtol=0)
        assert np.max(result.stress_error) < 1e-17
    monkeypatch.setattr(tm, "compute_torch", lambda *a, **kw: pytest.fail("recomputed the cached stress"))
    np.testing.assert_array_equal(sscha(harmonic, tm, stress=True, **opts).stress, result.stress)


def test_hydrostatic_relaxation_agrees_with_harmonic_volume_minimum(tmp_path):
    import torch
    from turbomace.sscha import relax_sscha_volume

    ref, v0, modulus = crystal(), 1000., 0.05

    class ElasticPair(PairCrystal):
        # Polar-style system inputs supply each population member's cell to this analytic fixture.
        is_polar = True

        def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems,
                          version=-1, forces=True, virial=True, **kw):
            cells = kw["cells"].to(positions)
            volumes = cells.det().abs()
            q = positions.reshape(n_systems, 2, 3)
            d = q[:, 1] - q[:, 0] - 0.1 * cells[:, 0]
            derivative = modulus * (volumes - v0) / v0
            out = dict(energy=0.5 * d.square().sum(1) + 0.5 * (volumes - v0) * derivative,
                       forces=torch.stack((d, -d), dim=1).reshape(-1, 3), charges=torch.zeros_like(positions[:, 0]),
                       dipoles=torch.zeros_like(positions))
            if virial:
                out["dE_dstrain"] = d[:, :, None] * d[:, None, :] + (derivative * volumes)[:, None, None] * torch.eye(3)
            return out

    # F(V) = B(V-V0)^2/(2 V0) - kT log V + constant (volume-independent internal frequencies).
    pressure, temperature = 0.12, 300.
    opts = dict(pressure=pressure, pressure_tol=0.0001, temperature=temperature, population=8)
    model = ElasticPair()
    run = relax_sscha_volume(ref, model, [920., 1060.], run_dir=tmp_path, **opts)
    assert run.converged
    expected = brentq(lambda V: modulus*(V-v0)/v0 - temperature*units.kB/V + pressure*units.GPa, 920., 1060.)
    assert run.volumes[-1] == pytest.approx(expected, abs=0.015)
    assert abs(run.pressures[-1] - pressure) < opts["pressure_tol"]
    final_cell = run.result.auxiliary.atoms.cell.array
    np.testing.assert_allclose(final_cell / np.cbrt(np.linalg.det(final_cell)), np.eye(3), atol=1e-14)
    replay = relax_sscha_volume(ref, model, [920., 1060.], run_dir=tmp_path, **opts)
    np.testing.assert_array_equal(replay.pressures, run.pressures)
    limited = relax_sscha_volume(ref, model, [920., 1060.], max_steps=2, **opts)
    assert not limited.converged and len(limited.volumes) == 2
    with pytest.raises(ValueError, match="bracket"):
        relax_sscha_volume(ref, model, [800., 900.], **opts)


def test_quantum_fluctuations_restore_the_symmetric_soft_mode():
    """A two-site periodic cell has two classical distortions and one quantum density maximum."""
    import torch
    from scipy.linalg import eigh_tridiagonal

    from turbomace.pimd.crystal import HarmonicCrystal

    minimum, quartic, temperature = 0.18, 4.0, 40.0

    class SoftMode(PairCrystal):
        def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems,
                          version=-1, forces=True, virial=False, **kw):
            r = positions.reshape(n_systems, 2, 3)
            d = r[:, 1] - r[:, 0] - r.new_tensor([1., 0., 0.])
            d -= 10 * (d / 10).round()
            x = d[:, 0]
            energy = quartic * (x.square() - minimum**2).square() + 0.5 * d[:, 1:].square().sum(1)
            grad = d.clone()
            grad[:, 0] = 4 * quartic * x * (x.square() - minimum**2)
            return dict(energy=energy, forces=torch.stack((grad, -grad), dim=1).reshape(-1, 3))

    kt = temperature * units.kB
    # P_cl(x) is proportional to exp(-V/kT). The bare harmonic reference at x=0 is unstable.
    assert np.exp(quartic * minimum**4 / kt) > 3
    assert -4 * quartic * minimum**2 < 0

    # Independent thermal density from grid diagonalisation of the relative-coordinate Hamiltonian.
    # The two transverse harmonic coordinates factor out. Boundaries at ±2 Å are in the forbidden tails.
    grid = np.linspace(-2., 2., 1001)
    hopping = units.hbar**2 / (2 * (2 / 3) * (grid[1] - grid[0])**2)
    energy, states = eigh_tridiagonal(2 * hopping + quartic * (grid**2 - minimum**2)**2,
                                      np.full(len(grid) - 1, -hopping), select="i", select_range=(0, 16))
    weights = np.exp(-(energy - energy[0]) / kt)
    assert weights[-1] < 1e-12
    density = states**2 @ weights
    assert grid[np.argmax(density)] == 0
    assert density.max() > 1.3 * density[np.argmin(abs(grid - minimum))]

    for displacement in (-minimum, minimum):
        atoms = crystal().atoms.copy()
        atoms.positions[1, 0] += displacement
        well_hessian = np.diag([8 * quartic * minimum**2, 1., 1.])
        ref = HarmonicCrystal(atoms, np.kron([[1., -1.], [-1., 1.]], well_hessian), energy=0.)
        result = sscha(ref, SoftMode(), temperature, population=2048, iterations=20, seed=3,
                       mixing=0.55, curvature_tol=0.004, centroid_tol=0.001)
        assert result.converged
        centroid = result.auxiliary.atoms.positions
        assert abs(centroid[1, 0] - centroid[0, 0] - 1.) < 0.015
        assert result.auxiliary.omega2[3:].min() > 0


def test_full_cell_relaxation_recovers_an_elastic_crystals_metric(tmp_path):
    import torch
    from turbomace.pimd.crystal import HarmonicCrystal
    from turbomace.sscha import relax_sscha_cell

    class ElasticShape(PairCrystal):
        is_polar = True

        def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems,
                          version=-1, forces=True, virial=True, **kw):
            cells = kw["cells"].to(positions)
            shape = cells / 10.
            strain = (shape @ shape.transpose(1, 2) - torch.eye(3)) / 2
            # E_el = V0 C ||strain||² / 2, V0=1000 Å³, C=.1 eV/Å³.
            xyz = positions.reshape(n_systems, 2, 3)
            relative = xyz[:, 1] - xyz[:, 0] - .1 * cells[:, 0]
            energy = 50. * strain.square().sum((1, 2)) + .5 * relative.square().sum(1)
            out = dict(energy=energy, forces=torch.stack((relative, -relative), dim=1).reshape(-1, 3),
                       charges=torch.zeros_like(positions[:, 0]), dipoles=torch.zeros_like(positions))
            if virial:
                out["dE_dstrain"] = (100. * shape.transpose(1, 2) @ strain @ shape
                                     + relative[:, :, None] * relative[:, None, :])
            return out

    ref = crystal()
    distorted = ref.atoms.copy()
    distorted.set_cell([[10.3, .4, -.2], [0., 9.8, .3], [0., 0., 10.1]], scale_atoms=True)
    model = ElasticShape()
    # At the cubic cell the target pressure balances the free COM term exactly.
    p = units.kB * 300. / (1000. * units.GPa)
    start = distorted.cell.array / 10.
    elastic_energy = 50. * np.sum(((start @ start.T - np.eye(3)) / 2)**2)
    ref = HarmonicCrystal(distorted, ref.hessian, elastic_energy)
    opts = dict(pressure=p, elastic_scale=.1 / units.GPa, stress_tol=.0001, population=8)
    limited = relax_sscha_cell(ref, model, max_steps=2, run_dir=tmp_path, **opts)
    assert not limited.converged
    run = relax_sscha_cell(ref, model, run_dir=tmp_path, **opts)
    assert run.converged
    final = run.cells[-1]
    np.testing.assert_allclose(final @ final.T, np.eye(3) * 100., atol=.001)
    np.testing.assert_allclose(run.stresses[-1], -np.eye(3) * p, atol=.0001)
    fresh = relax_sscha_cell(ref, model, **opts)
    np.testing.assert_array_equal(run.cells, fresh.cells)


@pytest.mark.parametrize("kw, error, message", [
    (dict(population=1), ValueError, "population must be at least two to estimate an error"),
    (dict(stress=1), TypeError, "stress must be a boolean"),
    (dict(seed=-1), ValueError, "seed must be a nonnegative integer"),
    (dict(seed=True), ValueError, "seed must be a nonnegative integer"),
    (dict(seed=1.5), ValueError, "seed must be a nonnegative integer"),
    (dict(mixing=1.5), ValueError, "mixing and reuse_fraction must be at most one"),
    (dict(reuse_fraction=2.), ValueError, "mixing and reuse_fraction must be at most one"),
])
def test_invalid_arguments(kw, error, message):
    with pytest.raises(error, match=message):
        sscha(crystal(), PairCrystal(), 100., **kw)


def test_drivers_need_a_harmonic_crystal_and_own_the_stress_request():
    from turbomace.sscha import relax_sscha_cell, relax_sscha_volume

    ref, tm = crystal(), PairCrystal()
    for call in (lambda: sscha(ref.atoms, tm), lambda: relax_sscha_volume(ref.atoms, tm, [900., 1100.]),
                 lambda: relax_sscha_cell(ref.atoms, tm)):
        with pytest.raises(TypeError, match="reference must be a HarmonicCrystal"):
            call()
    for bounds in ([1100., 900.], [0., 900.], [900., float("inf")], [900.]):
        with pytest.raises(ValueError, match="volume_bounds must be two increasing positive finite volumes"):
            relax_sscha_volume(ref, tm, bounds)
    with pytest.raises(ValueError, match="max_steps must allow both volume bounds"):
        relax_sscha_volume(ref, tm, [900., 1100.], max_steps=1)
    with pytest.raises(ValueError, match="relax_sscha_volume requests stress at each trial volume"):
        relax_sscha_volume(ref, tm, [900., 1100.], stress=True)
    with pytest.raises(ValueError, match="relax_sscha_cell requests stress at every cell"):
        relax_sscha_cell(ref, tm, stress=True)


def test_starting_force_constants_must_respect_the_requested_symmetry(monkeypatch):
    from ase.spacegroup import symmetrize
    from turbomace.pimd.crystal import HarmonicCrystal

    ref = crystal()
    anisotropic = HarmonicCrystal(ref.atoms, np.kron([[1., -1.], [-1., 1.]], np.diag([1., 2., 3.])), energy=-1.0)
    swap_yz = np.array([[1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])
    # the identity, the y <-> z swap (which the force constants break) and an operation that exchanges the two
    # isotopes (dropped: not in the subgroup of the isotope pattern)
    monkeypatch.setattr(symmetrize, "prep_symmetry", lambda atoms, symprec:
                        ([np.eye(3), swap_yz, -np.eye(3)], [np.zeros(3)] * 3, [[0, 1], [0, 1], [1, 0]]))
    with pytest.raises(ValueError, match="the starting force constants break the requested space-group symmetry"):
        sscha(anisotropic, PairCrystal(), population=8, symprec=1e-5)
    assert sscha(ref, PairCrystal(), 200., population=8, iterations=1, symprec=1e-5).converged


def test_resume_refuses_a_population_that_differs_from_the_trial(tmp_path):
    ref, tm = crystal(), PairCrystal()
    sscha(ref, tm, 200., seed=5, population=8, run_dir=tmp_path)
    saved = sorted(tmp_path.rglob("population-*.npz"))
    assert saved
    with np.load(saved[0]) as f:
        arrays = dict(f)
    arrays["coordinates"] = arrays["coordinates"] + 1e-3
    np.savez(saved[0], **arrays)
    with pytest.raises(ValueError, match="SSCHA population in .* differs from the trial distribution"):
        sscha(ref, tm, 200., seed=5, population=8, run_dir=tmp_path)


def test_non_finite_population_results_are_refused():
    import torch

    class NaNStress(PairCrystal):
        def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                          forces=True, virial=True, **kw):
            out = super().compute_torch(positions, species, system, sender, receiver, shifts, n_systems, version,
                                        forces, virial, **kw)
            if virial:
                out["dE_dstrain"] = torch.full((n_systems, 3, 3), float("nan"), dtype=positions.dtype)
            return out

    with pytest.raises(ValueError, match="non-finite SSCHA population energy or force"):
        sscha(crystal(), PairCrystal(quartic=float("nan")), 200., population=8)
    with pytest.raises(ValueError, match="non-finite SSCHA population stress"):
        sscha(crystal(), NaNStress(), 200., population=8, stress=True)


def test_averaged_free_energy_error_tracks_scatter_between_seeds():
    ref, model = crystal(), PairCrystal(quartic=1.)
    target, k = exact(ref, 300., model.quartic)
    runs = [sscha(ref, model, population=64, iterations=12, seed=i, average=True) for i in range(64)]
    errors = np.array([r.free_energy - target for r in runs])
    reported = np.mean([r.error for r in runs])
    assert abs(errors.mean()) < 4 * errors.std(ddof=1) / np.sqrt(len(runs))
    assert .5 < reported / errors.std(ddof=1) < 1.6
    assert sum(r.converged for r in runs) >= .9 * len(runs)
    for r in runs:
        assert r.iterations == 12 and np.all(r.effective_samples == 64)
        assert 6 * 64 < r.pooled_samples <= 7 * 64
        assert r.curvature_error > 0
        # A reflection-symmetric potential has zero centroid step for each opposite pair.
        np.testing.assert_allclose(r.auxiliary.atoms.positions, ref.atoms.positions, atol=1.e-14, rtol=0)
    assert np.mean([r.auxiliary.omega2[-1] for r in runs]) == pytest.approx(k / (2/3), rel=.025)


def test_opposite_pairs_are_independent_units_for_errors():
    from turbomace.sscha import _paired_statistics

    values = np.array([1., 2., 3., 0., 4., 1., 0., -1., -2., 2., 0., 3.])
    estimates = values.reshape(2, 2, 3).mean(1).ravel()
    mean, error = _paired_statistics(values, np.ones(len(values)) / len(values), 6)
    assert mean == pytest.approx(estimates.mean())
    assert error == pytest.approx(estimates.std(ddof=1) / np.sqrt(len(estimates)))


def test_pool_uses_normalized_density_and_virial_about_the_final_centroid():
    from scipy.stats import multivariate_normal
    from turbomace.sscha import _Population, _pool

    ref = crystal()
    modes = ref.modes[:, 3:]
    cart, basis = modes.T / ref.sqrt_mass, ref.sqrt_mass[:, None] * modes
    volume = ref.atoms.get_volume()
    rng = np.random.default_rng(551)
    groups, densities, forces = [], [], []
    for n in [4, 8, 6]:
        U = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        var = rng.uniform(.05, .5, 3)
        y = rng.normal(0., .1, 3)
        densities.append(multivariate_normal(mean=y, cov=(U * var) @ U.T))
        z = densities[-1].rvs(n, random_state=rng)
        # Even a force with a translation component gives the same change in stress.
        f = rng.normal(size=(n, 2, 3))
        forces.append(f)
        u = ((z - y) @ cart).reshape(n, 2, 3)
        tensor = np.einsum("nia,nib->nab", f, u) / volume
        groups.append(_Population(y, U, var, z, np.arange(n), f.reshape(n, -1) @ cart.T, np.zeros(n),
                                  (tensor + tensor.transpose(0, 2, 1)) / 2))
    z, _, _, stress, w, ess = _pool(groups, basis, cart, volume)
    ratio = densities[-1].pdf(z) / sum(len(g.z) * d.pdf(z) for g, d in zip(groups, densities))
    np.testing.assert_allclose(w, ratio / ratio.sum(), rtol=2e-14)
    assert ess == pytest.approx(1 / (w @ w))
    u = ((z - groups[-1].centre) @ cart).reshape(-1, 2, 3)
    direct = np.einsum("nia,nib->nab", np.concatenate(forces), u) / volume
    np.testing.assert_allclose(stress, (direct + direct.transpose(0, 2, 1)) / 2, atol=2e-17, rtol=1e-14)


def test_averaged_populations_resume_and_respect_symmetry(tmp_path, monkeypatch):
    from ase.spacegroup import symmetrize

    reflection = np.diag([1., -1., 1.])
    monkeypatch.setattr(symmetrize, "prep_symmetry", lambda atoms, symprec:
                        ([np.eye(3), reflection], [np.zeros(3)] * 2, [[0, 1], [0, 1]]))
    ref, tm = crystal(), PairCrystal(quartic=1.)
    opts = dict(population=64, iterations=8, run_dir=tmp_path, symprec=1e-5)
    first = sscha(ref, tm, **opts, average=True)
    second = sscha(ref, tm, **opts, average=True)
    assert first.free_energy == second.free_energy
    operation = np.kron(np.eye(2), reflection)
    np.testing.assert_allclose(operation @ first.auxiliary.hessian @ operation.T,
                               first.auxiliary.hessian, atol=5e-14)
    assert len(list(tmp_path.glob("population-*.npz"))) == 9
    with pytest.raises(ValueError, match="average"):
        sscha(ref, tm, **opts)


@pytest.mark.parametrize("kw, error", [(dict(average=1), TypeError), (dict(population=2), ValueError),
                                        (dict(population=17), ValueError)])
def test_invalid_averaging_settings(kw, error):
    with pytest.raises(error, match="average"):
        sscha(crystal(), PairCrystal(), **{"average": True, **kw})


def test_unstable_average_is_rejected():
    # Strongly negative local quartic gives an indefinite undamped estimate. A one-step
    # budget leaves the starting trial as the last positive-definite reference.
    ref = crystal()
    result = sscha(ref, PairCrystal(quartic=-50.), average=True, iterations=1, population=128, seed=3)
    assert not result.converged
    np.testing.assert_allclose(result.auxiliary.omega2, ref.omega2, atol=1.e-14)
    np.testing.assert_array_equal(result.auxiliary.atoms.positions, ref.atoms.positions)
    assert np.isfinite(result.free_energy)
