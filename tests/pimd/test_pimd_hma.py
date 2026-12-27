"""Finite-P harmonic mapping, the free translation, and anharmonic fluctuation heat capacity."""

import numpy as np
import pytest
from ase.constraints import FixCom

from support.crystal_helpers import PairCrystal, crystal
from turbomace import units
from turbomace.pimd import pimd
from turbomace.pimd.hma import HMA
from turbomace.pimd.normal_modes import frequencies


class PolarPair(PairCrystal):
    """Harmonic pair with a known energy offset for each choice of charge, spin and field."""

    is_polar = True

    def compute_torch(self, positions, *args, **kwargs):
        out = super().compute_torch(positions, *args, **kwargs)
        shift = kwargs["total_charges"] + .5 * kwargs["total_spins"] + kwargs["external_fields"][:, 0]
        out["energy"] += positions.new_tensor(shift)
        out.update(charges=positions.new_zeros(len(positions)), dipoles=positions.new_zeros(positions.shape))
        return out


def test_mapped_polar_walkers_use_their_sampled_charge_spin_and_field():
    ref, tm = crystal(), PolarPair()
    walkers = [ref.atoms.copy(), ref.atoms.copy()]
    for i, atoms in enumerate(walkers):
        atoms.info.update(total_charge=float(i), total_spin=1. + i, external_field=[.2 * i, 0., 0.])
    hma = HMA(ref)
    left, right = pimd(walkers, tm, 2, steps=2, log_interval=1, hma=hma, structure_ids=[9, 4])
    np.testing.assert_allclose(right.hma.energy_hma - left.hma.energy_hma, 1.7, atol=1e-12, rtol=0)
    repeated = hma.analyze(right, tm)
    np.testing.assert_array_equal(repeated.energy_hma, right.hma.energy_hma)
    for key in ("total_charge", "total_spin", "external_field"):
        original = right.atoms.info[key]
        right.atoms.info[key] = left.atoms.info[key]
        with pytest.raises(ValueError, match="inputs differ.*walker 4"):
            hma.analyze(right, tm)
        right.atoms.info[key] = original
    # Version 1 saved polar inputs only as a digest of each whole input array.
    right.config["version"] = 1
    del right.config["dispersion"], right.config["walker_inputs"], right.config["model"]["fingerprint_sha256"]
    with pytest.raises(ValueError, match="legacy batch record"):
        hma.analyze(right, tm)


def test_legacy_shared_polar_inputs_and_endpoint_energy():
    ref, tm = crystal(), PolarPair()
    left, _ = pimd([ref.atoms] * 2, tm, 2, steps=1, trajectory_interval=1, beads_in_trajectory=True)
    hma = HMA(ref)
    original = hma.analyze(left, tm)
    left.config["version"] = 1
    del left.config["dispersion"], left.config["walker_inputs"], left.config["model"]["fingerprint_sha256"]
    np.testing.assert_array_equal(hma.analyze(left, tm).energy_hma, original.energy_hma)
    with pytest.raises(ValueError, match="sampled endpoint energy"):
        hma.analyze(left, PolarPair(offset=0.))


@pytest.mark.parametrize("beads,fix_com", [(1, False), (4, True), (5, False)])
def test_harmonic_crystal_has_zero_fluctuations(beads, fix_com):
    ref = crystal()
    at = ref.atoms.copy()
    if fix_com:
        at.set_constraint(FixCom())
    r = pimd(at, PairCrystal(), beads, temperature=300., steps=12, hma=HMA(ref, discard=2.0),
             log_interval=2, max_atoms=8, init="free")

    def exact_energy(t):
        kt = t * units.kB
        nu2 = (beads * kt / units.hbar * frequencies(beads))**2
        return ref.energy + kt * ((0. if fix_com else 1.5) + 3 * (1.5 / (nu2 + 1.5)).sum())

    e = exact_energy(300.)
    np.testing.assert_allclose(r.hma.energy_hma, e, atol=5e-14, rtol=0.)
    np.testing.assert_allclose(r.hma.kinetic_hma, (e - ref.energy)/2 + (0. if fix_com else .75*units.kB*300.),
                               atol=5e-14, rtol=0.)
    cv = (exact_energy(300.01) - exact_energy(299.99)) / 0.02
    np.testing.assert_allclose(r.hma.capacity_derivative, cv, atol=5e-13)
    assert r.hma.heat_capacity_hma == pytest.approx(cv, abs=5e-13)
    assert r.hma.steps.tolist() == [4, 6, 8, 10, 12]


def test_quartic_crystal_heat_capacity_and_energy():
    from scipy.integrate import quad

    t, g = 300., 1.0
    ref = crystal()
    tm = PairCrystal(g)
    r = pimd(ref.atoms, tm, 1, steps=2, log_interval=1, trajectory_interval=1, beads_in_trajectory=True)
    # Independent classical Boltzmann configurations from exact rejection sampling of the harmonic proposal.
    rng = np.random.default_rng(3)
    kt = units.kB * t
    d = rng.normal(0., np.sqrt(kt), (12000, 3))
    d = d[rng.random(len(d)) < np.exp(-g*d[:, 0]**4 / kt)][:4000]
    r.trajectory = ref.atoms.positions[None, None] + np.stack([-2*d/3, d/3], axis=1)[:, None]
    r.trajectory_steps = np.arange(len(d))
    est = HMA(ref, chunk=100).analyze(r, tm)

    def exact_energy(t):
        kt = units.kB * t
        def weight(x):
            return np.exp(-(0.5*x*x + g*x**4) / kt)
        u = quad(lambda x: (0.5*x*x + g*x**4)*weight(x), -3, 3)[0] / quad(weight, -3, 3)[0]
        return -1 + 4*kt + u

    cv = (exact_energy(t+0.05) - exact_energy(t-0.05)) / 0.1
    assert est.heat_capacity_hma == pytest.approx(cv, rel=0.015)
    ordinary = -1 + 3*kt + 0.5*(d*d).sum(1) + g*d[:, 0]**4
    assert est.energy_hma.mean() == pytest.approx(exact_energy(t), abs=4*est.energy_hma.std()/np.sqrt(len(d)))
    assert est.energy_hma.std() < 0.25 * ordinary.std()


def test_refuses_incompatible_sampling_early():
    ref = crystal()
    with pytest.raises(ValueError, match="thermostat"):
        pimd(ref.atoms, PairCrystal(), 2, hma=HMA(ref), thermostat=None)
    with pytest.raises(ValueError, match="masses"):
        pimd(ref.atoms, PairCrystal(), 2, hma=HMA(ref), masses=[1., 1.])
    with pytest.raises(ValueError, match="frames"):
        pimd(ref.atoms, PairCrystal(), 2, hma=HMA(ref), steps=1)


def test_offline_hma_rejects_piglet():
    from turbomace.pimd import PIGLET

    ref, tm = crystal(), PairCrystal()
    A = np.ones((2, 1, 1)) * 0.1
    C = np.ones_like(A) * 700.
    result = pimd(ref.atoms, tm, 2, steps=2, thermostat=PIGLET(A, C, 300.),
                  trajectory_interval=1, beads_in_trajectory=True)
    with pytest.raises(ValueError, match="canonical thermostat"):
        HMA(ref).analyze(result, tm)


def test_finite_bead_quartic_pair_matches_centroid_virial():
    """Sample the four-bead relative oscillator directly from its finite-P Boltzmann distribution."""
    from turbomace.pimd.normal_modes import transform

    ref, model = crystal(), PairCrystal(quartic=1.)
    beads, temperature = 4, 300.
    kT = units.kB * temperature
    reduced_mass = 1 / (1 / ref.atoms.get_masses()).sum()
    nu = frequencies(beads) * beads * kT / units.hbar
    sigma = np.sqrt(beads * kT / (1. + reduced_mass * nu**2))
    rng = np.random.default_rng(402)
    modes = rng.normal(size=(10000, beads, 3)) * sigma[None, :, None]
    d = transform(beads) @ modes
    accept = rng.random(len(d)) < np.exp(-model.quartic * (d[..., 0]**4).mean(1) / kT)
    d = d[accept][:2000]
    assert len(d) == 2000
    result = pimd(ref.atoms, model, beads, steps=1, temperature=temperature, trajectory_interval=1,
                  beads_in_trajectory=True)
    result.trajectory = ref.atoms.positions + np.stack((-2*d/3, d/3), axis=2)
    result.trajectory_steps = np.arange(len(d))
    mapped = HMA(ref, chunk=64).analyze(result, model)
    grad = d.copy()
    grad[..., 0] += 4 * model.quartic * d[..., 0]**3
    kinetic = 3*kT + .5*((d - d.mean(1, keepdims=True))*grad).sum(2).mean(1)
    energy = kinetic + ref.energy + (.5*(d*d).sum(2) + model.quartic*d[..., 0]**4).mean(1)
    for ordinary, estimate in [(energy, mapped.energy_hma), (kinetic, mapped.kinetic_hma)]:
        delta = estimate - ordinary
        stderr = delta.std(ddof=1) / np.sqrt(len(delta))
        variance_ratio = ordinary.var() / estimate.var()
        print(f"mapped - CV {delta.mean():.6f} +- {stderr:.6f} eV, variance ratio {variance_ratio:.1f}")
        assert abs(delta.mean()) < 4 * stderr
        assert variance_ratio > 2.


@pytest.mark.slow
def test_argon_mapped_and_centroid_virial_means():
    from ase.build import bulk

    from support.mtk_helpers import FastLJ
    from turbomace.pimd import PILE, mean_and_error
    from turbomace.pimd.crystal import HarmonicCrystal
    from turbomace.pimd.instanton import bead_hessians

    atoms = bulk("Ar", "fcc", a=5.3, cubic=True)
    atoms.set_constraint(FixCom())
    model = FastLJ()
    hessian, energy, _ = bead_hessians(model, atoms, atoms.positions[None])
    reference = HarmonicCrystal(atoms, hessian[0], energy[0])
    replicas = pimd([atoms.copy() for _ in range(12)], model, beads=4, temperature=20., steps=2000,
                    timestep=2., log_interval=10, trajectory_interval=10, init="free", seed=1420,
                    thermostat=PILE(80.), hma=HMA(reference, discard=1200.))
    for field, attr in [("total", "energy_hma"), ("kinetic", "kinetic_hma")]:
        differences, ordinary_all, mapped_all = [], [], []
        for r in replicas:
            mapped = getattr(r.hma, attr)
            log = r.log[np.isin(r.log["step"], r.hma.steps)]
            ordinary = log["kinetic_cv"] + (log["potential"] if field == "total" else 0.)
            differences.append(ordinary - mapped)
            ordinary_all.extend(ordinary)
            mapped_all.extend(mapped)
        diff = np.array(differences)
        # Compare both between-replica scatter and within-replica autocorrelation estimates.
        means = diff.mean(axis=1)
        stderr = max(means.std(ddof=1) / np.sqrt(len(means)),
                     np.linalg.norm([mean_and_error(series)[1] for series in diff]) / len(means))
        variance_ratio = np.var(ordinary_all) / np.var(mapped_all)
        print(f"argon {field}: CV - mapped {means.mean():.6f} +- {stderr:.6f} eV, variance ratio {variance_ratio:.1f}")
        assert abs(means.mean()) < 4 * stderr
        assert variance_ratio > 2.
        half = diff.shape[1] // 2
        drift = diff[:, -half:].mean(axis=1) - diff[:, :half].mean(axis=1)
        drift_error = drift.std(ddof=1) / np.sqrt(len(drift))
        print(f"change between production halves {drift.mean():.6f} +- {drift_error:.6f} eV")
        assert abs(drift.mean()) < 4 * drift_error
