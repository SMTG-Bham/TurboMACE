"""Finite-P harmonic mapping, the free translation, and anharmonic fluctuation heat capacity."""

import numpy as np
import pytest
from ase.constraints import FixCom

from support.crystal_helpers import PairCrystal, crystal
from turbomace import units
from turbomace.pimd import pimd
from turbomace.pimd.hma import HMA
from turbomace.pimd.normal_modes import frequencies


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
