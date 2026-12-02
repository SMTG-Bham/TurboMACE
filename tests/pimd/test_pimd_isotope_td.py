"""Thermodynamic free-energy perturbation of isotopes and direct fractionation estimators (#528, items 1 and 2).

At fixed bead positions a mass change enters the path-integral weight only through the spring energy (linear in
the mass, for Trotter and Eco springs) and the kinetic prefactor ``(m1/m0)^(d P/2)`` (``d`` free Cartesian
components), so ``F(m1) - F(m0) = -(d P/2) kB T ln(m1/m0) - kB T ln <exp(-(beta/P) (m1/m0 - 1) U_spring)>_m0``
(Ceriotti and Markland, J. Chem. Phys. 138, 014112 (2013)), with no extra force evaluation. For trapped atoms the
exact finite-P value is ``(kB T/2) sum_k ln((k/m1 + omega_k^2) / (k/m0 + omega_k^2))`` per component.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import HarmonicTrap
from turbomace import units
from turbomace.pimd import PILE, isotope_fep
from turbomace.pimd.eco import eco_fit, reduced_cutoff
from turbomace.pimd.normal_modes import frequencies

torch.set_default_dtype(torch.float64)

MH, MD = 1.008, 2.01410178
M1 = 1.25 * MH  # a small mass change, where the thermodynamic estimator's exponential average converges


def delta_f(k, P, T, m0, m1, ratios=None):
    """Exact finite-P substitution free energy of one trapped Cartesian component (eV)."""
    beta = 1.0 / (units.kB * T)
    wk2 = ((frequencies(P) if ratios is None else ratios) * P / (beta * units.hbar)) ** 2
    return 0.5 * units.kB * T * np.sum(np.log((k / m1 + wk2) / (k / m0 + wk2)))


def two_sites():
    """A hydrogen in a soft trap (``H``, k = 1) and one in a stiff trap (``Li`` with a hydrogen mass, k = 3): the
    stiffer site prefers the heavy isotope."""
    a = Atoms("HLi", positions=[[0, 0, 0], [0.7, 0, 0]])
    a.set_masses([MH, MH])
    return a


@pytest.mark.parametrize("springs", ["trotter", "eco"])
def test_thermodynamic_fep_matches_the_exact_substitution(springs):
    """A 25% mass increase of two trapped atoms (P = 8, 300 K, 0.25 fs: the estimator weights the spring-energy
    distribution, which is more sensitive to the timestep than the potential): the thermodynamic estimator gives the
    exact finite-P free energy within its error, per atom too, with Trotter and Eco springs."""
    T, P = 300.0, 8
    kw = {} if springs == "trotter" else dict(path_integral="eco", omega_max=4000.0)
    ratios = None if springs == "trotter" else eco_fit(P, reduced_cutoff(4000.0, T)).ratios
    model = HarmonicTrap({1: 1.0, 3: 3.0})
    fep = isotope_fep(two_sites(), model, [M1, M1], beads=P, temperature=T, replicas=8, steps=8000, discard=200.0,
                      trajectory_interval=10, timestep=0.25, seed=1, thermostat=PILE(tau=20.0), per_atom=True,
                      method="td", **kw)
    exact_atoms = np.array([3 * delta_f(1.0, P, T, MH, M1, ratios), 3 * delta_f(3.0, P, T, MH, M1, ratios)])
    assert abs(fep.delta_f - exact_atoms.sum()) < 4 * fep.error and fep.error < 0.06 * abs(fep.quantum_excess)
    for i in range(2):
        assert abs(fep.delta_f_atoms[i] - exact_atoms[i]) < 4 * fep.error_atoms[i]
    assert fep.method == "td"


def test_thermodynamic_fep_is_noisier_for_large_mass_ratios():
    """For H -> D at P = 8 the thermodynamic estimator's error is several times the scaled-coordinate one's from the
    same frames' worth of sampling: its spring-energy weights overlap poorly (the large prefactor term is cancelled
    by the average), which is why the guide recommends ``"sc"`` there."""
    kw = dict(beads=8, temperature=300.0, replicas=4, steps=3000, discard=200.0, trajectory_interval=5, timestep=0.5,
              seed=3, thermostat=PILE(tau=20.0))
    td = isotope_fep(two_sites(), HarmonicTrap({1: 1.0, 3: 3.0}), [MD, MD], method="td", **kw)
    sc = isotope_fep(two_sites(), HarmonicTrap({1: 1.0, 3: 3.0}), [MD, MD], method="sc", **kw)
    assert td.error > 3 * sc.error


def test_one_bead_is_classical():
    """At P = 1 there are no springs: the thermodynamic estimator is the classical ``-(3/2) kB T ln(m1/m0)``
    exactly."""
    T = 300.0
    fep = isotope_fep(two_sites(), HarmonicTrap({1: 1.0, 3: 3.0}), [MD, MD], beads=1, temperature=T, replicas=2,
                      steps=200, discard=10.0, trajectory_interval=5, timestep=0.5, seed=1, method="td")
    assert fep.delta_f == pytest.approx(-3.0 * units.kB * T * np.log(MD / MH), rel=1e-12)
    assert fep.error == 0.0


@pytest.mark.parametrize("reweight", [None, "ti"])
def test_paired_estimators_share_paths_and_propagate_site_covariance(reweight):
    from turbomace.pimd.statistics import mean_and_error

    model = HarmonicTrap({1: 1., 3: 3.})
    kw = dict(beads=4, replicas=2, steps=70, discard=2., trajectory_interval=2, timestep=.25, seed=3,
              per_atom=True, reweight=reweight)
    comp = isotope_fep(two_sites(), model, [M1, M1], method="both", **kw)
    assert comp.sc.results is comp.td.results
    n = sum(map(len, comp.sc.delta_v))
    # Full SC run: original, both substituted together, and one perturbation for each site.
    assert comp.sc.bead_evaluations == 4 * kw["beads"] * n
    assert comp.td.bead_evaluations == (0 if reweight is None else kw["beads"] * n)
    assert comp.shared_bead_evaluations == comp.td.bead_evaluations
    assert comp.bead_evaluations == comp.sc.bead_evaluations
    assert comp.sc.analysis_seconds > 0 and comp.td.analysis_seconds > 0

    kt = units.kB * 300
    groups = [0, 1]
    numerators = []
    for estimate in (comp.td, comp.sc):
        # Identical classical prefactors for these two sites. Build the site average directly.
        weights = np.exp(-np.stack(estimate.delta_v_atoms) / kt).mean(axis=2)
        if reweight:
            weights *= np.exp(-np.stack(estimate.ti_reference) / kt)
        numerators.append(weights / weights.mean())
        assert estimate.site_effective_samples(groups) == pytest.approx(weights.sum()**2 / (weights**2).sum())
    influence = kt * (numerators[0] - numerators[1])
    diff, err = comp.site_difference(groups)
    assert diff == pytest.approx(comp.td.site_substitution(groups)[0] - comp.sc.site_substitution(groups)[0])
    assert err == pytest.approx(np.linalg.norm([mean_and_error(row)[1] for row in influence]) / kw["replicas"])


@pytest.mark.parametrize("beads,masses,reweight,expected_sc,expected_td", [
    (4, [M1, MH], "ti", 2, 1),       # original and one substituted path; both estimators use the original
    (4, [M1, M1], "ti", 4, 1),       # joint substitution differs from the two individual substitutions
    (4, [M1, MH], None, 2, 0),       # no model evaluations for ordinary TD
    (1, [M1, M1], "ti", 1, 1),       # one bead has no displacement to scale
    (4, [MH, MH], None, 0, 0),       # identity substitution
])
def test_paired_cost_matches_evaluated_geometries_and_standalone_results(
        monkeypatch, tmp_path, beads, masses, reweight, expected_sc, expected_td):
    from turbomace.pimd import isotopes

    recorded = []
    original = isotopes._bead_observables

    def count(model, atoms, max_atoms, correction, paths, **kwargs):
        recorded.append(paths.shape[0] * paths.shape[1])
        return original(model, atoms, max_atoms, correction, paths, **kwargs)

    monkeypatch.setattr(isotopes, "_bead_observables", count)
    opts = dict(beads=beads, steps=20, discard=1., trajectory_interval=2, timestep=.25,
                replicas=2, per_atom=True, reweight=reweight, seed=81, run_dir=tmp_path)
    atoms, model = two_sites(), HarmonicTrap({1: 1., 3: 3.})
    comp = isotope_fep(atoms, model, masses, method="both", **opts)
    samples = sum(map(len, comp.sc.delta_v)) * beads
    assert sum(recorded) == comp.bead_evaluations == expected_sc * samples
    assert comp.shared_bead_evaluations == expected_td * samples
    assert comp.analysis_seconds > 0.
    for estimate, factor in ((comp.sc, expected_sc), (comp.td, expected_td)):
        recorded.clear()
        single = isotope_fep(atoms, model, masses, method=estimate.method, **opts)
        assert sum(recorded) == single.bead_evaluations == estimate.bead_evaluations == factor * samples
        for key in ("delta_f", "error", "delta_f_atoms", "error_atoms", "delta_v", "delta_v_atoms"):
            np.testing.assert_array_equal(getattr(estimate, key), getattr(single, key))
        if reweight:
            np.testing.assert_array_equal(estimate.ti_reference, single.ti_reference)
        if masses == [M1, MH]:
            for joint, site in zip(estimate.delta_v, estimate.delta_v_atoms):
                np.testing.assert_array_equal(site[:, 0], joint)


@pytest.mark.parametrize("method, m1", [("sc", MD), ("td", M1)])
def test_direct_fractionation_between_two_sites(method, m1):
    """The fractionation between the soft and the stiff site, ``F(heavy at the soft site) - F(heavy at the stiff
    site)``, from one all-H run with the correlation of the two averages in its error, matches the exact value with
    both estimators; for these independent sites its error is the two per-atom errors combined."""
    T, P = 300.0, 8
    model = HarmonicTrap({1: 1.0, 3: 3.0})
    fep = isotope_fep(two_sites(), model, [m1, m1], beads=P, temperature=T, replicas=8, steps=4000, discard=200.0,
                      trajectory_interval=5, timestep=0.5, seed=2, thermostat=PILE(tau=20.0), per_atom=True,
                      method=method)
    exact = 3 * (delta_f(1.0, P, T, MH, m1) - delta_f(3.0, P, T, MH, m1))
    ddf, err = fep.fractionation(0, 1)
    assert exact > 0 and abs(ddf - exact) < 4 * err, (ddf, exact, err)
    np.testing.assert_allclose(ddf, fep.delta_f_atoms[0] - fep.delta_f_atoms[1], rtol=1e-10)
    # the two trapped atoms move independently, so the correlated error is the per-atom errors in quadrature
    assert 0.8 < err / np.hypot(fep.error_atoms[0], fep.error_atoms[1]) < 1.25


def test_argument_checks():
    with pytest.raises(ValueError, match="method"):
        isotope_fep(two_sites(), HarmonicTrap(1.0), [MD, MD], beads=2, temperature=300.0, steps=20, discard=1.0,
                    method="other")
    fep = isotope_fep(two_sites(), HarmonicTrap(1.0), [MD, MD], beads=2, temperature=300.0, steps=40, discard=1.0)
    with pytest.raises(ValueError, match="per_atom"):
        fep.fractionation(0, 1)
