"""Global search (#45): basin hopping (Wales and Doye 1997) and minima hopping (Goedecker 2004) over batched walkers.

Lennard-Jones clusters in reduced units (tests/support/search_helpers.py): from starts that relax into other minima, the
searches find the known global minima of LJ7 (-16.505384) and LJ13 (-44.326801); runs are reproducible and a
walker's run does not depend on the other walkers; the trial-minimum statistics of basin hopping follow ASE's
``BasinHopping`` (a black-box oracle) qualitatively.
"""

import io
import re

import numpy as np
import pytest
from ase import units

from support.search_helpers import GLOBAL_MINIMA, UnitLJCalculator, UnitLJModel, random_cluster
from turbomace.relax import FIRE, LBFGS, ExpCell, NoCell  # noqa: F401 (NoCell: eval of the reprs)
from turbomace.search import BasinHopping, GlobalSearch, MinimaHopping, search

EPS_K = 1.0 / units.kB  # epsilon = 1 eV as a temperature
TOL = 1e-4

# starts that relax into a minimum above the global one (checked in the tests)
LJ7_STARTS = (0, 1)
LJ13_STARTS = (0, 1)

METHODS = [BasinHopping(), BasinHopping(temperature=500.0, step=0.3, from_minimum=True, container=4.0,
                                        target_acceptance=None, optimizer=FIRE(maxstep=0.1), fmax=0.05,
                                        relax_steps=200, energy_tol=1e-2, distance_tol=None),
           MinimaHopping(), MinimaHopping(temperature=300.0, ediff=0.2, mdmin=1, timestep=2.0, md_chunk=10,
                                          md_max_steps=50, alpha1=0.9, alpha2=1.1, beta1=1.1, beta2=1.2, beta3=0.8,
                                          optimizer=LBFGS(memory=5), cell=ExpCell(pressure=0.01))]


@pytest.mark.parametrize("method", METHODS, ids=repr)
def test_round_trip_and_repr(method):
    d = method.to_dict()
    assert GlobalSearch.from_dict(d) == method
    assert eval(repr(method)) == method  # the repr is the constructor call
    assert GlobalSearch.from_dict(d).to_dict() == d


@pytest.mark.parametrize("make", [
    lambda: BasinHopping(temperature=-1), lambda: BasinHopping(step=0), lambda: BasinHopping(step=float("nan")),
    lambda: BasinHopping(from_minimum=1), lambda: BasinHopping(container=-2.0),
    lambda: BasinHopping(target_acceptance=1.0), lambda: BasinHopping(adjust_interval=2.5),
    lambda: BasinHopping(adjust_factor=1.0), lambda: BasinHopping(optimizer="lbfgs"), lambda: BasinHopping(cell=1),
    lambda: BasinHopping(fmax=0), lambda: BasinHopping(relax_steps=0), lambda: BasinHopping(energy_tol=0),
    lambda: MinimaHopping(temperature=0), lambda: MinimaHopping(ediff=float("inf")), lambda: MinimaHopping(mdmin=0),
    lambda: MinimaHopping(timestep=-1), lambda: MinimaHopping(md_chunk=0), lambda: MinimaHopping(alpha1=1.0),
    lambda: MinimaHopping(alpha2=1.0), lambda: MinimaHopping(beta1=0.9), lambda: MinimaHopping(beta2=1),
    lambda: MinimaHopping(beta3=1.02), lambda: MinimaHopping(distance_tol=-1),
    lambda: GlobalSearch.from_dict({"type": "Annealing"})])
def test_invalid_arguments_are_rejected(make):
    with pytest.raises(ValueError):
        make()


def test_invalid_search_calls():
    m = UnitLJModel()
    at = random_cluster(7, 0)
    for kw in (dict(steps=-1), dict(steps=1.5), dict(seed=-1), dict(walker_ids=[0, 1]), dict(stop_energy=[1.0, 2.0]),
               dict(max_atoms=0)):
        with pytest.raises(ValueError):
            search([at], m, BasinHopping(), **kw)
    with pytest.raises(ValueError):
        search([at], m, "basin")
    with pytest.raises(ValueError, match="periodic"):
        search([at], m, BasinHopping(cell=ExpCell()))
    with pytest.raises(NotImplementedError, match="domains"):
        search(at, m, BasinHopping(), domains="auto")


def test_exported_from_relax():
    import turbomace.relax as tr
    import turbomace.search as ts

    assert tr.BasinHopping is ts.BasinHopping and tr.MinimaHopping is ts.MinimaHopping and tr.search is ts.search


@pytest.mark.parametrize("masses", [[4.0], [1.0, 4.0, 16.0]])
def test_minima_escape_velocities_keep_exact_energy_and_rng_sequence(masses):
    from ase import Atoms

    atoms = Atoms("H" * len(masses), masses=masses)
    rng = np.random.default_rng(71)
    velocities = MinimaHopping()._velocities(atoms, 700.0, rng)
    mass = np.asarray(masses)[:, None]
    dof = 3 * len(masses) - (3 if len(masses) > 1 else 0)
    assert 0.5 * (mass * velocities**2).sum() == pytest.approx(0.5 * dof * units.kB * 700.0)
    if len(masses) > 1:
        np.testing.assert_allclose((mass * velocities).sum(axis=0), 0.0, atol=1e-15)
    reference_rng = np.random.default_rng(71)
    reference_rng.standard_normal((len(masses), 3))
    assert rng.random() == reference_rng.random()


def same_log(a, b):
    return a.shape == b.shape and all(np.array_equal(a[f], b[f], equal_nan=a.dtype[f].kind == "f")
                                      for f in a.dtype.names)


def _check_found(res, n):
    gm = GLOBAL_MINIMA[n]
    for r in res:
        assert r.minima_energies[0] > gm + 0.1  # the start relaxed into another minimum
        assert abs(r.energy - gm) < TOL, (r.energy, gm)
        assert abs(r.best.get_potential_energy() - r.energy) < 1e-12
        assert np.all(np.diff(r.log["best"]) <= 0) and abs(r.log["best"][-1] - gm) < TOL
        assert len(r.minima) == len(r.minima_energies) and r.minima_energies.min() == r.energy


@pytest.mark.parametrize("n", [7, 13])
def test_basin_hopping_finds_the_lj_global_minimum(n):
    starts = [random_cluster(n, s) for s in (LJ7_STARTS if n == 7 else LJ13_STARTS)]
    # Wales and Doye's kT and step size; both forms of the move (LJ13 displaces the minimum, which is faster)
    bh = BasinHopping(temperature=0.8 * EPS_K, step=0.4, from_minimum=n == 13, fmax=1e-3)
    res = search(starts, UnitLJModel(), bh, steps=40, seed=0, stop_energy=GLOBAL_MINIMA[n] + TOL)
    _check_found(res, n)
    assert bh == BasinHopping(temperature=0.8 * EPS_K, step=0.4, from_minimum=n == 13, fmax=1e-3)  # unchanged


@pytest.mark.parametrize("n", [7, 13])
def test_minima_hopping_finds_the_lj_global_minimum(n):
    starts = [random_cluster(n, s) for s in (LJ7_STARTS if n == 7 else LJ13_STARTS)]
    mh = MinimaHopping(temperature=1.0 * EPS_K, ediff=1.0, timestep=2.0, fmax=1e-3)
    res = search(starts, UnitLJModel(), mh, steps=30, seed=1, stop_energy=GLOBAL_MINIMA[n] + TOL)
    _check_found(res, n)
    for r in res:
        log = r.log
        # Goedecker's feedback: the kinetic energy rises by beta1 after falling back into the current minimum and
        # by beta2 after a known minimum, falls by beta3 after a new one; E_diff falls after an acceptance
        t = np.concatenate([[mh.temperature], log["temperature"]])
        e = np.concatenate([[mh.ediff], log["ediff"]])
        ratio = {0: mh.beta3, 1: mh.beta2, 2: mh.beta1}
        for k, row in enumerate(log):
            if row["outcome"] >= 0:
                assert t[k + 1] == pytest.approx(t[k] * ratio[int(row["outcome"])], rel=1e-12)
            if row["outcome"] in (0, 1):
                assert e[k + 1] == pytest.approx(e[k] * (mh.alpha1 if row["accepted"] else mh.alpha2), rel=1e-12)
                assert row["accepted"] == (row["energy"] - (log["current"][k - 1] if k else r.minima_energies[0])
                                           < e[k])
            else:
                assert not row["accepted"] and e[k + 1] == e[k]


def test_minima_hopping_md_chunking_does_not_change_the_run():
    """The molecular-dynamics phase runs in chunks of md_chunk steps (skipping the repeated step 0 and carrying the
    energy window across calls); the chunk size must not change the trial minima."""
    starts = [random_cluster(7, s) for s in range(2)]
    runs = [search(starts, UnitLJModel(), MinimaHopping(temperature=EPS_K, timestep=2.0, fmax=1e-3, md_chunk=c),
                   steps=4, seed=1) for c in (1000, 13, 1)]
    for other in runs[1:]:
        for x, y in zip(runs[0], other):
            assert np.array_equal(x.log["outcome"], y.log["outcome"])
            assert np.allclose(x.log["energy"], y.log["energy"], rtol=0, atol=1e-6)


def test_basin_hopping_displacing_the_unrelaxed_configuration_finds_lj13():
    """The default move (from_minimum=False, displace the configuration reached by the last relaxation step)."""
    starts = [random_cluster(13, s) for s in LJ13_STARTS]
    bh = BasinHopping(temperature=0.8 * EPS_K, step=0.4, fmax=1e-3)
    assert not bh.from_minimum
    res = search(starts, UnitLJModel(), bh, steps=150, seed=0, stop_energy=GLOBAL_MINIMA[13] + TOL)
    _check_found(res, 13)


def test_runs_are_reproducible_and_walkers_independent():
    """The same seed gives the same run; a walker's run does not depend on the walkers batched with it."""
    m = UnitLJModel()
    starts = [random_cluster(7, s) for s in range(2)]
    for method, steps in ((BasinHopping(temperature=0.8 * EPS_K, step=0.4, from_minimum=True, fmax=1e-3), 4),
                          (MinimaHopping(temperature=EPS_K, timestep=2.0, fmax=1e-3), 2)):
        a = search(starts, m, method, steps=steps, seed=5)
        b = search(starts, m, method, steps=steps, seed=5)
        alone = search(starts[1], m, method, steps=steps, seed=5, walker_ids=[1])
        for x, y in zip(a, b):
            assert same_log(x.log, y.log)
            assert np.array_equal(x.atoms.positions, y.atoms.positions)
        # alone or batched: the same decisions, energies and positions to rounding (the batched relaxation sums
        # in another order)
        x, y = alone.log, a[1].log
        for f in x.dtype.names:
            if x.dtype[f].kind == "f":
                assert np.allclose(x[f], y[f], rtol=0, atol=1e-7, equal_nan=True), f
            else:
                assert np.array_equal(x[f], y[f]), f
        assert np.allclose(alone.best.positions, a[1].best.positions, rtol=0, atol=1e-5)
        if isinstance(method, BasinHopping):
            other = search(starts, m, method, steps=steps, seed=6)
            assert not all(same_log(x.log, y.log) for x, y in zip(a, other))


def test_basin_hopping_metropolis_and_step_adjustment():
    """Near T = 0 only trials that do not raise the energy are accepted; the step size follows the acceptance."""
    m = UnitLJModel()
    starts = [random_cluster(7, s) for s in range(2)]
    res = search(starts, m, BasinHopping(temperature=0.0, step=0.4, from_minimum=True, fmax=1e-3, adjust_interval=4),
                 steps=12, seed=2)
    for r in res:
        prev = np.concatenate([[r.minima_energies[0]], r.log["current"][:-1]])
        up = r.log["energy"] > prev + 1e-3
        assert not np.any(r.log["accepted"] & up)
        assert np.all(np.diff(r.log["current"]) <= 1e-3)
        steps = r.log["step_size"]
        for k in (3, 7, 11):  # adjusted after every 4 trials
            acc = r.log["accepted"][k - 3:k + 1].mean()
            assert steps[k] == pytest.approx(steps[k - 1] * (1 / 0.9 if acc > 0.5 else 0.9), rel=1e-12)
        assert np.all(steps[[0, 1, 2]] == 0.4)
    res = search(starts, m, BasinHopping(temperature=1e3 * EPS_K, step=0.4, from_minimum=True, fmax=1e-3,
                                         target_acceptance=None), steps=6, seed=2)
    assert all(r.acceptance > 0.9 for r in res)  # kT far above every energy difference


def test_container_rejects_dissociated_minima():
    """A trial minimum with an atom farther than ``container`` from its centroid is rejected (outcome -1); displaced
    atoms are moved back into the sphere."""
    m = UnitLJModel()
    start = random_cluster(7, 0)
    res = search([start], m, BasinHopping(temperature=EPS_K, step=0.4, container=0.5, fmax=1e-3), steps=3,
                 seed=4)[0]  # every LJ7 minimum is wider than 0.5 sigma
    assert np.all(res.log["outcome"] == -1) and res.accepted == 0 and len(res.minima) == 1
    res = search([start], m, BasinHopping(temperature=EPS_K, step=1.2, container=1.6, fmax=1e-3), steps=4,
                 seed=4)[0]
    for at in res.minima[1:]:
        p = at.positions
        assert np.linalg.norm(p - p.mean(0), axis=1).max() <= 1.6


@pytest.mark.slow
def test_basin_hopping_compares_with_ase_qualitatively(tmp_path):
    """ASE's BasinHopping (black box) and ours with the same temperature and step on LJ7: both find the global
    minimum, and the fraction of trial minima that are the global minimum, after it was first found, agrees within
    0.15 (3 ASE runs against 3 of ours) near T = 0 and at a high temperature (ASE logs every trial minimum's energy)."""
    from ase.optimize import FIRE as AseFIRE
    from ase.optimize.basin import BasinHopping as AseBH

    gm = GLOBAL_MINIMA[7]

    def gm_fraction(energies):
        hit = np.abs(np.asarray(energies) - gm) < 0.01
        assert hit.any()
        return hit[np.argmax(hit):].mean()

    for kt in (1e-6, 5.0):  # eV
        ase_frac = []
        for seed in (0, 1, 2):
            at = random_cluster(7, seed)
            at.calc = UnitLJCalculator()
            log = io.StringIO()
            np.random.seed(seed)  # ASE's BasinHopping draws from numpy's global generator
            AseBH(at, temperature=kt, dr=0.4, optimizer=AseFIRE, fmax=0.05, logfile=log, optimizer_logfile=None,
                  trajectory=str(tmp_path / "lowest.traj"),
                  local_minima_trajectory=str(tmp_path / "minima.traj")).run(20)
            rows = [re.search(r"step (-?\d+), energy\s+(\S+),", ln) for ln in log.getvalue().splitlines()]
            # drop the starting configuration (step -1) and its relaxation (step 0)
            energies = [float(m.group(2)) for m in rows if m and int(m.group(1)) >= 1]
            assert len(energies) == 19
            ase_frac.append(gm_fraction(energies))
        res = search([random_cluster(7, s) for s in range(3)], UnitLJModel(),
                     BasinHopping(temperature=kt * EPS_K, step=0.4, target_acceptance=None, fmax=0.05), steps=20,
                     seed=3)
        ours = np.mean([gm_fraction(r.log["energy"]) for r in res])
        assert abs(ours - np.mean(ase_frac)) < 0.15, (kt, ours, ase_frac)


def test_periodic_walkers_with_a_variable_cell():
    """Periodic structures relax their cell too (ExpCell) and minima are compared by minimum-image distances."""
    from ase.build import bulk

    from support.relax_helpers import LJModel

    starts = []
    for s in range(2):
        at = bulk("Ar", "fcc", a=5.6, cubic=True)
        at.rattle(0.2, seed=s)
        starts.append(at)
    for method in (BasinHopping(temperature=50.0, step=0.3, cell=ExpCell(), fmax=1e-3),
                   MinimaHopping(temperature=100.0, cell=ExpCell(), fmax=1e-3, md_chunk=50, md_max_steps=200)):
        res = search(starts, LJModel(), method, steps=2, seed=0)
        for r, at in zip(res, starts):
            assert r.trials == 2 and not r.failed and np.isfinite(r.energy)
            assert abs(r.atoms.get_volume() / at.get_volume() - 1) > 1e-3  # the cell relaxed
            assert r.minima_energies[0] < -0.02 * len(at)  # bound argon
