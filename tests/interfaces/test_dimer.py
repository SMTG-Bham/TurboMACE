"""Known saddles, ragged batches and independent finite-difference checks."""

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixBondLength, FixCartesian
from turbomace.dimer import Dimer, _shift


class Wells:
    """A separable double well along the last atom's x coordinate."""

    def __init__(self):
        self.batches = []

    def compute(self, structures, *, forces, stress):
        assert forces and not stress
        self.batches.append(len(structures))
        energies, rows = [], []
        for a in structures:
            x, y, z = a.positions[-1]
            energies.append((1 - x * x) ** 2 + y * y + 2 * z * z)
            f = np.ones_like(a.positions)  # forces on fixed atoms must not affect the residual
            f[-1] = [4 * x * (1 - x * x), -2 * y, -4 * z]
            rows.append(f)
        return {"energy": np.array(energies), "forces": np.concatenate(rows)}


def well(x, n=1):
    a = Atoms("H" * n)
    a.positions[-1] = (x, .09, -.03)
    if n > 1:
        a.set_constraint(FixAtoms(indices=np.arange(n - 1)))
    axis = np.zeros_like(a.positions)
    axis[-1] = [1., .13, -.04]
    return a, axis


@pytest.mark.parametrize("interval", [1, 3])
@pytest.mark.parametrize("two_sided", [False, True])
def test_saddle_and_both_sides(two_sided, interval):
    a, n = well(-.76, n=2)
    a.info["x"] = np.arange(2)
    initial = a.copy()
    engine = Wells()
    driver = Dimer(engine, two_sided=two_sided, rotation_interval=interval, rotation_tol=.001)
    r, stats = driver.run(a, n, fmax=1.e-6, return_stats=True)
    assert r.converged and r.fmax < 1.e-6
    assert a == initial and a.calc is None
    assert stats.evaluations == r.evaluations == sum(engine.batches)
    assert stats.calls == len(engine.batches)
    assert r.energy == pytest.approx(1., abs=1.e-10)
    assert r.atoms.get_potential_energy() == r.energy
    assert r.curvature == pytest.approx(-4., abs=2.e-5)
    assert r.mode_residual < .001
    assert np.linalg.norm(r.mode) == pytest.approx(1.)
    np.testing.assert_allclose(r.atoms.positions, np.zeros((2, 3)), atol=5.e-7)
    np.testing.assert_array_equal(r.atoms.get_forces(apply_constraint=False)[0], np.ones(3))
    assert np.linalg.norm(r.atoms.get_forces(), axis=1).max() == pytest.approx(r.fmax)
    p, q = r.sides(.2)
    assert p.positions[-1, 0] < 0 < q.positions[-1, 0]
    np.testing.assert_allclose(q.positions - p.positions, .4 * r.mode)
    assert p.calc is q.calc is None
    p.info["x"][0] = 10
    assert r.atoms.info["x"][0] == a.info["x"][0] == 0


def test_batch_independent_of_grouping():
    starts, modes = zip(well(-.65), well(.23, 2), well(-.39, 3))
    potential = Wells()
    results, stats = Dimer(potential, batch_size=4).run(starts, modes, return_stats=True)
    assert stats.calls < stats.evaluations and max(potential.batches) == 4
    assert stats.evaluations == sum(r.evaluations for r in results)
    for r, a, mode in zip(results, starts, modes):
        solo = Dimer(potential, batch_size=1).run(a, mode)
        assert r.converged and solo.converged
        assert (r.steps, r.energy, r.curvature) == (solo.steps, solo.energy, solo.curvature)
        np.testing.assert_array_equal(r.atoms.positions, solo.atoms.positions)
        np.testing.assert_array_equal(r.mode, solo.mode)


def test_positive_mode_is_not_convergence():
    a = Atoms("H", positions=[[-1., 0, 0]])
    axis = [[1., 0, 0]]
    d = Dimer(Wells(), separation=.01)
    r = d.run(a, axis, steps=0)
    assert r.fmax == 0 and not r.converged
    assert r.curvature == pytest.approx(8.0004)  # fresh symmetric derivative
    assert d.run(a, axis, fmax=1.e-5).converged
    r = d.run(a, axis, steps=0, displacement=.8)
    assert r.curvature < 0 and not r.converged and r.fmax > .1
    np.testing.assert_allclose(r.atoms.positions[0], [-.2, 0, 0])


def test_final_measurement_uses_actual_rotated_axis():
    a, axis = well(-.24, 2)
    a.set_constraint([FixAtoms([0]), FixCartesian(1, mask=[False, False, True])])
    r = Dimer(Wells(), separation=.08, rotation_tol=.0001).run(a, axis, steps=0)
    assert r.mode[1, 2] == 0 and np.all(r.mode[0] == 0)
    # The x quartic makes an interpolated force at the final orientation inexact.
    left, right = r.sides(.08)
    minus, plus = Wells().compute([left, right], forces=True, stress=False)["forces"].reshape(2, 2, 3)
    product = (minus - plus) / .16
    expected = np.vdot(r.mode, product)
    assert r.curvature == pytest.approx(expected, abs=1.e-12)
    assert r.mode_residual == pytest.approx(np.linalg.norm(product - expected * r.mode), abs=1.e-12)


def test_saddle_inputs_and_failures():
    a, axis = well(-.5)
    for bad in ({"separation": 0.}, {"memory": -1}, {"rotation_interval": 0},
                {"max_rotations": False}, {"skin": 0.1}, {"batch_size": .1}):
        with pytest.raises(ValueError):
            Dimer(Wells(), **bad)
    d = Dimer(Wells())
    for mode in (np.zeros((1, 3)), np.ones((2, 3)), [[np.nan, 1, 1]]):
        with pytest.raises(ValueError, match="direction"):
            d.run(a, mode)
    with pytest.raises(ValueError, match="direction"):
        d.run([a, a], [axis])
    b = Atoms("HH")
    with pytest.raises(ValueError, match="free"):
        d.run(b, np.ones((2, 3)))
    b.set_constraint(FixBondLength(0, 1))
    with pytest.raises(ValueError, match="FixAtoms"):
        d.run(b, np.ones((2, 3)))
    with pytest.raises(ValueError, match="steps"):
        d.run(a, axis, steps=1.5)

    class Bad(Wells):
        def compute(self, *args, **kw):
            result = super().compute(*args, **kw)
            result["energy"][0] = np.nan
            return result

    with pytest.raises(FloatingPointError):
        Dimer(Bad()).run(a, axis)
    assert a.calc is None


def test_spectator_is_the_softest_direction_only_in_the_initial_well():
    atoms, axis = well(-.76)
    # Orthogonal harmonic motion is softer than the desired escape at the
    # start. With the initial direction guide, the x mode becomes unstable.
    assert Dimer(Wells()).run(atoms, axis, steps=40).converged
    r = Dimer(Wells(), escape="mode").run(atoms, axis, steps=6)
    assert not r.converged and r.curvature > 0


def test_engine_final_central_curvature_and_skin():
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model

    engine = load(export_model(make_model()), radial="exact")
    a = sample_structures()[0]
    a.set_constraint(FixAtoms([0, 3]))
    mode = np.random.default_rng(31).normal(size=(len(a), 3))
    d = Dimer(engine, batch_size=1, skin=.3)
    r, stats = d.run(a, mode, steps=1, return_stats=True)
    assert stats.calls == stats.evaluations == r.evaluations
    assert np.all(r.mode[[0, 3]] == 0)
    left, right = r.sides(d.separation)
    expected = engine.compute([left, r.atoms, right])
    lo, centre, hi = expected["forces"].reshape(3, len(a), 3)
    np.testing.assert_allclose(r.atoms.get_forces(apply_constraint=False), centre, atol=1.e-10)
    assert r.energy == pytest.approx(expected["energy"][1], abs=1.e-11)
    assert r.curvature == pytest.approx(np.vdot(r.mode, lo - hi) / (2 * d.separation), abs=2.e-9)


def test_mode_following_recovers_hidden_instability():
    from turbomace.dimer import MinimumModeFollowing

    # At the origin the initial y direction is an exact positive eigenvector.
    # The unstable x direction is orthogonal to it.
    point = Atoms("H")
    start = np.array([[0., 1., 0.]])
    locked = MinimumModeFollowing(Wells(), seed=None).run(point, start, steps=0)
    assert not locked.converged and locked.curvature == pytest.approx(2.)
    solver = MinimumModeFollowing(Wells(), subspace=3, rotation_tol=1.e-5, seed=14)
    found = solver.run(point, start, steps=0)
    assert found.converged
    assert found.curvature == pytest.approx(-4., abs=1.e-5)
    np.testing.assert_allclose(np.abs(found.mode), [[1., 0., 0.]], atol=1.e-6)
    with pytest.raises(ValueError, match="subspace"):
        MinimumModeFollowing(Wells(), subspace=1)


def test_mode_following_full_quadratic_plane_and_ragged_searches():
    from turbomace.dimer import MinimumModeFollowing

    rng = np.random.default_rng(33)
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    h = q @ np.diag([-1., .02, .45, 1., 2., 10.]) @ q.T

    class Quadratic:
        def compute(self, frames, **options):
            x = np.array([a.positions.ravel() for a in frames])
            return {"energy": .5 * np.sum(x * (x @ h), axis=1), "forces": -(x @ h).reshape(-1, 3)}

    mode = MinimumModeFollowing(Quadratic(), subspace=6, remove_translation=False, rotation_tol=1.e-9)
    r = mode.run(Atoms("HH"), np.ones((2, 3)), steps=0)
    assert r.converged and r.curvature == pytest.approx(-1.)
    assert abs(np.vdot(r.mode.ravel(), q[:, 0])) == pytest.approx(1.)
    starts, directions = zip(well(-.6), well(.4, 3))
    for result in MinimumModeFollowing(Wells(), two_sided=False, rotation_interval=3).run(starts, directions):
        assert result.converged and result.curvature < -3.99


def test_minimum_mode_preserves_seed_bits():
    from turbomace.dimer import MinimumModeFollowing

    assert MinimumModeFollowing(Wells(), seed=2**110 + 1).seed == 2**110 + 1
    with pytest.raises(ValueError, match="seed"):
        MinimumModeFollowing(Wells(), seed=False)


class SavedWells(Wells):
    def checkpoint_fingerprint(self):
        return {"potential": "double-well", "version": 1}


@pytest.mark.parametrize("two_sided", [False, True])
def test_refine_fixed_saddle_without_repeating_centre(tmp_path, two_sided):
    class CountCentres(SavedWells):
        centres = 0

        def compute(self, structures, **kw):
            self.centres += sum(not a.positions.any() for a in structures)
            return super().compute(structures, **kw)

    # The origin is stationary. One rotation cannot resolve this mixture
    # of three distinct modes. Only displaced probes need fresh forces.
    model = CountCentres()
    driver = Dimer(model, rotation_tol=1.e-6, separation=.05, max_rotations=1, two_sided=two_sided)
    path = tmp_path / "refine.json.gz"
    r = driver.run(Atoms("H"), [[1., .7, -.4]], steps=20, checkpoint=path, checkpoint_interval=1)
    assert r.converged and r.steps > 1 and r.mode_residual < 1.e-6
    assert r.curvature == pytest.approx(-4. + 4 * driver.separation**2, abs=1.e-10)
    assert model.centres == 1
    assert not r.atoms.positions.any()
    saved, stats = driver.resume(path, return_stats=True)
    assert stats.calls == 0 and saved.evaluations == r.evaluations


def test_invalid_saved_translation_never_reaches_the_model(tmp_path):
    from copy import deepcopy

    from turbomace import _search_checkpoint as storage

    path = tmp_path / "progress.gz"

    class Interrupt(SavedWells):
        def compute(self, *args, **kw):
            if path.exists():
                raise InterruptedError
            return super().compute(*args, **kw)

    model = Interrupt()
    driver = Dimer(model, rotation_interval=3)
    with pytest.raises(InterruptedError):
        driver.run(*well(-.8), checkpoint=path, checkpoint_interval=1)
    settings = driver._checkpoint_settings()
    data = storage.read(path, model, settings)
    record = data["searches"][0]
    assert record["pending"]
    for edit in ({"last": np.zeros((2, 2))}, {"hold": 1, "curvature": 2.},
                 {"axis": 2 * record["axis"]}, {"geometry": {**record["geometry"], "geometry": "changed"}}):
        corrupted = deepcopy(data)
        corrupted["searches"][0].update(edit)
        storage.write(path, model, settings, corrupted)
        with pytest.raises(ValueError, match="saddle checkpoint"):
            driver.resume(path)


@pytest.mark.parametrize("krylov", [False, True])
@pytest.mark.parametrize("memory", [0, 5])
def test_interrupted_batch_resumes_after_translation(tmp_path, krylov, memory):
    from turbomace.dimer import MinimumModeFollowing

    source = tmp_path / "partial.json.gz"
    dest = tmp_path / "finished.json.gz"
    point = Atoms("H")
    starts, modes = zip((point, [[1., 0., 0.]]), well(-.85, 3), well(.34))
    starts[1].info["fragment"] = np.array([0, 1, 2])
    kind = MinimumModeFollowing if krylov else Dimer
    options = {"memory": memory, "rotation_interval": 3, "rotation_tol": .003}

    class Model(SavedWells):
        def compute(self, *args, **kw):
            if source.exists() and not getattr(self, "restart", False):
                raise InterruptedError("allocation ended")
            return super().compute(*args, **kw)

    expected = kind(SavedWells(), **options).run(starts, modes, fmax=1.e-5)
    before = Model()
    with pytest.raises(InterruptedError):
        kind(before, **options).run(starts, modes, checkpoint=source, checkpoint_interval=6, fmax=1.e-5)
    saved = source.read_bytes()
    after = Model()
    after.restart = True
    driver = kind(after, **options)
    found, stats = driver.resume(source, checkpoint=dest, checkpoint_interval=2, return_stats=True)
    assert saved == source.read_bytes()
    assert stats.calls == len(after.batches)
    assert 0 < stats.evaluations == sum(after.batches)
    assert sum(before.batches) + stats.evaluations == sum(x.evaluations for x in expected)
    complete, none = driver.resume(dest, return_stats=True)
    assert none.evaluations == none.calls == 0
    assert len(found) == len(complete) == 3
    assert complete[0].steps == 0
    np.testing.assert_array_equal(complete[1].atoms.info["fragment"], starts[1].info["fragment"])
    for results in (found, complete):
        for r, ref in zip(results, expected, strict=True):
            assert r.converged == ref.converged
            assert r.energy == ref.energy and r.mode_residual == ref.mode_residual
            assert r.steps == ref.steps and r.evaluations == ref.evaluations
            assert r.curvature == ref.curvature and r.fmax == ref.fmax
            np.testing.assert_array_equal(r.mode, ref.mode)
            np.testing.assert_array_equal(r.atoms.positions, ref.atoms.positions)
            np.testing.assert_array_equal(r.atoms.get_forces(), ref.atoms.get_forces())


def test_saddle_checkpoint_rejects_incompatible_data(tmp_path):
    from turbomace import _search_checkpoint as storage
    from turbomace.dimer import MinimumModeFollowing

    a, mode = well(-.85, 2)
    path = tmp_path / "single.gz"
    with pytest.raises(ValueError, match="checkpoint_interval"):
        Dimer(SavedWells()).run(a, mode, checkpoint_interval=0)
    with pytest.raises(ValueError, match="checkpoint_fingerprint"):
        Dimer(Wells()).run(a, mode, checkpoint=path)
    model = SavedWells()
    d = Dimer(model)
    r = d.run(a, mode, steps=1, checkpoint=path, checkpoint_interval=1)
    assert not r.converged and r.steps == 1
    once = d.resume(path)
    assert not once.converged and once.evaluations == r.evaluations
    with pytest.raises(ValueError, match="same model"):
        Dimer(model, scale=.3).resume(path)
    with pytest.raises(ValueError, match="same model"):
        MinimumModeFollowing(model).resume(path)
    data = storage.read(path, model, d._checkpoint_settings())
    data["searches"][0]["axis"][:] = 0.
    storage.write(path, model, d._checkpoint_settings(), data)
    with pytest.raises(ValueError, match="saddle checkpoint"):
        d.resume(path)
    path.write_bytes(path.read_bytes()[:4])
    with pytest.raises(ValueError, match="truncated"):
        d.resume(path)


def test_probes_share_all_but_the_positions():
    """A probe is the centre with other positions. Changing it, or building it, leaves the centre as it was."""
    a = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.8]], cell=np.eye(3) * 5, pbc=True, info={"list": [1]})
    a.calc, before = object(), a.positions.copy()
    d = np.arange(6.0)
    b = _shift(a, d)
    assert b.calc is None and a.calc is not None and b.info is a.info and b.numbers is a.numbers
    assert np.array_equal(b.positions, before + d.reshape(2, 3)) and np.array_equal(b.cell, a.cell) and b.pbc.all()
    b.positions[:] = 0
    b.wrap()
    assert np.array_equal(a.positions, before)
