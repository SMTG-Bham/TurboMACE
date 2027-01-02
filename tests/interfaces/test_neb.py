"""Elastic band evaluation against independent ASE calculators."""

import copy

import numpy as np
import pytest
from ase.constraints import FixAtoms
from ase.mep import NEB

from support.devices import requires_cuda
from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.ase import TurboMACECalculator
from turbomace.export.mace_export import export_model
from turbomace.neb import DyNEB as TurboDyNEB
from turbomace.neb import NEB as TurboNEB
from turbomace.neb import Anderson, _image_window, _mix, _project, _within_box, _within_skin, attach_calculators


@pytest.fixture(scope="module")
def program():
    return export_model(make_model(embedding=True))


@pytest.fixture(scope="module")
def model(program):
    return load(program, radial="exact")


def _images(n=7):
    base = sample_structures()[0]
    base.set_constraint(FixAtoms(indices=[0, 3]))
    images = [base.copy() for _ in range(n)]
    for i, image in enumerate(images):
        image.rattle(0.012, seed=18 + i)
        image.positions[2] += [i * 0.06, 0.01 * i ** 2, 0]
        image.info["total_spin"] = np.array([1. + 0.1 * i])
    return images


def _reference(images, model, method="improvedtangent", climb=True):
    points = [image.copy() for image in images]
    for point in points:
        point.calc = TurboMACECalculator(model, skin=0.)
    return NEB(points, method=method, climb=climb)


def _track(monkeypatch, model, images):
    calls = []
    compute = model.compute
    indices = {id(image): i for i, image in enumerate(images)}

    def trace(batch, **kwargs):
        assert kwargs["forces"] and not kwargs["stress"]
        calls.append([indices[id(image)] for image in batch])
        return compute(batch, **kwargs)

    monkeypatch.setattr(model, "compute", trace)
    return calls


@pytest.mark.parametrize("method,climb", [("aseneb", False), ("improvedtangent", True), ("eb", False)])
def test_band_ase(model, monkeypatch, method, climb):
    images = _images()
    band = NEB(images, method=method, climb=climb)
    attach_calculators(images, model)
    assert len({id(image.calc) for image in images}) == len(images)
    calls = _track(monkeypatch, model, images)

    def evaluate():
        expected = _reference(images, model, method, climb)
        actual = band.get_forces()
        np.testing.assert_allclose(actual, expected.get_forces(), atol=1e-10, rtol=1e-10)
        assert band.get_potential_energy() == pytest.approx(expected.get_potential_energy(), abs=1e-10)
        assert band.imax == expected.imax
        return actual

    initial = evaluate()
    np.testing.assert_array_equal(evaluate(), initial)
    assert calls == [list(range(7))]
    images[1].positions[2, 0] += 0.024
    images[4].positions[2, 1] -= 0.019
    newer = evaluate()
    assert calls[-1] == [1, 4] and len(calls) == 2
    # Image 3 has not moved but an adjacent spring or tangent has.
    n = len(images[0])
    assert not np.array_equal(newer[2 * n:3 * n], initial[2 * n:3 * n])
    images[-1].info["total_spin"][0] += 0.3
    images[2].info["total_spin"][0] += 0.1
    evaluate()
    assert calls[-1] == [2, 6] and len(calls) == 3


def test_band_snapshots_and_chunks(model, monkeypatch):
    images = _images()
    attach_calculators(iter(images), model, batch_size=np.int64(3))
    calls = _track(monkeypatch, model, images)
    images[3].get_forces()
    assert calls == [[0, 1, 2], [3, 4, 5], [6]]
    for image in images:
        a = image.copy()
        a.calc = TurboMACECalculator(model)
        assert not image.calc.check_state(image)
        assert not image.calc.calculation_required(image, ["energy", "forces"])
        assert image.get_potential_energy(force_consistent=True) == pytest.approx(a.get_potential_energy())
        np.testing.assert_allclose(image.get_forces(), a.get_forces(), atol=1e-10)
        np.testing.assert_allclose(image.get_forces(apply_constraint=False),
                                   a.get_forces(apply_constraint=False), atol=1e-10)
        np.testing.assert_allclose(image.get_stress(), a.get_stress(), atol=1e-10)
    moving = images[3]
    assert "stress" in moving.calc.results
    moving.positions[1, 0] += 0.05
    moving.get_forces()
    assert calls[3:] == [[3]] and "stress" not in moving.calc.results
    assert all(not image.calc.check_state(image) for image in images)
    clone = moving.copy()
    clone.calc = copy.copy(moving.calc)
    clone.positions[2, 0] += 0.1
    clone.get_forces()
    assert not moving.calc.check_state(moving) and len(calls) == 4


def test_band_error_recovery(model, monkeypatch):
    images = _images(4)
    attach_calculators(images, model)
    images[1].get_forces()
    images[1].positions[2, 0] += 0.03
    images[2].positions[2, 0] -= 0.07

    def fail(*args, **kwargs):
        raise RuntimeError("model failed")

    with monkeypatch.context() as m:
        m.setattr(model, "compute", fail)
        with pytest.raises(RuntimeError, match="model failed"):
            images[1].get_forces()
    assert all(not images[i].calc.results for i in [1, 2])
    calls = _track(monkeypatch, model, images)
    images[2].get_forces()
    assert calls == [[1, 2]]


def test_concurrent_image_requests(model, monkeypatch):
    """Several readers of one shared engine see the same complete batch."""
    from concurrent.futures import ThreadPoolExecutor

    images = _images()
    attach_calculators(images, model, batch_size=len(images))
    control = model.compute(images, forces=True, stress=False)
    calls = _track(monkeypatch, model, images)
    with ThreadPoolExecutor(max_workers=4) as pool:
        energies = list(pool.map(lambda a: a.get_potential_energy(), images))
        np.testing.assert_allclose(energies, control["energy"], rtol=0., atol=1e-10)
        for i in [2, 5]:
            images[i].positions[1] += .02
        forces = list(pool.map(lambda a: a.get_forces(apply_constraint=False), images))
    assert calls == [list(range(7)), [2, 5]]
    expected = model.compute(images, forces=True, stress=False)
    np.testing.assert_allclose(np.concatenate(forces), expected["forces"], rtol=0., atol=1e-10)


def test_band_reattach(program, monkeypatch):
    images = _images()
    attach_calculators(images, program, radial="exact")
    model = images[0].calc.model
    calls = _track(monkeypatch, model, images)
    assert all(image.calc.model is model for image in images)
    attach_calculators(images[1:4], model)
    images[5].calc = None
    images[2].get_forces()
    images[4].get_potential_energy()
    assert calls == [[1, 2, 3], [0, 4, 6]]


def test_band_releases_discarded_images(model, monkeypatch):
    """A surviving endpoint's calculator must not keep the entire band alive."""
    import gc
    import weakref

    images = _images(4)
    attach_calculators(images, model)
    calls = _track(monkeypatch, model, images)
    removed = weakref.ref(images[1])
    del images[1]
    gc.collect()
    assert removed() is None
    images[0].get_forces()
    assert calls == [[0, 2, 3]]
    _check_fresh(images, model)


def test_band_validation(model, monkeypatch):
    a, b = _images(2)
    for batch in (False, 0, 1.5, -2):
        with pytest.raises(ValueError, match="batch_size"):
            attach_calculators([a, b], model, batch_size=batch)
    for skin in (-0.2, True, np.inf, np.nan, "auto", None):
        with pytest.raises(ValueError, match="skin"):
            attach_calculators([a, b], model, skin=skin)
    with pytest.raises(ValueError, match="distinct"):
        attach_calculators([a, b, a], model)
    with pytest.raises(ValueError, match="nonempty"):
        attach_calculators([], model)
    with pytest.raises(TypeError, match="attach_calculators"):
        attach_calculators([a, b], object())
    # Check device validation before any calculation or replacement of calculators.
    monkeypatch.setattr(model, "device", "cuda")
    with pytest.raises(ValueError, match="CPU"):
        attach_calculators([a, b], model, skin=.1)
    assert a.calc is None and b.calc is None


def _check_fresh(images, model):
    expected = model.compute(images, forces=True, stress=False)
    np.testing.assert_allclose([a.get_potential_energy() for a in images], expected["energy"], rtol=0, atol=1e-10)
    raw = np.concatenate([a.get_forces(apply_constraint=False) for a in images])
    np.testing.assert_allclose(raw, expected["forces"], rtol=0, atol=1e-10)


def test_band_skin_boundary():
    motion = np.array([[.25, 0., 0.], [0., -.125, 0.], [.25, 0., 0.], [0., 0., 0.]])
    assert _within_skin(motion, .4, 2)
    assert not _within_skin(motion, .375, 2)  # exact tie
    assert not _within_skin(motion, .4, 1)


def test_band_box_boundary():
    # Opposite corners attain the diagonal. Each image has its own drift.
    corners = np.array([[0., 0., 0.], [3., -4., 12.]]) / 32
    motion = np.concatenate([corners + 9, corners - 7])
    guard = 64 * np.finfo(float).eps
    assert not _within_box(motion, 13 / 32, 2, 0.)
    assert _within_box(motion, 14 / 32, 2, guard)
    assert not _within_box(motion, 14 / 32, 1, guard)
    for drift in [1.e16, np.inf, -np.inf, np.nan]:
        assert not _within_box(np.full_like(motion, drift), 1., 2, guard)


def test_band_box_bounds_all_pairs():
    rng = np.random.default_rng(358)
    guard = 64 * np.finfo(float).eps
    decisions = set()
    for _ in range(100):
        move = rng.normal(size=(4, 9, 3)) * rng.uniform(.002, .1)
        move += rng.normal(size=(4, 1, 3))
        keep = _within_box(move.reshape(-1, 3), .2, len(move), guard)
        decisions.add(keep)
        if keep:
            relative = move[:, :, None] - move[:, None, :]
            assert np.linalg.norm(relative, axis=-1).max() < .2
    assert decisions == {False, True}


def test_band_thread_default(model, monkeypatch):
    images = [a.repeat((1, 1, 2)) for a in _images(4)]
    calls = _track(monkeypatch, model, images)
    monkeypatch.setattr(model, "num_threads", 1)
    attach_calculators(images, model)
    images[0].get_forces()
    assert calls == [[0], [1], [2], [3]]
    calls.clear()
    attach_calculators(images, model, batch_size=3)
    images[0].get_forces()
    assert calls == [[0, 1, 2], [3]]
    calls.clear()
    monkeypatch.setattr(model, "num_threads", 2)
    attach_calculators(images, model)
    images[0].get_forces()
    assert calls == [[0, 1, 2, 3]]


@pytest.mark.parametrize("order", ["C", "F"])
def test_band_small_motion(model, monkeypatch, order):
    """The native half-skin check covers contiguous batches. Keep other layouts valid too."""
    import turbomace.neb as tm_neb

    images = _images(2)
    attach_calculators(images, model, batch_size=2, skin=.2)
    _check_fresh(images, model)
    group = images[0].calc._images
    initial = group.lists[0]
    original = tm_neb._within_skin
    checks = []

    def checked(*args):
        checks.append(True)
        return original(*args)

    monkeypatch.setattr(tm_neb, "_within_skin", checked)
    for image in images:
        image.arrays["positions"] = image.positions.copy(order=order)
        image.positions[2, 0] += .02
    _check_fresh(images, model)
    assert group.lists[0] is initial
    if order == "C":
        assert not checks


def test_band_skin_crossing(model):
    """Two distinct atoms can close a gap. Motions on different images cannot."""
    from ase import Atoms

    images = [Atoms("HCO", positions=[[0., 0., 0.], [model.r_max + gap, 0., 0.], [0., 1., 0.]])
              for gap in (.09, .21)]
    attach_calculators(images, model, skin=.2)
    _check_fresh(images, model)
    group = images[0].calc._images
    initial = group.lists[0].graph.version
    for a in images:
        a.positions[0, 0] += .12  # crosses the cutoff of the retained first pair
    _check_fresh(images, model)
    assert group.lists[0].graph.version == initial >= 0
    for a in images:
        a.positions[1, 0] -= .1  # cumulative motion .22 now includes a previously absent pair
    _check_fresh(images, model)
    assert group.lists[0].graph.version != initial


@pytest.mark.parametrize("pbc", [True, [True, False, True], False])
def test_band_skin_moves_with_each_image(model, pbc):
    """Rigid drift can differ by image. Only the relative motion can close an omitted gap."""
    from ase import Atoms

    images = [Atoms("HCO", positions=[[0., 0., 0.], [model.r_max + gap, 0., 0.], [0., 1., 0.]],
                    cell=[[18., 0., 0.], [1., 16., 0.], [0., 1., 15.]], pbc=pbc)
              for gap in (.09, .21)]
    attach_calculators(images, model, batch_size=2, skin=.2)
    _check_fresh(images, model)
    group = images[0].calc._images
    original = group.lists[0]
    centre = original.centre.copy()
    for _ in range(3):
        for i, a in enumerate(images):
            a.positions += (-1)**i * np.array([.31, .12, -.18])
            a.positions[0, 0] += .04
        _check_fresh(images, model)
        assert group.lists[0] is original
        np.testing.assert_array_equal(original.centre, centre)
    # The second H-C pair began outside the shell. Its gap now closes by .22 Å.
    for a in images:
        a.positions[1, 0] -= .1
    _check_fresh(images, model)
    assert group.lists[0] is not original


def test_band_skin_invalidation(model):
    images = _images(4)
    attach_calculators(images, model, skin=.25, batch_size=2)
    group = images[0].calc._images

    def versions():
        _check_fresh(images, model)
        return [r.graph.version for r in group.lists.values()]

    initial = versions()
    assert len(set(initial)) == 2
    for a in images:
        a.info["total_spin"][0] += .25
        a.positions[1, 0] += .02
    assert versions() == initial
    for a in images:
        a.cell[0, 0] += .01
    cells = versions()
    assert set(initial).isdisjoint(cells)
    for a in images:
        a.pbc[2] = False
    slab = versions()
    assert set(cells).isdisjoint(slab)
    for a in images:
        a.numbers[0] = 8 if a.numbers[0] != 8 else 1
    assert set(slab).isdisjoint(versions())


def test_band_skin_self_and_ragged(model):
    images = [a[:1] for a in _images(3)]
    attach_calculators(images, model, skin=.15)
    _check_fresh(images, model)
    group = images[0].calc._images
    version = group.lists[0].graph.version
    for a in images:
        a.positions[0] += a.cell[0]
    _check_fresh(images, model)
    assert group.lists[0].graph.version == version
    images = sample_structures()
    attach_calculators(images, model, skin=.15)
    _check_fresh(images, model)
    for a in images:
        a.positions[0, 0] -= .01
    _check_fresh(images, model)


@pytest.mark.parametrize("pbc,wrap", [(False, False), (True, False), (True, True), ([1, 0, 1], True)])
@pytest.mark.parametrize("climb", [False, True])
def test_vector_band(model, pbc, wrap, climb):
    images = _images()
    for image in images:
        image.pbc = pbc
    if wrap:
        images[2].positions[2] += images[2].cell[0] - images[2].cell[2]
    springs = np.linspace(.05, .3, len(images) - 1).tolist()
    band = TurboNEB(images, model, climb=climb, k=springs)
    control = _reference(images, model, climb=climb)
    control.k = springs
    for i in range(3):
        x = band.get_positions()
        x[2, 0] += .017 * i
        band.set_positions(x.copy())
        control.set_positions(x.copy())
        np.testing.assert_allclose(band.get_forces(), control.get_forces(), atol=1e-10, rtol=1e-10)
        assert band.get_residual() == pytest.approx(control.get_residual(), abs=1e-10)
        assert band.get_potential_energy() == pytest.approx(control.get_potential_energy(), abs=1e-10)
        assert band.imax == control.imax
        np.testing.assert_allclose(band.energies, control.energies, atol=1e-10)
        band.climb = control.climb = not band.climb


def test_uncertain_cell_disables_reuse(model, monkeypatch):
    """A failed matrix factorisation must leave both cell shortcuts disabled."""
    images = _images(4)
    attach_calculators(images, model, skin=.25)
    group = images[0].calc._images
    cell, pbc = images[0].cell.array, images[0].pbc

    def failed(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    with monkeypatch.context() as patch:
        patch.setattr(np.linalg, "pinv", failed)
        assert _image_window(cell, pbc) == (0., None)
    with monkeypatch.context() as patch:
        patch.setattr(np.linalg, "cond", failed)
        images[0].get_forces()
    original = group.lists[0].graph.version
    for image in images:
        image.positions[2, 0] += .001
    _check_fresh(images, model)
    assert group.lists[0].graph.version != original


def test_direct_and_wrapped_segments(model, monkeypatch):
    import turbomace.neb as tm_neb

    images = _images(5)
    for i, image in enumerate(images):
        image.set_cell([6., 6., 6.])
        image.positions[:] = images[0].positions
        image.positions[2, 0] = [0., .2, 3.2, 4., 10.1][i]
    band = TurboNEB(images, model)
    cell, pbc = images[0].cell.array, images[0].pbc
    mic = tm_neb.find_mic
    calls = []

    def trace(vector, *args):
        calls.append(vector.copy())
        return mic(vector, *args)

    monkeypatch.setattr(tm_neb, "find_mic", trace)
    segments = band._segments(cell, pbc)
    assert len(calls) == 1 and calls[0][2, 0] == 3.  # only the half-cell tie
    for i, segment in enumerate(segments):
        expected = mic(images[i + 1].positions - images[i].positions, cell, pbc)[0]
        np.testing.assert_allclose(segment, expected, atol=1e-12)
    old_radius = band._window[1]
    band._segments(3 * cell, pbc)
    assert len(calls) == 1 and band._window[1] == pytest.approx(3 * old_radius)
    assert np.isinf(_image_window(cell, np.zeros(3, dtype=bool))[0])
    assert _image_window(np.zeros_like(cell), pbc)[0] == 0.
    # A skew slab with one short lattice combination.
    skew = np.array([[5., 0, 0], [4.99, .1, 0], [0., 0, 0]])
    slab = np.array([True, True, False])
    assert 0 < _image_window(skew, slab)[0] < .051
    short = np.array([.01, .02, -.01])
    wrapped = short + 7 * skew[0] - 3 * skew[1]
    np.testing.assert_allclose(band._mic(wrapped[None, None], skew, slab)[0, 0], short, atol=1e-14)
    assert len(calls) == 1
    # Fractional rounding gives (0, 0), but subtracting a lattice vector is far better.
    d = .48 * (skew[0] + skew[1])
    result = band._mic(d[None, None].copy(), skew, slab)[0, 0]
    assert len(calls) == 2 and np.linalg.norm(result) < .3
    np.testing.assert_allclose(result, mic(d, skew, slab)[0], atol=1e-13)


def test_projection_extrema_and_flat_segments():
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    rng = np.random.default_rng(16)
    energy = np.array([0., 2., 1., 1., 1., 0., 1., 3., 1., -1.])
    k = np.linspace(.05, .6, len(energy) - 1)
    pos = rng.normal(size=(len(energy), 3, 3))
    forces = rng.normal(size=pos.shape)
    images = []
    for x, e, f in zip(pos, energy, forces):
        a = Atoms("H3", positions=x)
        a.calc = SinglePointCalculator(a, energy=e, forces=f)
        images.append(a)
    for climb in [False, True]:
        band = NEB(images, k=k.tolist(), method="improvedtangent", climb=climb)
        actual, (lengths, tangent) = _project(np.diff(pos, axis=0), energy, forces[1:-1], k, 6 if climb else None)
        np.testing.assert_allclose(lengths, [np.linalg.norm(b - a) for a, b in zip(pos, pos[1:])])
        np.testing.assert_array_equal(tangent[2], 0.)
        np.testing.assert_allclose(np.linalg.norm(np.delete(tangent, 2, axis=0), axis=(1, 2)), 1.)
        np.testing.assert_array_equal(actual[2], forces[3])
        usual = band.get_forces().reshape(actual.shape)
        # Older ASE releases do not guard a zero tangent.
        keep = np.arange(len(actual)) != 2
        np.testing.assert_allclose(actual[keep], usual[keep], atol=2e-14)
        back, (_, reversed_tangent) = _project(-np.diff(pos, axis=0)[::-1], energy[::-1],
                                               forces[-2:0:-1], k[::-1], 1 if climb else None)
        np.testing.assert_allclose(reversed_tangent[::-1], -tangent, atol=2e-14)
        np.testing.assert_allclose(back[::-1], actual, atol=2e-14)


def test_vector_band_trajectory(model, tmp_path):
    from ase.io import read
    from ase.optimize import FIRE

    points = _images(6)
    control = _reference(points, model)
    band = TurboNEB(points, model, climb=True)
    trajectory = tmp_path / "band.traj"
    for trial, target in [(control, None), (band, str(trajectory))]:
        with FIRE(trial, trajectory=target, logfile=None) as opt:
            opt.run(fmax=1.e-10, steps=4)
    np.testing.assert_allclose(band.get_positions(), control.get_positions(), atol=1e-10)
    np.testing.assert_allclose(band.real_forces,
                               [a.get_forces(apply_constraint=False) for a in points], atol=1e-12)
    saved = read(trajectory, index=":")
    assert len(saved) == 5 * len(points)
    for current, restored in zip(points, saved[-len(points):]):
        np.testing.assert_array_equal(current.positions, restored.positions)
        assert restored.get_potential_energy() == current.get_potential_energy()
        np.testing.assert_allclose(restored.get_forces(apply_constraint=False),
                                   current.get_forces(apply_constraint=False), atol=1e-12)
    snapshot = list(band.iterimages())[2]
    original = snapshot.get_forces()
    points[2].positions[2, 0] += .2
    band.get_forces()
    np.testing.assert_array_equal(snapshot.get_forces(), original)
    assert not np.array_equal(points[2].get_forces(), original)


@pytest.mark.parametrize("climb", [False, True])
def test_spring_step(model, monkeypatch, climb):
    """Compare the prefix sums with a dense fixed-end spring solve."""
    from ase import Atoms

    calls = []

    def hill(batch, **kwargs):
        x, y, _ = np.stack([a.positions[0] for a in batch], axis=1)
        calls.append(len(x))
        f = np.column_stack((2 * (x - .47), np.ones_like(y), np.zeros_like(y)))
        return {"energy": -(x - .47) ** 2 - y, "forces": f}

    monkeypatch.setattr(model, "compute", hill)
    x = np.array([0., .04, .11, .38, .44, .6, .68, .7, 1.])
    k = np.array([.3, .04, .1, .5, .15, .12, .7, .23])
    images = [Atoms("H", positions=[[r, 0., 0.]]) for r in x]
    band = TurboNEB(images, model, climb=climb, k=k.tolist())
    force = band.get_forces()
    assert band.imax == 4
    active = np.ones(len(force), bool)
    if climb:
        active[band.imax - 1] = False
    difference = np.diff(np.eye(len(x)), axis=0)[:, 1:-1][:, active]
    matrix = difference.T @ np.diag(k) @ difference
    shift = np.linalg.solve(matrix, force[active, 0])
    expected = .03 * force
    expected[active, 0] = .65 * shift
    start = band.get_positions()
    with Anderson(band, scale=.03, spring_step=.65, maxstep=1.) as solver:
        solver.step()
    np.testing.assert_allclose(band.get_positions() - start, expected, atol=1e-14)
    assert calls == [len(x)]


def test_spring_balance(model, monkeypatch):
    """On a straight path all ordinary images reach equal tension in one step."""
    from ase import Atoms

    def ramp(batch, **kwargs):
        return {"energy": np.array([a.positions[0, 0] for a in batch]),
                "forces": np.tile([-1., 0., 0.], (len(batch), 1))}

    monkeypatch.setattr(model, "compute", ramp)
    images = [Atoms("H", positions=[[x, 0., 0.]]) for x in (0., .07, .35, .59, .93, 1.)]
    band = TurboNEB(images, model, k=[1., .2, .5, .25, 1.])
    with Anderson(band, maxstep=1., spring_step=1.) as solver:
        assert solver.run(fmax=1.e-10, steps=1)
        assert solver.nsteps == 1
    positions = [a.positions[0, 0] for a in images]
    np.testing.assert_allclose(np.diff(positions) * band.k, 1 / 13, atol=1.e-15)
    assert np.max(np.abs(band.get_forces())) < 1.e-14


@pytest.mark.parametrize("dynamic", [False, True])
def test_spring_anchors(model, monkeypatch, dynamic):
    """Split at a vanishing tangent or a masked row, leaving its force intact."""
    from ase import Atoms

    def law(batch, **kwargs):
        x = np.array([a.positions[0, 0] for a in batch])
        energy = x.copy()
        f = np.zeros((len(x), 3))
        if not dynamic:
            energy[(x >= .1) & (x <= .7)] = .4
            f[x == .4, 1] = .2
        return {"energy": energy, "forces": f}

    monkeypatch.setattr(model, "compute", law)
    points = [Atoms("H", positions=[[x, 0., 0.]]) for x in (0., .1, .4, .7, .8, 1.)]
    band = (TurboDyNEB(points, model, k=1., fmax=.05) if dynamic
            else TurboNEB(points, model, k=1.))
    with Anderson(band, scale=.05, spring_step=1., maxstep=1.) as solver:
        solver.step()
    expected = np.zeros((4, 3))
    expected[:, 0] = [.2, .4, .6, .8]
    if not dynamic:
        expected[1, 1] = .01
    np.testing.assert_allclose(band.get_positions(), expected, atol=1e-14)


def test_spring_validation(model):
    from turbomace.ase import TurboMACECalculator

    band = TurboNEB(_images(), model)
    for bad in (True, "1", np.nan, np.inf, -.1, 1.01):
        with pytest.raises(ValueError, match="spring_step"):
            Anderson(band, spring_step=bad)
    for bad in (_reference(_images(), model), TurboNEB(_images(), model, method="aseneb")):
        with pytest.raises(ValueError, match="improved tangents"):
            Anderson(bad, spring_step=.5)
    for bad in (0., -.1, np.inf, np.nan):
        band.k = [.1] * (len(band.images) - 2) + [bad]
        with pytest.raises(ValueError, match="positive spring"):
            Anderson(band, spring_step=1.)
    # A replaced calculator causes a fallback to ASE projection.
    band = TurboNEB(_images(), model)
    band.images[1].calc = TurboMACECalculator(model)
    with Anderson(band, spring_step=.5) as solver, pytest.raises(ValueError, match="projection"):
        solver.step()


def test_anderson_least_squares():
    """Compare with the augmented rectangular problem, including a dependent row."""
    rng = np.random.default_rng(42)
    s = rng.normal(size=(5, 36))
    y = rng.normal(size=s.shape)
    y[3] = y[1]
    f = rng.normal(size=y.shape[1])
    ridge = 1.e-4 * np.sum(y ** 2) / len(y)
    matrix = np.vstack((y.T, np.sqrt(ridge) * np.eye(len(y))))
    c, *_ = np.linalg.lstsq(matrix, np.r_[-f, np.zeros(len(y))], rcond=None)
    reference = c @ s + .04 * (f + c @ y)
    np.testing.assert_allclose(_mix(list(zip(s, y)), f, .04), reference, atol=1e-10, rtol=0.)
    assert np.linalg.norm(f + c @ y) <= np.linalg.norm(f)


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("k,second", [(8., .06), (80., -.05)])
def test_anderson_single_mode(model, monkeypatch, dynamic, k, second):
    """One secant determines the inverse stiffness of a climbing parabola."""
    from ase import Atoms

    calls = []

    def parabola(batch, **kwargs):
        x = np.array([a.positions[0, 0] for a in batch])
        calls.append(x)
        f = np.zeros((len(x), 3))
        f[:, 0] = k * x
        return {"energy": -.5 * k * x ** 2, "forces": f}

    monkeypatch.setattr(model, "compute", parabola)
    path = [Atoms("H", positions=[[x, 0., 0.]]) for x in (-1., .1, 1.)]
    goal = 1.e-10
    band = (TurboDyNEB(path, model, climb=True, fmax=goal) if dynamic
            else TurboNEB(path, model, climb=True))
    with Anderson(band) as solver:
        assert solver.run(fmax=goal, steps=3)
        assert solver.nsteps == 2
    assert [len(x) for x in calls] == [3, 1, 1]
    np.testing.assert_allclose(np.concatenate(calls), [-1., .1, 1., second, 0.], atol=1e-14)
    assert band.imax == 1
    assert band.emax - band.energies[0] == pytest.approx(.5 * k)


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("spring_step", [0., .5])
def test_anderson_climbing_double_well(model, monkeypatch, dynamic, spring_step):
    """The transverse perturbation puts the initial climber away from the saddle."""
    from ase import Atoms

    def well(batch, **kwargs):
        x, y, z = np.stack([a.positions[0] for a in batch], axis=1)
        energy = (1 - x * x) ** 2 + 8 * y * y + 2.5 * z * z
        forces = np.stack([4 * x * (1 - x * x), -16 * y, -5 * z], axis=1)
        return {"energy": energy, "forces": forces}

    monkeypatch.setattr(model, "compute", well)
    points = [Atoms("H", positions=[[x, 0., 0.]]) for x in np.linspace(-1., 1., 9)]
    points[3].positions[0, 1] = .17
    points[4].positions[0, 2] = .025
    goal = .005
    band = (TurboDyNEB(points, model, k=1.5, climb=True, fmax=goal) if dynamic
            else TurboNEB(points, model, k=1.5, climb=True))
    band.get_forces()
    assert band.imax == 3
    with Anderson(band, spring_step=spring_step) as solver:
        assert solver.run(fmax=goal, steps=60)
    assert np.linalg.norm(band.get_forces(), axis=1).max() < goal
    assert band.imax == 4
    assert np.linalg.norm(points[4].positions) < .002
    assert np.linalg.norm(points[4].get_forces()) < goal
    assert band.emax == pytest.approx(1., abs=1.e-5)


@pytest.mark.parametrize("dynamic", [False, True])
def test_anderson_path(model, tmp_path, dynamic):
    """Use the same optimiser with independent calculators and with batched forces."""
    from ase.io import read
    from ase.mep import DyNEB

    points = _images()
    goal = .12
    control = _reference(points, model)
    if dynamic:
        control = DyNEB(control.images, climb=True, fmax=goal, method="improvedtangent")
        band = TurboDyNEB(points, model, climb=True, fmax=goal, batch_size=3)
    else:
        band = TurboNEB(points, model, climb=True, batch_size=3)
    frames = []
    trajectory = str(tmp_path / "mix.traj")
    for path, dest in [(control, None), (band, trajectory)]:
        positions = []
        with Anderson(path, maxstep=.018, memory=3, trajectory=dest) as solver:
            solver.attach(lambda: positions.append(path.get_positions()))
            solver.run(fmax=goal, steps=7)
            assert len(solver._history) <= 3
        frames.append(np.array(positions))
    assert len(frames[1]) == 8
    np.testing.assert_allclose(*frames, atol=2.e-10, rtol=0.)
    moves = np.diff(frames[1], axis=0)
    assert np.linalg.norm(moves, axis=2).max() == pytest.approx(.018)
    np.testing.assert_array_equal(moves.reshape(7, -1, len(points[0]), 3)[:, :, [0, 3]], 0.)
    saved = read(trajectory, index=":")
    assert len(saved) == 8 * len(points)
    for restored, current in zip(saved[-len(points):], points):
        np.testing.assert_array_equal(restored.positions, current.positions)
        np.testing.assert_allclose(restored.get_forces(apply_constraint=False),
                                   current.get_forces(apply_constraint=False), atol=1.e-12)


def test_anderson_validation(model):
    with pytest.raises(TypeError, match="band"):
        Anderson(_images()[0])
    band = TurboNEB(_images(), model)
    for key in ("scale", "maxstep", "memory"):
        for value in (0, -1, True, np.inf, np.nan, "2"):
            with pytest.raises(ValueError, match=key):
                Anderson(band, **{key: value})
    with pytest.raises(ValueError, match="memory"):
        Anderson(band, memory=1.5)


@pytest.mark.parametrize("event", ["growth", "peak", "reverse", "stale", "solve"])
def test_anderson_reset(model, monkeypatch, event):
    """Unusable histories must revert to a force step without an extra evaluation."""
    from ase import Atoms

    band = TurboNEB([Atoms("H", positions=[[i, 0., 0.]]) for i in range(4)], model, climb=True)
    band.imax = 1
    f = np.zeros((2, 3))
    f[0, 0] = 1.
    calls = []

    def force():
        calls.append(band.imax)
        return f

    def fail(*args):
        raise np.linalg.LinAlgError("simulated failure")

    monkeypatch.setattr(band, "get_forces", force)
    with Anderson(band, memory=np.int64(1), maxstep=.4) as solver:
        solver.step()
        f[0, 0] = .5
        solver.step()
        assert len(solver._history) == 1
        start = band.get_positions()
        if event == "peak":
            band.imax = 2
        elif event == "solve":
            monkeypatch.setattr(np.linalg, "solve", fail)
        # With one pair, two forces increasing in magnitude predict a root
        # behind the current position. The "reverse" case restarts along f.
        f[0, 0] = {"peak": .25, "growth": 1.5, "reverse": .75, "stale": .5, "solve": .25}[event]
        solver.step()
        assert not solver._history
        assert len(calls) == 3
        scale = .125 if event in ("peak", "solve") else .05
        np.testing.assert_allclose(band.get_positions(), start + scale * f, atol=1e-14)


def test_anderson_nonfinite(model, monkeypatch):
    band = TurboNEB(_images(4), model)
    start = band.get_positions()
    f = np.ones_like(start)
    monkeypatch.setattr(band, "get_forces", lambda: f)
    with Anderson(band, scale=1.e170) as solver, np.errstate(over="ignore"):
        with pytest.raises(FloatingPointError, match="step"):
            solver.step()
        f[0, 0] = np.nan
        with pytest.raises(FloatingPointError, match="force"):
            solver.step()
    np.testing.assert_array_equal(start, band.get_positions())


def test_fixed_snapshot(model, monkeypatch):
    """Keep the geometry buffer but take an independent copy of the current constraint."""
    monkeypatch.setenv("TM_ASE_SNAPSHOT", "1")
    points = _images(4)
    band = TurboNEB(points, model)
    band.get_forces()
    a = points[1]
    saved = a.calc.atoms
    a.set_constraint(FixAtoms(indices=[0, 5]))
    a.positions[2, 0] += .04
    band.get_forces()
    assert saved is a.calc.atoms
    np.testing.assert_array_equal(saved.positions, a.positions)
    np.testing.assert_array_equal(saved.constraints[0].index, [0, 5])
    a.constraints[0].index[1] = 4
    np.testing.assert_array_equal(saved.constraints[0].index, [0, 5])
    np.testing.assert_allclose(band.get_forces(), _reference(points, model, climb=False).get_forces(), atol=1e-10)


def test_joint_physical_read(model, monkeypatch):
    """One state check per image. Keep the saved force through constraint edits."""
    from ase.constraints import Hookean

    points = _images(6)
    band = TurboNEB(points, model, climb=True)
    band.get_forces()
    raw = points[2].get_forces(apply_constraint=False)
    cls = type(points[0].calc)
    original = cls.check_state
    reads = []

    def trace(self, atoms, **kwargs):
        reads.append(id(atoms))
        return original(self, atoms, **kwargs)

    monkeypatch.setattr(cls, "check_state", trace)
    points[2].set_constraint(FixAtoms(indices=[1, 5]))
    points[4].info["total_spin"][0] += .2
    result = band.get_forces()
    assert reads == [id(a) for a in points]
    np.testing.assert_array_equal(points[2].get_forces(apply_constraint=False), raw)
    np.testing.assert_allclose(result, _reference(points, model).get_forces(), atol=1e-10)
    # This constraint affects both energy and force. Delegate to Atoms.
    points[2].set_constraint(Hookean(0, 3, k=.8, rt=.1))
    control = _reference(points, model)
    np.testing.assert_allclose(band.get_forces(), control.get_forces(), atol=1e-10)
    np.testing.assert_allclose(band.energies, control.energies, atol=1e-10)


def test_single_climber(model):
    """With a single climber the list of ordinary image residuals would be empty."""
    points = _images(3)
    band = TurboNEB(points, model, climb=True)
    forces = band.get_forces()
    np.testing.assert_allclose(forces, _reference(points, model).get_forces(), atol=1e-10)
    assert band.get_residual() == band.precon.get_residual(1, forces)


def test_vector_band_fallback(model):
    with pytest.raises(ValueError, match="internal image"):
        TurboNEB(_images(2), model)
    with pytest.raises(ValueError, match="spring constant"):
        TurboNEB(_images(5), model, k=[.1, .2])
    points = _images(6)
    for method in ["aseneb", "improvedtangent"]:
        band = TurboNEB(points, model, method=method)
        if method == "improvedtangent":
            points[2].calc = TurboMACECalculator(model)
        expected = _reference(points, model, method=method, climb=False)
        np.testing.assert_allclose(band.get_forces(), expected.get_forces(), atol=1e-10)
        if method == "aseneb" and isinstance(getattr(NEB, "real_forces", None), property):
            # ASE 3.30 can lack endpoint forces in the band, even for cached calculators.
            raw = [a.get_forces(apply_constraint=False) for a in expected.images]
        else:
            raw = expected.real_forces
        np.testing.assert_allclose(band.real_forces, raw, atol=1e-10)
        saved = list(band.iterimages())
        assert len(saved) == len(points)
        for a, b in zip(saved, expected.iterimages()):
            np.testing.assert_allclose(a.positions, b.positions, atol=1e-12)
            np.testing.assert_allclose(a.get_forces(apply_constraint=False),
                                       b.get_forces(apply_constraint=False), atol=1e-10)


def test_legacy_force_storage(model, monkeypatch):
    """Older ASE assigns real_forces before a projection and may reuse that buffer."""
    monkeypatch.setattr(NEB, "real_forces", None, raising=False)
    points = _images(5)
    band = TurboNEB(points, model)
    saved = np.zeros((len(points), len(points[0]), 3))
    band.real_forces = saved
    assert band.real_forces is saved
    band.get_forces()
    raw = [a.get_forces(apply_constraint=False) for a in points]
    np.testing.assert_array_equal(band.real_forces, raw)
    assert not saved.any()


@pytest.mark.parametrize("scale,climb", [(0., False), (0., True), (1.25, True)])
@pytest.mark.parametrize("prefetch,skin", [(False, 0.), (True, 0.), (True, .22)])
def test_dynamic_sweep(model, scale, climb, prefetch, skin):
    """Compare every ordered acceptance and force mask, with fixed atoms and a wrapped step."""
    from ase.mep import DyNEB

    kw = dict(method="improvedtangent", climb=climb, fmax=.48, scale_fmax=scale)
    points = _images(8)
    points[2].positions[2] += points[2].cell[1]
    control = DyNEB(_reference(points, model).images, **kw)
    band = TurboDyNEB(points, model, batch_size=3, prefetch=prefetch, skin=skin, **kw)
    rms = np.random.default_rng(863)
    for i in range(6):
        np.testing.assert_allclose(band.get_forces(), control.get_forces(), atol=1e-10, rtol=1e-10)
        assert band.imax == control.imax
        x = control.get_positions()
        proposed = x + rms.normal(0., .05, x.shape)
        if i % 2:
            proposed[:len(points[0])] = x[:len(points[0])]
        control.set_positions(proposed.copy())
        band.set_positions(proposed.copy())
        np.testing.assert_allclose(band.get_positions(), control.get_positions(), rtol=0, atol=1e-14)


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize("start,trial,expected", [
    # The first move wakes the next image, which in turn wakes the third.
    ([1., 2., 3.], [1.25, 2.25, 3.25], [1.25, 2.25, 3.25]),
    # Restoring the first spring to its ideal length freezes the second image.
    ([1.25, 2., 3.], [1., 2.25, 3.25], [1., 2., 3.]),
    # A bad proposal is immaterial if the actual decision discards it.
    ([1.25, 2., 3.], [1., 100., 3.25], [1., 2., 3.]),
])
def test_dynamic_prediction_misses(model, monkeypatch, start, trial, expected, managed):
    from ase import Atoms

    calls = []

    def line(batch, **kwargs):
        x = [a.positions[0, 0] for a in batch]
        calls.append(x)
        if 100. in x:
            raise ValueError("invalid trial")
        # A transverse force on the first image gets its move started.
        return {"energy": np.array(x), "forces": np.array([[0., .2 if 0 < q < 2 else 0., 0.] for q in x])}

    monkeypatch.setattr(model, "compute", line)
    points = [Atoms("H", positions=[[x, 0., 0.]]) for x in [0., *start, 4.]]
    band = TurboDyNEB(points, model, k=1., fmax=.1)
    x = band.get_positions()
    x[:, 0] = trial
    if managed:
        monkeypatch.setattr(Anderson, "_advance", lambda self, force: self.atoms.set_positions(x.copy()))
        assert band.run_anderson(steps=1).steps == 1
    else:
        band.set_positions(x)
    np.testing.assert_array_equal(band.get_positions()[:, 0], expected)
    band.get_forces()
    np.testing.assert_array_equal(band.energies[1:-1], expected)
    assert calls[0] == [0., *start, 4.]
    assert calls[1] == (trial[:1] if start[0] == 1. else trial[:2])


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize("old,new,third", [(1., 8., 3.), (8., 1., 3.2)])
def test_dynamic_peak_changes_after_a_distant_move(model, monkeypatch, old, new, third, managed):
    """Image 1 takes or loses the peak. The resulting role change at 3 reverses its decision."""
    from ase import Atoms
    from ase.mep import DyNEB

    def line(batch, **kwargs):
        x = [a.positions[0, 0] for a in batch]
        height = {0.: 0., 1.: old, 1.2: new, 2.: 2., 2.02: 2., 3.: 4., 3.2: 4., 4.: 3., 4.1: 3., 5.: 0.}
        forces = [[.25, 0., 0.] if 3 <= u < 4 else [0., .2, 0.] for u in x]
        return {"energy": np.array([height[u] for u in x]), "forces": np.array(forces)}

    monkeypatch.setattr(model, "compute", line)
    points = [Atoms("H", positions=[[i, 0., 0.]]) for i in range(6)]
    control = [a.copy() for a in points]
    attach_calculators(control, model)
    opts = dict(k=1., fmax=.1, climb=True, method="improvedtangent")
    reference = DyNEB(control, **opts)
    band = TurboDyNEB(points, model, **opts)
    trial = band.get_positions()
    trial[:, 0] = [1.2, 2.02, 3.2, 4.1]
    reference.set_positions(trial.copy())
    if managed:
        monkeypatch.setattr(Anderson, "_advance", lambda self, force: self.atoms.set_positions(trial.copy()))
        assert band.run_anderson(steps=1).steps == 1
    else:
        band.set_positions(trial.copy())
    assert band.get_positions()[2, 0] == third
    np.testing.assert_array_equal(band.get_positions(), reference.get_positions())
    np.testing.assert_allclose(band.get_forces(), reference.get_forces(), atol=1e-12)
    assert band.imax == reference.imax


def test_dynamic_validation(model):
    for opts in (dict(fmax=np.nan), dict(fmax=0.), dict(scale_fmax=-.1), dict(scale_fmax=np.inf)):
        with pytest.raises(ValueError, match="fmax"):
            TurboDyNEB(_images(), model, **opts)


def test_dynamic_other_constraints(model):
    """Positions with more general constraints use ASE's per-image setters only on acceptance."""
    from ase.constraints import FixCartesian
    from ase.mep import DyNEB

    kw = dict(method="improvedtangent", climb=True, fmax=.4)
    points = _images(5)
    for image in points:
        image.set_constraint(FixCartesian(0, mask=[True, False, True]))
    control = DyNEB(_reference(points, model).images, **kw)
    band = TurboDyNEB(points, model, **kw)
    proposed = band.get_positions() + .03
    band.set_positions(proposed.copy())
    control.set_positions(proposed.copy())
    np.testing.assert_array_equal(band.get_positions(), control.get_positions())
    np.testing.assert_allclose(band.get_forces(), control.get_forces(), atol=1e-10)


def test_band_model_path_and_heads(tmp_path):
    path = tmp_path / "heads.tmace"
    export_model(make_model(heads=["a", "b"])).save(path)
    images = _images(5)
    band = TurboNEB(images, path, radial="exact", climb=True)
    model = images[0].calc.model
    for head in ("a", "b"):
        images[2].info["head"] = head
        expected = _reference(images, model)
        np.testing.assert_allclose(band.get_forces(), expected.get_forces(), atol=1e-10)
        np.testing.assert_allclose(band.energies, expected.energies, atol=1e-10)
        assert not images[2].calc.check_state(images[2])


def test_band_dispersion_charge(program):
    from turbomace import Dispersion, _core

    if not getattr(_core, "has_host_dispersion", False):
        pytest.skip("needs CPU dispersion")
    dispersion = Dispersion(model="d4", method="pbe", cutoff={"cn": 6, "disp2": 8, "disp3": 6})
    model = load(program, radial="exact", dispersion=dispersion)
    points = _images(5)
    band = TurboNEB(points, model, climb=True, batch_size=2, skin=.12)
    old = band.get_forces()
    for i, a in enumerate(points):
        a.info["total_charge"] = float(1 - 2 * (i % 2))
        assert "dispersion_charge" in a.calc.check_state(a)
    fresh = _reference(points, model)
    current = band.get_forces()
    assert not np.array_equal(old, current)
    np.testing.assert_allclose(current, fresh.get_forces(), atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(band.energies, fresh.energies, atol=1e-9, rtol=1e-9)
    assert all(not a.calc.check_state(a) for a in points)


def test_band_polar_inputs():
    from support.polar_cases import oracle_skip, with_inputs
    from turbomace._testing import make_polar_model

    reason = oracle_skip()
    if reason:
        pytest.skip(reason)
    model = load(export_model(make_polar_model()), radial="exact")
    points = with_inputs(_images(5))
    band = TurboNEB(points, model, climb=True, skin=.12)
    band.get_forces()
    points[2].info["external_field"][0] += .2
    points[4].info["total_charge"] -= .5
    assert "polar_inputs" in points[2].calc.check_state(points[2])
    assert "polar_inputs" in points[4].calc.check_state(points[4])
    expected = _reference(points, model)
    np.testing.assert_allclose(band.get_forces(), expected.get_forces(), atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(band.energies, expected.energies, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(points[2].get_charges(), expected.images[2].get_charges(), atol=1e-9)
    assert not points[2].calc.check_state(points[2])


def test_interpolate_reinstates_calculators(model):
    images = _images(5)
    band = TurboNEB(images, model, climb=True)
    calculators = [a.calc for a in images]
    band.interpolate(method="idpp", mic=True, apply_constraint=True)
    assert [a.calc for a in images] == calculators
    np.testing.assert_allclose(band.get_forces(), _reference(images, model).get_forces(), atol=1e-10)


@pytest.mark.parametrize("device,precision", [
    ("cpu", "fp32"),
    pytest.param("cuda", "fp64", marks=[pytest.mark.cuda, requires_cuda]),
    pytest.param("hip", "fp64", marks=pytest.mark.hip),
])
def test_band_backend(device, precision):
    """Compare a chunked band and an ordered sweep with single-image calls on the same backend."""
    from ase.mep import DyNEB

    if device == "hip":
        import torch

        if not torch.version.hip or not torch.cuda.is_available():
            pytest.skip("needs ROCm PyTorch and an AMD GPU")
    model = load(export_model(make_model()), device=device, precision=precision, radial="exact")
    tol = 2e-5 if precision == "fp32" else 1e-9
    points = _images(7)
    if device != "cpu":
        with pytest.raises(ValueError, match="CPU"):
            attach_calculators(points, model, skin=.1)
    opts = dict(method="improvedtangent", climb=True, fmax=.1)
    band = TurboDyNEB(points, model, batch_size=3, **opts)
    reference = DyNEB(_reference(points, model).images, **opts)
    for step in range(3):
        np.testing.assert_allclose(band.get_forces(), reference.get_forces(), atol=tol, rtol=tol)
        np.testing.assert_allclose(band.energies, reference.energies, atol=tol, rtol=tol)
        assert band.imax == reference.imax
        trial = band.get_positions() + np.random.default_rng(step).normal(0., .02, band.get_positions().shape)
        band.set_positions(trial.copy())
        reference.set_positions(trial.copy())
        np.testing.assert_array_equal(band.get_positions(), reference.get_positions())


@pytest.mark.parametrize("steps,climb,skin", [(0, False, 0.), (4, True, 0.), (3, False, .3)])
def test_managed_fire_projects_once_per_state(model, steps, climb, skin):
    from ase.optimize import FIRE

    def run(managed):
        band = TurboNEB(_images(5), model, k=[.1, .2, .15, .12], climb=climb, batch_size=3, skin=skin)
        states = []
        evaluate = band._physical

        def capture():
            states.append(band.get_positions().copy())
            return evaluate()

        band._physical = capture
        if managed:
            result = band.run_fire(steps=steps, fmax=1.e-10, dt=.07, maxstep=.04)
            info = result.converged, result.steps, result.fmax
        else:
            with FIRE(band, logfile=None, dt=.07, maxstep=.04) as opt:
                done = opt.run(steps=steps, fmax=1.e-10)
                info = done, opt.nsteps, np.linalg.norm(band.get_forces(), axis=1).max()
        group = band.images[0].calc._images
        return band, states, info, (group.calls, group.evaluations)

    control, reads, expected, calls = run(False)
    fast, states, actual, used = run(True)
    assert actual == expected and used == calls
    assert actual[1] == steps and len(states) == steps + 1
    distinct = [r for i, r in enumerate(reads) if i == 0 or not np.array_equal(r, reads[i - 1])]
    np.testing.assert_array_equal(states, distinct)
    np.testing.assert_array_equal(fast.energies, control.energies)
    np.testing.assert_array_equal(fast.get_forces(), control.get_forces())
    assert len(states) == steps + 2  # an ordinary call always checks external changes
    fast.k[0] *= 2.
    control.k[0] *= 2.
    fast.images[2].positions[2, 0] += .04
    control.images[2].positions[2, 0] += .04
    np.testing.assert_array_equal(fast.get_forces(), control.get_forces())
    assert fast.run_fire(fmax=1.e6).converged


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_cuda])])
@pytest.mark.parametrize("solver,options", [("run_fire", {}), ("run_anderson", dict(memory=4))])
def test_band_in_device_memory(program, monkeypatch, device, solver, options):
    """Bands that stay in device memory (TM_NEB_FUSED, the default on CUDA) take the steps of the solvers on the host."""
    from turbomace import _band

    model = load(program, device=device, radial="exact")
    finished, run_band = [], _band.run
    monkeypatch.setattr(_band, "run", lambda *args: finished.append(run_band(*args)) or finished[-1])

    def run(fused, steps=12, shift=None, climb=True, energies=None, **kw):
        monkeypatch.setenv("TM_NEB_FUSED", fused)
        images = _images(6)
        if shift:  # from the image before
            images[3].positions[1] = images[2].positions[1] + shift @ images[3].cell.array
        band = TurboNEB(images, model, k=[.1, .2, .15, .12, .3], climb=climb)
        if energies is not None:
            # Prescribe exact ties in the initial cached results without also
            # making the segments coincide. Subsequent forces use the real model.
            band.get_forces()
            for image, energy in zip(images, energies):
                image.calc.results["energy"] = energy
        result = getattr(band, solver)(steps=steps, **{"fmax": 1e-9, **options, **kw})
        group = images[0].calc._images
        return (result.converged, result.steps, band.imax, group.calls, group.evaluations), np.concatenate(
            [[result.fmax], band.energies, band.get_forces().ravel(), np.ravel([a.positions for a in images])])

    # the last two: a step farther than half the shortest translation, and one of half a cell, which is left to ASE
    for kw in (dict(), dict(climb=False, fmax=1.1, steps=40), dict(steps=0), dict(steps=2, shift=(.4, .43, .46)),
               dict(steps=2, shift=(.5, 0., 0.))):
        host, fused = run("0", **kw), run("1", **kw)
        assert fused[0] == host[0], kw
        np.testing.assert_allclose(fused[1], host[1], rtol=0, atol=1e-8, err_msg=str(kw))
    assert finished[0] == 12 and 0 < finished[1] < 40 and finished[2:] == [2, None]

    # NumPy's argsort can choose either of the tied maxima. Only a tie
    # that can change the climbing image needs the host's decision.
    for climb, energies, expected in [
        (True, [0., 1., 1., 0., 0., 0.], None),
        (False, [0., 1., 1., 0., 0., 0.], 1),
        (True, [1., 1., 0., 0., -1., 1.], 1),
    ]:
        host, fused = [run(flag, steps=1, climb=climb, energies=energies) for flag in ("0", "1")]
        assert finished[-1] == expected
        assert fused[0] == host[0]
        np.testing.assert_allclose(fused[1], host[1], rtol=0, atol=1e-8)

    # A tie after a tentative move must restart from the original images.
    step, calls = _band._Run._step, []

    def tie_on_second_step(state):
        calls.append(1)
        if len(calls) == 2:
            state.energy.fill_(1.)
        return step(state)

    monkeypatch.setattr(_band._Run, "_step", tie_on_second_step)
    host, fused = run("0", steps=3), run("1", steps=3)
    assert len(calls) == 2 and finished[-1] is None
    assert fused[0] == host[0]
    np.testing.assert_allclose(fused[1], host[1], rtol=0, atol=1e-8)


def test_managed_fire_cleanup_and_validation(model, monkeypatch):
    # Keep identical batch shapes for the exact comparison below. The interrupted band
    # has cached endpoints, while the independent band must evaluate every image.
    band = TurboNEB(_images(5), model, batch_size=1)
    for kw in (dict(fmax=np.nan), dict(steps=True), dict(steps=-1), dict(dt=0.), dict(maxstep=-1.)):
        with pytest.raises(ValueError):
            band.run_fire(**kw)

    update = band.set_positions

    def interrupt(positions, *args, **kwargs):
        update(positions, *args, **kwargs)
        raise RuntimeError("interrupted during FIRE")

    with monkeypatch.context() as patch:
        patch.setattr(band, "set_positions", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            band.run_fire(steps=1, fmax=1.e-9)
    band.images[1].positions[2, 0] += .03
    assert not band._managed and band._saved_read is None
    fresh = TurboNEB([a.copy() for a in band.images], model, batch_size=1)
    np.testing.assert_array_equal(band.get_forces(), fresh.get_forces())
    assert band.run_fire(steps=1, fmax=1.e-9).steps == 1


def test_managed_fire_preserves_constraint_callbacks(model):
    from ase.optimize import FIRE

    class CountingFix(FixAtoms):
        calls = 0

        def adjust_forces(self, atoms, forces):
            self.calls += 1
            super().adjust_forces(atoms, forces)

    def run(managed):
        images = _images(5)
        fix = CountingFix(indices=[0, 3])
        images[1].set_constraint(fix)
        band = TurboNEB(images, model)
        if managed:
            band.run_fire(steps=2, fmax=1.e-9)
        else:
            with FIRE(band, logfile=None) as opt:
                opt.run(steps=2, fmax=1.e-9)
                band.get_forces()
        return fix.calls, band.get_positions()

    expected, ref = run(False)
    actual, got = run(True)
    assert actual == expected and expected > 0
    np.testing.assert_array_equal(got, ref)


def _adaptive_pair():
    first, last = _images(2)
    last.info = copy.deepcopy(first.info)
    return first, last


def test_adaptive_cache_and_order(model, monkeypatch):
    from turbomace.neb import AutoNEB

    first, last = _adaptive_pair()
    saved = [a.copy() for a in (first, last)]
    actual = []
    submit = model.compute

    def track(batch, **kw):
        actual.append([a.positions.copy() for a in batch])
        return submit(batch, **kw)

    monkeypatch.setattr(model, "compute", track)
    stages = []
    result = AutoNEB(model, batch_size=2, n_max=9, n_simul=3, space_energy_ratio=0.).run(
        [first, last], steps=0, fmax=1.e-12, callback=lambda s, path: stages.append((s, path)))
    assert not result.converged
    assert [s.size for s, _ in stages] == [5, 6, 7, 8, 9]
    assert all(s.last - s.first == 2 for s, _ in stages[:-1])
    assert result.stages[-1].final and result.stages[-1].last == 7
    assert result.calls == len(actual) == 7
    # Every old physical frame is still valid. Each new image costs one evaluation.
    assert result.evaluations == sum(map(len, actual)) == 9
    assert [len(group) for group in actual] == [2, 2, 1, 1, 1, 1, 1]
    for start, end in zip(saved, (first, last)):
        assert start == end and end.calc is None
    np.testing.assert_allclose([a.positions for a in result.images],
                               np.linspace(first.positions, last.positions, 9), atol=1.e-11)
    assert result.stages[-1].springs == (0.1,) * 8
    assert stages[1][0].springs.count(.2) == 2
    final = _reference(result.images, model)
    force = final.get_forces()
    assert result.stages[-1].fmax == pytest.approx(np.linalg.norm(force, axis=1).max())
    np.testing.assert_allclose(result.energies, final.energies, rtol=0, atol=1.e-11)
    assert result.barrier == pytest.approx(final.emax - final.energies[0])
    assert result.reverse_barrier == pytest.approx(final.emax - final.energies[-1])
    assert result.peak == final.imax
    assert stages[-1][1][0] is not result.images[0]


def _check_recomputed_restart(resumed, complete, start):
    # Explicit images are evaluated together instead of in their original
    # windows. Different batch shapes can change fp64 reduction order.
    from dataclasses import replace

    for got, expected in zip(resumed.stages, complete.stages[start:], strict=True):
        assert replace(got, fmax=expected.fmax) == expected
        assert got.fmax == pytest.approx(expected.fmax, abs=1.e-11, rel=0.)
    np.testing.assert_allclose(resumed.energies, complete.energies, rtol=0., atol=1.e-11)
    np.testing.assert_allclose([a.positions for a in resumed.images], [a.positions for a in complete.images],
                               rtol=0., atol=1.e-11)


def test_adaptive_restart_and_full_residual(model):
    from turbomace.neb import AutoNEB

    driver = AutoNEB(model, n_simul=2, n_max=8, optimizer_kwargs={"maxstep": .01})
    saved = []

    def save(stage, images):
        saved.append((stage, images))
        if len(images) == 6:
            # A callback must not alias the ongoing run, even in mutable metadata.
            images[1].positions[:] = -2.
            images[0].info["total_spin"][0] = 7.

    path = _adaptive_pair()
    result = driver.run(path, steps=2, fmax=1.e-9, callback=save)
    stage, images = saved[1]
    assert not result.converged
    assert len(images) == 5 and stage.springs.count(.2) == 2
    # Do not assume that an external single-point cache came from this model.
    images[0].calc.results["energy"] += 1.e3
    resumed = driver.run(images, resume=stage, steps=2, fmax=1.e-9)
    _check_recomputed_restart(resumed, result, 2)
    with pytest.raises(ValueError, match="resume"):
        driver.run(path, resume=stage)
    again = driver.run(result.images, resume=result.stages[-1], steps=0)
    assert len(again.stages) == 1 and again.stages[0].final
    np.testing.assert_allclose(again.energies, result.energies, atol=1.e-11)


def test_adaptive_periodic_and_external_solver(model):
    from ase.optimize import FIRE
    from turbomace.neb import AutoNEB, _gap

    a, b = _adaptive_pair()
    b.positions[2] += a.cell[0]
    band = AutoNEB(model, optimizer=FIRE, n_max=3, n_simul=4, climb=False).run([a, b], steps=0)
    np.testing.assert_allclose(band.images[1].positions[2],
                               (a.positions[2] + b.positions[2] - a.cell[0]) / 2, atol=1.e-11)
    assert len(band.stages) == 1 and band.evaluations == 3
    dist, energy = np.array([1., 2., 1.]), np.array([0., 1., .9, .85])
    assert _gap(dist, energy, 0.) == 1
    assert _gap(dist, energy, 2.) == 0
    assert _gap(dist, np.ones(4), 2.) == 1
    # Start from a partly sampled path with more knots than the first window.
    points = list(AutoNEB(model, n_max=5, n_simul=3).run([a, b], steps=0).images)
    partial = AutoNEB(model, n_max=6, n_simul=1, skin=.2).run(points, steps=0)
    assert partial.evaluations == 6


@pytest.mark.parametrize("sign", [-1., 1.])
def test_adaptive_half_cell_direction(model, sign):
    from turbomace.neb import AutoNEB

    a = sample_structures()[0]
    a.set_cell(np.diag([6., 7., 9.]))
    b = a.copy()
    b.positions[2, 0] += sign * 3.
    d = AutoNEB(model, n_max=5, n_simul=3)
    path = d.run([a, b], steps=0).images
    np.testing.assert_allclose(np.diff([image.positions[2, 0] for image in path]), sign * .75, atol=1.e-13)
    b.positions[2, 0] += sign * 1.e-5
    path = d.run([a, b], steps=0).images
    np.testing.assert_allclose([image.positions[2, 0] - a.positions[2, 0] for image in path[1:-1]],
                               -sign * np.arange(1, 4) * (3. - 1.e-5) / 4, atol=1.e-13)


def test_adaptive_validation(model):
    from turbomace.neb import AutoNEB

    for kwargs in ({"n_max": 2}, {"n_simul": 0}, {"k": -1}, {"space_energy_ratio": np.nan},
                   {"interpolate": "bad"}, {"batch_size": True}):
        with pytest.raises(ValueError):
            AutoNEB(model, **kwargs)
    driver = AutoNEB(model)
    with pytest.raises(ValueError, match="inputs"):
        driver.run(_images(2))
    a, b = _adaptive_pair()
    with pytest.raises(ValueError, match="length"):
        driver.run([a, a.copy()])
    with pytest.raises(ValueError, match="n_max"):
        driver.run([a])
    with pytest.raises(ValueError, match="steps"):
        driver.run([a, b], steps=-1)
    b.positions[0] += .1
    with pytest.raises(ValueError, match="constrained"):
        driver.run([a, b])
    b.set_constraint()
    with pytest.raises(ValueError, match="constraints"):
        driver.run([a, b])
    b.cell[0, 0] += .1
    with pytest.raises(ValueError, match="cell"):
        driver.run([a, b])


def test_adaptive_disk_restart_reproduces_insertions_and_final_path(model, tmp_path):
    from turbomace.neb import AutoNEB

    driver = AutoNEB(model, n_simul=2, n_max=7)
    saved = tmp_path / "window.json.gz"
    original = _adaptive_pair()

    def checkpoint(stage, images):
        if stage.size == 5:
            driver.save_checkpoint(saved, stage, images)

    complete = driver.run(original, steps=2, fmax=1.e-9, callback=checkpoint)
    restart = AutoNEB(model, n_simul=2, n_max=7)
    stage, images = restart.load_checkpoint(saved)
    assert stage == complete.stages[1]
    assert type(stage.springs) is tuple
    assert len(images) == 5
    for a in images:
        np.testing.assert_array_equal(a.info["total_spin"], original[0].info["total_spin"])
    assert images[0].get_potential_energy() == complete.energies[0]
    continued = restart.run(images, steps=2, fmax=1.e-9, resume=stage)
    _check_recomputed_restart(continued, complete, 2)
    warm = restart.run(resume=saved, steps=2, fmax=1.e-9)
    assert warm.evaluations == continued.evaluations - len(images)
    assert warm.calls < continued.calls and warm.stages == complete.stages[2:]
    np.testing.assert_array_equal(warm.energies, complete.energies)
    np.testing.assert_array_equal([a.positions for a in warm.images], [a.positions for a in complete.images])
    with pytest.raises(ValueError, match="omit images"):
        restart.run(images, resume=saved)
    with pytest.raises(ValueError, match="provide images"):
        restart.run()
    with pytest.raises(ValueError, match="same model"):
        AutoNEB(model, n_simul=2, n_max=7, k=.2).load_checkpoint(saved)
    with pytest.raises(ValueError, match="matching"):
        restart.save_checkpoint(saved, stage, images[:-1])
    assert restart.load_checkpoint(saved)[0] == stage
    restart.save_checkpoint(saved, complete.stages[-1], complete.images)
    final = restart.run(resume=str(saved), steps=0, fmax=1.e-9)
    assert final.evaluations == 0 and final.calls == 0
    np.testing.assert_array_equal(final.energies, complete.energies)
    assert final.stages[0].fmax == complete.stages[-1].fmax


def test_adaptive_slab_nearest_image_ignores_vacuum_vector(model):
    from turbomace.neb import AutoNEB, _lengths

    a = sample_structures()[0]
    a.pbc = [True, True, False]
    a.cell = [[4., 0., 0.], [1.5, 5., 0.], [5., 2., 3.]]
    b = a.copy()
    displacement = np.array([6., 7., 14.3])
    b.positions[2] += displacement
    trial = np.array([(i, j) for i in range(-4, 5) for j in range(-4, 5)]) @ a.cell.array[:2]
    vectors = displacement - trial
    answer = vectors[np.linalg.norm(vectors, axis=1).argmin()]
    segment = AutoNEB(model)._insert(a, b, 1)[0]
    np.testing.assert_allclose(segment.positions[2] - a.positions[2], .5 * answer, atol=1.e-13)
    np.testing.assert_allclose(_lengths([a, b]), [np.linalg.norm(answer)], atol=1.e-13)
    band = TurboNEB([a, segment, b], model)
    np.testing.assert_allclose(band._segments(a.cell.array, a.pbc)[:, 2],
                               np.repeat(.5 * answer[None, :], 2, axis=0), atol=1.e-13)


def test_adaptive_short_gap_needs_no_general_image_search(model, monkeypatch):
    from turbomace import neb

    a, b = _adaptive_pair()
    a.cell = b.cell = np.diag([7., 8., 9.])
    a.pbc = b.pbc = True
    calls = []
    mic = neb.find_mic

    def record(x, *args):
        calls.append(len(x))
        return mic(x, *args)

    monkeypatch.setattr(neb, "find_mic", record)
    driver = neb.AutoNEB(model)
    initial = driver._insert(a, b, 3)
    lengths = neb._lengths([a, *initial, b])
    assert not calls
    b.positions[2] += a.cell[0]
    again = driver._insert(a, b, 3)
    np.testing.assert_allclose(neb._lengths([a, *again, b]), lengths, atol=1.e-13)
    assert calls == [1, 1]
    # IDPP uses a private copy of the periodic lattice for the interpolation.
    a.pbc[2] = b.pbc[2] = False
    a.cell[2] = b.cell[2] = [5., 2., 3.]
    for p in neb.AutoNEB(model, interpolate="idpp")._insert(a, b, 2):
        np.testing.assert_array_equal(p.cell, a.cell)
        assert np.isfinite(p.positions).all()


@pytest.mark.parametrize("dynamic,prefetch,scale,climb", [
    (True, True, 0., False), (True, True, 1., True), (True, False, .4, True), (False, None, None, True)])
@pytest.mark.parametrize("method", ["fire", "anderson", "springs"])
def test_managed_ordered_sweep(model, dynamic, prefetch, scale, climb, method):
    """Match the entire ASE trace, including changed peak roles and the images accepted in order."""
    from ase.optimize import FIRE

    def trace(managed):
        points = _images(8)
        points[2].positions[2] += points[2].cell[1]
        opts = dict(climb=climb, batch_size=3, skin=.25 if prefetch else 0.)
        target = .48 if dynamic else 1.e-10
        if dynamic:
            band = TurboDyNEB(points, model, scale_fmax=scale, fmax=target, prefetch=prefetch, **opts)
        else:
            band = TurboNEB(points, model, **opts)
        group = points[0].calc._images
        reads, moves = [], []
        physical, write = band._physical, band.set_positions

        def observe():
            reads.append(band.get_positions().copy())
            return physical()

        def move(x, *args, **kwargs):
            moves.append((band.imax, band.energies.copy(), x.copy()))
            write(x, *args, **kwargs)
            moves[-1] += (band.get_positions().copy(),)

        band._physical, band.set_positions = observe, move
        if method == "fire":
            cls, settings = FIRE, dict(dt=.08, maxstep=.06)
        else:
            cls, settings = Anderson, dict(memory=3, maxstep=.06, spring_step=.5 if method == "springs" else 0.)
        if managed:
            run = band.run_fire if cls is FIRE else band.run_anderson
            result = run(steps=5, fmax=target, **settings)
            done, steps, fmax = result.converged, result.steps, result.fmax
        else:
            with cls(band, logfile=None, **settings) as solver:
                done = solver.run(fmax=target, steps=5)
                steps = solver.nsteps
                fmax = float(np.linalg.norm(band.get_forces(), axis=1).max())
        assert len(moves) == steps > 0
        assert not managed or len(reads) == steps + 1
        counts = group.calls, group.evaluations
        return band, moves, (done, steps, fmax), counts

    ref, before, expected, calls = trace(False)
    band, moves, got, used = trace(True)
    assert got == expected and used == calls
    for control, trial in zip(before, moves, strict=True):
        for a, b in zip(control, trial, strict=True):
            np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(band.get_positions(), ref.get_positions())
    np.testing.assert_array_equal(band.energies, ref.energies)
    for current in (ref, band):
        current.images[2].positions[2, 0] += .02
        current.k[2] *= 1.5
    np.testing.assert_array_equal(band.get_forces(), ref.get_forces())


@pytest.mark.parametrize("method", ["run_fire", "run_anderson"])
def test_managed_sweep_cleanup(model, monkeypatch, method):
    """The masked read can be discarded. Even a failed write consumes the unmasked sweep."""
    band = TurboDyNEB(_images(6), model, fmax=1.e-10, batch_size=1, climb=True)
    run = getattr(band, method)
    for bad in [dict(steps=-1), dict(steps=True), dict(fmax=np.inf), dict(maxstep=-.2)]:
        with pytest.raises(ValueError):
            run(**bad)

    def interrupt(*args):
        assert band._saved_read is None
        raise RuntimeError("interrupted during prediction")

    update = band.set_positions

    def write(*args, **kwargs):
        original = band.get_forces().copy()
        band.get_forces()[:] = np.nan
        np.testing.assert_array_equal(band.get_forces(), original)
        with pytest.raises(RuntimeError, match="already running"):
            band.run_anderson(steps=1)
        update(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(band, "_predict", interrupt)
        patch.setattr(band, "set_positions", write)
        with pytest.raises(RuntimeError, match="interrupted during prediction"):
            run(steps=1)
    assert not band._managed and band._saved_read is None
    band.images[2].positions[2, 0] += .04
    ref = TurboDyNEB([a.copy() for a in band.images], model, fmax=band.fmax, batch_size=1, climb=True)
    np.testing.assert_array_equal(band.get_forces(), ref.get_forces())
    assert run(steps=1).steps == 1
    assert not band._managed and band._saved_read is None


def test_managed_preserves_external_residual_callbacks(model):
    def trace(managed):
        band = TurboNEB(_images(5), model)
        band.get_forces()
        identity = band.precon
        calls = []

        class RecordingPrecon:
            def get_residual(self, i, f):
                calls.append(i)
                return identity.get_residual(i, f)

        band.precon = RecordingPrecon()
        if managed:
            band.run_anderson(steps=2, fmax=1.e-10)
        else:
            with Anderson(band, logfile=None) as opt:
                opt.run(steps=2, fmax=1.e-10)
                band.get_forces()
        return calls, band.get_positions()

    before, ref = trace(False)
    after, got = trace(True)
    assert before and before == after
    np.testing.assert_array_equal(ref, got)


@pytest.mark.parametrize("batch_size,prefetch,skin", [(1, True, 0.), (3, False, .25)])
def test_managed_sweep_checks_one_accepted_image(model, monkeypatch, batch_size, prefetch, skin):
    """An on-demand energy needs one state check, even on a long band."""
    def trace(managed):
        points = _images(10)
        band = TurboDyNEB(points, model, batch_size=batch_size, skin=skin, climb=True,
                          prefetch=prefetch, fmax=1.e-10)
        group = points[0].calc._images
        checks, moves = [], []
        write, changes = band.set_positions, TurboMACECalculator._geometry_changes

        def watch(calc, atoms, tol):
            checks.append(id(atoms))
            return changes(calc, atoms, tol)

        def move(x, *args, **kwargs):
            with monkeypatch.context() as patch:
                patch.setattr(TurboMACECalculator, "_geometry_changes", watch)
                write(x, *args, **kwargs)
            moves.append(band.get_positions().copy())

        band.set_positions = move
        if managed:
            result = band.run_anderson(steps=3)
            assert result.steps == 3
        else:
            with Anderson(band, logfile=None) as opt:
                opt.run(fmax=band.fmax, steps=3)
                band.get_forces()
        endpoints = {id(points[0]), id(points[-1])}
        return moves, band.energies, (group.calls, group.evaluations), len(checks), endpoints.intersection(checks)

    before, energies, calls, visits, _ = trace(False)
    after, actual, used, checks, endpoints = trace(True)
    assert calls == used
    np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(energies, actual)
    assert 0 < checks <= 3 * 7 < visits  # only the seven images with another decision to follow
    assert not endpoints


def test_managed_sweep_failed_accepted_move(model, monkeypatch):
    """Retry a failed singleton from the partially updated band without stale results."""
    points = _images(6)
    band = TurboDyNEB(points, model, batch_size=1, climb=True, fmax=1.e-10)
    band.get_forces()
    compute = model.compute
    rejected = []

    def fail(batch, **kwargs):
        if batch[0] is points[2]:
            rejected.append(points[2].positions.copy())
            raise RuntimeError("failed on second move")
        return compute(batch, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(model, "compute", fail)
        with pytest.raises(RuntimeError, match="failed on second move"):
            band.run_anderson(steps=1)
    assert len(rejected) == 1 and not points[2].calc.results
    np.testing.assert_array_equal(points[2].positions, rejected[0])
    calls = _track(monkeypatch, model, points)
    forces = band.get_forces()
    assert calls == [[2]]
    monkeypatch.setattr(model, "compute", compute)
    reference = TurboDyNEB([a.copy() for a in points], model, batch_size=1, climb=True, fmax=band.fmax)
    np.testing.assert_array_equal(forces, reference.get_forces())
    np.testing.assert_array_equal(band.energies, reference.energies)
