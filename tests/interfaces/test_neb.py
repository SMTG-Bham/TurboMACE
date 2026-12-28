"""Elastic band evaluation against independent ASE calculators."""

import copy

import numpy as np
import pytest
from ase.constraints import FixAtoms
from ase.mep import NEB

from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.ase import TurboMACECalculator
from turbomace.export.mace_export import export_model
from turbomace.neb import NEB as TurboNEB
from turbomace.neb import _direct_radius, _project, attach_calculators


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


def test_band_validation(model):
    a, b = _images(2)
    for batch in (False, 0, 1.5, -2):
        with pytest.raises(ValueError, match="batch_size"):
            attach_calculators([a, b], model, batch_size=batch)
    with pytest.raises(ValueError, match="distinct"):
        attach_calculators([a, b, a], model)
    with pytest.raises(ValueError, match="nonempty"):
        attach_calculators([], model)
    assert a.calc is None and b.calc is None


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
    assert len(calls) == 2  # the half-cell tie and the wrapped segment
    for i, segment in enumerate(segments):
        expected = mic(images[i + 1].positions - images[i].positions, cell, pbc)[0]
        np.testing.assert_allclose(segment, expected, atol=1e-12)
    old_radius = band._window[1]
    band._segments(3 * cell, pbc)
    assert len(calls) == 2 and band._window[1] == pytest.approx(3 * old_radius)
    assert np.isinf(_direct_radius(cell, np.zeros(3, dtype=bool)))
    assert _direct_radius(np.zeros_like(cell), pbc) == 0.
    # A skew slab with one short lattice combination.
    skew = np.array([[5., 0, 0], [4.99, .1, 0], [0., 0, 0]])
    assert 0 < _direct_radius(skew, np.array([True, True, False])) < .051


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
        actual = _project(np.diff(pos, axis=0), energy, forces[1:-1], k, 6 if climb else None)
        np.testing.assert_array_equal(actual[2], forces[3])
        usual = band.get_forces().reshape(actual.shape)
        # Older ASE releases do not guard a zero tangent.
        keep = np.arange(len(actual)) != 2
        np.testing.assert_allclose(actual[keep], usual[keep], atol=2e-14)
        back = _project(-np.diff(pos, axis=0)[::-1], energy[::-1], forces[-2:0:-1], k[::-1],
                        1 if climb else None)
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
