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
from turbomace.neb import attach_calculators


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
