"""Public ASE comparisons and analytic static response laws."""

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, Hookean
from ase.eos import EquationOfState
from ase.stress import get_elasticity_tensor
from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.ase import TurboMACECalculator
from turbomace.export.mace_export import export_model
from turbomace.scans import elastic_tensor, equation_of_state, evaluate_frames, fit_eos


@pytest.fixture(scope="module")
def model():
    return load(export_model(make_model()), radial="exact")


class Solid:
    """A quadratic in inverse length or its square, with a linear stress law."""

    def __init__(self, reference, exponent=1 / 3):
        self.cell = reference.cell.array
        self.x = reference.get_volume() ** -exponent
        self.exponent = exponent
        self.calls = []

    def compute(self, group, *, forces, stress):
        self.calls.append((len(group), forces, stress))
        x = np.array([a.get_volume() ** -self.exponent for a in group])
        result = {"energy": 20 * (x / self.x - 1) ** 2 - 4}
        if stress:
            f = np.linalg.solve(self.cell, np.array([a.cell.array for a in group]))
            result["stress"] = f + f.swapaxes(1, 2) - 2 * np.eye(3)
        return result


@pytest.mark.parametrize("eos, exponent", [("sj", 1 / 3), ("birchmurnaghan", 2 / 3)])
def test_minimum_and_derivatives(eos, exponent):
    a = sample_structures()[0]
    solid = Solid(a, exponent)
    v = a.get_volume()
    r = equation_of_state(solid, a, eos=eos, batch_size=4)
    assert solid.calls == [(4, False, False), (4, False, False), (3, False, False)]
    assert r.v0 == pytest.approx(v, abs=2.e-10)
    assert r.e0 == pytest.approx(-4)
    assert r.bulk_modulus == pytest.approx(40 * exponent ** 2 / v)
    assert r.bulk_derivative == pytest.approx(2 + 3 * exponent)
    np.testing.assert_allclose(r.energy(r.volumes), r.energies, atol=1.e-12, rtol=0)
    assert abs(r.pressure(v)) < 1.e-12
    h = v * 1.e-5
    assert (r.pressure(v - h) - r.pressure(v + h)) * v / (2 * h) == pytest.approx(r.bulk_modulus)
    for method in (r.pressure, r.energy):
        with pytest.raises(ValueError, match="volume"):
            method([v, 0])
    if eos == "sj":
        ref = EquationOfState(r.volumes, r.energies).fit()
        np.testing.assert_allclose([r.v0, r.e0, r.bulk_modulus], ref, atol=1.e-9, rtol=1.e-10)


def test_missing_minimum_and_inputs():
    a = sample_structures()[0]
    solid = Solid(a)
    for kwargs in ({"eps": 1}, {"eps": np.inf}, {"npoints": 3}, {"npoints": 5.5}, {"eos": "typo"}):
        with pytest.raises(ValueError):
            equation_of_state(solid, a, **kwargs)
    for v, e in [([1, 2, 3, 3], [0] * 4), ([0, 1, 2, 3], [0] * 4),
                 ([1, 2, 3, 4], [0] * 3), ([1, 2, 3, 4], [0, 1, 2, np.nan])]:
        with pytest.raises(ValueError):
            fit_eos(v, e)
    v = np.linspace(8, 11, 11)
    for y in [np.zeros_like(v), v ** (-1 / 3), -(v ** (-1 / 3) - 0.47) ** 2]:
        with pytest.raises(ValueError, match="minimum"):
            fit_eos(v, y)
    with pytest.raises(ValueError):
        elastic_tensor(solid, Atoms("H"))
    with pytest.raises(ValueError):
        elastic_tensor(solid, a, h=-0.001)
    assert not solid.calls


def test_elastic_off_diagonal_and_fractional_geometry(model):
    a = sample_structures()[0]
    orig = a.copy()
    a.calc = TurboMACECalculator(model)
    reference = get_elasticity_tensor(a, h=0.001)
    a = orig.copy()
    a.calc = calc = TurboMACECalculator(model)
    tensor = elastic_tensor(model, a, batch_size=4)
    np.testing.assert_allclose(tensor, reference, atol=2.e-10, rtol=1.e-10)
    assert a == orig and a.calc is calc
    solid = Solid(a)
    full = elastic_tensor(solid, a)
    shear = elastic_tensor(solid, a, symmetric=True, batch_size=5)
    np.testing.assert_allclose(full, shear, rtol=0, atol=1.e-11)
    assert shear[0, 1, 0, 1] == pytest.approx(1.)
    assert shear[0, 0, 0, 0] == pytest.approx(2.)
    assert solid.calls == [(18, False, True), (5, False, True), (5, False, True), (2, False, True)]


def test_ragged_frames_with_constraints_and_existing_calculators(model):
    frames = sample_structures()
    frames[0].set_constraint(FixAtoms([1, 2]))
    frames[2].set_constraint(Hookean(0, 1, k=0.5, rt=0.1))
    for a in frames:
        a.calc = TurboMACECalculator(model)
    sources = [a.calc for a in frames]
    out = evaluate_frames(model, frames, forces=True, stress=True, batch_size=4, max_atoms=6)
    assert out.calls == 2
    assert [a.calc for a in frames] == sources
    for i, a in enumerate(frames):
        assert not a.calc.results
        np.testing.assert_allclose(out.energies[i], a.get_potential_energy(), atol=1.e-11, rtol=0)
        np.testing.assert_allclose(out.forces[i], a.get_forces(), atol=1.e-10, rtol=0)
        np.testing.assert_allclose(out.stresses[i], a.get_stress(voigt=False), atol=1.e-11, rtol=0)
    raw = evaluate_frames(model, frames, apply_constraint=False)
    assert raw.forces is None and raw.stresses is None
    np.testing.assert_allclose(raw.energies, model.compute(frames)["energy"], atol=1.e-11, rtol=0)
    assert raw.energies[-1] < out.energies[-1]
    assert evaluate_frames(model, frames[0]).energies.shape == (1,)


def test_iterator_snapshots_and_limits(model):
    a = sample_structures()[1]

    def generator():
        for i in range(4):
            a.positions[0, 0] = 0.1 * i
            yield a

    ref = model.compute([p.copy() for p in generator()])["energy"]
    out = evaluate_frames(model, generator(), max_atoms=5)
    assert out.calls == 2
    np.testing.assert_allclose(out.energies, ref, rtol=0, atol=1.e-11)
    assert evaluate_frames(model, [], stress=True).stresses.shape == (0, 3, 3)
    for bad in (0, -1, True, 4.5):
        with pytest.raises(ValueError):
            evaluate_frames(model, [a], batch_size=bad)
    with pytest.raises(ValueError, match="frame"):
        evaluate_frames(model, [Atoms()])
    with pytest.raises(ValueError, match="stress"):
        evaluate_frames(model, Atoms("H"), stress=True)
