"""Point-group reduction of all-atom molecular vibrations (#1061)."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from ase.constraints import FixAtoms

from support.vibration_helpers import MorsePairs
from turbomace import load
from turbomace._displacement_symmetry import displacement_count, molecule_operations
from turbomace.vibrations import Vibrations


def _structure(name):
    if name == "ring":
        angle = np.arange(6) * np.pi / 3
        ring = np.column_stack([np.cos(angle), np.sin(angle), np.zeros(6)])
        return Atoms("C6H6", positions=np.concatenate([1.4 * ring, 2.49 * ring]))
    if name == "octahedron":
        return Atoms("SF6", positions=1.55 * np.concatenate([np.zeros((1, 3)), np.eye(3), -np.eye(3)]))
    return molecule(name)


@pytest.mark.parametrize("name, order, count", [
    ("H2", 8, 3), ("CO", 4, 6), ("CO2", 8, 5), ("H2O", 4, 9),
    ("CH4", 24, 3), ("ring", 24, 8), ("octahedron", 48, 4),
])
def test_point_operations(name, order, count):
    a = _structure(name)
    ops = molecule_operations(a)
    assert len(ops.perm) == order
    assert displacement_count(ops, np.eye(3), len(a)) == count
    a.rotate(27., [3., -4., 7.])
    a.translate([2., 5., -1.])
    a.set_cell([[10., 0., 0.], [1., 11., 0.], [2., 3., 12.]])
    ops = molecule_operations(a)
    assert len(ops.perm) == order
    x = a.positions - a.positions.mean(0)
    for rotation, perm in zip(ops.rotations, ops.perm):
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1.e-12)
        np.testing.assert_array_equal(np.sort(perm), np.arange(len(a)))
        np.testing.assert_array_equal(a.numbers[perm], a.numbers)
        np.testing.assert_allclose(x @ rotation.T, x[perm], atol=1.e-12)


@pytest.mark.parametrize("name", ["CO2", "H2O", "CH4"])
@pytest.mark.parametrize("nfree", [2, 4])
def test_reconstruct_molecular_hessian(name, nfree):
    a = molecule(name)
    a.rotate(27., [3., -4., 7.])
    a.translate([.125, -.875, .25])
    model = MorsePairs(r0=1.1)
    options = dict(delta=.005, nfree=nfree, method="Frederiksen", max_batch=8)
    full = Vibrations(model, **options).run(a).to_ase().get_hessian_2d()
    out, stats = Vibrations(model, symmetry=True, **options).run(a, return_stats=True)
    assert stats.rebuilt > 0 and stats.rebuilt + stats.evaluations == 1 + nfree * 3 * len(a)
    tolerance = 2.e-4 if nfree == 2 else 2.e-8
    np.testing.assert_allclose(out.to_ase().get_hessian_2d(), full, atol=tolerance * np.abs(full).max(), rtol=0)


def test_nearly_degenerate_molecular_frames():
    """At a loose tolerance even the apex and the opposite base corner are candidates."""
    a = Atoms("C5", positions=[[0., 0., 1.125], [1.85, 0., 0.], [0., 1.85, 0.],
                              [-1.85, 0., 0.], [0., -1.85, 0.]])
    expected = molecule_operations(a)
    assert len(expected.perm) == 8
    # Disjoint balls still identify every site. Exclude near-central and
    # near-collinear frames before normalising either spanning vector.
    loose = molecule_operations(a, symprec=1.)
    assert set(map(tuple, loose.perm)) == set(map(tuple, expected.perm))
    x = a.positions - a.positions.mean(0)
    for q, p in zip(loose.rotations, loose.perm):
        np.testing.assert_allclose(x @ q.T, x[p], atol=1.e-12)
    assert molecule_operations(a, symprec=1.1) is None  # overlapping tolerance balls


def test_molecular_inputs_and_tolerance():
    a = molecule("CH4")
    a.positions[1:] += 1.e-4 * np.random.default_rng(8).normal(size=(4, 3))
    assert molecule_operations(a) is None
    ops = molecule_operations(a, symprec=.001)
    assert len(ops.perm) == 24
    x = a.positions - a.positions.mean(0)
    for q, p in zip(ops.rotations, ops.perm):
        assert np.linalg.norm(x @ q.T - x[p], axis=1).max() <= .001
    a = molecule("CH4")
    a.set_array("site_value", np.arange(5))
    assert molecule_operations(a) is None
    a.arrays["site_value"][1:] = [1, 1, 2, 2]
    ops = molecule_operations(a)
    for p in ops.perm:
        np.testing.assert_array_equal(a.arrays["site_value"][p], a.arrays["site_value"])
    a.positions[2] = a.positions[1]
    assert molecule_operations(a) is None
    assert molecule_operations(Atoms("He")) is None


@pytest.mark.parametrize("case", ["field", "polar", "subset", "fixed", "asymmetric", "site_values"])
def test_molecular_fallback(case):
    atoms = molecule("CH4")
    model = MorsePairs(r0=1.1)
    indices = None
    if case == "field":
        atoms.info["external_field"] = [0., 1.e-10, 0.]
    elif case == "polar":
        model.is_polar = True
    elif case == "subset":
        indices = [2]
    elif case == "fixed":
        atoms.set_constraint(FixAtoms(indices=[0]))
    elif case == "asymmetric":
        atoms.positions += np.random.default_rng(4).normal(size=(5, 3)) * .001
    else:
        atoms.set_array("tag", np.arange(len(atoms)))
    ref = Vibrations(model).run(atoms, indices=indices)
    out, stats = Vibrations(model, symmetry=True).run(atoms, indices=indices, return_stats=True)
    assert not stats.rebuilt
    np.testing.assert_array_equal(out.to_ase().get_hessian_2d(), ref.to_ase().get_hessian_2d())


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_methane_on_native_model(variant_cases, precision):
    model = load(variant_cases("residual")[0][0], device="cpu", precision=precision, radial="exact")
    atoms = molecule("CH4")
    ref = Vibrations(model, nfree=4).run(atoms).to_ase().get_hessian_2d()
    out, stats = Vibrations(model, nfree=4, symmetry=True).run(atoms, return_stats=True)
    assert stats.evaluations == 7 and stats.rebuilt == 54
    factor = 1.e-10 if precision == "fp64" else 2.e-4
    np.testing.assert_allclose(out.to_ase().get_hessian_2d(), ref, atol=factor * np.abs(ref).max(), rtol=0)


def test_molecule_stencil_cache(tmp_path):
    atoms, model = molecule("H2O"), MorsePairs(r0=1.1)
    reduced = Vibrations(model, nfree=4, symmetry=True)
    full = Vibrations(model, nfree=4)
    first, a = reduced.run(atoms, checkpoint_dir=tmp_path, return_stats=True)
    second, b = full.run(atoms, checkpoint_dir=tmp_path, return_stats=True)
    last, c = reduced.run(atoms, checkpoint_dir=tmp_path, return_stats=True)
    assert a.evaluations == 19 and b.evaluations == 18 and c.evaluations == 0
    for run in (first, last):
        np.testing.assert_allclose(run.to_ase().get_hessian_2d(), second.to_ase().get_hessian_2d(), atol=1.e-10)
