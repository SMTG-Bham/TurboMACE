"""Stress of cells with an open axis: ``virial / V_cell`` for any cell spanning a positive volume."""

import numpy as np
import pytest
from ase.build import fcc111, molecule

from turbomace import load
from turbomace._stress import stress_volume, stress_volumes
from turbomace._testing import make_model
from turbomace.ase import TurboMACECalculator
from turbomace.export.mace_export import export_model


@pytest.fixture(scope="module")
def tm():
    return load(export_model(make_model()), radial="exact")


def _slab():
    a = fcc111("Al", size=(2, 2, 3), vacuum=6.0)
    a.numbers[:] = 6
    a.numbers[::3] = 8
    a.rattle(0.05, seed=1)
    a.pbc = [True, True, False]
    return a


def _box():
    a = molecule("CH3OH")
    a.cell = np.diag([9.0, 10.0, 11.0])
    a.center()
    a.pbc = False
    return a


def _strained_energy(tm, atoms, i, j, eps):
    f = np.eye(3)
    f[i, j] += eps / 2
    f[j, i] += eps / 2
    a = atoms.copy()
    a.set_cell(atoms.cell.array @ f.T, scale_atoms=True)
    return tm.compute(a, forces=False, stress=False)["energy"]


@pytest.mark.parametrize("make", [_slab, _box], ids=["slab", "molecule_in_box"])
def test_stress_is_the_strain_derivative_over_the_cell_volume(tm, make):
    atoms = make()
    stress = tm.compute(atoms)["stress"]
    vol = atoms.get_volume()
    assert np.abs(stress).max() > 1e-4
    h = 1e-5
    for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
        fd = (_strained_energy(tm, atoms, i, j, h) - _strained_energy(tm, atoms, i, j, -h)) / (2 * h)
        assert abs(fd / vol - stress[i, j]) < 1e-8, (i, j)


def test_slab_stress_is_invariant_under_a_rigid_shift(tm):
    atoms = _slab()
    shifted = atoms.copy()
    shifted.positions[:, 2] += 3.0
    shifted.positions[:, 0] += 0.7
    np.testing.assert_allclose(tm.compute(shifted)["stress"], tm.compute(atoms)["stress"], rtol=0, atol=1e-12)


def test_singular_cell_has_zero_stress(tm):
    atoms = _box()
    atoms.cell = np.zeros((3, 3))
    assert not tm.compute(atoms)["stress"].any()


def test_stresses_of_a_batch_are_those_of_its_structures(tm):
    """A batch takes the volumes of all structures at once: the same numbers, zero where the cell has no volume."""
    flat = _box()
    flat.cell = np.zeros((3, 3))
    crystal = _slab()
    crystal.pbc = True
    atoms = [_slab(), flat, _box(), crystal]
    batch = tm.compute(atoms)["stress"]
    assert not batch[1].any()
    for a, s in zip(atoms, batch):
        np.testing.assert_allclose(s, tm.compute(a)["stress"], rtol=0, atol=1e-12)
    rng = np.random.default_rng(0)
    cells = rng.normal(size=(200, 3, 3)) * 10.0 ** rng.integers(-5, 3, size=(200, 1, 1))
    cells[3], cells[7, 0, 0] = 0.0, np.nan
    pbcs = rng.random((200, 3)) < 0.7
    for polar in (False, True):
        one = [stress_volume(c, p, polar) for c, p in zip(cells, pbcs)]
        np.testing.assert_array_equal(stress_volumes(cells, pbcs, polar), one)
    cell = np.eye(3)
    assert stress_volume(cell, True) == 1.0
    cell[2, 2] = 2.0  # changed in place, as an optimizer does
    assert stress_volume(cell, True) == 2.0


def test_ase_calculator_returns_the_open_axis_stress(tm):
    atoms = _slab()
    atoms.calc = TurboMACECalculator(tm)
    ref = tm.compute(atoms)["stress"]
    s = atoms.get_stress(voigt=False)
    np.testing.assert_allclose(s, ref, rtol=0, atol=1e-14)
    stresses = atoms.get_stresses()
    np.testing.assert_allclose(stresses.sum(0), atoms.get_stress(), rtol=0, atol=1e-12)


def test_torchsim_returns_the_open_axis_stress(tm):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    from types import SimpleNamespace

    from turbomace.torchsim import TorchSimModel

    ats = [_slab(), _box()]
    state = SimpleNamespace(
        positions=torch.tensor(np.concatenate([a.positions for a in ats])),
        row_vector_cell=torch.tensor(np.stack([a.cell.array for a in ats])),
        pbc=torch.tensor(np.stack([a.pbc for a in ats])),
        atomic_numbers=torch.tensor(np.concatenate([a.numbers for a in ats])),
        system_idx=torch.tensor(np.repeat(np.arange(len(ats)), [len(a) for a in ats])))
    out = TorchSimModel(tm, skin=0.5)(state)
    ref = tm.compute(ats)["stress"]
    np.testing.assert_allclose(out["stress"].numpy(), ref, rtol=0, atol=1e-12)


def test_masked_slab_relaxes_its_in_plane_cell(tm):
    from turbomace.relax import ExpCell, Relaxation

    atoms = _slab()
    atoms.set_cell(atoms.cell.array * [[1.03], [1.03], [1.0]], scale_atoms=True)
    before = tm.compute(atoms)["stress"]
    res = Relaxation(tm, cell=ExpCell(mask=[1, 1, 0, 0, 0, 1])).run([atoms], fmax=1e-3, steps=600)[0]
    assert res.converged
    out = res.atoms
    s = tm.compute(out)["stress"]
    # the cell rows carry -dE/dL over the atom count: the in-plane virial per atom is below fmax
    assert np.abs(s[[0, 1, 0], [0, 1, 1]]).max() * out.get_volume() / len(out) < 1e-3
    assert np.abs(before[[0, 1, 0], [0, 1, 1]]).max() * atoms.get_volume() / len(atoms) > 1e-2
    np.testing.assert_allclose(out.cell.array[2], atoms.cell.array[2], rtol=0, atol=1e-12)
    assert not np.allclose(out.cell.array[:2], atoms.cell.array[:2])


@pytest.mark.parametrize("kwargs, match", [
    (dict(), "needs a mask"),
    (dict(mask=[1, 1, 1, 0, 0, 1]), "needs a mask"),
    (dict(mask=[1, 1, 0, 0, 0, 1], pressure=0.01), "pressure=0"),
    (dict(mask=[1, 1, 0, 0, 0, 1], hydrostatic_strain=True), "pressure=0"),
])
def test_variable_cell_on_a_slab_needs_the_open_axis_masked(kwargs, match):
    from turbomace.relax import ExpCell

    with pytest.raises(ValueError, match=match):
        ExpCell(**kwargs).check_structure(0, [True, True, False], _slab().cell.array)
    ExpCell().check_structure(0, [True, True, True])
    with pytest.raises(ValueError, match="at least one periodic"):
        ExpCell(mask=[1, 1, 0, 0, 0, 1]).check_structure(0, [False, False, False])


def test_open_axis_must_be_a_cartesian_axis():
    from turbomace.relax import ExpCell

    cell = _slab().cell.array.copy()
    cell[2, 0] = 1.0  # tilted open vector
    with pytest.raises(ValueError, match="Cartesian axis z"):
        ExpCell(mask=[1, 1, 0, 0, 0, 1]).check_structure(0, [True, True, False], cell)


def test_dsf_electrostatics_slab_stress_is_the_strain_derivative():
    """Fixed-charge DSF electrostatics on a slab: the stress over the cell volume matches finite differences."""
    from turbomace.electrostatics import Electrostatics

    atoms = _slab()
    q = np.random.default_rng(0).normal(size=len(atoms))
    atoms.set_initial_charges(q - q.mean())
    el = Electrostatics("dsf", cutoff=8.0, alpha=0.2)
    stress = el.compute(atoms)["stress"]
    assert np.abs(stress).max() > 1e-3
    vol, h = atoms.get_volume(), 1e-5
    for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2)):
        def energy(eps):
            f = np.eye(3)
            f[i, j] += eps / 2
            f[j, i] += eps / 2
            a = atoms.copy()
            a.set_cell(atoms.cell.array @ f.T, scale_atoms=True)
            return el.compute(a, forces=False, stress=False)["energy"]

        assert abs((energy(h) - energy(-h)) / (2 * h) / vol - stress[i, j]) < 1e-9, (i, j)
