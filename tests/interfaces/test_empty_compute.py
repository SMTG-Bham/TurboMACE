"""Zero structures are independent of graph size and backend availability."""
import numpy as np
import pytest
from ase import Atoms

from turbomace import TurboMACE, load


def check(result, **shapes):
    assert result.keys() == shapes.keys()
    for field, shape in shapes.items():
        assert result[field].shape == shape, field
        assert result[field].dtype == np.float64


def test_empty_iterables_preserve_the_next_batch(variant_cases, monkeypatch):
    program, _ = variant_cases()[0]
    model = load(program)
    frames = [Atoms("CO", positions=[[0., 0., 0.], [1.13, 0., 0.]])]
    before = model.compute(frames, node_energy=True)
    with monkeypatch.context() as patch:
        patch.setattr("turbomace.neighbors.build_graph",
                      lambda *a, **kw: pytest.fail("zero systems should skip the neighbour search"))
        check(model.compute([]), energy=(0,), forces=(0, 3), stress=(0, 3, 3))
        check(model.compute((), forces=False, node_energy=True), energy=(0,), stress=(0, 3, 3), node_energy=(0,))
        check(model.compute(iter(()), forces=False, stress=False), energy=(0,))
        check(model.compute([], atom_virial=True, stress=False), energy=(0,), forces=(0, 3), atom_virial=(0, 3, 3))
        with pytest.raises(ValueError, match="one structure"):
            model.compute([], skin=.5)
        with pytest.raises(ValueError, match="polar model"):
            model.compute([], response=True)
    one = model.compute([Atoms()], node_energy=True)
    check(one, energy=(1,), forces=(0, 3), stress=(1, 3, 3), node_energy=(0,))
    after = model.compute(frames, node_energy=True)
    for field, value in before.items():
        np.testing.assert_array_equal(after[field], value)


@pytest.fixture
def shell():
    # No engine, accelerator, embedding tables or long-range library should be touched.
    model = object.__new__(TurboMACE)
    model.is_cuda = False
    return model


def test_empty_device_budgets_and_output_guards(shell):
    shell.is_cuda = True
    with pytest.raises(ValueError, match="max_atoms"):
        shell.compute([], max_atoms=0)
    check(shell.compute([], max_atoms=1), energy=(0,), forces=(0, 3), stress=(0, 3, 3))
    shell.is_cuda = False
    shell.is_metal = True
    check(shell.compute([], forces=False, stress=False), energy=(0,))
    shell._result_pending = True
    with pytest.raises(RuntimeError, match="pending"):
        shell.compute([])


@pytest.mark.parametrize("spin_width", [0, 2, 8])
def test_empty_polar_response(shell, spin_width):
    shell.is_polar = True
    shell._spin_id = 0 if spin_width else None
    shell._spin_width = spin_width
    spins = dict(spins=(0,), spin_charge_density=(0, 2, spin_width // 2)) if spin_width else {}
    check(shell.compute([], response=True, forces=False, stress=False), energy=(0,), charges=(0,),
          dipoles=(0, 3), dipole=(0, 3), becs=(0, 3, 3), polarization=(0, 3),
          polarizability=(0, 3, 3), susceptibility=(0, 3, 3), **spins)
    with pytest.raises(ValueError, match="polar"):
        shell.compute([], atom_virial=True)


def test_empty_field_dipole_requires_derivatives(shell):
    shell.is_field = True
    check(shell.compute([], forces=False, stress=False), energy=(0,))
    check(shell.compute([], forces=False), energy=(0,), stress=(0, 3, 3), dipole=(0, 3))
    check(shell.compute([], forces=False, stress=False, response=True), energy=(0,), dipole=(0, 3),
          becs=(0, 3, 3), polarization=(0, 3), polarizability=(0, 3, 3), susceptibility=(0, 3, 3))


def test_empty_latent_ewald(shell):
    shell.is_les = True
    check(shell.compute([], forces=False, stress=False), energy=(0,), latent_charges=(0,), les_energy=(0,))
    check(shell.compute([], node_energy=True), energy=(0,), latent_charges=(0,), les_energy=(0,),
          node_energy=(0,), les_node_energy=(0,), forces=(0, 3), stress=(0, 3, 3))
    with pytest.raises(ValueError, match="MACELES"):
        shell.compute([], atom_virial=True)
