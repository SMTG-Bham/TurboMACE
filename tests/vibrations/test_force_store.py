"""Force replay remains exact when bounded host storage spills to disk."""

import numpy as np
import pytest

from support.vibration_helpers import HarmonicModel, molecule
from turbomace._displacement_store import ForceStore, geometry_key, stored_force_calculator
from turbomace.vibrations import Vibrations


@pytest.mark.parametrize("persistent", [False, True])
def test_force_store_bounds_memory_and_replays_spilled_records(tmp_path, persistent):
    model = HarmonicModel()
    # Each two-atom force array takes 48 bytes. Only one record fits in memory.
    store = ForceStore(tmp_path, persistent=persistent, memory_budget=48)
    records = []
    for index in range(5):
        atoms = molecule()
        atoms.positions += index * 0.1
        energy, forces = model.evaluate(atoms)
        records.append((atoms, energy, forces.copy()))
        store.put(atoms, energy, forces)
        forces[:] = 123.0
        assert store._resident_bytes <= 48
    files = list(store.directory.glob("*.npz"))
    assert len(files) == (5 if persistent else 4)
    for atoms, energy, forces in reversed(records):
        actual_energy, actual_forces = store.get(atoms)
        assert actual_energy == energy
        np.testing.assert_array_equal(actual_forces, forces)
        actual_forces[:] = 456.0
        np.testing.assert_array_equal(store.get(atoms)[1], forces)
        assert store._resident_bytes <= 48


def test_force_record_larger_than_budget_is_written_without_resident_copy(tmp_path):
    atoms = molecule()
    energy, forces = HarmonicModel().evaluate(atoms)
    store = ForceStore(tmp_path, memory_budget=1)
    store.put(atoms, energy, forces)
    assert store._resident_bytes == 0
    assert len(list(store.directory.glob("*.npz"))) == 1
    np.testing.assert_array_equal(store.get(atoms)[1], forces)


def test_overwriting_an_evicted_record_does_not_replay_stale_forces(tmp_path):
    first, second = molecule(), molecule()
    second.positions += 0.3
    model = HarmonicModel()
    store = ForceStore(tmp_path, memory_budget=48)
    for atoms in (first, second):
        store.put(atoms, *model.evaluate(atoms))
    # The first entry is now on disk. Replace it, then evict the replacement too.
    store.put(first, 4.0, np.ones((len(first), 3)))
    store.put(second, *model.evaluate(second))
    energy, forces = store.get(first)
    assert energy == 4.0
    np.testing.assert_array_equal(forces, 1)
    assert store._resident_bytes <= 48


def test_replay_calculator_validates_features_and_returns_raw_force_copies(tmp_path):
    atoms = molecule()
    atoms.info["total_charge"] = 0.0
    energy, forces = HarmonicModel().evaluate(atoms)
    store = ForceStore(tmp_path, memory_budget=1)
    store.put(atoms, energy, forces)
    atoms.calc = stored_force_calculator(store)
    actual = atoms.get_forces()
    np.testing.assert_array_equal(actual, forces)
    actual[:] = 0
    np.testing.assert_array_equal(atoms.get_forces(), forces)
    atoms.info["total_charge"] = 1.0
    with pytest.raises(RuntimeError, match="missing or mismatched"):
        atoms.get_forces()


def test_result_remains_usable_after_spill_storage_cleanup(tmp_path, monkeypatch):
    from turbomace import _displacement_store

    stores = []

    class TinyStore(ForceStore):
        def __init__(self, directory, **kwargs):
            super().__init__(directory, memory_budget=48, **kwargs)
            self.spilled = 0
            stores.append(self)

        def _persist(self, *args):
            self.spilled += 1
            return super()._persist(*args)

    monkeypatch.setattr(_displacement_store, "ForceStore", TinyStore)
    atoms = molecule()
    model = HarmonicModel()
    result = Vibrations(model, max_batch=4).run(atoms)
    assert stores and stores[0].spilled > 0
    assert stores[0]._resident_bytes <= 48
    assert not stores[0].directory.exists()
    np.testing.assert_allclose(result.to_ase().get_hessian_2d(), model.hessian(atoms), atol=2e-12)
    assert np.isfinite(result.get_energies()).all()


def test_force_store_does_not_accept_a_record_with_wrong_geometry_key(tmp_path):
    atoms = molecule()
    store = ForceStore(tmp_path, memory_budget=1)
    key = geometry_key(atoms)
    np.savez(store.directory / f"{key}.npz", key="unrelated", energy=0.0, forces=np.zeros((2, 3)))
    assert store.get(atoms) is None
