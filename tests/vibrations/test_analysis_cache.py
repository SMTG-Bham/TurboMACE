"""ASE analysis consumes bounded force records without another displacement run."""

import gc
import weakref

import numpy as np
import pytest
from ase.phonons import Phonons as ASEPhonons
from ase.utils.filecache import MultiFileJSONCache
from ase.vibrations import Vibrations as ASEVibrations

from support.vibration_helpers import (
    HarmonicModel, PotentialCalculator, SpringLatticeModel, lattice_cell, molecule,
)
from turbomace._displacement_store import ASEForceCache, ForceStore, geometry_key
from turbomace.phonons import Phonons
from turbomace.vibrations import Vibrations


@pytest.mark.parametrize("memory_budget", [1, 64 << 20], ids=["spilled", "resident"])
def test_frederiksen_read_is_repeatable_and_preserves_raw_forces(tmp_path, memory_budget):
    class DriftingSprings(SpringLatticeModel):
        def evaluate(self, atoms):
            energy, forces = super().evaluate(atoms)
            # Frederiksen must modify its input arrays to remove this net force.
            return energy, forces + [0.2, -0.1, 0.3]

    model = DriftingSprings()
    atoms = lattice_cell(model)
    store = ForceStore(tmp_path / "store", memory_budget=memory_budget)
    entries, original = {}, {}

    class RecordingPhonons(ASEPhonons):
        def calculate(self, image, displacement):
            result = super().calculate(image, displacement)
            key = geometry_key(image)
            store.put(image, model.evaluate(image)[0], result["forces"], key=key)
            entries[displacement.name] = (key, len(image))
            original[key] = result["forces"].copy()
            return result

    reference = RecordingPhonons(atoms, PotentialCalculator(model), supercell=(2, 2, 2),
                                 name=str(tmp_path / "ase"))
    reference.run()
    reference.read(method="Frederiksen", symmetrize=3, acoustic=True)
    get_constants = getattr(reference, "get_force_constants", None)
    if get_constants is None:
        get_constants = reference.get_force_constant
    expected = get_constants().copy()
    reference.cache = ASEForceCache(store, entries, store.directory)
    for _ in range(2):
        reference.read(method="Frederiksen", symmetrize=3, acoustic=True)
        np.testing.assert_array_equal(get_constants(), expected)
        for key, raw in original.items():
            np.testing.assert_array_equal(store.get_by_key(key, len(raw))[1], raw)


@pytest.mark.parametrize("invalid_record", ["missing", "wrong_size"])
def test_analysis_cache_rejects_missing_or_mismatched_record(tmp_path, invalid_record):
    atoms = molecule()
    store = ForceStore(tmp_path)
    key = geometry_key(atoms)
    if invalid_record == "wrong_size":
        store.put(atoms, *HarmonicModel().evaluate(atoms))
    natoms = len(atoms) + (invalid_record == "wrong_size")
    cache = ASEForceCache(store, {"eq": (key, natoms)}, store.directory)
    with pytest.raises(RuntimeError, match="missing or mismatched displacement force record"):
        cache["eq"]


def test_phonon_result_releases_spilled_store_before_bands_and_dos(monkeypatch):
    from turbomace import _displacement_store

    model = SpringLatticeModel()
    atoms = lattice_cell(model)
    config = Phonons(model, supercell=(2, 2, 2), max_batch=3)
    expected = config.run(atoms)
    stores, directories, writes = [], [], []

    class TinyStore(ForceStore):
        def __init__(self, directory, **kwargs):
            super().__init__(directory, memory_budget=1, **kwargs)
            stores.append(weakref.ref(self))
            directories.append(self.directory)

        def _persist(self, *args):
            writes.append(1)
            return super()._persist(*args)

    monkeypatch.setattr(_displacement_store, "ForceStore", TinyStore)
    actual = config.run(atoms)
    gc.collect()
    assert writes and stores and all(reference() is None for reference in stores)
    assert all(not directory.exists() for directory in directories)
    assert actual._analysis.cache == {}
    qpoints = [[0.13, 0.21, 0.07], [0.31, -0.17, 0.22]]
    np.testing.assert_array_equal(actual.band_structure(qpoints), expected.band_structure(qpoints))
    actual_dos, expected_dos = actual.get_dos(kpts=(2, 2, 2)), expected.get_dos(kpts=(2, 2, 2))
    np.testing.assert_array_equal(actual_dos.get_energies(), expected_dos.get_energies())
    np.testing.assert_array_equal(actual_dos.get_weights(), expected_dos.get_weights())


@pytest.mark.parametrize("kind", [Vibrations, Phonons])
def test_duplicate_inputs_need_no_ase_displacement_run_or_json_writes(monkeypatch, kind):
    def unexpected(*args, **kwargs):
        pytest.fail("ASE displacement execution or per-displacement JSON write was requested")

    monkeypatch.setattr(ASEVibrations, "run", unexpected)
    monkeypatch.setattr(ASEPhonons, "run", unexpected)
    monkeypatch.setattr(MultiFileJSONCache, "lock", unexpected)
    if kind is Vibrations:
        model, atoms, options, expected_evaluations = HarmonicModel(), molecule(), {}, 13
    else:
        model = SpringLatticeModel()
        atoms, options, expected_evaluations = lattice_cell(model), {"supercell": (2, 2, 2)}, 8
    results, stats = kind(model, max_batch=3, **options).run(
        [atoms, atoms.copy()], return_stats=True
    )
    assert len(results) == 2 and all(not result.failed for result in results)
    assert stats.evaluations == model.evaluations == expected_evaluations
    assert results[0].energy == results[1].energy
    if kind is Vibrations:
        for result in results:
            np.testing.assert_allclose(result.to_ase().get_hessian_2d(), model.hessian(atoms), atol=2e-12)
    else:
        np.testing.assert_array_equal(results[0].get_force_constants(), results[1].get_force_constants())
        assert np.any(results[0].get_force_constants())
