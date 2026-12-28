"""Finite-displacement accuracy, ASE interoperability and independent run state."""

import inspect

import numpy as np
import pytest
from ase import Atoms, units
from ase.build import molecule as ase_molecule
from ase.constraints import FixAtoms, FixBondLength
from ase.phonons import Phonons as ASEPhonons
from ase.spectrum.dosdata import RawDOSData
from ase.thermochemistry import CrystalThermo, HarmonicThermo, IdealGasThermo
from ase.vibrations import Vibrations as ASEVibrations

from support.vibration_helpers import (
    HarmonicModel, PotentialCalculator, SpringLatticeModel, lattice_cell, molecule,
)
from turbomace.phonons import Phonons
from turbomace.vibrations import Vibrations


ENERGY_FACTOR = units._hbar * 1e10 / np.sqrt(units._e * units._amu)


def ase_vibrations(atoms, model, name, *, delta=0.01, nfree=2, indices=None):
    copied = atoms.copy()
    copied.calc = PotentialCalculator(model)
    reference = ASEVibrations(copied, indices=indices, name=str(name), delta=delta, nfree=nfree)
    reference.run()
    return reference.get_vibrations()


def ase_phonons(atoms, model, name, supercell):
    reference = ASEPhonons(atoms.copy(), PotentialCalculator(model),
                           name=str(name), supercell=supercell, delta=0.01)
    reference.run()
    reference.read(method="Frederiksen", symmetrize=3, acoustic=True)
    return reference


def test_analytic_hessian_masses_modes_and_ase_parity(tmp_path):
    nfree = 2
    atoms = molecule()
    original = atoms.copy()
    model = HarmonicModel()
    result, stats = Vibrations(model, nfree=nfree, max_batch=4).run(atoms, return_stats=True)
    expected = ase_vibrations(atoms, model, tmp_path / "reference", nfree=nfree)
    assert not result.failed
    assert result.energy == pytest.approx(model.evaluate(atoms)[0])
    np.testing.assert_allclose(result.to_ase().get_hessian_2d(), model.hessian(atoms), atol=2e-12)
    expected_squared = np.sort(np.tile(model.stiffness, len(atoms)) / np.repeat(atoms.get_masses(), 3))
    np.testing.assert_allclose(result.get_energies()**2 / ENERGY_FACTOR**2, expected_squared, atol=2e-12)
    np.testing.assert_allclose(result.get_energies(), expected.get_energies(), atol=2e-13)
    np.testing.assert_allclose(result.get_frequencies(), result.get_energies() / units.invcm)
    modes = result.get_modes()
    assert modes.shape == (6, 2, 3)
    weighted = modes.reshape(6, 6) * np.sqrt(np.repeat(atoms.get_masses(), 3))
    np.testing.assert_allclose(weighted @ weighted.T, np.eye(6), atol=2e-12)
    assert stats.evaluations == 1 + 3 * len(atoms) * nfree
    assert stats.batches == len(model.calls)
    assert max(map(len, model.calls)) <= 4 and any(len(batch) > 1 for batch in model.calls)
    assert result.atoms is not atoms and atoms.calc is None
    np.testing.assert_array_equal(atoms.positions, original.positions)
    np.testing.assert_array_equal(atoms.get_masses(), original.get_masses())


def test_four_point_stencil_removes_quartic_central_difference_error():
    atoms = molecule()
    model = HarmonicModel(quartic=3.0)
    expected = model.hessian(atoms)
    coarse = Vibrations(model, delta=0.04, nfree=2).run(atoms).to_ase().get_hessian_2d()
    fine = Vibrations(model, delta=0.02, nfree=2).run(atoms).to_ase().get_hessian_2d()
    fourth = Vibrations(model, delta=0.04, nfree=4).run(atoms).to_ase().get_hessian_2d()
    np.testing.assert_allclose(np.diag(coarse - expected), 3.0 * 0.04**2, atol=2e-12)
    np.testing.assert_allclose(coarse - expected, 4 * (fine - expected), atol=2e-12)
    np.testing.assert_allclose(fourth, expected, atol=2e-12)


def test_selected_atoms_keep_frozen_environment_and_isotope_masses(tmp_path):
    atoms = molecule()
    atoms.set_constraint(FixAtoms(indices=[0]))
    result = Vibrations(HarmonicModel()).run(atoms)
    reference = ase_vibrations(atoms, HarmonicModel(), tmp_path / "selected", indices=[1])
    np.testing.assert_allclose(result.get_energies(), reference.get_energies(), atol=2e-13)
    assert result.get_modes().shape == (3, 1, 3)
    full_modes = result.get_modes(all_atoms=True)
    assert full_modes.shape == (3, 2, 3)
    np.testing.assert_array_equal(full_modes[:, 0], 0)
    assert len(atoms.constraints) == 1
    with pytest.raises(ValueError, match="fixed|constraint"):
        Vibrations(HarmonicModel()).run(atoms, indices=[0])


def test_imaginary_and_zero_modes_are_preserved():
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    result = Vibrations(HarmonicModel(stiffness=(-2.0, 0.0, 3.0))).run(atoms)
    energies = result.get_energies()
    assert len(energies) == 3 and energies[0].imag > 0 and energies[0].real == 0
    assert energies[1] == 0 and energies[2].real > 0
    with pytest.raises(ValueError, match="(?i)imaginary"):
        HarmonicThermo(vib_energies=energies)


def test_ase_molecular_thermochemistry_accepts_result_values():
    atoms = ase_molecule("H2O")
    result = Vibrations(HarmonicModel()).run(atoms)
    hessian = HarmonicModel().hessian(atoms)
    squared = np.linalg.eigvalsh(hessian / np.sqrt(
        np.repeat(atoms.get_masses(), 3)[:, None] * np.repeat(atoms.get_masses(), 3)[None, :]
    ))
    energies = ENERGY_FACTOR * np.sqrt(squared)
    actual = HarmonicThermo(result.get_energies(), potentialenergy=result.energy)
    expected = HarmonicThermo(energies, potentialenergy=result.energy)
    assert actual.get_helmholtz_energy(300, verbose=False) == pytest.approx(
        expected.get_helmholtz_energy(300, verbose=False), abs=2e-12
    )
    arguments = dict(potentialenergy=result.energy, atoms=result.atoms,
                     geometry="nonlinear", symmetrynumber=2, spin=0)
    actual = IdealGasThermo(vib_energies=result.get_energies(), **arguments)
    expected = IdealGasThermo(vib_energies=energies, **arguments)
    assert actual.get_gibbs_energy(300, 101325, verbose=False) == pytest.approx(
        expected.get_gibbs_energy(300, 101325, verbose=False), abs=2e-12
    )


@pytest.mark.parametrize("repeat", [(2, 2, 2), (3, 3, 3)])
def test_periodic_springs_match_analytic_off_grid_dispersion(repeat):
    model = SpringLatticeModel()
    atoms = lattice_cell(model)
    result = Phonons(model, supercell=repeat, max_batch=3).run(atoms)
    qpoints = np.array([[0.0, 0.0, 0.0], [0.13, 0.21, 0.07], [0.31, -0.17, 0.22]])
    squared = 4 * model.stiffness * np.sin(np.pi * qpoints)**2
    expected = ENERGY_FACTOR * np.sqrt(squared.sum(axis=1) / atoms.get_masses()[0])
    actual = result.band_structure(qpoints)
    np.testing.assert_allclose(actual, np.repeat(expected[:, None], 3, axis=1), atol=3e-9)
    np.testing.assert_allclose(actual, result.band_structure(-qpoints), atol=3e-9)
    np.testing.assert_allclose(actual, result.band_structure(qpoints + [1, -1, 0]), atol=3e-9)
    assert result.energy == pytest.approx(-1.25)


def test_phonons_match_ase_for_skew_cell_and_unequal_mass_basis(tmp_path):
    repeat = (3, 2, 2)
    model = SpringLatticeModel(lattice=[[3.0, 0.0, 0.0], [0.4, 3.0, 0.0], [0.1, 0.3, 3.0]])
    atoms = lattice_cell(model, basis=2)
    before = atoms.copy()
    result = Phonons(model, supercell=repeat, max_batch=4).run(atoms)
    reference = ase_phonons(atoms, model, tmp_path / "phonons", repeat)
    qpoints = np.array([[0.13, 0.21, 0.07], [0.31, -0.17, 0.22]])
    np.testing.assert_allclose(result.band_structure(qpoints), reference.band_structure(qpoints), atol=2e-12)
    path = atoms.cell.bandpath(npoints=8)
    band = result.get_band_structure(path)
    np.testing.assert_allclose(band.energies, reference.get_band_structure(path).energies, atol=3e-9)
    np.testing.assert_array_equal(atoms.positions, before.positions)
    np.testing.assert_array_equal(atoms.cell.array, before.cell.array)
    assert atoms.calc is None and not result.failed
    assert result.energy == pytest.approx(-2.5)


@pytest.fixture(scope="module")
def basis_phonons(tmp_path_factory):
    """A two-site spring lattice on a (3, 2, 2) supercell: the native result and ASE's reference."""
    model = SpringLatticeModel()
    atoms = lattice_cell(model, basis=2)
    result = Phonons(model, supercell=(3, 2, 2)).run(atoms)
    reference = ase_phonons(atoms, model, tmp_path_factory.mktemp("phonons") / "reference", (3, 2, 2))
    return model, atoms, result, reference


def test_phonon_dos_and_crystal_thermochemistry_use_input_cell_normalization(basis_phonons):
    model, atoms, result, reference = basis_phonons
    raw = result.get_dos(kpts=(4, 4, 4))
    expected_raw = reference.get_dos(kpts=(4, 4, 4))
    assert raw.get_weights().sum() == pytest.approx(3 * len(atoms))
    np.testing.assert_allclose(raw.get_energies(), expected_raw.get_energies(), atol=2e-12)
    dos = raw.sample_grid(npts=1500, xmin=0.0, width=0.001)
    # ASE 3.23 assigned weight 1 to each q-point mode; newer releases use 1/Nq.
    # Define the physical mode-count normalization independently of that version.
    expected_raw = RawDOSData(expected_raw.get_energies(),
                             np.full(len(expected_raw.get_energies()), 1 / 4**3))
    reference_dos = expected_raw.sample_grid(npts=1500, xmin=0.0, width=0.001)
    actual = CrystalThermo(dos.get_weights(), dos.get_energies(), potentialenergy=result.energy)
    expected = CrystalThermo(reference_dos.get_weights(), reference_dos.get_energies(),
                             potentialenergy=model.evaluate(atoms)[0])
    assert actual.get_helmholtz_energy(300, verbose=False) == pytest.approx(
        expected.get_helmholtz_energy(300, verbose=False), abs=2e-12
    )


def test_partial_phonon_dos_partitions_total_with_the_same_mesh_normalization(basis_phonons):
    _, atoms, result, reference = basis_phonons
    empty_projection = reference.get_dos(kpts=(1, 1, 1), indices=[])
    supports_projection = np.all(empty_projection.get_weights() == 0)
    for mesh in ((2, 2, 2), (4, 2, 2)):
        total = result.get_dos(kpts=mesh)
        expected_total = reference.get_dos(kpts=mesh)
        np.testing.assert_allclose(total.get_weights(), 1 / np.prod(mesh), atol=2e-12)
        assert total.get_weights().sum() == pytest.approx(3 * len(atoms))
        together = result.get_projected_dos([[0], [1], [], [True, True]], kpts=mesh)
        np.testing.assert_array_equal(together[2].get_weights(), 0.)
        np.testing.assert_allclose(together[3].get_weights(), total.get_weights(), atol=2.e-12)
        scale = (3 * len(atoms)) / expected_total.get_weights().sum()
        projections = []
        for index in (0, 1):
            partial = result.get_dos(kpts=mesh, indices=[index])
            np.testing.assert_allclose(partial.get_energies(), total.get_energies(), atol=2e-12)
            np.testing.assert_allclose(together[index].get_weights(), partial.get_weights(), atol=2.e-12)
            if supports_projection:
                expected_partial = reference.get_dos(kpts=mesh, indices=[index])
                expected = expected_partial.get_weights() * scale
            else:
                from ase.dft.kpoints import monkhorst_pack

                _, displacements = reference.band_structure(monkhorst_pack(mesh), modes=True, verbose=False)
                squared = np.linalg.norm(displacements, axis=-1)**2
                expected = (squared[..., index] / squared.sum(axis=-1)).ravel() / np.prod(mesh)
            np.testing.assert_allclose(partial.get_weights(), expected, atol=2.e-12)
            projections.append(partial.get_weights())
        np.testing.assert_allclose(sum(projections), total.get_weights(), atol=2e-12)


def test_force_constant_layout_and_acoustic_sum_rule(basis_phonons):
    _, atoms, result, _ = basis_phonons
    constants = result.get_force_constants()
    assert constants.shape == (12, 6, 6)
    translations = np.tile(np.eye(3), (len(atoms), 1))
    np.testing.assert_allclose(constants.sum(axis=0) @ translations, 0, atol=2e-12)
    gamma = constants.sum(axis=0)
    np.testing.assert_allclose(gamma, gamma.T, atol=2e-12)
    inverse_mass = np.repeat(atoms.get_masses()**-0.5, 3)
    eigenvalues = np.linalg.eigvalsh(inverse_mass[:, None] * gamma * inverse_mass)
    energy = result.band_structure([[0, 0, 0]])[0]
    np.testing.assert_allclose(np.sign(energy) * energy**2, ENERGY_FACTOR**2 * eigenvalues, atol=2e-13)
    constants[:] = 0  # Public arrays cannot mutate the stored postprocessing state.
    assert np.any(result.get_force_constants())


def test_mean_image_option_rejects_unsupported_ase_before_loading(monkeypatch):
    class LegacyPhonons:
        def __init__(self, atoms, calc=None, supercell=(1, 1, 1)):
            pytest.fail("unsupported image mode reached ASE construction")

    monkeypatch.setattr("ase.phonons.Phonons", LegacyPhonons)
    monkeypatch.setattr("turbomace.model.as_model", lambda *args: pytest.fail("unexpected model loading"))
    atoms = lattice_cell(SpringLatticeModel())
    with pytest.raises(NotImplementedError, match="use_mean_minimum_images|ASE version"):
        Phonons("missing.tmace", supercell=(2, 2, 2), use_mean_minimum_images=True).run(atoms)


def test_legacy_ase_does_not_receive_new_image_keyword(monkeypatch):
    calls = []

    class LegacyPhonons(ASEPhonons):
        def __init__(self, atoms, calc=None, supercell=(1, 1, 1), delta=0.01,
                     center_refcell=False, name="phonon", comm=None):
            calls.append(True)
            super().__init__(atoms, calc=calc, supercell=supercell, delta=delta,
                             center_refcell=center_refcell, name=name, comm=comm)

    monkeypatch.setattr("ase.phonons.Phonons", LegacyPhonons)
    model = SpringLatticeModel()
    result = Phonons(model, supercell=(2, 2, 2), use_mean_minimum_images=False).run(lattice_cell(model))
    assert calls == [True] and not result.failed


def test_mean_image_option_matches_ase_when_available(tmp_path):
    if "use_mean_minimum_images" not in inspect.signature(ASEPhonons.__init__).parameters:
        pytest.skip("installed ASE does not provide mean-minimum-image phases")
    model = SpringLatticeModel(lattice=[[3, 0, 0], [0.4, 3, 0], [0.1, 0.3, 3]])
    atoms = lattice_cell(model, basis=2)
    result = Phonons(model, supercell=(2, 2, 2), use_mean_minimum_images=True).run(atoms)
    reference = ASEPhonons(atoms.copy(), PotentialCalculator(model), supercell=(2, 2, 2),
                           delta=0.01, use_mean_minimum_images=True, name=str(tmp_path / "images"))
    reference.run()
    reference.read(method="Frederiksen", symmetrize=3, acoustic=True)
    qpoints = np.array([[0.17, 0.29, 0.08], [0.31, -0.19, 0.23]])  # ASE 3.30 needs an array
    np.testing.assert_allclose(result.band_structure(qpoints), reference.band_structure(qpoints), atol=2e-12)


def test_ase_spacegroup_metadata_works_with_temporary_and_persistent_records(tmp_path):
    from ase.spacegroup import crystal

    atoms = crystal("Ar", basis=[(0, 0, 0)], spacegroup=221, cellpar=[3, 3, 3, 90, 90, 90])
    assert "spacegroup" in atoms.info
    model = SpringLatticeModel()
    config = Phonons(model, supercell=(2, 2, 2))
    temporary = config.run(atoms)
    persistent = config.run(atoms, checkpoint_dir=tmp_path / "spacegroup")
    model.calls.clear()
    resumed = config.run(atoms, checkpoint_dir=tmp_path / "spacegroup")
    assert model.calls == []
    qpoints = [[0.17, 0.29, 0.08]]
    np.testing.assert_array_equal(persistent.band_structure(qpoints), temporary.band_structure(qpoints))
    np.testing.assert_array_equal(resumed.band_structure(qpoints), temporary.band_structure(qpoints))


def test_configuration_is_lazy_read_only_and_reusable(monkeypatch):
    model = SpringLatticeModel()
    atoms = lattice_cell(model)
    calls = []

    def load(path):
        calls.append(path)
        return model

    monkeypatch.setattr("turbomace.model.as_model", load)
    config = Phonons("potential.tmace", supercell=(2, 2, 2))
    assert calls == []
    with pytest.raises(AttributeError, match="read-only"):
        config.delta = 0.2
    first, stats = config.run(atoms, return_stats=True)
    first.atoms.positions[:] = 123.0
    second, next_stats = config.run(atoms, return_stats=True)
    assert calls == ["potential.tmace"]
    assert stats is not next_stats and stats.evaluations == next_stats.evaluations
    np.testing.assert_array_equal(second.atoms.positions, atoms.positions)
    assert not np.shares_memory(first.atoms.positions, second.atoms.positions)


def test_list_order_empty_inputs_and_cpu_atom_budget():
    model = HarmonicModel()
    structures = [molecule(), molecule()[:1], molecule()]
    structures[2].positions += 0.4
    result, stats = Vibrations(model, max_batch=3, max_atoms=4).run(iter(structures), return_stats=True)
    assert len(result) == len(structures)
    for atoms, output in zip(structures, result):
        assert output.energy == pytest.approx(model.evaluate(atoms)[0])
        np.testing.assert_array_equal(output.atoms.positions, atoms.positions)
    assert all(sum(batch) <= 4 and len(batch) <= 3 for batch in model.calls)
    assert stats.batch_atoms == [sum(batch) for batch in model.calls]
    assert stats.batch_sizes == list(map(len, model.calls))
    model.calls.clear()
    empty, empty_stats = Vibrations(model).run([], return_stats=True)
    assert empty == [] and empty_stats.evaluations == 0 and model.calls == []


def test_input_features_are_forwarded_and_separate_identical_geometries():
    class FeatureModel(HarmonicModel):
        def evaluate(self, atoms):
            energy, forces = super().evaluate(atoms)
            scale = 1.0 + float(atoms.info["total_charge"])
            return scale * energy, scale * forces

    first, second = molecule(), molecule()
    first.info["total_charge"] = 0.0
    second.info["total_charge"] = 2.0
    result = Vibrations(FeatureModel(), max_batch=4).run([first, second])
    np.testing.assert_allclose(result[1].get_energies(), np.sqrt(3) * result[0].get_energies(), atol=2e-12)
    assert result[1].energy == pytest.approx(3 * result[0].energy)
    assert first.info["total_charge"] == 0.0 and second.info["total_charge"] == 2.0


def test_checkpoint_skips_completed_forces_and_rejects_changed_physics(tmp_path):
    model = HarmonicModel()
    atoms = molecule()
    config = Vibrations(model, max_batch=3)
    first = config.run(atoms, checkpoint_dir=tmp_path / "checkpoint")
    count = model.evaluations
    second, stats = config.run(atoms, checkpoint_dir=tmp_path / "checkpoint", return_stats=True)
    assert model.evaluations == count and stats.evaluations == 0 and stats.cached > 0
    np.testing.assert_allclose(second.get_energies(), first.get_energies(), atol=2e-13)
    with pytest.raises(ValueError, match="checkpoint|fingerprint|mismatch"):
        Vibrations(HarmonicModel(stiffness=(2, 3, 6))).run(atoms, checkpoint_dir=tmp_path / "checkpoint")
    with pytest.raises(ValueError, match="checkpoint|fingerprint|mismatch"):
        Vibrations(model, delta=0.02).run(atoms, checkpoint_dir=tmp_path / "checkpoint")


def test_interrupted_checkpoint_reuses_only_completed_batches(tmp_path):
    model = HarmonicModel()
    config = Vibrations(model, max_batch=3)
    compute = model.compute

    def interrupted(*args, **kwargs):
        if model.calls:
            raise RuntimeError("interrupted after one batch")
        return compute(*args, **kwargs)

    model.compute = interrupted
    with pytest.raises(RuntimeError, match="interrupted after one batch"):
        config.run(molecule(), checkpoint_dir=tmp_path / "partial")
    completed = model.evaluations
    assert 0 < completed < 13
    model.compute = compute
    model.calls.clear()
    result, stats = config.run(molecule(), checkpoint_dir=tmp_path / "partial", return_stats=True)
    assert not result.failed
    assert model.evaluations == 13 - completed
    assert stats.cached == completed


@pytest.mark.parametrize("corruption", ["truncated", "wrong-energy-shape"])
def test_checkpoint_recomputes_malformed_record(tmp_path, corruption):
    model = HarmonicModel()
    config = Vibrations(model, max_batch=3)
    directory = tmp_path / "checkpoint"
    expected = config.run(molecule(), checkpoint_dir=directory)
    path = next((directory / "forces").glob("*.npz"))
    if corruption == "truncated":
        path.write_bytes(b"incomplete force record")
    else:
        with np.load(path, allow_pickle=False) as record:
            key, forces = record["key"], record["forces"]
        np.savez(path, key=key, energy=np.array([1.0, 2.0]), forces=forces)
    model.calls.clear()
    actual, stats = config.run(molecule(), checkpoint_dir=directory, return_stats=True)
    assert stats.evaluations == model.evaluations == 1
    np.testing.assert_allclose(actual.get_energies(), expected.get_energies(), atol=2e-13)


def test_nonfinite_structure_fails_without_losing_other_results():
    model = HarmonicModel()
    model.nan_element = 2
    result = Vibrations(model, max_batch=4).run([molecule(), molecule()[:1]])
    assert result[0].failed and np.isnan(result[0].energy)
    assert not result[1].failed
    with pytest.raises(RuntimeError, match="failed|incomplete"):
        result[0].get_energies()


def test_configuration_recovers_after_unexpected_model_error():
    model = HarmonicModel()
    config = Vibrations(model)
    model.raise_error = True
    with pytest.raises(RuntimeError, match="injected model failure"):
        config.run(molecule())
    model.raise_error = False
    assert not config.run(molecule()).failed


def test_cuda_oom_splits_batches_without_losing_order_or_hessian_columns(monkeypatch):
    import torch

    model = HarmonicModel()
    model.is_cuda, model.device = True, "cuda"
    compute = model.compute
    attempted, released = [], []

    def limited(atoms_list, **kwargs):
        attempted.append(len(atoms_list))
        if len(atoms_list) > 2:
            raise torch.cuda.OutOfMemoryError("injected displacement batch allocation failure")
        return compute(atoms_list, **kwargs)

    monkeypatch.setattr(model, "compute", limited)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: released.append(True))
    first, second = molecule(), molecule()
    second.positions += 0.4
    results, stats = Vibrations(model, max_batch=5, max_atoms=1000).run(
        [first, second], return_stats=True
    )
    assert released and any(size > 2 for size in attempted)
    assert all(size <= 5 for size in attempted)
    assert stats.batches == len(attempted) and stats.evaluations == sum(attempted)
    assert stats.evaluations > model.evaluations == 26
    assert stats.failed == 0
    for atoms, result in zip((first, second), results):
        assert not result.failed
        assert result.energy == pytest.approx(model.evaluate(atoms)[0])
        np.testing.assert_array_equal(result.atoms.positions, atoms.positions)
        np.testing.assert_allclose(result.to_ase().get_hessian_2d(), model.hessian(atoms), atol=2e-12)


def test_single_displacement_cuda_oom_marks_failure_and_next_run_recovers(monkeypatch):
    import torch

    model = HarmonicModel()
    model.is_cuda, model.device = True, "cuda"
    compute = model.compute

    def fail(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("injected single displacement allocation failure")

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(model, "compute", fail)
    calculation = Vibrations(model, max_batch=1, max_atoms=1000)
    failed, stats = calculation.run(molecule(), return_stats=True)
    assert failed.failed and np.isnan(failed.energy) and stats.failed > 0
    with pytest.raises(RuntimeError, match="failed"):
        failed.get_energies()
    monkeypatch.setattr(model, "compute", compute)
    recovered, new_stats = calculation.run(molecule(), return_stats=True)
    assert not recovered.failed and new_stats.failed == 0
    np.testing.assert_allclose(recovered.to_ase().get_hessian_2d(), model.hessian(molecule()), atol=2e-12)


@pytest.mark.parametrize("kind, options", [
    (Vibrations, {"delta": 0}), (Vibrations, {"nfree": 3}), (Vibrations, {"max_batch": 0}),
    (Phonons, {"supercell": (2, 2)}),
])
def test_invalid_options_reject_before_model_loading(monkeypatch, kind, options):
    monkeypatch.setattr("turbomace.model.as_model", lambda *args: pytest.fail("unexpected model loading"))
    with pytest.raises((ValueError, TypeError)):
        kind("missing.tmace", **options)


@pytest.mark.parametrize("options, message", [
    ({"supercell": 2}, "supercell must be three positive integers"),
    ({"supercell": (2, 2, 0)}, "supercell must be three positive integers"),
    ({"supercell": (2, True, 2)}, "supercell must be three positive integers"),
    ({"supercell": (2, 2, 2.0)}, "supercell must be three positive integers"),
    ({"supercell": (2, 2, 2), "symmetrize": -1}, "symmetrize must be a nonnegative integer"),
    ({"supercell": (2, 2, 2), "symmetrize": True}, "symmetrize must be a nonnegative integer"),
    ({"supercell": (2, 2, 2), "acoustic": 1}, "acoustic and use_mean_minimum_images must be booleans"),
    ({"supercell": (2, 2, 2), "use_mean_minimum_images": "yes"}, "acoustic and use_mean_minimum_images must be"),
    ({"supercell": (2, 2, 2), "symmetry": 1}, "symmetry must be a boolean"),
    ({"supercell": (2, 2, 2), "symprec": 0.0}, "symprec must be positive and finite"),
    ({"supercell": (2, 2, 2), "symprec": np.nan}, "symprec must be positive and finite"),
    ({"supercell": (2, 2, 2), "symprec": True}, "symprec must be positive and finite"),
])
def test_invalid_phonon_options_name_the_option(monkeypatch, options, message):
    monkeypatch.setattr("turbomace.model.as_model", lambda *args: pytest.fail("unexpected model loading"))
    with pytest.raises(ValueError, match=message):
        Phonons("missing.tmace", **options)


def test_unsupported_constraints_and_empty_selection_are_explicit():
    atoms = molecule()
    atoms.set_constraint(FixBondLength(0, 1))  # FixCartesian, FixedPlane, FixedLine are supported
    with pytest.raises((ValueError, NotImplementedError), match="constraint|FixBondLength"):
        Vibrations(HarmonicModel()).run(atoms)
    atoms.set_constraint(FixAtoms(indices=[0, 1]))
    with pytest.raises(ValueError, match="active|indices|fixed|empty"):
        Vibrations(HarmonicModel()).run(atoms)
    model = SpringLatticeModel()
    periodic = lattice_cell(model)
    periodic.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises((ValueError, NotImplementedError), match="constrain"):
        Phonons(model, supercell=(2, 2, 2)).run(periodic)


def test_root_exports_are_the_calculation_classes():
    from turbomace import Phonons as PublicPhonons, Vibrations as PublicVibrations

    assert PublicPhonons is Phonons and PublicVibrations is Vibrations


def test_projected_dos_shares_panels_and_checks_selections(basis_phonons, monkeypatch):
    from turbomace import _phonon_mesh

    _, _, result, _ = basis_phonons
    meshes = []
    band = result._analysis.band_structure

    def record(qpoints, **kw):
        meshes.append(len(qpoints))
        return band(qpoints, **kw)

    monkeypatch.setattr(result._analysis, "band_structure", record)
    monkeypatch.setattr(_phonon_mesh, "_WORK_BYTES", 96 * 6**2 * 3)
    a, b, both = result.get_projected_dos([[0], [-1], [0, 1]], kpts=(2, 2, 2), method="ase")
    assert meshes == [3, 3, 2]
    np.testing.assert_allclose(a.get_weights() + b.get_weights(), both.get_weights(), atol=1.e-14)
    for bad in ([], [[-1, 1]], [[2]], [[0.1]], [[True]], [[[1]]]):
        with pytest.raises(ValueError):
            result.get_projected_dos(bad, kpts=(1, 1, 1))
