"""HIP phonon host contracts and separately marked AMD numerical acceptance.

Unmarked tests use an analytic host model for scheduling and restriction checks.
Tests marked ``hip`` execute the native HIP engine on an AMD device.
"""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from support.vibration_helpers import SpringLatticeModel, lattice_cell
from turbomace.phonons import Phonons


def _host_hip():
    """Analytic host double for API routing, never numerical GPU acceptance."""
    model = SpringLatticeModel()
    model.is_hip, model.device = True, "hip:1"
    return model


def test_host_hip_phonons_preserve_force_constants_acoustic_rule_and_resume(tmp_path):
    model = _host_hip()
    atoms = lattice_cell(model)
    config = Phonons(model, supercell=(2, 2, 2), max_atoms=16, max_batch=3)
    result, stats = config.run(atoms, checkpoint_dir=tmp_path, return_stats=True)
    reference = Phonons(SpringLatticeModel(), supercell=(2, 2, 2), max_atoms=16).run(atoms)
    assert not result.failed and max(stats.batch_atoms) <= 16
    np.testing.assert_allclose(result.get_force_constants(), reference.get_force_constants(), atol=2e-12)
    np.testing.assert_allclose(result.get_force_constants().sum(axis=0), 0, atol=2e-12)
    qpoints = [[0, 0, 0], [0.13, 0.21, 0.07], [0.31, -0.17, 0.22]]
    np.testing.assert_allclose(result.band_structure(qpoints), reference.band_structure(qpoints), atol=3e-9)
    assert result.get_dos(kpts=(2, 2, 2)).get_weights().sum() == pytest.approx(3 * len(atoms))
    model.calls.clear()
    resumed, cached = config.run(atoms, checkpoint_dir=tmp_path, return_stats=True)
    assert cached.evaluations == 0 and cached.cached == stats.evaluations and not model.calls
    np.testing.assert_array_equal(resumed.get_force_constants(), result.get_force_constants())


def test_host_hip_phonons_preserve_embedding_and_constraint_restrictions():
    model = _host_hip()
    model.program = SimpleNamespace(meta={"embedding": {"features": [{"name": "charge", "per": "graph"}]}})
    with pytest.raises(ValueError, match="supercell feature scaling"):
        Phonons(model, supercell=(2, 2, 2), max_atoms=100).run(lattice_cell(model))
    atoms = lattice_cell(model)
    atoms.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="constrained"):
        Phonons(model, supercell=(1, 1, 1), max_atoms=100).run(atoms)
    assert not model.calls


@pytest.fixture(scope="module")
def hip_phonon_backend():
    try:
        backend = import_module("turbomace._hip")
    except ModuleNotFoundError as error:
        if error.name == "turbomace._hip":
            pytest.skip("the optional HIP extension was not built")
        raise
    assert backend.has_inference, "rebuild the HIP extension to include inference"
    if backend.device_count() == 0:
        pytest.skip("an AMD HIP device is required")
    return backend


@pytest.mark.hip
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["exact", "spline"])
def test_native_hip_phonons_match_cpu_bands_dos_and_acoustic_rule(
        hip_phonon_backend, variant_cases, tmp_path, precision, radial):
    from turbomace import load

    program, _ = variant_cases("one_layer")[0]
    model = load(program, device="hip", precision=precision, radial=radial)
    expected_type = hip_phonon_backend.HipEngineF32 if precision == "fp32" else hip_phonon_backend.HipEngine
    assert type(model.engine) is expected_type
    cpu = load(program, precision=precision, radial=radial)
    atoms = Atoms("C2", positions=[[0, 0, 0], [1.8, 1.8, 1.8]], cell=[3.6] * 3, pbc=True)
    options = dict(supercell=(2, 2, 2), max_atoms=64)
    config = Phonons(model, max_batch=3, **options)
    actual, stats = config.run(atoms, checkpoint_dir=tmp_path, return_stats=True)
    expected = Phonons(cpu, max_batch=3, **options).run(atoms)
    serial, serial_stats = Phonons(model, max_batch=1, **options).run(atoms, return_stats=True)
    assert not actual.failed and not expected.failed and not serial.failed
    assert stats.batches < serial_stats.batches and max(stats.batch_sizes) > 1
    tolerance = 2e-7 if precision == "fp64" else 5e-4
    constants = actual.get_force_constants()
    np.testing.assert_allclose(constants, expected.get_force_constants(), atol=tolerance, rtol=tolerance)
    np.testing.assert_allclose(constants, serial.get_force_constants(), atol=tolerance, rtol=tolerance)
    energy_tolerance = 1e-9 if precision == "fp64" else 2e-5
    np.testing.assert_allclose(actual.energy, expected.energy, atol=energy_tolerance, rtol=energy_tolerance)
    translations = np.tile(np.eye(3), (len(atoms), 1))
    np.testing.assert_allclose(constants.sum(axis=0) @ translations, 0, atol=2e-12)
    qpoints = [[0, 0, 0], [0.17, 0.29, 0.08], [0.31, -0.19, 0.23]]
    band, reference = actual.band_structure(qpoints), expected.band_structure(qpoints)
    eigenvalue_tolerance = 1e-10 if precision == "fp64" else 1e-6
    np.testing.assert_allclose(np.sign(band) * band**2, np.sign(reference) * reference**2,
                               atol=eigenvalue_tolerance, rtol=tolerance)
    dos, expected_dos = actual.get_dos(kpts=(2, 2, 2)), expected.get_dos(kpts=(2, 2, 2))
    energies, expected_energies = dos.get_energies(), expected_dos.get_energies()
    np.testing.assert_allclose(np.sign(energies) * energies**2, np.sign(expected_energies) * expected_energies**2,
                               atol=eigenvalue_tolerance, rtol=tolerance)
    np.testing.assert_array_equal(dos.get_weights(), expected_dos.get_weights())
    assert dos.get_weights().sum() == pytest.approx(3 * len(atoms))
    resumed, cached = config.run(atoms, checkpoint_dir=tmp_path, return_stats=True)
    assert cached.evaluations == 0 and cached.cached == stats.evaluations
    np.testing.assert_array_equal(resumed.get_force_constants(), constants)
