"""Real exported MACE models through the batch driver and ASE calculator path."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from ase.phonons import Phonons as ASEPhonons
from ase.vibrations import Vibrations as ASEVibrations

from turbomace import load
from turbomace.ase import TurboMACECalculator
from turbomace.phonons import Phonons
from turbomace.vibrations import Vibrations


def test_native_vibration_hessian_matches_serial_ase_and_rebatching(variant_cases, tmp_path):
    program, _ = variant_cases("one_layer")[0]
    model = load(program, device="cpu", precision="fp64", radial="exact")
    atoms = molecule("H2O")
    config = Vibrations(model, max_batch=7)
    batched = config.run(atoms, checkpoint_dir=tmp_path / "checkpoint")
    resumed, stats = config.run(atoms, checkpoint_dir=tmp_path / "checkpoint", return_stats=True)
    assert stats.evaluations == 0 and stats.cached > 0
    np.testing.assert_array_equal(resumed.get_energies(), batched.get_energies())
    serial = Vibrations(model, max_batch=1).run(atoms)
    reference_atoms = atoms.copy()
    reference_atoms.calc = TurboMACECalculator(model)
    reference = ASEVibrations(reference_atoms, delta=0.01, name=str(tmp_path / "native-vib"))
    reference.run()
    hessian = reference.get_vibrations().get_hessian_2d()
    np.testing.assert_allclose(batched.to_ase().get_hessian_2d(), hessian, atol=2e-8, rtol=1e-7)
    np.testing.assert_allclose(serial.to_ase().get_hessian_2d(), hessian, atol=2e-8, rtol=1e-7)
    assert not batched.failed and not serial.failed
    np.testing.assert_allclose(batched.energy, model.compute(atoms, stress=False)["energy"], atol=1e-10)


def test_native_phonon_bands_and_dos_match_serial_ase(variant_cases, tmp_path):
    program, _ = variant_cases("one_layer")[0]
    model = load(program, device="cpu", precision="fp64", radial="exact")
    atoms = Atoms("C", positions=[[0, 0, 0]], cell=[3.5] * 3, pbc=True)
    result = Phonons(model, supercell=(2, 2, 2), max_batch=3).run(atoms)
    reference = ASEPhonons(atoms.copy(), TurboMACECalculator(model),
                           supercell=(2, 2, 2), delta=0.01,
                           name=str(tmp_path / "native-phonons"))
    reference.run()
    reference.read(method="Frederiksen", symmetrize=3, acoustic=True)
    qpoints = [[0.17, 0.29, 0.08], [0.31, -0.19, 0.23]]
    np.testing.assert_allclose(result.band_structure(qpoints), reference.band_structure(qpoints),
                               atol=2e-7, rtol=2e-6)
    actual = result.get_dos(kpts=(2, 2, 2))
    expected = reference.get_dos(kpts=(2, 2, 2))
    np.testing.assert_allclose(actual.get_energies(), expected.get_energies(), atol=2e-7, rtol=2e-6)
    np.testing.assert_array_equal(actual.get_weights(), np.full(len(actual.get_energies()), 1 / 2**3))


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_vibrations_match_serial_across_native_neighbor_paths(
        cuda_device, variant_cases, tmp_path, precision):
    from support.helpers import sample_structures

    program, _ = variant_cases("one_layer")[0]
    model = load(program, device="cuda", precision=precision, radial="exact")
    atoms = sample_structures()[0]  # 16 atoms: a 9-image batch crosses the GPU-NL threshold.
    config = Vibrations(model, max_batch=9)
    batched, stats = config.run(atoms, indices=[0, 1], return_stats=True,
                                checkpoint_dir=tmp_path / precision)
    serial = Vibrations(model, max_batch=1).run(atoms, indices=[0, 1])
    assert max(stats.batch_atoms) >= 128
    tolerance = 2e-7 if precision == "fp64" else 5e-4
    np.testing.assert_allclose(batched.to_ase().get_hessian_2d(), serial.to_ase().get_hessian_2d(),
                               atol=tolerance, rtol=tolerance)
    assert not batched.failed and not serial.failed
    if precision == "fp32":
        # Tensor-core precision changes are force-model changes, even when the
        # Python model and source program are otherwise identical.
        model.engine.tf32 = True
        with pytest.raises(ValueError, match="checkpoint|manifest|match"):
            config.run(atoms, indices=[0, 1], checkpoint_dir=tmp_path / precision)


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_phonons_match_serial_across_native_neighbor_paths(cuda_device, variant_cases, precision):
    program, _ = variant_cases("one_layer")[0]
    model = load(program, device="cuda", precision=precision, radial="exact")
    atoms = Atoms("C2", positions=[[0, 0, 0], [1.8, 1.8, 1.8]], cell=[3.6] * 3, pbc=True)
    options = dict(supercell=(3, 3, 2))  # 36 atoms per image; four images activate GPU neighbours.
    batched, stats = Phonons(model, max_batch=4, **options).run(atoms, return_stats=True)
    serial = Phonons(model, max_batch=1, **options).run(atoms)
    assert max(stats.batch_atoms) >= 128
    tolerance = 2e-7 if precision == "fp64" else 5e-4
    np.testing.assert_allclose(batched.get_force_constants(), serial.get_force_constants(),
                               atol=tolerance, rtol=tolerance)
    qpoints = [[0.17, 0.29, 0.08], [0.31, -0.19, 0.23]]
    actual, expected = batched.band_structure(qpoints), serial.band_structure(qpoints)
    # Signed squares compare the dynamical eigenvalues without magnifying
    # harmless rounding of a near-zero acoustic mode through a square root.
    np.testing.assert_allclose(np.sign(actual) * actual**2, np.sign(expected) * expected**2,
                               atol=1e-10 if precision == "fp64" else 1e-6, rtol=tolerance)
