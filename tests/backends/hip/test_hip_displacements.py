"""HIP host-driver contracts and separate, explicitly marked AMD hardware checks.

Unmarked tests use analytic host models to exercise routing, recovery and cache
contracts only. Tests marked ``hip`` require the real extension and an AMD GPU.
"""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
from ase import units
from ase.constraints import FixAtoms

from support.vibration_helpers import HarmonicModel, molecule
from turbomace.vibrations import Vibrations


def _host_hip(model):
    """Mark an analytic host double for API routing, never numerical GPU acceptance."""
    model.is_hip = True
    model.device = "hip:1"
    model.released = 0

    def release():
        model.released += 1

    model.engine = SimpleNamespace(release_workspace=release)
    return model


def test_host_hip_vibrations_need_per_atom_features_in_atoms_arrays():
    """A per-atom embedding feature is read from atoms.arrays (#431): a missing one fails before any evaluation."""
    model = _host_hip(HarmonicModel())
    model.program = SimpleNamespace(meta={"embedding": {"features": [{"name": "spin", "per": "atom"}]}})
    with pytest.raises(ValueError, match="per-atom feature .spin."):
        Vibrations(model, max_atoms=100).run(molecule())
    assert not model.calls


class _InjectedHipOOM(RuntimeError):
    pass


def _host_oom_contract(monkeypatch):
    import torch
    from turbomace import _displacement_evaluation as evaluation

    def classify(kind, error):
        assert kind == "hip"
        return isinstance(error, _InjectedHipOOM)

    # The native exception classifier is tested with the HIP runtime separately.
    # Here an explicit stand-in isolates the displacement retry protocol.
    monkeypatch.setattr(evaluation, "_is_device_oom", classify)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: pytest.fail("HIP touched the torch CUDA allocator"))


def test_host_hip_oom_retries_preserve_order_and_hessian_columns(monkeypatch):
    _host_oom_contract(monkeypatch)
    model = _host_hip(HarmonicModel())
    compute = model.compute
    attempts = []

    def limited(atoms, **kwargs):
        attempts.append(len(atoms))
        if len(atoms) > 2:
            raise _InjectedHipOOM("injected device allocation failure")
        return compute(atoms, **kwargs)

    monkeypatch.setattr(model, "compute", limited)
    first, second = molecule(), molecule()
    second.positions += 0.4
    results, stats = Vibrations(model, max_atoms=1000, max_batch=5).run(
        [first, second], return_stats=True
    )
    assert model.released and any(size > 2 for size in attempts)
    assert stats.failed == 0 and stats.batches == len(attempts)
    assert stats.evaluations > model.evaluations == 26
    for atoms, result in zip((first, second), results):
        assert not result.failed and result.energy == pytest.approx(model.evaluate(atoms)[0])
        np.testing.assert_array_equal(result.atoms.positions, atoms.positions)
        np.testing.assert_allclose(result.to_ase().get_hessian_2d(), model.hessian(atoms), atol=2e-12)


def test_host_hip_failed_displacement_does_not_lose_other_structures(monkeypatch):
    _host_oom_contract(monkeypatch)
    model = _host_hip(HarmonicModel())
    compute = model.compute

    def fail_one(atoms, **kwargs):
        if any(2 in item.numbers for item in atoms):
            raise _InjectedHipOOM("injected single-geometry allocation failure")
        return compute(atoms, **kwargs)

    monkeypatch.setattr(model, "compute", fail_one)
    results, stats = Vibrations(model, max_atoms=1000, max_batch=3).run(
        [molecule(), molecule()[:1]], return_stats=True
    )
    assert results[0].failed and np.isnan(results[0].energy) and stats.failed > 0
    assert not results[1].failed
    with pytest.raises(RuntimeError, match="failed"):
        results[0].get_energies()
    monkeypatch.setattr(model, "compute", compute)
    recovered = Vibrations(model, max_atoms=1000).run(molecule())
    assert not recovered.failed


def test_hip_native_rebuild_invalidates_displacement_checkpoint_identity(monkeypatch, tmp_path):
    import sys
    from turbomace import TurboMACE
    from turbomace._displacement_store import model_identity

    model = object.__new__(TurboMACE)
    model.program = SimpleNamespace(meta={}, ops=[], tensors={})
    model.engine = SimpleNamespace()
    model.device, model.precision, model.radial = "hip:0", "fp64", "exact"
    model.is_hip = True
    model.spline_tol, model.spline_mem_budget, model.dispersion = 1e-7, 1024, None
    extension = tmp_path / "_hip.so"
    extension.write_bytes(b"first native build")
    monkeypatch.setitem(sys.modules, "turbomace._hip", SimpleNamespace(__file__=str(extension)))
    first = model_identity(model)
    extension.write_bytes(b"second native build with changed code")
    assert model_identity(model) != first
    model.device, model.is_hip = "cpu", False
    cpu_identity = model_identity(model)
    extension.write_bytes(b"an unrelated HIP rebuild must not invalidate a CPU checkpoint")
    assert model_identity(model) == cpu_identity


@pytest.fixture(scope="module")
def hip_displacement_backend():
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


def _native_models(backend, variant_cases, precision, radial):
    from turbomace import load

    program, _ = variant_cases("one_layer")[0]
    actual = load(program, device="hip", precision=precision, radial=radial)
    expected_type = backend.HipEngineF32 if precision == "fp32" else backend.HipEngine
    assert type(actual.engine) is expected_type
    return actual, load(program, precision=precision, radial=radial)


@pytest.mark.hip
@pytest.mark.parametrize("radial,precision", [("exact", "fp64"), ("spline", "fp32")])
def test_native_hip_vibrations_match_cpu_modes_and_rebatching(
        hip_displacement_backend, variant_cases, tmp_path, precision, radial):
    from ase.build import molecule as ase_molecule

    model, cpu = _native_models(hip_displacement_backend, variant_cases, precision, radial)
    atoms = ase_molecule("H2O")
    atoms.set_constraint(FixAtoms(indices=[0]))
    config = Vibrations(model, max_batch=7, max_atoms=24)
    actual, stats = config.run(atoms, checkpoint_dir=tmp_path, return_stats=True)
    expected = Vibrations(cpu, max_batch=7, max_atoms=24).run(atoms)
    serial, serial_stats = Vibrations(model, max_batch=1, max_atoms=24).run(atoms, return_stats=True)
    assert not actual.failed and not expected.failed and not serial.failed
    assert stats.batches < serial_stats.batches and max(stats.batch_sizes) > 1
    # The existing CUDA finite-displacement path uses these same tolerances.
    tolerance = 2e-7 if precision == "fp64" else 5e-4
    hessian, reference = actual.to_ase().get_hessian_2d(), expected.to_ase().get_hessian_2d()
    np.testing.assert_allclose(hessian, reference, atol=tolerance, rtol=tolerance)
    np.testing.assert_allclose(serial.to_ase().get_hessian_2d(), hessian, atol=tolerance, rtol=tolerance)
    energy_tolerance = 1e-9 if precision == "fp64" else 2e-5
    np.testing.assert_allclose(actual.energy, expected.energy, atol=energy_tolerance, rtol=energy_tolerance)

    masses = np.repeat(atoms.get_masses()[[1, 2]], 3)
    scale = np.sqrt(masses[:, None] * masses[None, :])
    dynamic, reference_dynamic = hessian / scale, reference / scale
    factor = units._hbar * 1e10 / np.sqrt(units._e * units._amu)
    # Squared frequencies compare eigenvalues without a square-root amplification
    # of harmless rounding in near-zero modes. Weyl's bound follows directly from
    # the independently checked Hessian discrepancy, not a looser frequency gate.
    eigenvalues = np.real((actual.get_frequencies() * units.invcm / factor)**2)
    expected_eigenvalues = np.real((expected.get_frequencies() * units.invcm / factor)**2)
    roundoff = 2e-12 * max(1.0, np.linalg.norm(reference_dynamic, ord=2))
    bound = np.linalg.norm(dynamic - reference_dynamic, ord=2) + roundoff
    np.testing.assert_allclose(eigenvalues, expected_eigenvalues, atol=bound, rtol=0)
    modes = actual.get_modes().reshape(len(masses), len(masses)) * np.sqrt(masses)
    np.testing.assert_allclose(modes @ modes.T, np.eye(len(masses)), atol=2e-12, rtol=0)
    residual = modes @ reference_dynamic - eigenvalues[:, None] * modes
    assert np.max(np.linalg.norm(residual, axis=1)) <= bound
    np.testing.assert_array_equal(actual.get_modes(all_atoms=True)[:, 0], 0)
    resumed, cached = config.run(atoms, checkpoint_dir=tmp_path, return_stats=True)
    assert cached.evaluations == 0 and cached.cached == stats.evaluations
    np.testing.assert_array_equal(resumed.get_energies(), actual.get_energies())
