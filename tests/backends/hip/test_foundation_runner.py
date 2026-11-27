"""CPU checks of the fail-closed foundation qualification runner, not HIP validation."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


SPEC = importlib.util.spec_from_file_location(
    "qualify_foundation", Path(__file__).resolve().parents[3] / "scripts/hip/qualify_foundation.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_absolute_trained_gates_ignore_atomic_offsets():
    reference = dict(energy=np.array([-100000.]), forces=np.ones((2, 3)), node_energy=np.array([-50000., -50000.]),
                     stress=np.zeros((1, 3, 3)))
    actual = {key: value.copy() for key, value in reference.items()}
    actual.update(energy=actual["energy"][0], stress=actual["stress"][0])
    actual["energy"] += 2e-6
    actual["forces"][0, 0] += 2e-9
    errors = runner.absolute_errors(reference, actual, 2, True)
    assert errors["E"] == pytest.approx(1e-6, rel=1e-5)
    assert errors["E"] > runner.LIMITS["fp32", "exact"]["E"]
    assert errors["F"] > runner.LIMITS["fp64", "exact"]["F"]
    assert runner.LIMITS["fp64", "exact"] == dict(E=1e-10, F=1e-9, S=1e-10, NE=5e-9)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite_results_cannot_pass(bad):
    reference = dict(energy=np.zeros(1), forces=np.zeros((1, 3)), node_energy=np.zeros(1))
    with pytest.raises(ValueError, match="non-finite"):
        runner.absolute_errors(reference, dict(reference, energy=bad), 1, False)


@pytest.mark.parametrize("source,field,shape", [
    ("HIP", "forces", (6,)), ("oracle", "forces", (3, 2)),
    ("HIP", "stress", (9,)), ("oracle", "stress", (3, 3)),
    ("HIP", "energy", (1,)), ("oracle", "node_energy", (2, 1)),
])
def test_qualification_checks_output_layout(source, field, shape):
    ref = dict(energy=np.zeros(1), forces=np.zeros((2, 3)), node_energy=np.zeros(2), stress=np.zeros((1, 3, 3)))
    actual = dict(ref, energy=ref["energy"][0], stress=ref["stress"][0])
    (actual if source == "HIP" else ref)[field] = np.zeros(shape)
    with pytest.raises(ValueError, match=f"{source} {field} shape"):
        runner.absolute_errors(ref, actual, 2, True)


def test_missing_hardware_is_failure(monkeypatch):
    fake = SimpleNamespace(device_count=lambda: 0)
    # The same Torch-first loader as inference must run before the native device is opened.
    monkeypatch.setitem(sys.modules, "turbomace._hip_backend", SimpleNamespace(load_backend=lambda: fake))
    with pytest.raises(RuntimeError, match="unavailable"):
        runner.preflight("hip:0")
    with pytest.raises(ValueError, match="requires device hip"):
        runner.preflight("cpu")


def test_bad_checkpoint_and_preflight_write_failure_reports(tmp_path, monkeypatch):
    checkpoint = tmp_path / "trusted.model"
    checkpoint.write_bytes(b"not loaded until hash and hardware checks succeed")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        runner.checkpoint_record(checkpoint, "0" * 64)

    def unavailable(device):
        raise RuntimeError("no AMD hardware")

    monkeypatch.setattr(runner, "preflight", unavailable)
    output = tmp_path / "report"
    status = runner.main(["--checkpoint", str(checkpoint), "--checkpoint-sha256", runner.sha256(checkpoint),
                          "--output", str(output)])
    report = json.loads((output / "qualification.json").read_text())
    assert status == 1 and report["status"] == "failed"
    assert "no AMD hardware" in report["error"]
    assert report["checkpoint"]["sha256"] == runner.sha256(checkpoint)
    Path(str(checkpoint) + ".provenance.json").write_text(json.dumps({"sha256": "0" * 64}))
    wrong_provenance = tmp_path / "wrong-provenance"
    status = runner.main(["--checkpoint", str(checkpoint), "--checkpoint-sha256", runner.sha256(checkpoint),
                          "--output", str(wrong_provenance)])
    report = json.loads((wrong_provenance / "qualification.json").read_text())
    assert status == 1 and "provenance sidecar SHA256" in report["error"]


def test_lazy_spline_fallback_cannot_pass():
    tm = SimpleNamespace(notices=["falling back to the exact radial MLP: tables exceed memory budget"], spline_error=0.)
    with pytest.raises(RuntimeError, match="cannot pass"):
        runner.record_radial_status(tm, dict(radial="spline"))


def test_existing_output_artifacts_are_not_overwritten(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    program = output / "head-0.tmace"
    program.write_bytes(b"previous qualification program")
    with pytest.raises(SystemExit) as error:
        runner.main(["--checkpoint", str(tmp_path / "trusted.model"),
                     "--checkpoint-sha256", "0" * 64, "--output", str(output)])
    assert error.value.code == 2
    assert program.read_bytes() == b"previous qualification program"
    assert not (output / "qualification.json").exists()


def test_derivative_sign_strain_and_fp32_diagnostic():
    from ase import Atoms

    atoms = Atoms("HO", positions=[[.2, .4, .6], [.8, .1, .3]], cell=[[3, .1, 0], [0, 4, .2], [.1, 0, 5]], pbc=True)

    class Harmonic:
        def compute(self, atoms, forces=True, stress=True):
            positions = atoms.positions
            return dict(energy=float((positions**2).sum()), forces=-2*positions,
                        stress=2*positions.T @ positions/atoms.get_volume())

    exact = runner.derivatives(Harmonic(), atoms, "fp64", "exact")
    assert exact["passed"] and exact["hard_gate"]
    assert exact["best"]["F"] < 1e-10
    assert exact["best"]["S"] < 1e-10
    diagnostic = runner.derivatives(Harmonic(), atoms, "fp32", "exact")
    assert diagnostic["passed"] is None and diagnostic["limits"] is None
    assert not diagnostic["hard_gate"]


@pytest.mark.parametrize("profile,elements", [("materials", [8, 22, 38]), ("organic", [1, 6, 7, 8, 9, 15, 16, 17])])
def test_profiles_are_reproducible_and_reject_unsupported_elements(profile, elements):
    selected, first, active = runner.structures(profile, elements)
    _, second, _ = runner.structures(profile, elements)
    assert selected == profile and active == elements
    assert [runner.geometry_record(name, atoms)["sha256"] for name, atoms in first] == [
        runner.geometry_record(name, atoms)["sha256"] for name, atoms in second]
    assert len(first[-1][1]) == 1 and not first[-1][1].pbc.any()
    with pytest.raises(ValueError, match="unsupported elements"):
        runner.structures(profile, [8])
