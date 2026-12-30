"""CPU checks of the fail-closed foundation qualification runner, not HIP validation."""
import importlib.util
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest


SPEC = importlib.util.spec_from_file_location(
    "qualify_foundation", Path(__file__).resolve().parents[3] / "scripts/hip/qualify_foundation.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


@pytest.mark.parametrize("device", ["cpu", "hip"])
def test_provenance_records_the_cpu_module_used_for_reference(device):
    from turbomace import _isa

    hip = SimpleNamespace(build_info=lambda: {}, runtime_version=lambda: 60300,
                          device_info=lambda i: {"index": i}) if device == "hip" else None
    result = runner.provenance(hip, 2 if hip else None)
    env = result["environment"]
    assert env["device"] == ({"index": 2} if hip else "cpu")
    assert env["cpu_isa"] == _isa.name
    assert env["cpu_compile_features"] == getattr(_isa.cpu, "cpu_compile_features", None)
    assert result["extensions"][_isa.cpu.__name__]["sha256"] == runner.sha256(_isa.cpu.__file__)
    assert result["environment_sha256"] == runner.json_hash(env)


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


def test_qualified_tables_match_the_capability_matrix():
    from turbomace import _capabilities

    cells = _capabilities.feature("radial_spline")["cells"]
    for backend, methods in runner.TABLES.items():
        note = cells[backend.lower()]["note"]
        advertised = set(re.findall(r"`([^`]+)`", note))
        assert advertised == set(methods)


def _radial_model(engine, *slots):
    ops = [SimpleNamespace(op="radial", output=f"R{i}") for i in range(len(slots))]
    return SimpleNamespace(engine=engine, is_hip=False, notices=[], spline_error=0., program=SimpleNamespace(ops=ops),
                           value_ids={op.output: slot for op, slot in zip(ops, slots)})


@pytest.mark.parametrize("hip,table,available", [
    (True, "cubic", True), (True, "bspline", False), (True, "xtable", False), (True, "quintic", False),
    (False, "cubic", True), (False, "bspline", True), (False, "xtable", True), (False, "quintic", False),
])
@pytest.mark.parametrize("pin", [False, True])
def test_spline_evidence_must_be_possible_on_the_backend(hip, table, available, pin):
    path = {f"radial 3 {table}": 16, f"radial 7 {table}": 24}
    tm = _radial_model(SimpleNamespace(memory_report=lambda: dict(path, spline_tables=40)), 3, 7)
    tm.is_hip = hip
    mode = dict(radial="spline", spline_tol=1e-7, required_table=table if pin else None)
    if available:
        runner.check_radial_path(tm, mode)
    else:
        with pytest.raises(RuntimeError, match="HIP|CPU"):
            runner.check_radial_path(tm, mode)
    assert mode["radial_methods"] == path and mode["spline_bytes"] == 40


@pytest.mark.parametrize("path,size,requested", [
    ({}, 0, "spline"),
    ({"radial 3 exact": 0}, 0, "spline"),
    ({"radial 3 cubic": 8, "radial 4 exact": 0}, 8, "spline"),
    ({"radial 3 cubic": 8}, 0, "spline"),
    ({"radial 3 cubic": 0}, 0, "spline"),
    ({"radial 3 quintic": 8}, 8, "exact"),
    ({"radial 3 unknown": 8}, 8, "spline"),
    ({"radial 4 cubic": 8}, 8, "spline"),
    ({"radial 3 cubic": 8, "radial 3 bspline": 8}, 16, "spline"),
    ({"radial 3 mislabelled exact": 0}, 0, "exact"),
    ({"radial 3 exact": 0, "radial 7 exact": 0}, 0, "exact"),
    ({"radial 3 cubic": True}, 1, "spline"),
    ({"radial 3 cubic": 8}, 8.0, "spline"),
])
def test_radial_report_must_confirm_every_operation(path, size, requested):
    engine = SimpleNamespace(memory_report=lambda: dict(path, spline_tables=size))
    tm = _radial_model(engine, 3)
    mode = dict(radial=requested, spline_tol=1e-7)
    with pytest.raises(RuntimeError, match="every radial operation"):
        runner.check_radial_path(tm, mode)
    assert mode["radial_methods"] == path and mode["spline_bytes"] == size


def test_radial_report_matches_the_program_and_requested_table():
    path = {"radial 3 bspline": 16}
    tm = _radial_model(SimpleNamespace(memory_report=lambda: dict(path, spline_tables=sum(path.values()))), 3, 5)
    mode = dict(radial="spline", spline_tol=1e-7, required_table="bspline")
    with pytest.raises(RuntimeError, match="every radial operation"):
        runner.check_radial_path(tm, mode)
    path["radial 5 cubic"] = 8
    with pytest.raises(RuntimeError, match="bspline"):
        runner.check_radial_path(tm, mode)
    assert mode["radial_methods"] == path
    del mode["required_table"]
    runner.check_radial_path(tm, mode)
    assert mode["radial_output_ids"] == [3, 5]


@pytest.mark.parametrize("change", [2, 3, 4])
def test_check_radial_on_every_repeat_and_after_release(change):
    calls = []

    def report():
        slot = 6 if len(calls) == change else 3
        return {f"radial {slot} exact": 0, "spline_tables": 0}

    def compute(*args, **kwargs):
        calls.append(True)
        return dict(energy=0., forces=np.zeros((1, 3)), node_energy=np.zeros(1))

    tm = _radial_model(SimpleNamespace(memory_report=report, release_workspace=lambda: None), 3)
    tm.compute = compute
    mode = dict(radial="exact")
    with pytest.raises(RuntimeError, match="every radial operation"):
        runner.repeated_prediction(tm, None, False, mode)
    assert len(calls) == change and mode["radial_methods"] == {"radial 6 exact": 0}


def test_spline_method_must_survive_workspace_release():
    path = {"radial 3 bspline": 16}

    def release():
        path.clear()
        path["radial 3 cubic"] = 16

    engine = SimpleNamespace(memory_report=lambda: dict(path, spline_tables=16), release_workspace=release)
    tm = _radial_model(engine, 3)
    tm.compute = lambda *a, **k: dict(energy=0., forces=np.zeros((1, 3)), node_energy=np.zeros(1))
    mode = dict(radial="spline", spline_tol=1e-7)
    with pytest.raises(RuntimeError, match="changed"):
        runner.repeated_prediction(tm, None, False, mode)
    assert mode["radial_methods"] == {"radial 3 cubic": 16}


def test_table_target_and_oracle_limits_are_independent():
    engine = SimpleNamespace(memory_report=lambda: {"radial 4 cubic": 80, "spline_tables": 80})
    tm = _radial_model(engine, 4)
    tm.notices, tm.spline_error = ["interval cap"], 2e-10
    mode = dict(radial="spline", spline_tol=1e-10)
    runner.check_radial_path(tm, mode)
    assert mode["stored_error_within_tol"] is False
    assert mode["notices"] == tm.notices
    tm.spline_error = float("nan")
    with pytest.raises(ValueError, match="stored spline error"):
        runner.check_radial_path(tm, mode)


@pytest.mark.parametrize("args", [
    ["--extra-spline-tol", "0"], ["--extra-spline-tol", "1e-7"], ["--extra-spline-tol", "nan"],
    ["--require-table", "spline"],
    ["--require-table", "bspline"], ["--device", "hip:1", "--require-table", "xtable"],
    ["--require-table", "quintic"], ["--cpu-control", "--require-table", "quintic"],
    ["--extra-spline-tol", "1e-8", "--extra-spline-tol", "1.0e-8"], ["--cpu-control", "--device", "hip"],
])
def test_invalid_controls_rejected_before_starting(args, tmp_path):
    output = tmp_path / "out"
    with pytest.raises(SystemExit) as error:
        runner.main(["--checkpoint", "unused.model", "--checkpoint-sha256", "0"*64, "--output", str(output), *args])
    assert error.value.code == 2 and not output.exists()


def test_control_still_requires_native_engine_and_precision():
    cpu = SimpleNamespace(device="cpu", is_hip=False, engine=object())
    with pytest.raises(RuntimeError, match="native CPU"):
        runner.check_engine(cpu, None, "fp32")
    hip = SimpleNamespace(HipEngine=object, HipEngineF32=type(None))
    with pytest.raises(RuntimeError, match="native HIP"):
        runner.check_engine(cpu, hip, "fp64")
    cpu.is_hip = True
    runner.check_engine(cpu, hip, "fp64")
    with pytest.raises(RuntimeError, match="native HIP"):
        runner.check_engine(cpu, hip, "fp32")


@pytest.mark.parametrize("failure", ["none", "batch", "single", "shape", "release", "repeat"])
def test_isolated_elements_check_each_system_and_repeat(failure, monkeypatch):
    from ase import Atoms

    cases = [(z, Atoms(numbers=[z])) for z in (8, 1)]
    ref = {z: dict(energy=np.array([float(z)]), node_energy=np.array([float(z)]), forces=np.zeros((1, 3)))
           for z, _ in cases}
    mode = {"limits": runner.LIMITS["fp32", "exact"]}
    monkeypatch.setattr(runner, "check_radial_path", lambda *args: None)

    class Probe:
        engine = SimpleNamespace(release_workspace=lambda: None)
        calls = 0

        def compute(self, atoms, *, forces, stress, node_energy):
            assert forces and not stress and node_energy
            self.calls += 1
            if isinstance(atoms, list):
                e = np.array([float(a.numbers[0]) for a in atoms])
                if failure == "batch":
                    e += np.array([1e-6, -1e-6])  # the total alone would pass
                if failure == "release" and self.calls == 4:
                    e[0] += 1.e-12  # within tolerance but not an exact repeat
                if failure == "shape":
                    e = e[:, None]
                return dict(energy=e, node_energy=e.copy(), forces=np.zeros((len(e), 3)))
            z = int(atoms.numbers[0])
            e = float(z)
            if failure == "single" and z == 1:
                e += 1.e-6
            if failure == "repeat" and self.calls == 7:
                e += 1.e-12
            return {**ref[z], "energy": e}

    if failure == "shape":
        with pytest.raises(ValueError, match="batch energy shape"):
            runner.isolated_elements(Probe(), cases, ref, mode, "CPU")
        return
    result = runner.isolated_elements(Probe(), cases, ref, mode, "CPU")
    assert result["passed"] == (failure == "none")
    assert [row["atomic_number"] for row in result["cases"]] == [8, 1]
    if failure == "batch":
        assert all(row["errors"]["batch"]["E"] > mode["limits"]["E"] for row in result["cases"])
    if failure == "single":
        assert [row["passed"] for row in result["cases"]] == [True, False]
    if failure == "release":
        assert not result["identical_after_release"]["energy"]
    if failure == "repeat":
        assert not result["cases"][0]["identical_repeats"][1]["energy"]


@pytest.mark.parametrize("include_isolated", [False, True])
def test_cpu_control_is_separate_and_keeps_default_cases(tmp_path, monkeypatch, include_isolated):
    import torch
    from support.helpers import make_model, sample_structures

    checkpoint = tmp_path / "tiny.model"
    output = tmp_path / "results"
    torch.save(make_model(), checkpoint)
    _, periodic, cluster = sample_structures()
    cases = [("short_triclinic", periodic), ("cluster", cluster)]
    monkeypatch.setattr(runner, "structures", lambda *args: ("tiny", cases, [1, 6, 8]))
    monkeypatch.setattr(runner, "preflight", lambda device: pytest.fail("unexpected HIP preflight"))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    dtype, threads = torch.get_default_dtype(), torch.get_num_threads()
    try:
        status = runner.main(["--checkpoint", str(checkpoint), "--checkpoint-sha256", runner.sha256(checkpoint),
                              "--output", str(output), "--cpu-control", "--diagnostics", "--extra-spline-tol", "1e-8",
                              *(["--isolated-elements"] if include_isolated else [])])
    finally:
        torch.set_default_dtype(dtype)
        torch.set_num_threads(threads)
    report = json.loads((output / "cpu-control.json").read_text())
    assert not (output / "qualification.json").exists()
    assert report["purpose"] == "cpu_control" and report["device"] == "cpu"
    assert report["oracle_runtime"]["torch"] == str(torch.__version__)
    assert set(report["oracle_runtime"]) == {"mace", "torch", "ase"}
    assert report["environment"]["device"] == "cpu" and "hip_build" not in report["environment"]
    assert [(m["precision"], m["radial"], m["spline_tol"]) for m in report["modes"]] == [
        ("fp64", "exact", 1e-7), ("fp64", "spline", 1e-7),
        ("fp32", "exact", 1e-7), ("fp32", "spline", 1e-7), ("fp64", "spline", 1e-8)]
    for mode in report["modes"]:
        assert len(mode["cases"]) == 2 and "derivatives" in mode, mode.get("error")
        assert mode["radial_output_ids"] and mode["radial_checks"] >= 4 * len(mode["cases"]) + 1
        assert all(all(c["identical_after_release"].values()) for c in mode["cases"])
        assert bool(mode["spline_bytes"]) == (mode["radial"] == "spline")
        expected = include_isolated and mode["radial"] == "exact"
        assert ("isolated_elements" in mode) == expected
        if expected:
            check = mode["isolated_elements"]
            assert [row["atomic_number"] for row in check["cases"]] == report["coverage"]["model_elements"]
            assert all(check["identical_after_release"].values())
            assert all(all(row["identical_after_release"].values()) for row in check["cases"])
            label = f"{mode['head']}/{mode['precision']}/exact/isolated-elements"
            assert (label in report["failures"]) == (not check["passed"])
            if not check["passed"]:
                assert mode["status"] == "failed"
    assert ("isolated_elements" in report["coverage"]) == include_isolated
    if include_isolated:
        coverage = report["coverage"]
        assert coverage["untested_elements"] == []
        assert set(coverage["isolated_only_elements"]) == set(coverage["model_elements"]) - set(coverage["elements"])
    program = report["programs"][0]
    assert ("isolated_oracle" in program) == include_isolated
    if include_isolated:
        saved = runner.load_arrays(output, program["isolated_oracle"])
        rows = report["modes"][0]["isolated_elements"]["cases"]
        assert [r["atomic_number"] for r in rows] == coverage["isolated_elements"]
        np.testing.assert_array_equal(saved["energy"][:, 0], [r["oracle_energy"] for r in rows])
        assert saved["node_energy"].shape == (len(rows), 1)
        assert saved["forces"].shape == (len(rows), 1, 3)
    assert len(program["mace_fp32"]) == len(program["oracle"]) == 2
    for name in ("short_triclinic", "cluster"):
        assert runner.sha256(output / program["oracle"][name]["file"]) == program["oracle"][name]["file_sha256"]
    graphs = report["modes"][2]["fixed_graphs"]
    assert len(graphs) == 6
    assert graphs[-1]["group"] == ["short_triclinic", "cluster"]
    for row in graphs:
        assert all(row["identical_repeat"].values())
        assert [case["name"] for case in row["cases"]] == row["group"]
        with np.load(output / row["outputs"]["file"], allow_pickle=False) as data:
            assert set(data) == {"energy", "forces", "dE_dstrain", "node_energy"}
    native, permuted = [row["graph"] for row in graphs[-2:]]
    assert native["sha256"] != permuted["sha256"]
    with np.load(output / native["file"]) as base, np.load(output / permuted["file"]) as shuffled:
        order = np.random.default_rng(202).permutation(len(base["sender"]))
        for key in base:
            expected = base[key][order] if key in ("sender", "receiver", "shifts") else base[key]
            np.testing.assert_array_equal(expected, shuffled[key])
    # A synthetic checkpoint may miss the trained-model gates. Never relabel those misses as passes.
    assert status == int(any(m["status"] != "passed" for m in report["modes"]))
    assert (report["status"] == "failed") == bool(status)

    _check_transfer(checkpoint, output, report, status, include_isolated, monkeypatch)


def _check_transfer(checkpoint, output, report, status, include_isolated, monkeypatch):
    """Carry only the control folder to a worker without the checkpoint."""
    import torch

    tmp_path = output.parent
    program = report["programs"][0]
    source = output.rename(tmp_path / "transferred") / "cpu-control.json"
    original = runner.sha256(source)
    checkpoint.rename(tmp_path / "absent-on-worker")
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("loaded a pickle on the worker"))
    monkeypatch.setattr(runner, "oracle", lambda *a: pytest.fail("reran MACE on the worker"))
    shared = ["--cpu-reference", str(source), "--cpu-reference-sha256", original,
              "--checkpoint-sha256", report["checkpoint"]["sha256"], "--cpu-control",
              "--diagnostics", "--extra-spline-tol", "1e-8"]
    same = shared + (["--isolated-elements"] if include_isolated else [])
    if include_isolated:
        # Pin the method observed on the control machine for this comparison.
        table, = {label.split()[-1] for mode in report["modes"] if mode["radial"] == "spline"
                  for label in mode["radial_methods"]}
        same.extend(["--require-table", table])
    result = tmp_path / "from-control"
    assert runner.main([*same, "--output", str(result)]) == status
    replayed = json.loads((result / "cpu-control.json").read_text())
    assert replayed["oracle_runtime"] == report["oracle_runtime"]
    assert replayed.get("error") is None
    assert replayed["cpu_reference"]["sha256"] == runner.sha256(source) == original
    for key in ("coverage", "checkpoint", "status", "failures"):
        assert replayed[key] == report[key]
    other = replayed["programs"][0]
    for key in ("sha256", "oracle", "mace_fp32"):
        assert other[key] == program[key]
    if include_isolated:
        assert other["isolated_oracle"] == program["isolated_oracle"]
    for a, b in zip(report["modes"], replayed["modes"], strict=True):
        assert b["required_table"] == (table if include_isolated and b["radial"] == "spline" else None)
        for key in ("status", "cases", "derivatives", "fixed_graphs", "isolated_elements"):
            assert a.get(key) == b.get(key)
    mismatch = tmp_path / "changed-coverage"
    changed = shared + ([] if include_isolated else ["--isolated-elements"])
    assert runner.main([*changed, "--output", str(mismatch)]) == 1
    assert "coverage mismatch" in json.loads((mismatch / "cpu-control.json").read_text())["error"]


@pytest.mark.parametrize("options", [
    ["--cpu-reference", "control.json"],
    ["--checkpoint", "local.model", "--cpu-reference-sha256", "f"*64],
    ["--cpu-reference", "control.json", "--cpu-reference-sha256", "a"*64, "--provenance", "other.json"],
    ["--cpu-reference", "control.json", "--cpu-reference-sha256", "a"*64, "--checkpoint", "local.model"],
])
def test_only_one_trusted_source(options, tmp_path):
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        runner.main([*options, "--checkpoint-sha256", "e"*64, "--output", str(out)])
    assert not out.exists()


def test_reference_requires_complete_direct_control_and_independent_hashes(tmp_path):
    source = tmp_path / "control.json"
    checkpoint = "a" * 64
    control = dict(schema_version=1, backend="CPU", purpose="cpu_control", status="failed", device="cpu",
                   diagnostics=True, finished="yesterday", units=runner.UNITS, checkpoint={"sha256": checkpoint},
                   programs=[dict(head=h, mace_fp32=[{}], oracle={"case": {}}) for h in ("a", "b")],
                   coverage={"heads": ["a", "b"]})
    source.write_text(json.dumps(control))
    original = runner.sha256(source)
    assert runner.reference_report(source, original.upper(), checkpoint) == control
    with pytest.raises(ValueError, match="checkpoint SHA256"):
        runner.reference_report(source, original, "f"*64)
    for fields in [dict(backend="HIP"), dict(finished=None), dict(status="running"), dict(diagnostics=False),
                   dict(error="operator failed"), dict(cpu_reference={}), dict(units={}),
                   dict(programs=control["programs"][:1]), dict(programs=control["programs"][::-1]),
                   dict(programs=[{"head": "a", "diagnostic_error": "broken"}, {"head": "b"}])]:
        source.write_text(json.dumps({**control, **fields}))
        with pytest.raises(ValueError, match="reference SHA256"):
            runner.reference_report(source, original, checkpoint)
        with pytest.raises(ValueError, match="completed|heads|incomplete"):
            runner.reference_report(source, runner.sha256(source), checkpoint)


def test_worker_preflight_still_checks_the_hip_device_without_mace(monkeypatch):
    fake = SimpleNamespace(device_count=lambda: 1)
    monkeypatch.setitem(sys.modules, "turbomace._hip_backend", SimpleNamespace(load_backend=lambda: fake))
    loaded = []
    monkeypatch.setattr(runner.importlib, "import_module", loaded.append)
    assert runner.preflight("hip:0", needs_mace=False) == (fake, 0)
    assert loaded == ["torch", "ase"]
    with pytest.raises(RuntimeError, match="unavailable"):
        runner.preflight("hip:1", needs_mace=False)


def test_worker_checks_the_local_program_and_the_head_before_inference(tmp_path):
    from ase import Atoms
    from turbomace import Program

    output = tmp_path / "run"
    output.mkdir()
    src = tmp_path / "head-1.tmace"
    dest = output / src.name
    meta = dict(heads=["a", "b"], head="b", atomic_numbers=[1])
    Program(meta=meta, ops=[], tensors={}).save(str(src))
    coverage = dict(heads=meta["heads"], model_elements=[1])
    values = dict(energy=np.ones(1), node_energy=np.ones(1), forces=np.ones((1, 3)))
    record = dict(head="b", meta=meta, sha256=runner.sha256(src),
                  oracle={"h": runner.save_arrays(tmp_path, "h", values)})
    cases = [("h", Atoms("H"))]

    def read(row, isolated=()):
        return runner.reference_head(tmp_path, row, dest, coverage, cases, isolated)

    program, refs, isolated = read(record)
    assert program.meta == meta and not isolated
    np.testing.assert_array_equal(refs["h"]["energy"], values["energy"])
    with pytest.raises(ValueError, match="metadata"):
        read(dict(record, head="a"))
    with pytest.raises(ValueError, match="oracle cases"):
        read(dict(record, oracle={}))
    with pytest.raises(ValueError, match="isolated oracle"):
        read(record, [(1, cases[0][1])])
    with pytest.raises(ValueError, match="program SHA256"):
        read(dict(record, sha256="0" * 64))
    src.rename(tmp_path / "wrong.tmace")
    with pytest.raises(ValueError, match="local CPU reference"):
        read(record)


def test_reference_preserves_saved_coordinates_and_rejects_case_changes():
    from ase import Atoms

    atoms = Atoms("OH", positions=[[0, 0, 0], [1., 0., 0.]])
    cases = [("test", atoms)]
    row = runner.geometry_record("test", atoms)
    atoms.positions[1, 0] += 1.e-14
    assert runner.reference_cases(cases, [row])[0][1].positions[1, 0] == 1.
    for invalid in [dict(row, name="another"), dict(row, n_atoms=1), dict(row, sha256="0"*64),
                    dict(row, geometry=dict(row["geometry"], masses=[1, 16]))]:
        with pytest.raises(ValueError, match="geometry"):
            runner.reference_cases(cases, [invalid])
    atoms.positions[1, 0] += 1.e-6
    with pytest.raises(ValueError, match="geometry"):
        runner.reference_cases(cases, [row])


def test_reference_oracle_requires_float64_and_complete_batches(tmp_path):
    values = dict(energy=np.ones(1), node_energy=np.ones(2), forces=np.ones((2, 3)), stress=np.zeros((1, 3, 3)))
    for field in [dict(energy=np.ones(1, dtype=np.float32)), dict(node_energy=np.ones(1)),
                  dict(stress=np.zeros((3, 3))), dict(foo=np.ones(3))]:
        record = runner.save_arrays(tmp_path, "control", {**values, **field})
        with pytest.raises(ValueError, match="float64 oracle"):
            runner.reference_oracle(tmp_path, record, 2, True)
    record = runner.save_arrays(tmp_path, "control", values)
    with pytest.raises(ValueError, match="float64 oracle"):
        runner.reference_oracle(tmp_path, record, 2, True, count=2)
    with pytest.raises(ValueError, match="fp32 diagnostic layout"):
        runner.float_control_row("test", None, values, dict(values, energy=np.ones(2)), tmp_path, "fp32")


def test_array_hash_includes_layout_and_rejects_corrupt_evidence(tmp_path):
    array = np.arange(6, dtype=np.float64).reshape(2, 3)
    save = runner.save_arrays
    first = save(tmp_path, "a", {"forces": array})
    assert first["sha256"] == save(tmp_path, "b", {"forces": np.asfortranarray(array)})["sha256"]
    assert first["sha256"] != save(tmp_path, "c", {"forces": array.ravel()})["sha256"]
    with pytest.raises(ValueError, match="invalid array"):
        save(tmp_path, "d", {"forces": [float("inf")]})
    assert not (tmp_path / "d.npz").exists()


def test_graph_result_checks_layout_before_splitting():
    from ase import Atoms

    frame = Atoms("O", pbc=True, cell=np.eye(3)*2)
    values = dict(energy=np.zeros(1), forces=np.zeros((1, 3)), node_energy=np.zeros(1), dE_dstrain=np.ones((1, 3, 3)))
    ((_, _, result),) = runner.graph_cases([("test", frame)], values)
    np.testing.assert_allclose(result["stress"], np.ones((3, 3))/8)
    with pytest.raises(ValueError, match="graph dE_dstrain shape"):
        list(runner.graph_cases([("test", frame)], dict(values, dE_dstrain=np.ones((3, 3)))))


def test_load_saved_arrays_checks_archive_layout_and_hashes(tmp_path):
    values = np.arange(6, dtype=np.float64).reshape(2, 3)
    record = runner.save_arrays(tmp_path, "test", {"forces": values})
    np.testing.assert_equal(runner.load_arrays(tmp_path, record)["forces"], values)
    for invalid in ("../test.npz", str(tmp_path / "test.npz"), "test.json"):
        with pytest.raises(ValueError, match="local array"):
            runner.load_arrays(tmp_path, dict(record, file=invalid))
    with pytest.raises(ValueError, match="archive SHA256"):
        runner.load_arrays(tmp_path, dict(record, file_sha256="0"*64))
    with pytest.raises(ValueError, match="array manifest"):
        runner.load_arrays(tmp_path, dict(record, sha256="0"*64))
    for bad in (values.ravel(), values.view(np.int64), values + 1):
        other = runner.save_arrays(tmp_path, "test", {"forces": bad})
        with pytest.raises(ValueError, match="array manifest"):
            runner.load_arrays(tmp_path, dict(record, file_sha256=other["file_sha256"]))
    other = runner.save_arrays(tmp_path, "test", {"stress": values})
    with pytest.raises(ValueError, match="array names"):
        runner.load_arrays(tmp_path, dict(record, file_sha256=other["file_sha256"]))
