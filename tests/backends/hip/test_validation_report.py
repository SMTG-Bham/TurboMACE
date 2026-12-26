"""CPU-only checks of the acceptance decision made from pytest's hardware report."""
import json
from pathlib import Path
from runpy import run_path
import sys
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts/hip/validate.py"
runner = run_path(str(SCRIPT))
qualification_results = runner["qualification_results"]


@pytest.mark.parametrize("failure,diagnostic", [
    ("loader", "runtime unavailable"), ("device", "no AMD device"),
    ("image", "missing image"), ("dependency", "missing oracle"),
])
def test_preflight_failure_replaces_previous_qualification(tmp_path, monkeypatch, failure, diagnostic):
    report = tmp_path / "environment.json"
    report.write_text('{"status":"passed","exit_code":0}')
    write_test_results(tmp_path / "pytest.xml")
    (tmp_path / "pytest.log").write_text("previous tests passed")
    devices = [] if failure == "device" else [{"index": 0, "architecture": "gfx90a"}]

    def image(index):
        assert index == 0
        if failure == "image":
            raise RuntimeError("missing image")

    def load():
        assert json.loads(report.read_text())["status"] == "running"
        assert not (tmp_path / "pytest.xml").exists() and not (tmp_path / "pytest.log").exists()
        if failure == "loader":
            raise RuntimeError("runtime unavailable")
        return SimpleNamespace(device_count=lambda: len(devices), device_info=devices.__getitem__, check_device=image,
                               build_info=lambda: {}, runtime_version=lambda: 60342134)

    def dependency(name):
        assert failure == "dependency"
        raise ImportError("missing oracle")

    monkeypatch.setitem(sys.modules, "turbomace._hip_backend", SimpleNamespace(load_backend=load))
    monkeypatch.setattr(runner["importlib"], "import_module", dependency)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--output", str(tmp_path)])
    assert runner["main"]() == 1
    record = json.loads(report.read_text())
    assert record["status"] == "failed" and record["exit_code"] == 1 and record["finished"]
    assert diagnostic in record["report_error"] and "pytest_exit_code" not in record
    assert "counts" not in record and not (tmp_path / "pytest.xml").exists()
    if failure != "loader":
        assert record["devices"] == devices and record["runtime_version"] == 60342134
    assert bool(record.get("kernel_image_resolved")) == (failure == "dependency")
    if failure in ("image", "dependency"):
        assert record["qualification_device"] == devices[0]


def test_second_validation_cannot_replace_an_active_attempt(tmp_path, monkeypatch):
    import fcntl

    report = tmp_path / "environment.json"
    report.write_text('{"status":"running","started":"first attempt"}')
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--output", str(tmp_path)])
    with (tmp_path / ".validation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert runner["main"]() == 1
    assert json.loads(report.read_text())["started"] == "first attempt"


def write_test_results(path, last="passed", *, dispersion=False):
    suite = ET.Element("testsuite")
    for mode in ("exact-fp32", "exact-fp64", "spline-fp32", "spline-fp64"):
        ET.SubElement(suite, "testcase", classname="tests.backends.hip.test_hip_runtime",
                      name=f"test_subgroup_workspace_lifetime[{mode}]")
        outcome = last if mode == "spline-fp32" else "passed"
        if outcome != "missing":
            case = ET.SubElement(suite, "testcase", classname="tests.backends.hip.test_hip_inference",
                                 name=f"test_all_variants_against_cpu_and_oracle[{mode}]")
            if outcome == "skipped":
                ET.SubElement(case, "skipped")
    if dispersion:
        for kind, params in (("d3", "P1"), ("d4", "Q2")):
            for precision in ("fp32", "fp64"):
                ET.SubElement(suite, "testcase", classname="tests.backends.hip.test_hip_dispersion",
                              name=f"test_combined_model_on_amd[{precision}-{kind}]")
            ET.SubElement(suite, "testcase", classname="tests.bench.test_hip_dispersion_bench",
                          name=f"test_resident_stage_report[{kind}]")
            name = f"test_native_and_resident_match_pinned_dispersion_oracles[hip-{kind}-periodic-skewed_triclinic-{params}]"
            ET.SubElement(suite, "testcase", classname="tests.dispersion.test_dispersion_cuda", name=name)
        ET.SubElement(suite, "testcase", classname="tests.dispersion.test_dispersion_cuda",
                      name="test_d4_minres_charge_update_and_resident_parity[hip]")
    optional = ET.SubElement(suite, "testcase", name="test_two_gpus")
    ET.SubElement(optional, "skipped", message="requires two AMD devices")
    ET.ElementTree(suite).write(path)


@pytest.mark.parametrize("expected,matches", [
    (None, True), ("gfx90a", True), ("gfx90a:xnack-", True),
    ("gfx942", False), ("gfx90a:xnack+", False),
])
@pytest.mark.parametrize("dispersion", [False, True])
def test_only_primary_architecture_can_qualify(tmp_path, monkeypatch, expected, matches, dispersion):
    devices = [
        {"index": 0, "name": "MI210", "architecture": "gfx90a:sramecc+:xnack-", "wave_size": 64},
        {"index": 1, "name": "MI300X", "architecture": "gfx942", "wave_size": 64},
    ]
    checked = []
    binary = tmp_path / "example.so"
    binary.write_bytes(b"test")
    hip = SimpleNamespace(__file__=str(binary), device_count=lambda: len(devices),
                          device_info=devices.__getitem__, check_device=checked.append,
                          build_info=lambda: {"has_experimental_dispersion": dispersion}, runtime_version=lambda: 60342134)
    monkeypatch.setitem(sys.modules, "turbomace._hip_backend", SimpleNamespace(load_backend=lambda: hip))
    args = [str(SCRIPT), "--output", str(tmp_path), "--expected-wave-size", "64"]
    monkeypatch.setattr(sys, "argv", args if expected is None else [*args, "--expected-gfx", expected])
    monkeypatch.setattr(runner["subprocess"], "check_output", lambda *args, **kwargs: "test")
    monkeypatch.setattr(runner["importlib"], "import_module", lambda name: None)

    def start_pytest(command, **kwargs):
        assert matches, "wrong target must fail before starting pytest"
        assert ("tests/dispersion/test_dispersion_cuda.py" in command) == dispersion
        assert ("tests/bench/test_hip_dispersion_bench.py" in command) == dispersion
        junit_option = next(arg for arg in command if arg.startswith("--junitxml="))
        write_test_results(Path(junit_option.split("=", 1)[1]), dispersion=dispersion)
        return SimpleNamespace(stdout=(), wait=lambda: 0)

    monkeypatch.setattr(runner["subprocess"], "Popen", start_pytest)
    assert runner["main"]() == (0 if matches else 1)
    assert checked == ([0] if matches else [])
    record = json.loads((tmp_path / "environment.json").read_text())
    assert record["qualification_device"] == devices[0]
    assert record["devices"] == devices
    assert record["expected_gfx"] == expected
    assert record["extension"] == {"file": binary.name, "sha256": runner["digest"](binary)}
    if matches:
        assert record["counts"]["passed"] == (17 if dispersion else 8)
    else:
        assert record["exit_code"] == 1 and "logical HIP device 0" in record["report_error"]
        assert not (tmp_path / "pytest.xml").exists()


@pytest.mark.parametrize("last", ["passed", "skipped", "missing"])
def test_both_precisions_and_radial_modes_must_run(tmp_path, last):
    xml = tmp_path / "pytest.xml"
    write_test_results(xml, last)
    result = qualification_results(xml, 0)
    assert result["exit_code"] == (0 if last == "passed" else 1)
    assert result["counts"]["passed"] == (8 if last == "passed" else 7)
    assert result["counts"]["skipped"] == (2 if last == "skipped" else 1)
    assert result["required_cases"]["test_all_variants_against_cpu_and_oracle[spline-fp32]"] == last
    assert qualification_results(xml, 3)["exit_code"] == 3
    assert result["skipped_cases"][-1]["reason"] == "requires two AMD devices"


@pytest.mark.parametrize("status", ["skipped", "missing", "failure", "duplicate"])
def test_no_subgroup_case_can_be_omitted(tmp_path, status):
    xml = tmp_path / "pytest.xml"
    write_test_results(xml)
    tree = ET.parse(xml)
    name = "test_subgroup_workspace_lifetime[spline-fp64]"
    case = next(c for c in tree.iter("testcase") if c.get("name") == name)
    if status == "missing":
        tree.getroot().remove(case)
    elif status == "duplicate":
        ET.SubElement(tree.getroot(), "testcase", **case.attrib)
    else:
        ET.SubElement(case, status)
    tree.write(xml)
    result = qualification_results(xml, 0)
    assert result["exit_code"] == 1 and result["required_cases"][name] == status


@pytest.mark.parametrize("status", ["error", "failure", "skipped"])
def test_other_errors_and_unexplained_skips_invalidate_the_record(tmp_path, status):
    xml = tmp_path / "pytest.xml"
    write_test_results(xml)
    tree = ET.parse(xml)
    case = ET.SubElement(tree.getroot(), "testcase", name="other")
    ET.SubElement(case, status)
    tree.write(xml)
    assert qualification_results(xml, 0)["exit_code"] == 1


def test_wave_size_comes_from_the_device_used_for_inference(tmp_path, monkeypatch):
    devices = [{"index": 0, "architecture": "gfx1100", "wave_size": 32},
               {"index": 1, "architecture": "gfx90a", "wave_size": 64}]
    hip = SimpleNamespace(device_count=lambda: 2, device_info=devices.__getitem__, build_info=lambda: {},
                          runtime_version=lambda: 60342134)
    monkeypatch.setitem(sys.modules, "turbomace._hip_backend", SimpleNamespace(load_backend=lambda: hip))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--output", str(tmp_path), "--expected-wave-size", "64"])
    assert runner["main"]() == 1
    record = json.loads((tmp_path / "environment.json").read_text())
    assert record["expected_wave_size"] == 64
    assert "logical HIP device 0 reports 32" in record["report_error"]


def test_incomplete_report_cannot_pass(tmp_path):
    xml = tmp_path / "pytest.xml"
    xml.write_text("<testsuites>")
    result = qualification_results(xml, 0)
    assert result["exit_code"] == 1 and "report_error" in result


@pytest.mark.parametrize("status", ["passed", "absent", "skipped", "failure", "other-module", "duplicate"])
def test_polar_checks_cannot_skip_a_precision_or_substitute_a_case(tmp_path, status):
    xml = tmp_path / "pytest.xml"
    write_test_results(xml)
    suite = ET.parse(xml).getroot()
    for kind in ("synthetic", "trained"):
        for precision in ("fp32", "fp64"):
            name = f"test_hip_polar[{kind}-{precision}]"
            outcome = status if name == "test_hip_polar[trained-fp64]" else "passed"
            if outcome == "absent":
                continue
            module = "test_hip_inference" if outcome == "other-module" else "test_hip_polar"
            case = ET.SubElement(suite, "testcase", classname="tests.backends.hip." + module, name=name)
            if outcome in ("skipped", "failure"):
                ET.SubElement(case, outcome)
            if outcome == "duplicate":
                ET.SubElement(suite, "testcase", **case.attrib)
    ET.ElementTree(suite).write(xml)
    record = qualification_results(xml, 0, polar=True)
    assert len(record["required_cases"]) == 12
    assert record["exit_code"] == (0 if status == "passed" else 1)


def test_polar_model_request_records_digest_and_requires_cases(tmp_path, monkeypatch):
    import hashlib

    path = tmp_path / "trained.tmace"
    path.write_bytes(b"fixture")
    gpu = {"index": 0, "name": "MI210", "architecture": "gfx90a", "wave_size": 64}
    hip = SimpleNamespace(device_count=lambda: 1, device_info=lambda i: gpu, check_device=lambda i: None,
                          build_info=lambda: {}, runtime_version=lambda: 60342134)
    monkeypatch.setitem(sys.modules, "turbomace._hip_backend", SimpleNamespace(load_backend=lambda: hip))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--output", str(tmp_path), "--polar-model", str(path)])
    monkeypatch.setattr(runner["subprocess"], "check_output", lambda *args, **kwargs: "test")
    monkeypatch.setattr(runner["importlib"], "import_module", lambda name: None)

    def only_generic_cases(command, **kwargs):
        assert kwargs["env"]["TM_HIP_POLAR_MODEL"] == str(path)
        write_test_results(tmp_path / "pytest.xml")
        return SimpleNamespace(stdout=(), wait=lambda: 0)

    monkeypatch.setattr(runner["subprocess"], "Popen", only_generic_cases)
    assert runner["main"]() == 1
    record = json.loads((tmp_path / "environment.json").read_text())
    assert record["polar_model"] == {"file": path.name, "sha256": hashlib.sha256(b"fixture").hexdigest()}
    assert record["required_cases"]["test_hip_polar[trained-fp64]"] == "missing"


def test_extension_change_during_validation_invalidates_the_run(tmp_path, monkeypatch):
    binary = tmp_path / "image.so"
    binary.write_bytes(b"before")
    gpu = {"index": 0, "architecture": "gfx942", "wave_size": 64}
    hip = SimpleNamespace(__file__=str(binary), device_count=lambda: 1, device_info=lambda i: gpu,
                          check_device=lambda i: None, build_info=lambda: {}, runtime_version=lambda: 60342134)
    monkeypatch.setitem(sys.modules, "turbomace._hip_backend", SimpleNamespace(load_backend=lambda: hip))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--output", str(tmp_path)])
    monkeypatch.setattr(runner["subprocess"], "check_output", lambda *args, **kwargs: "test")
    monkeypatch.setattr(runner["importlib"], "import_module", lambda name: None)

    def rebuild(command, **kwargs):
        write_test_results(tmp_path / "pytest.xml")
        binary.write_bytes(b"after")
        return SimpleNamespace(stdout=(), wait=lambda: 0)

    monkeypatch.setattr(runner["subprocess"], "Popen", rebuild)
    assert runner["main"]() == 1
    record = json.loads((tmp_path / "environment.json").read_text())
    assert record["status"] == "failed" and "extension changed" in record["report_error"]
    assert record["extension"]["sha256"] != runner["digest"](binary)


def test_advertised_dispersion_requires_completed_checks(tmp_path):
    path = tmp_path / "report.xml"
    write_test_results(path)
    missing = qualification_results(path, 0, dispersion=True)
    assert missing["exit_code"] == 1
    assert missing["required_cases"]["test_combined_model_on_amd[fp64-d3]"] == "missing"
    write_test_results(path, dispersion=True)
    tree = ET.parse(path)
    case = next(case for case in tree.iter("testcase") if case.get("name") == "test_resident_stage_report[d4]")
    ET.SubElement(case, "skipped")
    tree.write(path)
    skipped = qualification_results(path, 0, dispersion=True)
    assert skipped["exit_code"] == 1
    assert skipped["required_cases"]["test_resident_stage_report[d4]"] == "skipped"
