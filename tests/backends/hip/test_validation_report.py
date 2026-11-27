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


def test_hardware_gate_uses_shared_loader_before_opening_the_device(tmp_path, monkeypatch):
    fake = SimpleNamespace(device_count=lambda: 0)
    monkeypatch.setitem(sys.modules, "turbomace._hip_backend", SimpleNamespace(load_backend=lambda: fake))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--output", str(tmp_path)])
    with pytest.raises(RuntimeError, match="no AMD device"):
        runner["main"]()
    assert not list(tmp_path.iterdir())


def write_test_results(path, last="passed"):
    suite = ET.Element("testsuite")
    for mode in ("exact-fp32", "exact-fp64", "spline-fp32", "spline-fp64"):
        outcome = last if mode == "spline-fp32" else "passed"
        if outcome != "missing":
            case = ET.SubElement(suite, "testcase", classname="tests.backends.hip.test_hip_inference",
                                 name=f"test_all_variants_against_cpu_and_oracle[{mode}]")
            if outcome == "skipped":
                ET.SubElement(case, "skipped")
    optional = ET.SubElement(suite, "testcase", name="test_two_gpus")
    ET.SubElement(optional, "skipped")
    ET.ElementTree(suite).write(path)


@pytest.mark.parametrize("expected,matches", [
    (None, True), ("gfx90a", True), ("gfx90a:xnack-", True),
    ("gfx942", False), ("gfx90a:xnack+", False),
])
def test_only_primary_architecture_can_qualify(tmp_path, monkeypatch, expected, matches):
    devices = [
        {"index": 0, "name": "MI210", "architecture": "gfx90a:sramecc+:xnack-", "wave_size": 64},
        {"index": 1, "name": "MI300X", "architecture": "gfx942", "wave_size": 64},
    ]
    hip = SimpleNamespace(device_count=lambda: len(devices), device_info=devices.__getitem__,
                          build_info=lambda: {}, runtime_version=lambda: 60342134)
    monkeypatch.setitem(sys.modules, "turbomace._hip_backend", SimpleNamespace(load_backend=lambda: hip))
    args = [str(SCRIPT), "--output", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args if expected is None else [*args, "--expected-gfx", expected])
    monkeypatch.setattr(runner["subprocess"], "check_output", lambda *args, **kwargs: "test")
    monkeypatch.setattr(runner["importlib"], "import_module", lambda name: None)

    def start_pytest(command, **kwargs):
        assert matches, "wrong target must fail before starting pytest"
        junit_option = next(arg for arg in command if arg.startswith("--junitxml="))
        write_test_results(Path(junit_option.split("=", 1)[1]))
        return SimpleNamespace(stdout=(), wait=lambda: 0)

    monkeypatch.setattr(runner["subprocess"], "Popen", start_pytest)
    assert runner["main"]() == (0 if matches else 1)
    record = json.loads((tmp_path / "environment.json").read_text())
    assert record["qualification_device"] == devices[0]
    assert record["devices"] == devices
    assert record["expected_gfx"] == expected
    if matches:
        assert record["counts"]["passed"] == 4
    else:
        assert record["exit_code"] == 1 and "logical HIP device 0" in record["report_error"]
        assert not (tmp_path / "pytest.xml").exists()


@pytest.mark.parametrize("last", ["passed", "skipped", "missing"])
def test_both_precisions_and_radial_modes_must_run(tmp_path, last):
    xml = tmp_path / "pytest.xml"
    write_test_results(xml, last)
    result = qualification_results(xml, 0)
    assert result["exit_code"] == (0 if last == "passed" else 1)
    assert result["counts"]["passed"] == (4 if last == "passed" else 3)
    assert result["counts"]["skipped"] == (2 if last == "skipped" else 1)
    assert result["required_cases"]["test_all_variants_against_cpu_and_oracle[spline-fp32]"] == last
    assert qualification_results(xml, 3)["exit_code"] == 3


def test_incomplete_report_cannot_pass(tmp_path):
    xml = tmp_path / "pytest.xml"
    xml.write_text("<testsuites>")
    result = qualification_results(xml, 0)
    assert result["exit_code"] == 1 and "report_error" in result
