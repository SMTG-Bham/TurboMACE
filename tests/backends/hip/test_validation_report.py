"""CPU-only checks of the acceptance decision made from pytest's hardware report."""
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


@pytest.mark.parametrize("last", ["passed", "skipped", "missing"])
def test_both_precisions_and_radial_modes_must_run(tmp_path, last):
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
    xml = tmp_path / "pytest.xml"
    ET.ElementTree(suite).write(xml)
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
