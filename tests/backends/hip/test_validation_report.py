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
    props = ET.SubElement(suite, "properties")
    cases = [("nonlinear", None), ("test", "a"), ("test", "b")]
    ET.SubElement(props, "property", name="turbomace.hip.fp64.cases", value=json.dumps(cases))
    for radial in ("exact", "spline"):
        cpu = dict(isa="base", file="_core.so", sha256="7" * 64, compile_features=[])
        ET.SubElement(props, "property", name=f"turbomace.hip.cpu_reference.{radial}", value=json.dumps(cpu))
        for variant, head in cases:
            tables = ({"cpu": {"radial 4 exact": 0}, "hip": {"radial 4 exact": 0}} if radial == "exact" else
                      {"cpu": {"radial 4 cubic": 128}, "hip": {"radial 4 cubic": 256}})
            errors = {key: dict(index=[0] * ndim, hip=1e-10, cpu=0., absolute=1e-10, scale=1., scaled=1e-10)
                      for ndim, key in enumerate(("energy", "forces", "stress"), 1)}
            row = dict(variant=variant, head=head, limit=1e-9, errors=errors, radial_bytes=tables)
            ET.SubElement(props, "property", name=f"turbomace.hip.fp64.{radial}", value=json.dumps(row))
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


def write_polar_results(xml, status="passed"):
    import numpy as np

    from support.hip_accuracy import compare_polar, polar_shapes
    from support.polar_cases import structures, with_inputs

    atoms = with_inputs(structures())
    write_test_results(xml)
    suite = ET.parse(xml).getroot()
    for kind in ("synthetic", "trained"):
        for precision in ("fp32", "fp64"):
            name = f"test_hip_polar[{kind}-{precision}]"
            model = dict(sha256="a" * 64 if kind == "trained" else None, interactions=1, elements=83)
            for group in [[a] for a in atoms] + [atoms]:
                counts = np.array([len(a) for a in group])
                outputs = {k: np.zeros(shape) for k, shape in polar_shapes(counts, "stress").items()}
                rows = []
                compare_polar(outputs, outputs, counts, precision, "stress", rows.append)
                row = dict(atoms=counts.tolist(), pbc=[a.pbc.tolist() for a in group], errors=rows[0], model=model,
                           total_charges=[a.info["total_charge"] for a in group])
                ET.SubElement(suite.find("properties"), "property", name=f"turbomace.hip.polar.{kind}-{precision}",
                              value=json.dumps(row))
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


@pytest.mark.parametrize("status", ["passed", "absent", "skipped", "failure", "other-module", "duplicate"])
def test_polar_checks_cannot_skip_a_precision_or_substitute_a_case(tmp_path, status):
    xml = tmp_path / "pytest.xml"
    write_polar_results(xml, status)
    record = qualification_results(xml, 0, polar_sha256="a" * 64)
    assert "report_error" not in record and len(record["polar_comparisons"]["trained-fp32"]) == 6
    assert len(record["required_cases"]) == 12
    assert record["exit_code"] == (0 if status == "passed" else 1)


@pytest.mark.parametrize("problem", [
    "digest", "architecture", "missing", "duplicate", "pbc", "size", "index", "limit", "over", "nonfinite", "scaled",
    "repeat-bulk",
])
def test_recheck_polar_reports_with_passing_test_ids(tmp_path, problem):
    xml = tmp_path / "pytest.xml"
    write_polar_results(xml)
    report = ET.parse(xml)
    props = report.find("properties")
    slab = props.findall("property[@name='turbomace.hip.polar.trained-fp32']")[2]
    data = json.loads(slab.get("value"))
    error = data["errors"]["stress"]
    if problem == "digest":
        data["model"]["sha256"] = "b" * 64
    elif problem == "architecture":
        data["model"]["interactions"] = 2
    elif problem == "missing":
        props.remove(slab)
    elif problem == "duplicate":
        props.append(slab)
    elif problem == "repeat-bulk":
        group = props.findall("property[@name='turbomace.hip.polar.trained-fp32']")
        group[3].set("value", group[0].get("value"))
    elif problem == "pbc":
        data["pbc"][0][2] = True
    elif problem == "size":
        data["atoms"] = [4]
    elif problem == "index":
        data["errors"]["spin_charge_density"]["index"] = [8, 1, 3]
    elif problem == "limit":
        error["limit"] = 1e-3
    elif problem == "over":
        error.update(hip=3e-5, absolute=3e-5, scaled=3e-5)
    elif problem == "nonfinite":
        error["cpu"] = float("nan")
    else:
        error["scaled"] = 1e-12
    slab.set("value", json.dumps(data))
    report.write(xml)
    result = qualification_results(xml, 0, polar_sha256="a" * 64)
    assert result["exit_code"] == 1 and "POLAR" in result["report_error"]
    assert "trained-fp32" in result["polar_comparisons"]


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


def test_all_required_hardware_ids_match_pytest_collection(tmp_path):
    """Check the complete inventory without an AMD device. TorchSim is an optional test dependency."""
    from support.process_helpers import ROOT, python_env, run_python

    path = tmp_path / "collected.json"
    run_python("""
import importlib.util, json, pathlib, pytest, sys

class Inventory:
    def pytest_collection_finish(self, session):
        ids = [item.nodeid for item in session.items]
        data = dict(ids=ids, torchsim=importlib.util.find_spec("torch_sim") is not None)
        pathlib.Path(sys.argv[1]).write_text(json.dumps(data))

args = ["--collect-only", "-q", "-m", "hip", "-p", "no:cacheprovider", "tests/backends/hip",
        "tests/dispersion/test_dispersion_cuda.py", "tests/bench/test_hip_dispersion_bench.py",
        "tests/bench/test_hip_regen.py", "tests/bench/test_hip_rebuild.py",
        "tests/domain_decomposition/test_hip_domain_runs.py", "tests/domain_decomposition/test_hip_domains.py",
        "tests/interfaces/test_lammps_hip.py", "tests/pimd/test_pimd_ipi.py"]
if importlib.util.find_spec("torch_sim") is not None:
    args.append("tests/qualification/test_torchsim_skin.py")
raise SystemExit(pytest.main(args, plugins=[Inventory()]))
""", path, env=python_env(remove=("PYTEST_ADDOPTS",)), cwd=ROOT)
    collected = json.loads(path.read_text())
    suites = set(runner["SUITES"])
    if not collected["torchsim"]:
        suites.difference_update(("torchsim", "torchsim-water"))
    required = runner["pytest_selection"](suites, dispersion=True, polar=True, only_required=True)
    assert sorted(collected["ids"]) == sorted(required)


@pytest.mark.parametrize("suites, dispersion, polar, count", [
    ([], False, False, 8), ([], True, True, 21), (["resident", "simulation"], False, False, 52),
    (["neighbors", "device-graph"], True, False, 38), (["torchsim", "torchsim"], False, True, 16),
    (["dispersion"], True, False, 46), (["inference", "tiling"], True, False, 79),
    (["domains"], False, False, 10), (["domains-8"], False, False, 9),
    (["ipi", "lammps", "kokkos", "torchsim-water"], False, False, 23),
    (runner["SUITES"], True, True, 237),
])
def test_small_selection_keeps_core_and_all_requested_tests(suites, dispersion, polar, count):
    paths = runner["pytest_selection"](suites, dispersion=dispersion, polar=polar, only_required=True)
    assert len(set(paths)) == len(paths) == count
    assert all("::test_" in path for path in paths)
    assert "tests/backends/hip/test_hip_inference.py::test_all_variants_against_cpu_and_oracle[spline-fp64]" in paths
    assert "tests/backends/hip/test_hip_runtime.py::test_subgroup_workspace_lifetime[exact-fp32]" in paths
    assert any("test_hip_polar[trained-fp64]" in path for path in paths) == polar
    assert any("test_combined_model_on_amd" in path for path in paths) == dispersion


def add_tiling_records(root):
    """Complete but synthetic records for the two topology versions and five reduction settings."""
    for name in runner["suite_cases"](["tiling"]):
        rows = []
        if name.startswith("test_tile_replay_inputs["):
            for v, edges in ((7, 1226), (8, 1102)):
                for cols, rec, keep in ((0, False, 0), (0, True, 0), (8, False, 0), (64, False, 0),
                                        (64, True, 0), (1 << 20, False, 0), (0, False, 1)):
                    wide = keep or cols == 1 << 20
                    rows.append(dict(version=v, atoms=22, edges=edges, keep=keep, columns=cols, recompute=rec,
                                     tile_rows_active=7, tile_layer_count=2, tile_keep_mask=0xffffffff if keep else 0,
                                     tile_keep_fallbacks=0, tile_arena=1024, tile_input_replay_ops=2 if rec else 0,
                                     tile_replay_ops=0 if wide else 4 if cols else 8,
                                     tile_kept_value_bytes=2816 if wide else 1408 if cols else 0,
                                     node_arena_used=4096 if rec else 4608, node_values=5120))
        elif name.startswith("test_hip_tiled_system_virial_limit["):
            systems = int(name.split("[")[1].split("-")[0])
            atoms = {1: 16, 64: 204, 65: 208}[systems]
            for mode, lazy in ((1, 0), (0, 0), (-1, 0), (-1, 1), (1, 1)):
                summed = systems <= 64 and (mode == 0 or mode == -1 and lazy == 1)
                rows.append(dict(mode=mode, lazy=lazy, per_system=int(summed), tile_rows=7, atoms=atoms,
                                 systems=systems, stress_max=1.e-13, stress_scaled=5.e-14,
                                 capacity=72 * (7 + systems if summed else atoms)))
        if rows:
            ET.SubElement(root.find("properties"), "property", name="turbomace.hip.tiling." + name,
                          value=json.dumps(rows))


@pytest.mark.parametrize("fault", [
    "missing", "duplicate", "fewer", "same graph", "graph slots", "reused mask", "fallback", "untiled",
    "no data", "alignment", "replay", "full", "node memory", "recompute", "no input ops", "negative", "layers",
    "virial rows", "virial mode", "65 systems", "virial bytes", "no saving", "nan", "inaccurate", "type",
])
def test_tiling_measurements_reject_wrong_policies_and_missing_inputs(tmp_path, fault):
    path = tmp_path / "report.xml"
    write_test_results(path)
    tree = ET.parse(path)
    root = tree.getroot()
    for name, module in runner["suite_cases"](["tiling"]).items():
        ET.SubElement(root, "testcase", name=name, classname=module)
    add_tiling_records(root)
    tree.write(path)
    result = qualification_results(path, 0, suites=["tiling"])
    assert not result["exit_code"] and len(result["tiling"]) == 12
    replay = result["tiling"]["test_tile_replay_inputs[three_layers-fp64-exact]"]
    assert replay[1]["node_arena_delta_bytes"] == -512 and replay[2]["replay_ops_saved_per_tile"] == 4
    assert result["tiling"]["test_hip_tiled_system_virial_limit[1-fp64]"][1]["capacity_saved"] == 576
    props = root.find("properties")
    by_name = {item.get("name").removeprefix("turbomace.hip.tiling."): item for item in props}
    prop = by_name["test_tile_replay_inputs[three_layers-fp64-exact]"]
    values = json.loads(prop.get("value"))
    if fault == "missing":
        props.remove(prop)
    elif fault == "duplicate":
        props.append(prop)
    elif fault == "fewer":
        values.pop()
    elif fault == "same graph":
        for r in values:
            r["edges"] = values[0]["edges"]
    elif fault in ("virial rows", "virial mode", "65 systems", "virial bytes", "no saving", "nan", "inaccurate", "type"):
        n = 65 if fault == "65 systems" else 1
        prop = by_name[f"test_hip_tiled_system_virial_limit[{n}-fp64]"]
        values = json.loads(prop.get("value"))
        if fault == "virial rows":
            values.pop()
        else:
            values[1].update({"virial mode": dict(lazy=1), "65 systems": dict(per_system=1),
                              "virial bytes": dict(capacity=1), "no saving": dict(capacity=72*16),
                              "nan": dict(stress_max=float("nan")), "type": dict(stress_max=True),
                              "inaccurate": dict(stress_max=1.e-9, stress_scaled=1.e-10)}[fault])
    else:
        i, change = {"graph slots": (0, dict(tile_input_replay_ops=2)), "reused mask": (6, dict(tile_keep_mask=0)),
                     "fallback": (1, dict(tile_keep_fallbacks=1)), "untiled": (2, dict(tile_rows_active=0)),
                     "no data": (6, dict(tile_kept_value_bytes=0)), "alignment": (1, dict(tile_kept_value_bytes=1)),
                     "replay": (5, dict(tile_replay_ops=1)), "full": (5, dict(tile_kept_value_bytes=176)),
                     "node memory": (4, dict(node_values=1)), "recompute": (1, dict(recompute=1)),
                     "no input ops": (1, dict(tile_input_replay_ops=0)), "negative": (4, dict(tile_replay_ops=-1)),
                     "layers": (1, dict(tile_layer_count=1))}[fault]
        values[i].update(change)
    prop.set("value", json.dumps(values))
    tree.write(path)
    result = qualification_results(path, 0, suites=["tiling"])
    assert result["exit_code"] == 1 and "Invalid tiling measurements" in result["report_error"]


def add_graph_records(root):
    record = run_path(str(Path(__file__).with_name("test_hip_inference.py")))["_record_device_graph"]

    def emit(label, value):
        ET.SubElement(root.find("properties"), "property", name=label, value=value)

    for name in runner["suite_cases"](["device-graph"]):
        count = 8 if "prepared" in name else 2
        data = dict(hip_device_graph_builds=count, hip_device_graph_verified=count,
                    hip_device_graph_rejected=0, hip_host_graph_builds=0,
                    hip_sort_workspace_max_bytes=96, hip_scan_workspace_max_bytes=48)
        record(dict(data, unrelated=888), name, emit)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "extra", "fallback", "rejected", "unverified",
                                   "too_few", "workspace", "negative", "wrong_type", "scan", "malformed"])
def test_device_graph_requires_verified_builds_and_workspace(tmp_path, fault):
    path = tmp_path / "report.xml"
    write_test_results(path)
    root = ET.parse(path).getroot()
    for name, module in runner["suite_cases"](["device-graph"]).items():
        ET.SubElement(root, "testcase", name=name, classname=module)
    add_graph_records(root)
    properties = root.find("properties")
    entries = [item for item in properties if item.get("name").startswith("turbomace.hip.device_graph.")]
    prop = entries[-1] if fault == "too_few" else entries[0]
    row = json.loads(prop.get("value"))
    if fault == "missing":
        properties.remove(prop)
    elif fault == "duplicate":
        properties.append(prop)
    elif fault == "extra":
        ET.SubElement(properties, "property", name=prop.get("name") + "other", value=json.dumps(row))
    elif fault == "fallback":
        row["hip_host_graph_builds"] = 1
    elif fault == "rejected":
        row["hip_device_graph_rejected"] = 1
    elif fault == "unverified":
        row["hip_device_graph_verified"] -= 1
    elif fault == "too_few":
        row.update(hip_device_graph_builds=2, hip_device_graph_verified=2)
    elif fault == "workspace":
        row["hip_sort_workspace_max_bytes"] = 0
    elif fault == "negative":
        row["hip_scan_workspace_max_bytes"] = -1
    elif fault == "wrong_type":
        row["hip_device_graph_rejected"] = False
    elif fault == "scan":
        row["hip_scan_workspace_max_bytes"] = 0
    prop.set("value", "{" if fault == "malformed" else json.dumps(row))
    ET.ElementTree(root).write(path)
    if fault == "scan":
        assert qualification_results(path, 0, suites=["device-graph"])["exit_code"] == 0
    result = qualification_results(path, 0, suites=["device-graph"], require_scan=True)
    assert result["exit_code"] == 1 and "device graph" in result["report_error"]


def add_lammps_records(root, modules):
    properties = ET.SubElement(root, "properties")
    for name in modules:
        if name.startswith("test_hip_lammps["):
            mode, n, precision = name.split("[")[1][:-1].split("-")
            n = int(n)
            profiles = [dict(rank=i, device=i, calls=10, builds=4, owned=216 // n, edges=3840, ghosts=210,
                             peak_device_buffer_bytes=32304, peak_rss_bytes=98304, mpi_staged_bytes=1024 * (n - 1),
                             pinned_bytes=2048 * (n - 1)) for i in range(n)]
            prefix = "KOKKOS " if mode == "KK_HIP" else ""
            row = dict(atoms=216, mpi_grid=[1, 1, n], precision=precision, rank_profiles=profiles,
                       pair_style=f"HIP device 0 on rank 0, {prefix}host-staged MPI exchange")
            ET.SubElement(properties, "property", name="turbomace.hip.lammps." + name, value=json.dumps(row))
    return properties


@pytest.mark.parametrize("fault", ["missing", "duplicate", "precision", "grid", "backend", "ownership", "rank",
                                   "negative", "empty", "staging", "calls", "workspace", "rss", "float"])
def test_both_plugin_reports_must_cover_all_ranks(tmp_path, fault):
    path = tmp_path / "report.xml"
    write_test_results(path)
    tree = ET.parse(path)
    root = tree.getroot()
    suites = ["lammps", "kokkos"]
    cases = runner["suite_cases"](suites)
    for name, module in cases.items():
        ET.SubElement(root, "testcase", name=name, classname="tests.interfaces." + module)
    props = add_lammps_records(root, cases)
    tree.write(path)
    result = qualification_results(path, 0, suites=suites)
    assert result["exit_code"] == 0 and len(result["lammps"]) == 8
    assert sum(len(item["rank_profiles"]) for item in result["lammps"].values()) == 12

    item = next(p for p in props if p.get("name").endswith("[KK_HIP-2-fp64]"))
    row = json.loads(item.get("value"))
    if fault == "missing":
        props.remove(item)
    elif fault == "duplicate":
        props.append(item)
    elif fault == "precision":
        row["precision"] = "fp32"
    elif fault == "grid":
        row["mpi_grid"] = [1, 1, 1]
    elif fault == "backend":
        row["pair_style"] = row["pair_style"].replace("KOKKOS ", "")
    else:
        field, value = {"ownership": ("owned", 2), "rank": ("rank", 0), "negative": ("device", -1),
                        "empty": ("edges", 0), "staging": ("mpi_staged_bytes", 0), "calls": ("calls", 9),
                        "workspace": ("peak_device_buffer_bytes", 0), "rss": ("peak_rss_bytes", 0),
                        "float": ("ghosts", 2.5)}[fault]
        row["rank_profiles"][1][field] = value
    item.set("value", json.dumps(row))
    tree.write(path)
    result = qualification_results(path, 0, suites=suites)
    assert result["exit_code"] and "LAMMPS" in result["report_error"]


@pytest.mark.parametrize("suite, count, sample", [
    ("inference", 36, "test_hip_wave_sender[exact-fp32]"),
    ("tiling", 26, "test_hip_reservation_exhaustion_and_recovery"),
    ("dispersion", 38, "test_d4_resident_partial_periodicity_matches_the_host[hip]"),
    ("neighbors", 15, "test_regeneration_on_amd[8-fp32]"),
    ("device-graph", 6, "test_device_graph_sort_and_reuse[spline-fp32]"),
    ("resident", 20, "test_restart_and_microbatches[hip-modes]"),
    ("graphs", 8, "test_direct_io_pointer_replacement_and_node_energy_fallback[spline-fp32]"),
    ("hiprtc", 29, "test_buffered_convolution_gradients[att-exact-fp64]"),
    ("multi-gpu", 1, "test_multi_gpu_host_inference[embedding-spline-fp32]"),
    ("torchsim", 4, "test_torchsim_on_amd[fp64]"),
    ("simulation", 24, "test_native_step_dispatch[hip-torch-com]"),
    ("domains", 2, "test_hip_domain_runs[True]"),
    ("domains-8", 1, "test_hip_domains_on_rocm[8]"),
    ("lammps", 6, "test_hip_lammps[HIP-2-fp64]"),
    ("kokkos", 6, "test_hip_rejections[gpu_aware yes-on-requires host-staged MPI-KK_HIP]"),
    ("ipi", 1, "test_turbomace_ipi_client_serves_the_model_energy[hip:0]"),
    ("torchsim-water", 2, "test_trained_water_autobatched_runs_match_fresh_graphs[npt-hip]"),
])
def test_requested_suite_cannot_be_skipped_or_replaced(tmp_path, suite, count, sample):
    path = tmp_path / "report.xml"
    write_test_results(path)
    tree = ET.parse(path)
    if suite == "device-graph":
        add_graph_records(tree.getroot())
    if suite == "tiling":
        add_tiling_records(tree.getroot())
    modules = runner["suite_cases"]([suite])
    if suite in ("lammps", "kokkos"):
        add_lammps_records(tree.getroot(), modules)
    assert len(modules) == count and sample in modules
    for name, module in modules.items():
        case = ET.SubElement(tree.getroot(), "testcase", name=name, classname="tests.backends.hip." + module)
        if name == sample:
            selected = case
    tree.write(path)
    assert qualification_results(path, 0, suites=[suite])["exit_code"] == 0
    skip = ET.SubElement(selected, "skipped", message="optional dependency unavailable")
    tree.write(path)
    assert qualification_results(path, 0)["exit_code"] == 0
    result = qualification_results(path, 0, suites=[suite])
    assert result["exit_code"] == 1 and result["required_cases"][sample] == "skipped"
    selected.remove(skip)
    selected.set("classname", "wrong_module")
    tree.write(path)
    assert qualification_results(path, 0, suites=[suite])["required_cases"][sample] == "missing"
    selected.set("classname", modules[sample])
    ET.SubElement(tree.getroot(), "testcase", name=sample, classname=modules[sample])
    tree.write(path)
    result = qualification_results(path, 0, suites=[suite])
    assert result["exit_code"] == 1 and result["required_cases"][sample] == "duplicate"


def test_required_features_need_an_explicit_configuration(monkeypatch):
    check = runner["check_suites"]
    with pytest.raises(ValueError, match="unknown HIP suites"):
        runner["suite_cases"](["typo"])
    with pytest.raises(RuntimeError, match="two visible"):
        check(["multi-gpu"], [{}], None, {}, {})
    for env in ({}, {"TM_HIP_EXPERIMENTAL_GRAPH": "1", "TM_GRAPH": "0"}):
        with pytest.raises(RuntimeError, match="TM_HIP_EXPERIMENTAL_GRAPH"):
            check(["graphs"], [], None, env, {})
    for env in ({}, {"TM_HIP_RTC_LIBRARY": "relative.so"}):
        with pytest.raises(RuntimeError, match="TM_HIP_RTC_LIBRARY"):
            check(["hiprtc"], [], None, env, {})
    for threshold, verify in ((None, None), ("0", "1"), ("2", "1"), ("1", "0"), ("1", None)):
        env = {"TM_HIP_DEVICE_GRAPH_EDGES": threshold, "TM_HIP_DEVICE_GRAPH_CHECK": verify}
        with pytest.raises(RuntimeError, match="TM_HIP_DEVICE_GRAPH_EDGES=1"):
            check(["device-graph"], [], None, env, {})
    with pytest.raises(RuntimeError, match="dispersion build"):
        check(["dispersion"], [], None, {}, {"build": {}})
    cpu_torch = SimpleNamespace(version=SimpleNamespace(hip=None))
    monkeypatch.setattr(runner["importlib"], "import_module", lambda name: cpu_torch)
    check(["inference", "tiling"], [], None, {}, {})
    for name in ("resident", "neighbors", "device-graph", "dispersion"):
        with pytest.raises(RuntimeError, match="ROCm PyTorch"):
            check([name], [], None, {"TM_HIP_DEVICE_GRAPH_EDGES": "1", "TM_HIP_DEVICE_GRAPH_CHECK": "1"},
                  {"build": {"has_experimental_dispersion": True}})


@pytest.mark.parametrize("replace_provider", [False, True])
@pytest.mark.parametrize("required_only", [False, True])
def test_combined_suites_bind_the_compiler_and_test_both_devices(tmp_path, monkeypatch, replace_provider, required_only):
    provider = tmp_path / "compiler.so"
    provider.write_bytes(b"compiler")
    initial = runner["digest"](provider)
    checked = []
    hip = SimpleNamespace(device_count=lambda: 2, device_info=lambda i: {"index": i}, check_device=checked.append,
                          build_info=lambda: {"has_experimental_dispersion": True}, runtime_version=lambda: 60342134)
    torch = SimpleNamespace(__version__="2.7", version=SimpleNamespace(hip="6.3"),
                            cuda=SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "turbomace._hip_backend", SimpleNamespace(load_backend=lambda: hip))
    monkeypatch.setattr(runner["importlib"], "import_module", lambda name: torch)
    monkeypatch.setattr(runner["subprocess"], "check_output", lambda *args, **kw: "test")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--output", str(tmp_path), "--require", "resident",
                                      "--require", "hiprtc", "multi-gpu", "graphs", "torchsim", "simulation",
                                      "neighbors", "device-graph", "tiling", "inference", "dispersion"])
    if required_only:
        sys.argv.append("--only-required")
    monkeypatch.setenv("TM_HIP_RTC_LIBRARY", str(provider))
    switches = dict(TM_HIP_DEVICE_GRAPH_EDGES="1", TM_HIP_DEVICE_GRAPH_CHECK="1",
                    TM_GRAPH_SCRATCH="0", TM_SORTED_OFFSETS="0")
    for key, value in switches.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("TM_HIP_EXPERIMENTAL_GRAPH", "1")
    monkeypatch.delenv("TM_GRAPH", raising=False)

    def start(command, *, env, **kwargs):
        assert env["TM_HIP_RTC_LIBRARY"] == str(provider)
        assert switches.items() <= env.items()
        if required_only:
            assert "tests/backends/hip" not in command
            assert len([arg for arg in command if "::test_" in arg]) == 215
            assert "tests/bench/test_hip_regen.py::test_regen_measurement_on_amd[counts]" in command
        else:
            assert "tests/bench/test_hip_regen.py" in command and "tests/bench/test_hip_rebuild.py" in command
            assert "tests/qualification/test_torchsim_skin.py::test_autobatched_changing_cells_match_fresh_graphs" in command
        path = tmp_path / "pytest.xml"
        write_test_results(path)
        tree = ET.parse(path)
        add_graph_records(tree.getroot())
        add_tiling_records(tree.getroot())
        for name, module in runner["suite_cases"](runner["STANDARD_SUITES"]).items():
            ET.SubElement(tree.getroot(), "testcase", name=name, classname=module)
        tree.write(path)
        if replace_provider:
            provider.write_bytes(b"replaced")
        return SimpleNamespace(stdout=(), wait=lambda: 0)

    monkeypatch.setattr(runner["subprocess"], "Popen", start)
    assert runner["main"]() == int(replace_provider)
    record = json.loads((tmp_path / "environment.json").read_text())
    assert checked == [0, 1]
    assert record["required_suites"] == sorted(runner["STANDARD_SUITES"])
    assert len(record["required_cases"]) == 215
    assert record["only_required"] == required_only
    assert record["device_graph_settings"] == switches
    assert len(record["device_graph"]) == 6
    assert all(len(row) == 6 for row in record["device_graph"].values())
    assert sum(row["hip_device_graph_verified"] for row in record["device_graph"].values()) == 24
    assert record["torch"] == {"version": "2.7", "hip": "6.3"}
    assert record["hiprtc"] == {"file": str(provider), "sha256": initial}
    if replace_provider:
        assert record["status"] == "failed" and "HIPRTC library changed" in record["report_error"]
    else:
        assert record["status"] == "passed"


@pytest.mark.parametrize("change", ["pass", "missing_head", "repeat", "stress", "no_list", "bad_json"])
def test_fp64_comparisons_survive_junit_and_must_pass(tmp_path, change):
    xml = tmp_path / "pytest.xml"
    write_test_results(xml)
    tree = ET.parse(xml)
    props = tree.getroot().find("properties")
    prop = props[-1]
    if change == "missing_head":
        props.remove(prop)
    elif change == "repeat":
        ET.SubElement(props, "property", **prop.attrib)
    elif change == "stress":
        row = json.loads(prop.get("value"))
        row["errors"]["stress"].update(hip=-1.1e-9, absolute=1.1e-9, scaled=1.1e-9)
        prop.set("value", json.dumps(row))
    elif change == "no_list":
        props.remove(props[0])
    elif change == "bad_json":
        prop.set("value", "{")
    tree.write(xml)
    result = qualification_results(xml, 0)
    assert result["exit_code"] == int(change != "pass")
    assert ("report_error" in result) == (change != "pass")
    if change == "pass":
        assert result["cpu_reference"]["isa"] == "base"
        assert result["cpu_reference"]["sha256"] == "7" * 64
        for rows in result["fp64_comparisons"].values():
            assert [row["head"] for row in rows] == [None, "a", "b"]
    if change == "stress":
        assert result["fp64_comparisons"]["spline"][-1]["errors"]["stress"]["scaled"] == 1.1e-9


@pytest.mark.parametrize("replacement", [
    {"cpu": {}, "hip": {"radial 4 cubic": 128}},
    {"cpu": {"radial 4 exact": 0}, "hip": {"radial 4 cubic": 128}},
    {"cpu": {"radial 4 cubic": 128}, "hip": {"radial 5 cubic": 128}},
    {"cpu": {"radial 4 cubic": 128}, "hip": {"radial 4 cubic": 0}},
    {"cpu": {"radial 4 cubic": 128}, "hip": {"radial 4 cubic": 128, "radial 4 quintic": 64}},
    dict(hip=-1.1040839063356821e-9), dict(cpu=None), dict(absolute=0.), dict(scale=0.5), dict(scaled=0.),
    dict(index=[1, 1]), dict(index=[0, 1, 3]),
])
def test_inconsistent_fp64_evidence_cannot_qualify(tmp_path, replacement):
    """Exercise the report reader even if the pytest summary and reported scaled error are green."""
    path = tmp_path / "report.xml"
    write_test_results(path)
    tree = ET.parse(path)
    prop = tree.getroot().find("properties")[-1]
    row = json.loads(prop.get("value"))
    if isinstance(replacement.get("hip"), dict):
        row["radial_bytes"] = replacement
    else:
        row["errors"]["stress"].update(replacement)
    prop.set("value", json.dumps(row))
    tree.write(path)
    result = qualification_results(path, 0)
    assert result["exit_code"] == 1 and "report_error" in result


@pytest.mark.parametrize("change", ["missing", "different", "duplicate", "short_hash"])
def test_same_cpu_reference_is_required_in_both_modes(tmp_path, change):
    path = tmp_path / "report.xml"
    write_test_results(path)
    tree = ET.parse(path)
    props = tree.getroot().find("properties")
    exact, spline = [p for p in props if p.get("name").startswith("turbomace.hip.cpu_reference.")]
    if change == "missing":
        props.remove(exact)
    elif change == "duplicate":
        ET.SubElement(props, "property", **spline.attrib)
    else:
        for item in ([spline] if change == "different" else [exact, spline]):
            value = json.loads(item.get("value"))
            value["sha256"] = "e" * (64 if change == "different" else 8)
            item.set("value", json.dumps(value))
    tree.write(path)
    result = qualification_results(path, 0)
    assert result["exit_code"] == 1 and "CPU reference" in result["report_error"]
    assert len(result["fp64_comparisons"]["spline"]) == 3


def test_external_allocations_require_explicit_selection():
    select = runner["pytest_selection"]
    external = runner["EXTERNAL_SUITES"]
    broad = select(runner["STANDARD_SUITES"], dispersion=True, polar=False, only_required=False)
    for suite in external:
        extra = set(select([suite], dispersion=False, polar=False, only_required=False)) - {"tests/backends/hip"}
        alone = set(select([suite], dispersion=False, polar=False, only_required=True))
        assert len(extra) == len(runner["suite_cases"]([suite]))
        assert extra <= alone
        for node in extra:
            assert all(not node.startswith(path) for path in broad)
        others = [s for s in external if s != suite]
        assert not extra.intersection(select(others, dispersion=False, polar=False, only_required=False))


@pytest.mark.parametrize("suite,required,missing", [
    ("domains", 2, "two"), ("domains-8", 8, "eight"), ("lammps", 2, "two"), ("kokkos", 2, "two"),
])
def test_visible_devices_checked_before_launch(suite, required, missing):
    def unavailable(index):
        raise RuntimeError(f"missing image on {index}")

    check = runner["check_suites"]
    devices = [{}] * required
    hip = SimpleNamespace(check_device=unavailable)
    with pytest.raises(RuntimeError, match=missing + " visible"):
        check([suite], devices[:-1], hip, {}, {})
    with pytest.raises(RuntimeError, match="missing image on 1"):
        check([suite], devices, hip, {}, {})


def test_domain_allocation_checks_every_image_and_rocms_device_count(monkeypatch):
    checked = []
    hip = SimpleNamespace(check_device=checked.append)
    torch = SimpleNamespace(__version__="2.7", version=SimpleNamespace(hip="6.3"),
                            cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 2))
    monkeypatch.setattr(runner["importlib"], "import_module", lambda name: torch)
    check = runner["check_suites"]
    check(["domains"], [{}] * 8, hip, {}, {})
    assert checked == [1]
    checked.clear()
    with pytest.raises(RuntimeError, match="8 AMD devices visible to ROCm PyTorch"):
        check(["domains", "domains-8"], [{}] * 8, hip, {}, {})
    assert checked == list(range(1, 8))


def test_only_named_suites_inspect_external_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    inputs = runner["allocation_inputs"]
    env = {"TM_IPI": "ipi", "TM_PIMD_MODEL": "trained", "TM_TORCHSIM_QUAL_MODEL": "trained",
           "TM_LAMMPS_HIP_PLUGIN": "plugin", "TM_LAMMPS_KK_HIP_PLUGIN": "plugin-kk"}
    assert not inputs([], env)
    for suite, key in [("ipi", "TM_IPI"), ("torchsim-water", "TM_TORCHSIM_QUAL_MODEL"),
                       ("lammps", "TM_LAMMPS_HIP_PLUGIN"), ("kokkos", "TM_LAMMPS_KK_HIP_PLUGIN")]:
        with pytest.raises(RuntimeError, match=key):
            inputs([suite], env)
    for name in env.values():
        Path(name).write_text(name)
    with pytest.raises(RuntimeError, match="executable"):
        inputs(["ipi"], env)
    Path("ipi").chmod(0o700)
    for invalid in ("", "0", "-3", "2.5", "nan"):
        with pytest.raises(RuntimeError, match="positive integer"):
            inputs(["torchsim-water"], dict(env, TM_TORCHSIM_QUAL_STEPS=invalid))
    for cmd in ("", "mpirun -np 1 lmp", "mpirun -np {{n}} lmp", "run {count}", "'unclosed-{n}"):
        with pytest.raises(RuntimeError, match="TM_LAMMPS_HIP_RUN"):
            inputs(["lammps"], dict(env, TM_LAMMPS_HIP_RUN=cmd))
    env.update(TM_LAMMPS_HIP_RUN="srun -n {n} lmp",
               TM_LAMMPS_KK_HIP_RUN="srun -n {n} lmp-kk -k on g {n} -sf kk -pk kokkos")
    settings = inputs(runner["SUITES"], env)
    assert len(settings["files"]) == 5
    for variable, item in settings["files"].items():
        path = Path(env[variable])
        assert path.is_absolute()
        assert item == {"file": path.name, "sha256": runner["digest"](path)}
    assert len(set(settings["launcher_sha256"].values())) == 2
    assert "srun" not in json.dumps(settings)
    assert settings["torchsim_steps"] == {"torchsim": 6, "torchsim-water": 200}
    env["TM_TORCHSIM_QUAL_STEPS"] = "60"
    assert inputs(["torchsim-water"], env)["torchsim_steps"] == {"torchsim-water": 60}


@pytest.mark.parametrize("change", [None, "TM_IPI", "TM_PIMD_MODEL"])
def test_ipi_qualification_keeps_executable_and_model_digests(tmp_path, monkeypatch, change):
    for key in ("TM_IPI", "TM_PIMD_MODEL"):
        path = tmp_path / key
        path.write_text(key)
        path.chmod(0o700)
        monkeypatch.setenv(key, str(path))
    hip = SimpleNamespace(device_count=lambda: 1, device_info=lambda i: {"index": i}, check_device=lambda i: None,
                          runtime_version=lambda: 60342134, build_info=lambda: {})
    monkeypatch.setitem(sys.modules, "turbomace._hip_backend", SimpleNamespace(load_backend=lambda: hip))
    monkeypatch.setattr(runner["importlib"], "import_module", lambda name: None)
    monkeypatch.setattr(runner["subprocess"], "check_output", lambda *a, **kw: "test")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--output", str(tmp_path), "--require", "ipi", "--only-required"])

    def start(command, *, env, **kwargs):
        assert "tests/pimd/test_pimd_ipi.py::test_turbomace_ipi_client_serves_the_model_energy[hip:0]" in command
        path = tmp_path / "pytest.xml"
        write_test_results(path)
        tree = ET.parse(path)
        for name, module in runner["suite_cases"](["ipi"]).items():
            ET.SubElement(tree.getroot(), "testcase", name=name, classname=module)
        tree.write(path)
        if change:
            Path(env[change]).write_text("replaced")
        return SimpleNamespace(stdout=(), wait=lambda: 0)

    monkeypatch.setattr(runner["subprocess"], "Popen", start)
    assert runner["main"]() == int(change is not None)
    record = json.loads((tmp_path / "environment.json").read_text())
    assert record["pytest_exit_code"] == 0
    assert set(record["allocation_inputs"]["files"]) == {"TM_IPI", "TM_PIMD_MODEL"}
    if change:
        assert change + " changed during qualification" in record["report_error"]
    else:
        assert record["status"] == "passed"
