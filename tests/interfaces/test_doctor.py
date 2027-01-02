"""``turbomace version`` / ``doctor`` / ``bench`` (turbomace_doctor): provenance read without importing the
extension, the checks of a healthy installation (CPU, and CUDA when a device is visible), and what a broken or stale
installation looks like."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from turbomace_doctor import info


def _run(*args, env=None, timeout=600):
    return subprocess.run([sys.executable, "-m", "turbomace_doctor", *args], capture_output=True, text=True,
                          timeout=timeout, env={**os.environ, **(env or {})})


def test_version_reads_the_provenance_without_importing_the_extension():
    code = ("import sys, json\n"
            "from turbomace_doctor import info\n"
            "p = info.provenance()\n"
            "loaded = [m for m in sys.modules if m == 'turbomace' or m.startswith('turbomace.')]\n"
            "print(json.dumps({'prov': p, 'loaded': loaded}))\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["loaded"] == []  # neither the package nor an extension module was imported
    prov = out["prov"]
    assert prov["installed"] and prov["version"]
    build = prov["build"]
    assert build is not None, "the extension carries no build provenance"
    assert re.fullmatch(r"[0-9a-f]{40}", build["commit"]) or build["commit"] == "unknown"
    assert build["dirty"] in ("true", "false", "unknown")
    assert build["version"] == prov["version"]


def test_every_compiled_file_carries_the_same_provenance():
    """The extension modules, the LAMMPS library and its ISA variants all embed the build's provenance: the
    variants lacked it, so `turbomace doctor` warned on every Linux x86-64 build."""
    prov = info.provenance()
    files = [e for e in prov["extensions"] if e["file"].startswith(("_core", "_hip", "libturbomace_lammps"))]
    assert files
    assert [e["file"] for e in files if not e.get("build")] == []
    assert len({json.dumps(e["build"], sort_keys=True) for e in files}) == 1
    assert not [w for w in prov["warnings"] if "no build provenance" in w]


def test_build_provenance_matches_the_loaded_extension():
    from turbomace import _core

    build = info.provenance()["build"]
    assert build["cuda"] == bool(_core.has_cuda)
    assert build["metal"] == bool(_core.has_metal)
    assert build["dispersion"] == bool(getattr(_core, "has_host_dispersion", False))
    assert json.loads(_core.build_info_json) == build  # the string the module exports is the one in the file


def test_lammps_library_names_the_build_embedded_in_it():
    """turbomace_lammps_build(), the text pair_style turbomace prints in the LAMMPS log: the version, short commit and
    dirty flag of the provenance in the same file."""
    path = next((str(p) for p in Path(info.package_dir()).glob("libturbomace_lammps.*")
                 if p.suffix in (".so", ".dylib")), None)
    if path is None:
        pytest.skip("the package has no libturbomace_lammps")
    build = info.read_build_info(path)
    code = ("import ctypes, sys; f = ctypes.CDLL(sys.argv[1]).turbomace_lammps_build; f.restype = ctypes.c_char_p; "
            "print(f().decode())")
    out = subprocess.run([sys.executable, "-c", code, path], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    dirty = ", modified" if build["dirty"] == "true" else ""
    assert out.stdout.strip() == f"{build['version']} (commit {build['commit'][:8]}{dirty})"


def test_version_command_prints_and_json_parses():
    text = _run("version")
    assert text.returncode == 0 and text.stdout.startswith("turbomace "), text.stdout + text.stderr
    assert "built with" in text.stdout
    js = _run("version", "--json")
    assert json.loads(js.stdout)["installed"] is True


def test_doctor_passes_on_this_machine():
    from turbomace import _isa

    r = _run("doctor", "--json", "--require-smoke")
    rep = json.loads(r.stdout)
    bad = [c for c in rep["checks"] if c["status"] == "fail"]
    assert r.returncode == 0 and rep["ok"] and not bad, bad
    status = {c["name"]: c["status"] for c in rep["checks"]}
    assert status["import"] == "ok" and status["smoke cpu fp64"] == "ok" and status["smoke cpu fp32"] == "ok"
    for k in ("provenance", "cpu", "gpus", "packages", "extension", "smoke"):
        assert k in rep
    human = _run("doctor")
    assert human.returncode == 0 and "all checks passed" in human.stdout
    features = rep["extension"]["cpu_compile_features"]
    assert features == list(_isa.cpu.cpu_compile_features)
    assert ", ".join([_isa.name, *features]) in human.stdout


def test_doctor_fails_when_two_openmp_runtimes_are_loaded(monkeypatch):
    from turbomace_doctor import cli

    images = ["/torch/lib/libomp.dylib", "/homebrew/lib/libomp.dylib"]
    extension = dict(version="test", cpu_module="_core", cpu_isa="base", cpu_modules_built=["_core"],
                     blas={}, num_threads=1, has_host_dispersion=True, has_cuda=False, has_metal=False,
                     hip_module=False, openmp_images=images)
    monkeypatch.setattr(cli, "_probe", lambda args, timeout: extension)
    report = cli.run_doctor(smoke=False)
    check = next(c for c in report["checks"] if c["name"] == "openmp")
    assert not report["ok"] and check["status"] == "fail"
    assert all(path in check["detail"] for path in images)


@pytest.mark.cuda
def test_doctor_checks_the_cuda_backend_when_a_device_is_visible():
    from support.devices import cuda_available

    if not cuda_available():
        pytest.skip("no CUDA device")
    rep = json.loads(_run("doctor", "--json").stdout)
    status = {c["name"]: c["status"] for c in rep["checks"]}
    assert status["cuda build"] == "ok" and status["cuda device"] == "ok", status
    assert status["smoke cuda fp64"] == "ok" and status["smoke cuda fp32"] == "ok", status
    assert any("kernel cache" in c["detail"] for c in rep["checks"] if c["name"] == "nvrtc")



@pytest.mark.parametrize("library,setting,require_smoke,expected", [
    ("libnvrtc.so.13", None, True, "ok"),
    ("", None, False, "warn"),
    ("", None, True, "fail"),  # the CUDA 13 wheel ran its generic kernels while doctor --require-smoke passed
    ("", "none", True, "warn"),  # generic kernels on request
])
def test_doctor_reports_the_cuda_engine_without_nvrtc(monkeypatch, library, setting, require_smoke, expected):
    from turbomace_doctor import cli

    reference = json.loads((Path(cli.DATA) / "doctor.json").read_text())
    good = dict(status="ran", energy=reference["energy"], forces=reference["forces"],
                first_call_s=.1, second_call_s=.01, repeatable=True)

    def probe(args, timeout):
        if args == ["ext"]:
            return dict(version="test", cpu_module="_core", cpu_isa="base", cpu_modules_built=["_core"], blas={},
                        num_threads=1, has_host_dispersion=True, has_cuda=True, has_metal=False, hip_module=False,
                        nvrtc_library=library, kernel_cache_dir="/cache")
        assert args[0] == "smoke"
        return good

    if setting is None:
        monkeypatch.delenv("TM_NVRTC_LIBRARY", raising=False)
    else:
        monkeypatch.setenv("TM_NVRTC_LIBRARY", setting)
    monkeypatch.setattr(cli, "_probe", probe)
    monkeypatch.setattr(info, "provenance", lambda: dict(installed=True, package_dir="wheel", build={}))
    monkeypatch.setattr(info, "gpus", lambda: {"devices": []})
    report = cli.run_doctor(require_smoke=require_smoke)
    check = next(c for c in report["checks"] if c["name"] == "nvrtc")
    assert check["status"] == expected, check
    assert "kernel cache: /cache" in check["detail"]
    assert (library in check["detail"]) if library else ("generic kernels" in check["detail"])
    assert report["ok"] == (expected != "fail")


_HIP_DEVICES = [
    dict(index=0, name="Instinct", architecture="gfx90a:xnack-", wave_size=64, total_memory=64 << 30),
    dict(index=1, name="Radeon", architecture="gfx1100", wave_size=32, total_memory=24 << 30),
]


@pytest.mark.parametrize("backend,discovery,smoke,device_status,smoke_status", [
    ("metal", {"devices": []}, None, "warn", None),
    ("metal", {"error": "device enumeration failed"}, None, "fail", None),
    ("metal", {"devices": ["Apple GPU"]}, {"error": "shader compile failed"}, "ok", "fail"),
    ("metal", {"devices": ["Apple GPU"]}, None, "ok", "ok"),
    ("hip", {"runtime_version": 60300000, "devices": []}, None, "warn", None),
    ("hip", {"error": "libamdhip64.so could not load"}, None, "fail", None),
    ("hip", {"runtime_version": 60300000, "devices": _HIP_DEVICES}, {"error": "kernel failed"}, "ok", "fail"),
    ("hip", {"runtime_version": 60300000, "devices": _HIP_DEVICES}, None, "ok", "ok"),
])
def test_doctor_distinguishes_headless_accelerator_from_runtime_failure(monkeypatch, backend, discovery, smoke,
                                                                        device_status, smoke_status):
    from turbomace_doctor import cli

    reference = json.loads((Path(cli.DATA) / "doctor.json").read_text())
    good = dict(status="ran", energy=reference["energy"], forces=reference["forces"],
                first_call_s=.1, second_call_s=.01, repeatable=True)
    target = "hip:0" if backend == "hip" else "metal"

    def probe(args, timeout):
        if args == ["ext"]:
            return dict(version="test", cpu_module="_core", cpu_isa="base", cpu_modules_built=["_core"],
                        blas={}, num_threads=1, has_host_dispersion=True, has_cuda=False,
                        has_metal=backend == "metal", hip_module=backend == "hip")
        if args == [backend]:
            return discovery
        if args[:2] == ["smoke", target]:
            assert discovery.get("devices")
            return smoke or good
        assert args[:2] == ["smoke", "cpu"]
        return good

    monkeypatch.setattr(cli, "_probe", probe)
    monkeypatch.setattr(info, "provenance", lambda: dict(installed=True, package_dir="wheel", build={}))
    monkeypatch.setattr(info, "gpus", lambda: {"devices": []})
    report = cli.run_doctor()
    assert report[backend] == discovery
    statuses = {c["name"]: c["status"] for c in report["checks"]}
    assert statuses["hip" if backend == "hip" else "metal device"] == device_status
    assert statuses.get(f"smoke {target} fp32") == smoke_status
    if backend == "hip":
        assert statuses.get("smoke hip:0 fp64") == smoke_status
        if discovery.get("devices"):
            detail = next(c["detail"] for c in report["checks"] if c["name"] == "hip")
            assert all(value in detail for value in ("hip:0 Instinct", "gfx90a:xnack-", "hip:1 Radeon", "gfx1100"))
    assert report["ok"] == ("fail" not in (device_status, smoke_status))
    assert statuses["smoke cpu fp32"] == "ok"


def test_hip_probe_uses_the_inference_loader_and_keeps_all_native_device_properties(monkeypatch, capsys):
    from types import SimpleNamespace

    from turbomace import _hip_backend
    from turbomace_doctor import _probe

    backend = SimpleNamespace(device_count=lambda: len(_HIP_DEVICES), device_info=_HIP_DEVICES.__getitem__,
                              runtime_version=lambda: 60300000)
    monkeypatch.setattr(_hip_backend, "load_backend", lambda: backend)
    assert _probe.main(["hip"]) == 0
    assert json.loads(capsys.readouterr().out) == {"runtime_version": 60300000, "devices": _HIP_DEVICES}


@pytest.mark.parametrize("names,precision,expected", [([], "fp32", "cpu"), (["Apple GPU"], "fp32", "metal"),
                                                     (["Apple GPU"], "fp64", "cpu")])
def test_bench_auto_selects_a_visible_compatible_metal_device(monkeypatch, names, precision, expected):
    import turbomace
    from turbomace import _core
    from turbomace_doctor.cli import run_bench

    monkeypatch.setattr(_core, "has_cuda", False)
    monkeypatch.setattr(_core, "has_metal", True)
    monkeypatch.setattr(_core, "metal_devices", lambda: names, raising=False)

    def observe_load(path, device, precision, head):
        assert device == expected
        raise FileNotFoundError(path)

    monkeypatch.setattr(turbomace, "load", observe_load)
    with pytest.raises(FileNotFoundError, match="no-model.tmace"):
        run_bench("no-model.tmace", 1, "auto", precision, 1)


def test_doctor_without_smoke_tests_loads_no_model():
    rep = json.loads(_run("doctor", "--json", "--no-smoke").stdout)
    assert rep["smoke"] == [] and not any(c["name"].startswith("smoke") for c in rep["checks"])


def test_wheel_doctor_requires_the_bundled_smoke_reference(tmp_path, monkeypatch, capsys):
    from turbomace_doctor import cli

    monkeypatch.setattr(cli, "DATA", str(tmp_path))
    for args, expected_code, expected_status in (([], 0, "skip"), (["--require-smoke"], 1, "fail")):
        assert cli.main(["doctor", "--json", *args]) == expected_code
        report = json.loads(capsys.readouterr().out)
        smoke = next(c for c in report["checks"] if c["name"] == "smoke")
        assert not report["smoke"] and smoke["status"] == expected_status and "doctor.json" in smoke["detail"]


def test_doctor_reports_malformed_cpu_and_accelerator_results(monkeypatch):
    from turbomace_doctor import cli

    reference = json.loads((Path(cli.DATA) / "doctor.json").read_text())
    good = dict(status="ran", energy=reference["energy"], forces=reference["forces"],
                first_call_s=.1, second_call_s=.01, repeatable=True)

    def probe(args, timeout):
        if args[1:] == ["cpu", "fp64"]:
            return dict(good, forces=[reference["forces"][0]])  # NumPy could broadcast the missing rows
        if args[1:] == ["hip:0", "fp32"]:
            return dict(good, energy=float("nan"))
        return good

    monkeypatch.setattr(cli, "_probe", probe)
    report = {"extension": {"has_cuda": False}, "hip": {"devices": _HIP_DEVICES}, "smoke": []}
    checks = {}
    cli._run_smoke_tests(report, lambda name, status, detail: checks.update({name: (status, detail)}), 1, True)
    assert checks["smoke cpu fp64"][0] == "fail" and "shape" in checks["smoke cpu fp64"][1]
    assert checks["smoke hip:0 fp32"][0] == "fail" and "nonfinite" in checks["smoke hip:0 fp32"][1]
    assert checks["smoke cpu fp32"][0] == "ok" and "stored mace-torch" in checks["smoke cpu fp32"][1]
    json.dumps(report, allow_nan=False)


def test_smoke_probe_rejects_a_nonfinite_warm_evaluation(monkeypatch):
    from turbomace import TurboMACE
    from turbomace_doctor import _probe

    compute = TurboMACE.compute_graph
    calls = 0

    def compute_graph(self, *args, **kwargs):
        nonlocal calls
        result = compute(self, *args, **kwargs)
        calls += 1
        if calls == 2:
            result["energy"][0] = float("inf")
        return result

    monkeypatch.setattr(TurboMACE, "compute_graph", compute_graph)
    with pytest.raises(ValueError, match="energy contains a nonfinite"):
        _probe.smoke("cpu", "fp64")


def test_build_info_is_found_in_a_file_and_stale_mixes_are_flagged(tmp_path):
    blob = {"version": "0.1.0", "commit": "a" * 40, "dirty": "false", "cuda": False}
    p = tmp_path / "_core.so"
    p.write_bytes(b"\x7fELF" + b"\0" * 50 + info.BEGIN + json.dumps(blob).encode() + info.END + b"\0" * 20)
    assert info.read_build_info(str(p)) == blob
    (tmp_path / "plain.so").write_bytes(b"no marker here")
    assert info.read_build_info(str(tmp_path / "plain.so")) is None
    assert info.read_build_info(str(tmp_path / "missing.so")) is None
    (tmp_path / "_hip.so").write_bytes(p.read_bytes().replace(b"a" * 40, b"d" * 40))
    extensions = info.extension_files(str(tmp_path))
    assert {e["file"]: e["build"]["commit"] for e in extensions} == {"_core.so": "a" * 40, "_hip.so": "d" * 40}
    prov = {"version": "0.1.0", "extensions": extensions + [
        {"file": "_core_v3.so", "build": dict(blob, commit="b" * 40)},
        {"file": "_core_v4.so", "build": None}], "source_tree": {"commit": "c" * 40}, "build": blob}
    text = " ".join(info.consistency_warnings(prov))
    assert "different commits" in text and "d" * 40 in text and "_core_v4.so" in text and "rebuild" in text
    prov2 = dict(prov, version="0.2.0", extensions=[{"file": "_core.so", "build": blob}], source_tree=None)
    assert "package version 0.2.0" in " ".join(info.consistency_warnings(prov2))
    assert "no compiled extension" in " ".join(info.consistency_warnings({"extensions": []}))


def test_a_broken_import_is_reported_and_version_still_works():
    """An environment in which `import turbomace` fails (TM_ISA=bogus makes the CPU module selection raise): doctor
    fails with the reason and exit code 1, while `version` still describes what is on disk."""
    env = {"TM_ISA": "bogus"}
    probe = subprocess.run([sys.executable, "-c", "import turbomace"], capture_output=True, text=True, env={**os.environ, **env})
    assert probe.returncode != 0  # the premise: the package does not import
    v = _run("version", env=env)
    assert v.returncode == 0 and v.stdout.startswith("turbomace ") and "built with" in v.stdout, v.stdout + v.stderr
    d = _run("doctor", "--json", env=env)
    rep = json.loads(d.stdout)
    assert d.returncode == 1 and not rep["ok"]
    imp = next(c for c in rep["checks"] if c["name"] == "import")
    assert imp["status"] == "fail" and "TM_ISA must be one of" in imp["detail"]
    assert rep["provenance"]["build"]["commit"]  # the provenance came from the files


def test_bench_takes_a_tmace_file_and_the_srtio3_case_is_fixed(tmp_path):
    import numpy as np

    from turbomace_doctor.cli import _srtio3

    nums, pos, cell = _srtio3(2)
    assert len(nums) == 40 and sorted(set(nums.tolist())) == [8, 22, 38] and np.allclose(cell, np.eye(3) * 3.905 * 2)
    assert np.array_equal(_srtio3(2)[1], pos)  # seeded: the same structure every time
    r = _run("bench", "engine", str(tmp_path / "x.model"))
    assert r.returncode != 0 and "export" in (r.stdout + r.stderr)


@pytest.mark.parametrize("output,bad_shape", [("forces", (1, 3)), ("energy", (2,)), ("dE_dstrain", (1, 1, 3))])
def test_bench_detects_malformed_or_nonfinite_results(output, bad_shape):
    import numpy as np
    from turbomace_doctor.cli import _check_bench_result

    result = {"forces": np.zeros((5, 3)), "energy": np.zeros(1), "dE_dstrain": np.zeros((1, 3, 3))}
    _check_bench_result(result, 5)
    with pytest.raises(SystemExit, match=f"{output} has shape"):
        _check_bench_result(dict(result, **{output: np.zeros(bad_shape)}), 5)
    result[output].flat[0] = np.nan
    with pytest.raises(SystemExit, match=f"{output} contains a nonfinite"):
        _check_bench_result(result, 5)


def test_bench_runs_on_a_model_with_sr_ti_o(tmp_path):
    """A model that covers Sr, Ti and O is timed; the synthetic model of the tests is exported with those elements."""
    try:
        import torch
        from support.helpers import make_model
        from turbomace.export.mace_export import export_model
    except ImportError as exc:
        pytest.skip(f"cannot export a model here ({exc})")
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        path = tmp_path / "sto.tmace"
        checkpoint = tmp_path / "sto.model"
        model = make_model(zs=(8, 22, 38), heads=["first", "second"], hidden="4x0e+4x1o", max_ell=1)
        torch.save(model, checkpoint)
        export_model(model).save(str(path))
    finally:
        torch.set_default_dtype(old)
    args = ("bench", "engine", str(path), "--cells", "1", "--device", "cpu", "--precision", "fp64", "--repeats", "1",
            "--head", "second", "--reference", str(checkpoint), "--check", "--json")
    r = _run(*args)
    assert r.returncode == 0, r.stdout + r.stderr
    out = json.loads(r.stdout)
    assert out["parity"]["ok"] and out["head"] == out["parity"]["head"] == "second", out["parity"]
    assert out["atoms"] == 5 and out["edges"] > 0 and out["engine_ms"] > 0 and out["device"] == "cpu"
    # Same architecture and head but different energy offsets must fail with a parseable JSON report.
    model.atomic_energies_fn.atomic_energies.add_(5.0)
    torch.save(model, checkpoint)
    r = _run(*args)
    assert r.returncode == 1, r.stdout + r.stderr
    parity = json.loads(r.stdout)["parity"]
    assert not parity["ok"] and parity["errors"]["energy_eV_per_atom"] == pytest.approx(5.0)


def test_bench_check_skips_cleanly_without_mace_torch(monkeypatch, tmp_path):
    """--check reports why the parity check was skipped; --reference alone still stops; --check needs --reference."""
    from turbomace_doctor import cli

    monkeypatch.setitem(sys.modules, "mace", None)  # makes `from mace.calculators import ...` raise ImportError
    monkeypatch.setitem(sys.modules, "mace.calculators", None)
    skipped = cli._bench_parity("x.model", None, None, None, "fp32", skip_if_unavailable=True)
    assert set(skipped) == {"skipped"} and "importable" in skipped["skipped"]
    with pytest.raises(SystemExit, match="--reference requires"):
        cli._bench_parity("x.model", None, None, None, "fp32")
    r = _run("bench", "engine", str(tmp_path / "x.tmace"), "--check")
    assert r.returncode == 2 and "--check" in r.stderr and "--reference" in r.stderr


@pytest.mark.parametrize("reverse", [False, True])
def test_editable_install_found_in_either_search_order(tmp_path, monkeypatch, reverse):
    """scikit-build-core's editable finder keeps the source tree and the compiled files in a set, so their order
    follows ``PYTHONHASHSEED``: the version, the extension and the git state are found in either order."""
    from types import SimpleNamespace

    source = tmp_path / "repo" / "python" / "turbomace"
    source.mkdir(parents=True)
    (tmp_path / "repo" / ".git").mkdir()
    (source / "__init__.py").write_text('__version__ = "9.8.7"\n')
    compiled = tmp_path / "site-packages" / "turbomace"
    compiled.mkdir(parents=True)
    blob = json.dumps({"version": "9.8.7", "commit": "unknown", "dirty": "unknown"}).encode()
    (compiled / "_core.cpython-312-x86_64-linux-gnu.so").write_bytes(info.BEGIN + blob + info.END)
    order = [str(compiled), str(source)]
    spec = SimpleNamespace(submodule_search_locations=order[::-1] if reverse else order)
    monkeypatch.setattr(info.importlib.util, "find_spec", lambda name: spec)
    prov = info.provenance()
    assert prov["package_dir"] == str(compiled)
    assert prov["version"] == "9.8.7"
    assert [e["file"] for e in prov["extensions"]] == ["_core.cpython-312-x86_64-linux-gnu.so"]
    assert prov["build"]["version"] == "9.8.7"
    assert prov["source_tree"]["root"] == str(tmp_path / "repo")
    assert not any("_core" in w for w in prov["warnings"])


@pytest.mark.parametrize(("cc", "architectures", "expected"), [
    ("7.0", "70,80", "requires at least 7.5"),
    ("7.5", "80-real,90-virtual", "no SM75 target"),
    ("7.5", "native", "Could not confirm"),
    ("7.5", "", "Could not confirm"),
    ("7.5", "75;80", "experimental source support"),
    ("7.5", "75-virtual,80", "experimental source support"),
    ("7.5", "75-real,80", "experimental source support"),
    ("8.0", "75,80", None),
    ("8.0", "75", "CMAKE_CUDA_ARCHITECTURES=80"),
    ("10.0", "75-real", "CMAKE_CUDA_ARCHITECTURES=100"),
    ("10.0", "native", None),
    ("N/A", "75", None),
    (None, "75", None),
])
def test_doctor_cuda_target_warning(cc, architectures, expected):
    from turbomace_doctor.cli import _cuda_target_warning

    warning = _cuda_target_warning({"name": "example", "compute_capability": cc}, architectures)
    if expected is None:
        assert warning is None
    else:
        assert "example" in warning and expected in warning


def test_hip_lammps_library_has_independent_provenance(tmp_path):
    path = tmp_path / "libturbomace_lammps_hip.so"
    path.write_bytes(b'prefixTURBOMACE_BUILD_INFO_BEGIN{"hip":true}TURBOMACE_BUILD_INFO_ENDsuffix')
    assert info.extension_files(str(tmp_path)) == [
        {"file": path.name, "bytes": path.stat().st_size, "build": {"hip": True}}]
