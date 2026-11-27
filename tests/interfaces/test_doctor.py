"""``turbomace version`` / ``doctor`` / ``bench`` (turbomace_doctor, #556): provenance read without importing the
extension, the checks of a healthy installation (CPU, and CUDA when a device is visible), and what a broken or stale
installation looks like."""

import json
import os
import re
import subprocess
import sys

import pytest

import turbomace_doctor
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


def test_build_provenance_matches_the_loaded_extension():
    from turbomace import _core

    build = info.provenance()["build"]
    assert build["cuda"] == bool(_core.has_cuda)
    assert build["metal"] == bool(_core.has_metal)
    assert build["dispersion"] == bool(getattr(_core, "has_host_dispersion", False))
    assert json.loads(_core.build_info_json) == build  # the string the module exports is the one in the file


def test_version_command_prints_and_json_parses():
    text = _run("version")
    assert text.returncode == 0 and text.stdout.startswith("turbomace "), text.stdout + text.stderr
    assert "built with" in text.stdout
    js = _run("version", "--json")
    assert json.loads(js.stdout)["installed"] is True


def test_doctor_passes_on_this_machine():
    r = _run("doctor", "--json")
    rep = json.loads(r.stdout)
    bad = [c for c in rep["checks"] if c["status"] == "fail"]
    assert r.returncode == 0 and rep["ok"] and not bad, bad
    status = {c["name"]: c["status"] for c in rep["checks"]}
    assert status["import"] == "ok" and status["smoke cpu fp64"] == "ok" and status["smoke cpu fp32"] == "ok"
    for k in ("provenance", "cpu", "gpus", "packages", "extension", "smoke"):
        assert k in rep
    human = _run("doctor")
    assert human.returncode == 0 and "all checks passed" in human.stdout


def test_doctor_checks_the_cuda_backend_when_a_device_is_visible():
    from support.devices import cuda_available

    if not cuda_available():
        pytest.skip("no CUDA device")
    rep = json.loads(_run("doctor", "--json").stdout)
    status = {c["name"]: c["status"] for c in rep["checks"]}
    assert status["cuda build"] == "ok" and status["cuda device"] == "ok", status
    assert status["smoke cuda fp64"] == "ok" and status["smoke cuda fp32"] == "ok", status
    assert any("kernel cache" in c["detail"] for c in rep["checks"] if c["name"] == "nvrtc")


def test_doctor_without_smoke_tests_loads_no_model():
    rep = json.loads(_run("doctor", "--json", "--no-smoke").stdout)
    assert rep["smoke"] == [] and not any(c["name"].startswith("smoke") for c in rep["checks"])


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
    r = _run("bench", str(tmp_path / "x.model"))
    assert r.returncode != 0 and "export" in (r.stdout + r.stderr)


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
        export_model(model, head="second").save(str(path))
    finally:
        torch.set_default_dtype(old)
    args = ("bench", str(path), "--cells", "1", "--device", "cpu", "--precision", "fp64", "--repeats", "1",
            "--reference", str(checkpoint), "--json")
    r = _run(*args)
    assert r.returncode == 0, r.stdout + r.stderr
    out = json.loads(r.stdout)
    assert out["parity"]["ok"] and out["parity"]["head"] == "second", out["parity"]
    assert out["atoms"] == 5 and out["edges"] > 0 and out["engine_ms"] > 0 and out["device"] == "cpu"
    # Same architecture and head but different energy offsets must fail with a parseable JSON report.
    model.atomic_energies_fn.atomic_energies.add_(5.0)
    torch.save(model, checkpoint)
    r = _run(*args)
    assert r.returncode == 1, r.stdout + r.stderr
    parity = json.loads(r.stdout)["parity"]
    assert not parity["ok"] and parity["errors"]["energy_eV_per_atom"] == pytest.approx(5.0)
