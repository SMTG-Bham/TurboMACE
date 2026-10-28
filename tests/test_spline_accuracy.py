"""Stored spline accuracy, precision and interval-cap diagnostics."""

from pathlib import Path
import shutil
import subprocess
import warnings

import numpy as np
import pytest

from turbomace import Graph, TurboMACEWarning, _core, load
from turbomace.program import Op, Program


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_native_stored_error_and_knot_continuity(tmp_path, precision):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++ compiler is required for the native spline test")
    root = Path(__file__).resolve().parents[1]
    executable = tmp_path / "spline_accuracy_test"
    command = [compiler, "-std=c++20", "-O2", f"-I{root / 'cpp' / 'include'}",
               f"-I{root / 'cpp' / 'src' / 'cpu'}",
               str(root / "tests" / "native" / "spline_accuracy_test.cpp"), "-o", str(executable)]
    if precision == "fp32":
        command.insert(1, "-DTM_CPU_F32")
    compiled = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    checked = subprocess.run([str(executable)], capture_output=True, text=True, timeout=30)
    assert checked.returncode == 0, checked.stdout + checked.stderr


def radial_program(coefficients=(-0.7,)):
    # A small analytic Gaussian radial with no neural layers; the energy is zero
    # so this fixture isolates preparation and reporting across all backends.
    ops = [Op("radial", ["r"], f"R{i}", {
        "basis": {"type": "gaussian", "w": [1.25], "coeff": coefficient},
        "cutoff": {"r_max": 4.5, "p": 5}, "transform": {"type": "none"},
        "apply_cutoff": False, "n_out": 1,
        "groups": [{"acts": [], "post": "none", "col": 0, "ncol": 1}],
    }) for i, coefficient in enumerate(coefficients)]
    ops.append(Op("energy", [], "E", {"n_scaled": 0, "scale": 1.0, "shift": 0.0}, {"e0": "e0"}))
    return Program({"atomic_numbers": [1], "sh_lmax": 0, "r_max": 4.5}, ops, {"e0": np.zeros(1)})


def small_graph():
    return Graph(np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]]),
                 np.zeros(2, dtype=np.int32), np.zeros(2, dtype=np.int32),
                 np.array([0, 1], dtype=np.int32), np.array([1, 0], dtype=np.int32),
                 np.zeros((2, 3)), 1)


@pytest.mark.parametrize("device,precision", [
    ("cpu", "fp64"), ("cpu", "fp32"),
    pytest.param("cuda", "fp64", marks=pytest.mark.cuda),
    pytest.param("cuda", "fp32", marks=pytest.mark.cuda),
    pytest.param("metal", "fp32", marks=pytest.mark.metal),
])
def test_interval_cap_notice_is_exposed_once(device, precision):
    if device == "cuda":
        import torch

        if not (_core.has_cuda and torch.cuda.is_available()):
            pytest.skip("needs CUDA build and device")
    elif device == "metal" and not (_core.has_metal and _core.metal_devices()):
        pytest.skip("needs Metal build and device")
    tm = load(radial_program(), device=device, precision=precision, spline_tol=1e-30)
    graph = small_graph()
    with pytest.warns(TurboMACEWarning, match="4096-interval cap") as caught:
        tm.compute_graph(graph, forces=False, virial=False)
    assert sum("4096-interval cap" in str(item.message) for item in caught) == 1
    assert any("stored-table sampled error" in str(item.message) for item in caught)
    assert any("capped tables remain in use" in notice for notice in tm.notices)
    assert tm.spline_error > 1e-30 and np.isfinite(tm.spline_error)
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        tm.compute_graph(graph, forces=False, virial=False)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_report_aggregates_all_radial_tables(precision):
    errors = []
    for coefficients in ((-0.7,), (-3.1,), (-0.7, -3.1), (-3.1, -0.7)):
        tm = load(radial_program(coefficients), precision=precision, spline_tol=1e-10)
        tm.compute_graph(small_graph(), forces=False, virial=False)
        errors.append(tm.spline_error)
    assert errors[2] == errors[3] == max(errors[:2])


def test_float_storage_floor_warns_without_interval_cap():
    tm = load(radial_program(), precision="fp32", spline_tol=1e-12)
    with pytest.warns(TurboMACEWarning, match="stored-table sampled error.*float32"):
        tm.compute_graph(small_graph(), forces=False, virial=False)
    assert tm.spline_error > 1e-12
    assert not any("4096-interval cap" in notice for notice in tm.notices)
    exact_storage = load(radial_program(), precision="fp64", spline_tol=1e-12)
    exact_storage.compute_graph(small_graph(), forces=False, virial=False)
    assert exact_storage.spline_error <= 1e-12
