"""Stored spline accuracy, precision and interval-cap diagnostics."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import warnings

import numpy as np
import pytest

from support.process_helpers import run_native_test
from support.devices import metal_available, skip_unless_cuda
from turbomace import Graph, TurboMACEWarning, load
from turbomace.program import Op, Program


@pytest.mark.skipif(sys.platform == "linux" and shutil.which(os.environ.get("CXX", "g++")) is not None,
                    reason="the GNU OpenMP test below compiles and runs the same checks")
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_native_stored_error_and_knot_continuity(tmp_path, precision):
    flags = ("-O2", "-DTM_CPU_F32") if precision == "fp32" else ("-O2",)
    run_native_test(tmp_path, "spline_accuracy_test.cpp", flags=flags,
                    includes=("cpp/include", "cpp/src/cpu"),
                    sources=("cpp/src/cpu/radial_prepare.cpp",))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_gnu_host_tables_preserve_coefficients_across_threads(tmp_path, precision):
    """GNU OpenMP table setup without changing the shared inline host definitions."""
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if sys.platform != "linux" or compiler is None:
        pytest.skip("GNU-host HIP table preparation requires Linux and g++")
    root = Path(__file__).resolve().parents[2]
    executable = tmp_path / "spline-tables"
    flags = ["-std=c++20", "-O2", "-fopenmp", "-DTM_RADIAL_TABLE_OPENMP"]
    if precision == "fp32":
        flags.append("-DTM_CPU_F32")
    command = [compiler, *flags, f"-I{root / 'cpp/include'}", f"-I{root / 'cpp/src/cpu'}",
               str(root / "tests/native/spline_accuracy_test.cpp"), str(root / "cpp/src/cpu/radial_prepare.cpp"),
               "-o", str(executable)]
    build = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert build.returncode == 0, build.stdout + build.stderr
    results = []
    for threads in (1, 4):
        prefix = tmp_path / f"threads-{threads}"
        environment = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_THREAD_LIMIT=str(threads), OMP_DYNAMIC="FALSE")
        result = subprocess.run([str(executable), str(prefix)], env=environment,
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
        results.append(result.stdout)
    assert results[0] == results[1]  # achieved errors, continuity and cap notices
    for suffix in (["float", "pairs-float", "bspline-float"] if precision == "fp32"
                   else ["double", "float", "pairs-double", "pairs-float", "bspline-double"]):
        serial = (tmp_path / f"threads-1-{suffix}.bin").read_bytes()
        parallel = (tmp_path / f"threads-4-{suffix}.bin").read_bytes()
        assert serial and serial == parallel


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
    ("cpu", "fp64"),
    pytest.param("cuda", "fp64", marks=pytest.mark.cuda),
    pytest.param("metal", "fp32", marks=pytest.mark.metal),
])
def test_interval_cap_notice_is_exposed_once(device, precision):
    if device == "cuda":
        skip_unless_cuda()
    elif device == "metal" and not metal_available():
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


def test_report_aggregates_all_radial_tables():
    errors = []
    for coefficients in ((-0.7,), (-3.1,), (-0.7, -3.1), (-3.1, -0.7)):
        tm = load(radial_program(coefficients), spline_tol=1e-10)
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


def bessel_program(r_max, *, apply_cutoff=True, n_basis=16):
    """Bessel functions times the cutoff as the radial columns, with no network and no energy."""
    radial = Op("radial", ["r"], "R0", {
        "basis": {"type": "bessel", "w": [np.pi * n / r_max for n in range(1, n_basis + 1)],
                  "prefactor": (2 / r_max) ** 0.5},
        "cutoff": {"r_max": r_max, "p": 5}, "transform": {"type": "none"},
        "apply_cutoff": apply_cutoff, "n_out": n_basis,
        "groups": [{"acts": [], "post": "none", "col": 0, "ncol": n_basis}],
    })
    energy = Op("energy", [], "E", {"n_scaled": 0, "scale": 1.0, "shift": 0.0}, {"e0": "e0"})
    return Program({"atomic_numbers": [1], "sh_lmax": 0, "r_max": r_max}, [radial, energy], {"e0": np.zeros(1)})


# The builder refines coarse segments at the default tolerance only.
NO_REFINEMENT = float(np.nextafter(1e-7, 1))


def test_coarse_bessel_segments_take_a_finer_grid(monkeypatch, capfd):
    """A shared cubic fp64 Bessel table takes 16 intervals in its coarse segments if this fits 1% and the budget (#1076)."""
    monkeypatch.setenv("TM_DEBUG", "1")
    monkeypatch.setenv("TM_BSPLINE", "0")

    def intervals(program, **options):
        capfd.readouterr()
        load(program, **options).compute_graph(small_graph(), forces=False, virial=False)
        match = re.search(r"radial: 1 pair tables x (\d+) intervals", capfd.readouterr().err)
        return int(match[1]) if match else None  # None: no table, the exact network

    # One segment from 8 to 16 intervals adds 0.6%.
    program = bessel_program(4.5)
    coarse = intervals(program, spline_tol=NO_REFINEMENT)
    assert intervals(program) == coarse + 8 <= 1.01 * coarse
    assert intervals(program, precision="fp32") == coarse
    assert intervals(bessel_program(4.5, apply_cutoff=False)) == coarse  # the same values, cut off after the basis
    # Two segments would add 1.2%, so neither changes.
    wide = bessel_program(6.0)
    assert intervals(wide) == intervals(wide, spline_tol=NO_REFINEMENT)
    # The budget holds four fp64 coefficients per column and interval. It never costs the table that already fits.
    row = 4 * 16 * 8
    assert intervals(program, spline_mem_budget=(coarse + 8) * row) == coarse + 8
    assert intervals(program, spline_mem_budget=(coarse + 8) * row - 1) == coarse
    assert intervals(program, spline_mem_budget=coarse * row) == coarse
    with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP"):
        assert intervals(program, spline_mem_budget=coarse * row - 1) is None


def test_refined_bessel_segment_lowers_the_pair_error(variant_cases, monkeypatch):
    """Half the spacing near the cutoff cuts a pair's energy error by about 2^4 and its force error by about 2^3.
    B-spline tables, whose fp64 grids are built to a tenth of the tolerance, are closer still."""
    from ase import Atoms
    from turbomace.neighbors import build_graph

    (program, _), = variant_cases()
    exact = load(program, radial="exact")
    # This model has one coarse segment, the last but one of 32.
    distances = exact.r_max * (30 + (np.arange(32) + 0.5) / 32) / 32
    pairs = [Atoms("CO", [[0, 0, 0], [0, 0, distance]]) for distance in distances]
    graph, *_ = build_graph(pairs, exact.r_max, exact.species_of)
    expected = exact.compute_graph(graph, forces=True)

    def errors(tolerance):
        result = load(program, spline_tol=tolerance).compute_graph(graph, forces=True)
        return [np.abs(result[key] - expected[key]).max() for key in ("energy", "forces")]

    monkeypatch.setenv("TM_BSPLINE", "0")
    # (the first convolution may read the hidden layer of the network, from a table with a quarter of the tolerance)
    coarse, refined = errors(4 * NO_REFINEMENT), errors(1e-7)
    energy, force = np.divide(refined, coarse)
    assert energy < 0.1 and force < 0.25
    monkeypatch.delenv("TM_BSPLINE")
    energy, force = np.divide(errors(1e-7), refined)
    assert energy < 1 and force < 1
