from types import SimpleNamespace

import numpy as np
import pytest

from bench import hip_dispersion as bench
from support.hip_drivers import CHECKPOINT
from turbomace import _core


@pytest.mark.skipif(not getattr(_core, "has_host_dispersion", False), reason="needs integrated dispersion")
@pytest.mark.parametrize("scope", ["short-range", "combined", "dispersion"])
@pytest.mark.parametrize("kind,geometry,skin", [("d3", "cluster", .4), ("d3", "slab", 0.),
                                                ("d4", "bulk", .5), ("d4", "slab", 0.)])
@pytest.mark.parametrize("listed", [False, True])
def test_real_cpu_controls(monkeypatch, scope, kind, geometry, skin, listed):
    # Force a list for the three-body term only. The pair path can still use images or columns.
    monkeypatch.setenv("TM_ATM_SIMD", "2" if listed else "3")
    monkeypatch.setenv("TM_D3_LIST", "0")
    args = SimpleNamespace(scope=scope, device="cpu", kind=kind, geometry=geometry, path="host", samples=2,
                           reps=1, skin=skin, charge=.5 if kind == "d4" else 0., profile=False, atm=True,
                           model=CHECKPOINT, precision="fp64")
    report = bench.measure(args)
    assert report["hardware"] == "cpu" and report["atoms"] == 3
    assert report["correction"] == ("none" if scope == "short-range" else "cpu")
    assert (report["model_sha256"] is None) == (scope == "dispersion")
    assert not report["profiles"] and report["timing"]["atom_steps_per_second"] > 0
    assert len(report["timing"]["samples_seconds"]) == 2
    assert (report["short_range_edges"] is None) == (scope == "dispersion")
    assert report["timed_rebuilds"] == (2 if listed and not skin and scope != "short-range" else 0)
    if scope != "short-range":
        assert report["dispersion"]["evaluations"] == 4
        assert report["dispersion"]["rebuilds"] == (0 if not listed else 1 if skin else 4)
    assert max(report["cpu_max_abs"].values()) < 2e-9
    assert max(report["repeat_max_abs"].values()) < 2e-9


def test_rebuild_check_distinguishes_hip_and_host_corrections():
    before = dict(rebuilds=0, evaluations=2)
    after = dict(rebuilds=0, evaluations=4)
    assert bench._check_rebuilds("cpu", before, after, 0., 2) == 0
    with pytest.raises(RuntimeError, match="reuse"):
        bench._check_rebuilds("hip", before, after, 0., 2)
    # Even if ALL the timed rebuilds are missing, warmup tells us the CPU used a list.
    for count in (2, 3):
        with pytest.raises(RuntimeError, match="reuse"):
            bench._check_rebuilds("cpu", dict(before, rebuilds=2), dict(after, rebuilds=count), 0., 2)
    with pytest.raises(RuntimeError, match="evaluations"):
        bench._check_rebuilds("cpu", before, before, 0., 2)


def test_errors_detect_dropped_or_nonfinite_outputs():
    expected = {"energy": np.array([1.])}
    with pytest.raises(ValueError, match="keys"):
        bench._errors({}, expected, "fp64")
    with pytest.raises(ValueError, match="energy"):
        bench._errors({"energy": np.array([np.nan])}, expected, "fp64")
    with pytest.raises(AssertionError, match="energy"):
        bench._errors({"energy": np.array([2.])}, expected, "fp32")


@pytest.mark.hip
@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_resident_stage_report(monkeypatch, kind):
    import torch
    from turbomace import _hip_backend

    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and an AMD device")
    if not getattr(_hip_backend.load_backend(), "has_experimental_dispersion", False):
        pytest.skip("HIP dispersion disabled at build time")
    monkeypatch.setenv("TM_HIP_DISPERSION", "1")
    monkeypatch.setenv("TM_HIP_DISPERSION_PROFILE", "1")
    device = f"hip:{torch.cuda.current_device()}"
    for scope in ("dispersion", "combined"):
        args = SimpleNamespace(scope=scope, device=device, kind=kind, geometry="bulk", path="resident", samples=2,
                               reps=2, skin=.5, charge=.5 if kind == "d4" else 0., profile=True, atm=True,
                               model=CHECKPOINT, precision="fp64")
        report = bench.measure(args)
        assert report["correction"] == "hip" and report["timed_rebuilds"] == 0
        assert report["memory"]["dispersion_bytes"] > 0 and len(report["profiles"]) == 2
        for profile in report["profiles"]:
            assert profile["pair_ns"] >= 0
            assert ("eeq_solve_ns" in profile) == (kind == "d4")
            if kind == "d4":
                assert profile["eeq_matrix_bytes"] > 0
                assert profile["eeq_adjoint_ns"] >= 0
