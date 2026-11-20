"""Shared bench helpers (#F32/F33): one peak-RSS rule, one OOM rule and one perovskite/MgO builder."""

import types

import pytest

from bench import suite


@pytest.mark.parametrize("platform,maxrss,expected", [("linux", 1536, 1536 * 1024), ("darwin", 1536, 1536)])
def test_peak_rss_is_bytes_on_linux_and_macos(monkeypatch, platform, maxrss, expected):
    resource = pytest.importorskip("resource")
    monkeypatch.setattr(suite.sys, "platform", platform)
    monkeypatch.setattr(resource, "getrusage", lambda who: types.SimpleNamespace(ru_maxrss=maxrss))
    assert suite._peak_rss_bytes() == expected and type(suite._peak_rss_bytes()) is int


def test_dispersion_rss_keeps_its_mib_unit(monkeypatch):
    from bench import dispersion_cpu

    monkeypatch.setattr(dispersion_cpu, "_peak_rss_bytes", lambda: 3 * 2**20)
    assert dispersion_cpu._maxrss_mb() == 3.0
    monkeypatch.setattr(dispersion_cpu, "_peak_rss_bytes", lambda: None)
    assert dispersion_cpu._maxrss_mb() != dispersion_cpu._maxrss_mb()  # NaN without the resource module


# Every allocation-failure message the plan drivers have recorded (bench/baselines/**/*.jsonl reasons) or can see,
# and messages that must stay "failed". drv.is_oom matched "failed to allocate" (Symmetrix-XL's Kokkos), kernels.is_oom
# a bare "oom" token; the shared rule is their union.
OOM_MESSAGES = [
    "OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
    "RuntimeError: CUDA error: out of memory",
    "torch.OutOfMemoryError: CUDA out of memory.",
    "RuntimeError: cudaMalloc failed: out of memory",
    "RuntimeError: std::bad_alloc",
    "MemoryError: std::bad_alloc",
    'RuntimeError: Kokkos ERROR: Cuda memory space failed to allocate 3.721 GiB (label="").',
    "RuntimeError('Kokkos ERROR: Cuda memory space failed to allocate 2.84 GiB (label=\"MACE H1 adjoint\").')",
    "worker killed: oom",
]
NOT_OOM_MESSAGES = [
    "ValueError: unknown variant",
    "RuntimeError: CUDA error: an illegal memory access was encountered",
    "KeyError: 'room'",
    "worker exit -9: Killed",
    "RuntimeError: zoom level oomph",
]


@pytest.mark.parametrize("message", OOM_MESSAGES)
def test_plan_drivers_classify_allocation_failures_as_oom(message):
    from bench.plan import drv, kernels

    assert drv.is_oom(message) and kernels.is_oom(message)


@pytest.mark.parametrize("message", NOT_OOM_MESSAGES)
def test_plan_drivers_keep_other_failures_failed(message):
    from bench.plan import drv, kernels

    assert not drv.is_oom(message) and not kernels.is_oom(message)
