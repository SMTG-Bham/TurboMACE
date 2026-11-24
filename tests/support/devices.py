"""Device availability for the test skips: one definition of "a CUDA device" and "a Metal device" (DR7).

A CUDA test needs both a CUDA build of the engine (``_core.has_cuda``) and a CUDA device that torch sees: torch alone
would run the engine tests of a CPU build on a GPU node and fail them. ``requires_cuda`` and ``requires_metal`` only
skip; the ``cuda`` and ``metal`` selection markers (``-m "not cuda"``) stay on the tests that carry them.
Tests that exercise torch itself, not the engine, keep ``torch.cuda.is_available()``.
"""

import pytest

import turbomace._core as _core

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def cuda_available():
    """A CUDA build of the engine and a visible CUDA device."""
    return bool(_core.has_cuda and torch is not None and torch.cuda.is_available())


def metal_available():
    """A Metal build of the engine and a Metal device."""
    return bool(getattr(_core, "has_metal", False) and _core.metal_devices())


def skip_unless_cuda(reason="needs a CUDA build and device"):
    """Skip the running test (or fixture) unless :func:`cuda_available`."""
    if not cuda_available():
        pytest.skip(reason)


def skip_unless_metal(reason="needs a Metal device"):
    """Skip the running test (or fixture) unless :func:`metal_available`."""
    if not metal_available():
        pytest.skip(reason)


requires_cuda = pytest.mark.skipif(not cuda_available(), reason="needs a CUDA build and device")
requires_metal = pytest.mark.skipif(not metal_available(), reason="needs a Metal device")
