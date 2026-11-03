"""Symmetric contraction on CUDA (#23): the depth-first NVRTC kernels (split into parts) and the generic
depth-first walk kernels that large monomial sets fall back to (CLAUDE.md NEEDS TESTING 6)."""

import warnings

import numpy as np
import pytest
import torch

import turbomace._core as core

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not (core.has_cuda and torch.cuda.is_available()), reason="needs CUDA build and device")]

from helpers import make_model, sample_structures  # noqa: E402
from turbomace import TurboMACEWarning, load  # noqa: E402
from turbomace.export.mace_export import export_model  # noqa: E402


@pytest.fixture(scope="module")
def big():
    """Correlation 4 on 16 input components (max_ell 3): 2652 walk nodes and 2091 coefficient entries in the
    first layer (968 stored monomials), formerly beyond the NVRTC limits (160 stored monomials, 4000 in total)."""
    prog = export_model(make_model(hidden="4x0e+4x1o", max_ell=3, correlation=4))
    ref = {p: load(prog, precision=p).compute(sample_structures()) for p in ("fp64", "fp32")}
    return prog, ref


def _close(res, ref, rel):
    for key in ("energy", "forces", "stress"):
        scale = max(1.0, np.abs(ref[key]).max())
        assert np.abs(res[key] - ref[key]).max() < rel * scale, (key, np.abs(res[key] - ref[key]).max())


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_large_symcon_runs_nvrtc_silently_and_matches_cpu(big, precision):
    prog, ref = big
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)  # no fallback notice
        tm = load(prog, device="cuda", precision=precision)
        res = tm.compute(sample_structures())
    assert tm.notices == []
    _close(res, ref[precision], 1e-10 if precision == "fp64" else 2e-5)


@pytest.mark.parametrize("env,notice", [
    ({"TM_SYMCON_JIT_PART": "40"}, None),  # many parts: ancestors reopened, later parts accumulate
    ({"TM_SYMCON_NB": "1"}, None),  # one row per thread
    ({"TM_SYMCON_NB": "4", "TM_SYMCON_JIT_PART": "300"}, None),  # 4 rows per thread (element boundaries, tail)
    ({"TM_SYMCON_JIT_MAX": "1"}, "generic depth-first CUDA kernels"),  # the automatic fallback
    ({"TM_SYMCON_JIT_MAX": "1", "TM_SYMCON_DFS": "0"}, "too large for the NVRTC"),  # previous kernels
    ({"TM_SYMCON_DFS": "0"}, "too large for the NVRTC"),
])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_symcon_paths_agree(big, monkeypatch, env, notice, precision):
    prog, ref = big
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    tm = load(prog, device="cuda", precision=precision)
    if notice:
        with pytest.warns(TurboMACEWarning, match=notice) as rec:
            res = tm.compute(sample_structures())
        assert len([w for w in rec if "symmetric contraction" in str(w.message)]) == 1
        with warnings.catch_warnings():  # said once
            warnings.simplefilter("error", TurboMACEWarning)
            tm.compute(sample_structures())
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", TurboMACEWarning)
            res = tm.compute(sample_structures())
    _close(res, ref[precision], 1e-10 if precision == "fp64" else 2e-5)


def test_symcon_walk_handles_tiles_and_overwrite(big, monkeypatch):
    """The generic walk kernels overwrite dE/dx when they are its first writer and run per receiver tile."""
    prog, ref = big
    monkeypatch.setenv("TM_SYMCON_JIT_MAX", "1")
    for tile_rows in (0, 16):
        tm = load(prog, device="cuda", precision="fp64")
        tm.engine.tile_rows = tile_rows
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", TurboMACEWarning)
            res = tm.compute(sample_structures())
        _close(res, ref["fp64"], 1e-10)
