"""Symmetric contraction on CUDA: the coupling-tree NVRTC kernels (default), the depth-first NVRTC kernels (split into
parts; TM_SYMCON_TREE=0 or trees beyond TM_SYMCON_TREE_MAX) and the generic depth-first walk kernels that large
monomial sets fall back to (CLAUDE.md NEEDS TESTING 6)."""

import warnings

import numpy as np
import pytest

from support.devices import requires_cuda

pytestmark = [pytest.mark.cuda, requires_cuda]

from support.helpers import gpu_spline_table, make_model, sample_structures  # noqa: E402
from turbomace import TurboMACEWarning, load  # noqa: E402
from turbomace.export.mace_export import export_model  # noqa: E402


@pytest.fixture(scope="module")
def big():
    """Correlation 4 on 16 input components (max_ell 3): 2652 walk nodes and 2091 coefficient entries in the
    first layer (968 stored monomials), formerly beyond the NVRTC limits (160 stored monomials, 4000 in total);
    coupling trees of 671 and 394 product terms by default."""
    prog = export_model(make_model(hidden="4x0e+4x1o", max_ell=3, correlation=4))
    with gpu_spline_table():  # fp64 CPU reference on a double spline table, compared at 1e-10
        ref = {
            p: load(prog, precision=p, spline_tol=1e-10 if p == "fp64" else 1e-7).compute(sample_structures())
            for p in ("fp64", "fp32")
        }
    return prog, ref


def _close(res, ref, rel):
    for key in ("energy", "forces", "stress"):
        scale = max(1.0, np.abs(ref[key]).max())
        assert np.abs(res[key] - ref[key]).max() < rel * scale, (key, np.abs(res[key] - ref[key]).max())


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_large_symcon_runs_nvrtc_silently_and_matches_cpu(big, precision):
    """The default kernels (coupling trees) of the correlation-4 model; the walk ones: test_symcon_paths_agree."""
    prog, ref = big
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)  # no fallback notice
        tm = load(prog, device="cuda", precision=precision, spline_tol=1e-10 if precision == "fp64" else 1e-7)
        res = tm.compute(sample_structures())
    assert tm.notices == []
    _close(res, ref[precision], 1e-10 if precision == "fp64" else 2e-5)


@pytest.mark.parametrize("env,notice", [
    ({"TM_SYMCON_TREE": "0"}, None),  # the depth-first walk kernels (the default for trees beyond TM_SYMCON_TREE_MAX)
    ({"TM_SYMCON_TREE": "0", "TM_SYMCON_JIT_PART": "40"}, None),  # many parts: ancestors reopened, later parts add
    ({"TM_SYMCON_JIT_MAX": "1"}, "generic depth-first CUDA kernels"),  # the automatic fallback
    ({"TM_SYMCON_DFS": "0"}, "too large for the NVRTC"),  # previous kernels
])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_symcon_paths_agree(big, monkeypatch, env, notice, precision):
    prog, ref = big
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    tm = load(prog, device="cuda", precision=precision, spline_tol=1e-10 if precision == "fp64" else 1e-7)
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
        tm = load(prog, device="cuda", precision="fp64", spline_tol=1e-10)
        tm.engine.tile_rows = tile_rows
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", TurboMACEWarning)
            res = tm.compute(sample_structures())
        _close(res, ref["fp64"], 1e-10)


@pytest.fixture(scope="module", params=[False, True], ids=["elements", "agnostic"])
def corr3(request):
    """MACE's usual contraction (correlation 3 on 0e+1o+2e+3o), with per-element weights or element-agnostic."""
    prog = export_model(make_model(agnostic=request.param))
    with gpu_spline_table():
        ref = {
            p: load(prog, precision=p, spline_tol=1e-10 if p == "fp64" else 1e-7).compute(sample_structures())
            for p in ("fp64", "fp32")
        }
    return prog, ref


@pytest.mark.parametrize("tile_rows", [0, 16])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_coupling_trees_match_cpu_and_the_walk(corr3, monkeypatch, capfd, precision, tile_rows):
    """The coupling-tree kernels (TM_SYMCON_TREE, the default) run, silently, and give the CPU results and those of the
    depth-first walk (TM_SYMCON_TREE=0) to rounding: their products and weights span the same polynomials, but the
    sums run in another order. Several elements per structure; tiles exercise the overwrite of dE/dx."""
    prog, ref = corr3
    monkeypatch.setenv("TM_DEBUG", "1")
    tm = load(prog, device="cuda", precision=precision, spline_tol=1e-10 if precision == "fp64" else 1e-7)
    tm.engine.tile_rows = tile_rows
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", TurboMACEWarning)
        res = tm.compute(sample_structures())
        again = tm.compute(sample_structures())
    assert not [w for w in rec if "symmetric contraction" in str(w.message)]  # (no fallback notice)
    err = capfd.readouterr().err
    assert "symcon: coupling trees in use" in err and "symcon: NVRTC kernels ready (coupling trees" in err, err
    for key in ("energy", "forces", "stress"):  # run to run: same bits
        assert np.array_equal(res[key], again[key])
    monkeypatch.setenv("TM_SYMCON_TREE", "0")
    walk = load(prog, device="cuda", precision=precision, spline_tol=1e-10 if precision == "fp64" else 1e-7)
    walk.engine.tile_rows = tile_rows
    walk_res = walk.compute(sample_structures())
    assert "coupling trees" not in capfd.readouterr().err
    rel = 1e-10 if precision == "fp64" else 2e-5
    _close(res, ref[precision], rel)
    _close(res, walk_res, 1e-12 if precision == "fp64" else 2e-5)


def test_trees_beyond_the_limit_keep_the_walk(corr3, monkeypatch, capfd):
    """A tree larger than TM_SYMCON_TREE_MAX product terms keeps the depth-first walk kernels, silently."""
    prog, ref = corr3
    monkeypatch.setenv("TM_DEBUG", "1")
    monkeypatch.setenv("TM_SYMCON_TREE_MAX", "10")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", TurboMACEWarning)
        tm = load(prog, device="cuda", precision="fp64", spline_tol=1e-10)
        res = tm.compute(sample_structures())
    assert not [w for w in rec if "symmetric contraction" in str(w.message)]
    err = capfd.readouterr().err
    assert "symcon: coupling trees not used" in err and "(depth-first;" in err, err
    _close(res, ref["fp64"], 1e-10)
