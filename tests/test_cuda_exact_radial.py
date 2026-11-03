"""Exact radial MLP on CUDA (#23): ``radial="exact"`` and the fallback when the spline tables exceed the budget.

The exact MLP is evaluated per edge on the device (value and d/dr in forward mode) and fed to the conv as
materialised weights, so it must agree with the CPU exact engine to rounding in fp64 and with mace-torch to
the fp32 tolerances in fp32, for every radial variant (Bessel/Gaussian/Chebyshev bases, Agnesi/Soft
transforms, element-pair inputs, LayerNorm, tanh(x^2) post-processing, cutoff on the output, density
normalisation through edge_sum, attention blocks).
"""

import warnings

import numpy as np
import pytest

from model_cases import VARIANTS, engine_on_oracle_graph, make_variant_cases, reference_force_cases
from turbomace import TurboMACEWarning, load

pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module", autouse=True)
def _gpu():
    import torch
    import turbomace._core as core

    if not (core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs a CUDA build and device")


_cache = {}


def cases(name):
    if name not in _cache:
        c = make_variant_cases(name)
        _cache[name] = reference_force_cases(c) if name == "chebyshev_basis" else c
    return _cache[name]


def rel(a, b):
    return np.abs(a - b).max() / max(1.0, np.abs(a).max())


@pytest.mark.parametrize("name", list(VARIANTS))
def test_cuda_exact_fp64_matches_cpu_exact(name):
    for prog, o in cases(name):
        a = engine_on_oracle_graph(load(prog, radial="exact"), o)
        with warnings.catch_warnings():
            warnings.simplefilter("error", TurboMACEWarning)  # radial="exact" is a choice: no notice
            gpu = load(prog, device="cuda", radial="exact")
            b = engine_on_oracle_graph(gpu, o)
        assert gpu.notices == []
        for k in ("energy", "forces", "stress", "node_energy"):
            if k in a:
                assert rel(a[k], b[k]) < 1e-9, (k, rel(a[k], b[k]))


@pytest.mark.parametrize("name", ["residual", "density", "agnesi_zbl", "no_apply_cutoff", "nonlinear_mixed",
                                  "gaussian_basis", "att", "att_mixed", "embedding", "bias_readout_multihead"])
def test_cuda_exact_fp32_matches_mace(name):
    for prog, o in cases(name):
        r = engine_on_oracle_graph(load(prog, device="cuda", precision="fp32", radial="exact"), o)
        n_atoms = np.bincount(o["batch"])
        de = np.abs((o["energy"] - r["energy"]) / n_atoms).max() / max(1.0, np.abs(o["energy"] / n_atoms).max())
        df = np.abs(o["forces"] - r["forces"]).max() / max(1.0, np.abs(o["forces"]).max())
        ds = np.abs(o["stress"] - r["stress"]).max() / max(1.0, np.abs(o["stress"]).max())
        assert de < 2e-5 and df < 2e-4 and ds < 2e-5, (de, df, ds)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_spline_budget_falls_back_to_exact_with_a_notice(precision):
    prog, o = cases("density")[0]
    tm = load(prog, device="cuda", precision=precision, spline_mem_budget=1)
    with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP") as rec:
        res = engine_on_oracle_graph(tm, o, version=1)
    assert len(rec) == 1
    msg = str(rec[0].message)  # the CPU's cost figure is replaced by the GPU's
    assert "on an A100" in msg and "on the CPU" not in msg and "KB per edge" in msg, msg
    exact = engine_on_oracle_graph(load(prog, device="cuda", precision=precision, radial="exact"), o)
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(res[k], exact[k]), k
    # raising the budget switches back to the tables
    tm.engine.set_options(True, tm.spline_tol, 1 << 30)
    sp = engine_on_oracle_graph(tm, o, version=2)
    ref = engine_on_oracle_graph(load(prog, device="cuda", precision=precision), o)
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(sp[k], ref[k]), k


@pytest.mark.parametrize("name", ["residual", "density", "att"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_exact_tiled_and_graph_replay_match(name, precision):
    """Receiver tiles (the exact MLP keeps graph-sized geometry) and CUDA-graph replay give the same result."""
    prog, o = cases(name)[0]
    base = engine_on_oracle_graph(load(prog, device="cuda", precision=precision, radial="exact"), o)
    tm = load(prog, device="cuda", precision=precision, radial="exact")
    tm.engine.tile_rows = 4
    tiled = engine_on_oracle_graph(tm, o)
    tol = 1e-12 if precision == "fp64" else 1e-5
    for k in ("energy", "forces", "stress"):
        assert rel(base[k], tiled[k]) < tol, (k, rel(base[k], tiled[k]))
    tm = load(prog, device="cuda", precision=precision, radial="exact")
    first = engine_on_oracle_graph(tm, o, version=7)
    again = engine_on_oracle_graph(tm, o, version=7)  # same graph: replayed
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(first[k], again[k]), k


_CHUNKED = r"""
import sys, numpy as np
sys.path.insert(0, {tests!r})
from model_cases import engine_on_oracle_graph, make_variant_cases
from turbomace import load
prog, o = make_variant_cases({name!r})[0]
r = engine_on_oracle_graph(load(prog, device="cuda", precision={precision!r}, radial="exact"), o)
np.savez({out!r}, **{{k: r[k] for k in ("energy", "forces", "stress")}})
"""


@pytest.mark.parametrize("name,env", [("residual", "TM_REX_CHUNK=7"), ("att", "TM_REX_CHUNK=7"),
                                      ("residual", "TM_REX_DIRECT=0"), ("no_apply_cutoff", "TM_REX_DIRECT=0"),
                                      ("density", "TM_REX_DIRECT=0"), ("no_apply_cutoff", "TM_REX_CHUNK=7")])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_exact_chunked_forward_matches(name, env, precision, tmp_path):
    """The exact MLP runs in chunks of edges through one shared scratch (#23): tiny chunks (TM_REX_CHUNK, read
    once per process, so in a subprocess) give the single-chunk result. The last layer writing straight into the
    weights with the cutoff folded into its input (#23 follow-up) matches the old layer path (TM_REX_DIRECT=0)."""
    import os
    import subprocess
    import sys

    prog, o = make_variant_cases(name)[0]
    base = engine_on_oracle_graph(load(prog, device="cuda", precision=precision, radial="exact"), o)
    out = tmp_path / "chunked.npz"
    code = _CHUNKED.format(tests=os.path.dirname(__file__), name=name, precision=precision, out=str(out))
    key, val = env.split("=")
    subprocess.run([sys.executable, "-c", code], env=dict(os.environ, **{key: val}), check=True)
    got = np.load(out)
    tol = (1e-12 if key == "TM_REX_CHUNK" else 1e-11) if precision == "fp64" else 1e-5
    for k in ("energy", "forces", "stress"):
        assert rel(base[k], got[k]) < tol, (k, rel(base[k], got[k]))


def test_cuda_exact_memory_is_reported_and_bounded():
    """Only the per-edge weights Wm and dWm grow with the graph; the forward scratch is shared and capped."""
    prog, o = cases("residual")[0]
    tm = load(prog, device="cuda", precision="fp64", radial="exact")
    engine_on_oracle_graph(tm, o)
    rep = tm.engine.memory_report()
    n_e = rep["n_edges"]
    assert n_e > 0 and rep["op_workspaces"] > 0
    assert rep["op_workspaces"] % (2 * 8 * n_e) == 0  # Wm and dWm: 2 x n_out fp64 values per edge and radial op
    assert 0 < rep["radial_exact_scratch"] <= 1 << 30


@pytest.mark.slow
def test_cuda_exact_too_large_fails_up_front_with_advice():
    """Per-edge exact radial weights that cannot fit give an out-of-memory error naming the remedies (spline
    budget/tolerance) before any allocation, and the engine stays usable (#23)."""
    import os

    import torch

    model = "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace"
    if not os.path.exists(model):
        pytest.skip("needs MACE-OMAT-0 medium")
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
    from memory_breakdown import perovskite

    tm = load(model, device="cuda", precision="fp64", radial="exact")
    free, _ = torch.cuda.mem_get_info()
    small = perovskite(3)
    e_small = tm.compute(small, forces=True, stress=True)["energy"]
    per_edge = tm.engine.memory_report()["op_workspaces"] / tm.engine.memory_report()["n_edges"]
    n = 4
    while perovskite(1).get_global_number_of_atoms() * n**3 * 74 * per_edge < 1.5 * free:  # about 74 edges per atom
        n += 2
    with pytest.raises(torch.cuda.OutOfMemoryError, match="exact radial MLP.*spline_mem_budget"):
        tm.compute(perovskite(n), forces=True, stress=True, max_atoms=10**9)
    assert np.allclose(tm.compute(small, forces=True, stress=True)["energy"], e_small, rtol=0, atol=1e-9)
