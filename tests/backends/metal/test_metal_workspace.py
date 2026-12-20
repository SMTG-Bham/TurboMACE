"""Metal engine workspace API (as the CPU and CUDA engines): ``memory_report()`` and ``release_workspace()``.

A release frees the per-call buffers (values, gradients, op scratch, the cached MPS matrices that hold them) and keeps
the weights, spline tables and the graph; the next call reallocates them and gives the same bits."""

import numpy as np
import pytest
from ase.build import bulk

from support.devices import requires_metal
from support.helpers import make_model
from support.model_cases import VARIANTS, check, engine_on_oracle_graph
from support.tolerances import FP32_CONTRACT
from turbomace import TurboMACEWarning, load, next_graph_version
from turbomace.export.mace_export import export_model

torch = pytest.importorskip("torch")
mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs torch MPS")

pytestmark = [pytest.mark.metal, requires_metal]

_KEYS = ("energy", "forces", "stress")


def _same(a, b):
    for k in _KEYS:
        assert np.array_equal(a[k], b[k]), k


def _released(rep):
    assert rep["node_values"] == 0 and rep["edge_values"] == 0 and rep["gradients"] == 0
    assert rep["values_allocated"] == 0 and rep["op_workspaces"] == 0 and rep["mps_matrices_cached"] == 0
    assert not any(k.startswith("value ") for k in rep)


@pytest.mark.parametrize("name,kw", [("residual", {}), ("att", {}), ("residual", {"radial": "exact"})])
@pytest.mark.parametrize("replay", ["1", "0"])
def test_metal_release_workspace_same_bits(name, kw, replay, variant_cases, monkeypatch):
    """compute, release, compute on the same graph version: the second call reallocates every per-call buffer (also
    the MPS matrices the replay cache held) and gives the same bits; the report shows what was freed and kept. With
    replay every GEMM goes through MPS (no fused linear or small-GEMM kernels), so the cache holds the buffers."""
    monkeypatch.setenv("TM_METAL_REPLAY", replay)
    if replay == "1":
        monkeypatch.setenv("TM_METAL_LIN_FUSED", "0")
        monkeypatch.setenv("TM_METAL_FAST_GEMM", "0")
    for prog, o in variant_cases(name):
        tm = load(prog, device="metal", precision="fp32", **kw)
        tm.engine.release_workspace()  # before any call: nothing to free
        version = next_graph_version()
        a = engine_on_oracle_graph(tm, o, version=version)
        rep = tm.engine.memory_report()
        assert rep["n_nodes"] == len(o["species"]) and rep["n_edges"] == o["edge_index"].shape[1]
        assert rep["node_values"] > 0 and rep["edge_values"] > 0 and rep["gradients"] > 0
        assert rep["values_allocated"] == rep["node_values"] + rep["edge_values"] + rep["gradients"]
        assert sum(v for k, v in rep.items() if k.startswith("value ")) == rep["node_values"] + rep["edge_values"]
        assert rep["graph"] > 0 and rep["edge_geometry"] > 0
        assert (rep["spline_tables"] > 0) == ("radial" not in kw)
        if name == "att" or "radial" in kw:  # the edge MLP's or the exact radial's scratch
            assert rep["op_workspaces"] > 0
        if replay == "1":
            assert rep["mps_matrices_cached"] > 0
        tables, graph = rep["spline_tables"], rep["graph"]
        tm.engine.release_workspace()
        rep = tm.engine.memory_report()
        _released(rep)
        assert rep["spline_tables"] == tables and rep["graph"] == graph  # kept
        b = engine_on_oracle_graph(tm, o, version=version)
        _same(a, b)
        _same(a, engine_on_oracle_graph(tm, o, version=version))  # and again without a release


def test_metal_release_workspace_keeps_owned_graph():
    """An engine-owned graph (the GPU cell-list search of ``compute``) survives a release: the next call on it gives
    the same bits."""
    tm = load(export_model(make_model(**VARIANTS["residual"])), device="metal", precision="fp32")
    at = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)
    at.rattle(0.05, seed=3)
    a = tm.compute(at, forces=True, stress=True)
    tm.engine.release_workspace()
    _released(tm.engine.memory_report())
    b = tm.compute(at, forces=True, stress=True)
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k


@mps
def test_metal_release_workspace_resident_tensors(variant_cases):
    """The zero-copy MPS path (compute_torch) after a release: same bits; the caller's tensors are not the engine's
    to free and stay valid."""
    (prog, o), = variant_cases("residual")[:1]
    tm = load(prog, device="metal", precision="fp32")
    snd, rcv = o["edge_index"]
    shifts = np.einsum("ei,eij->ej", o["unit_shifts"], o["cell"][o["batch"][snd]])
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a)).to(dtype=dt, device="mps")  # noqa: E731
    g = dict(positions=t(o["positions"], torch.float32), species=t(o["species"], torch.int32),
             system=t(o["batch"], torch.int32), sender=t(snd, torch.int32), receiver=t(rcv, torch.int32),
             shifts=t(shifts, torch.float32), n_systems=o["n_systems"])
    version = next_graph_version()
    a = tm.compute_torch(**g, version=version)
    a = {k: v.cpu().numpy().copy() for k, v in a.items()}
    tm.engine.release_workspace()
    _released(tm.engine.memory_report())
    b = tm.compute_torch(**g, version=version)
    for k, v in a.items():
        assert np.array_equal(v, b[k].cpu().numpy()), k
    assert torch.isfinite(g["positions"]).all()


def test_metal_exact_fallback_and_restore(variant_cases, monkeypatch):
    """A single radial switches modes on a cached graph. Only exact rows are workspace."""
    monkeypatch.delenv("TM_METAL_QUINTIC", raising=False)
    prog, oracle = variant_cases("residual")[0]
    tm = load(prog, device="metal", precision="fp32")
    version = next_graph_version()

    def call():
        return engine_on_oracle_graph(tm, oracle, version=version)

    ref = engine_on_oracle_graph(load(prog, device="cpu", precision="fp64", radial="exact"), oracle)
    ref["batch"] = oracle["batch"]
    spline = call()
    check(ref, spline, *FP32_CONTRACT)
    initial = tm.engine.memory_report()
    tables = initial["spline_tables"]
    assert 0 < tables == initial["spline_tables_peak"]
    tm.engine.set_options(True, tm.spline_tol, 0)
    with pytest.warns(TurboMACEWarning, match="spline memory budget"):
        exact = call()
    check(ref, exact, *FP32_CONTRACT)
    forced = load(prog, device="metal", precision="fp32", radial="exact")
    _same(exact, engine_on_oracle_graph(forced, oracle))
    fallback = tm.engine.memory_report()
    assert fallback["spline_tables"] == 0 and fallback["spline_tables_peak"] == tables
    assert any(k.endswith(" exact") for k in fallback)
    width = sum(op.attrs["n_out"] for op in prog.ops if op.op == "radial")
    assert width and fallback["op_workspaces"] >= 16 * width * fallback["n_edges"]
    tm.engine.release_workspace()
    _released(tm.engine.memory_report())
    _same(call(), exact)
    tm.engine.set_options(True, tm.spline_tol, None)
    _same(call(), spline)
    restored = tm.engine.memory_report()
    assert restored["spline_tables"] == restored["spline_tables_peak"] == tables
    assert restored["op_workspaces"] == initial["op_workspaces"]
    tm.engine.release_workspace()
    _released(tm.engine.memory_report())
    assert tm.engine.memory_report()["spline_tables"] == tables
