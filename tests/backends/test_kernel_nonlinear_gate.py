"""The NonLinear interaction block's fused gate (#23): ``lower`` turns gate(node_div(m1, rho) + res) into one
``nl_gate`` op (``TM_NL_FUSE=0`` or ``lower(..., fuse=False)`` keeps the three ops) and narrows the res linear to
the blocks it writes. Results must match the unfused ops on both engines, tiled and untiled."""

import numpy as np
import pytest

from support.lowering_cases import Recorder as _Recorder
from turbomace import _core

NL = ["nonlinear", "nonlinear_mixed"]


def _program(name):
    from support.helpers import make_model
    from support.model_cases import VARIANTS
    from turbomace.export.mace_export import export_model

    return export_model(make_model(**VARIANTS[name]))


def test_lower_fuses_the_chain(monkeypatch):
    from turbomace.lowering import lower

    prog = _program("nonlinear_mixed")
    n_gate = sum(o.op == "gate" for o in prog.ops)
    assert n_gate > 0
    plain, ids0 = lower(prog, engine_cls=_Recorder, fuse=False)
    fused, ids = lower(prog, engine_cls=_Recorder)
    kinds = [o[0] for o in fused.ops]
    assert kinds.count("nl_gate") == n_gate and "gate" not in kinds
    assert kinds.count("node_div") == 0 and len(fused.ops) == len(plain.ops) - 2 * n_gate
    assert fused.n_values == plain.n_values - 2 * n_gate == len(ids)
    assert ids["Y"] == 0 and ids["r"] == 1 and ids["E"] == 2
    used = {v for o in fused.ops for v in o[1] + [o[2]]}
    assert used <= set(range(fused.n_values))
    # the first layer's res linear maps scalars only: narrowed to the gate input's scalar block
    first = next(o for o in fused.ops if o[0] == "nl_gate")
    assert list(first[3]["res_blocks"]) == [0]
    res = next(o for o in fused.ops if o[2] == first[1][2])
    assert res[0] == "linear" and len(res[3]["irreps_out"]) == 3
    monkeypatch.setenv("TM_NL_FUSE", "0")
    off, _ = lower(prog, engine_cls=_Recorder)
    assert [o[0] for o in off.ops] == [o[0] for o in plain.ops]
    if hasattr(_core, "_read_tmace"):  # the native reader follows the same switch
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.tmace")
            prog.save(path)
            assert [o[0] for o in _core._read_tmace(path)[1]] == [o[0] for o in plain.ops]
            monkeypatch.delenv("TM_NL_FUSE")
            assert [o[0] for o in _core._read_tmace(path)[1]] == kinds


def _both(name, device, precision, monkeypatch, tile_rows=None):
    from support.helpers import sample_structures
    from turbomace import load
    from turbomace.neighbors import build_graph

    prog = _program(name)
    out = {}
    for fuse in ("0", "1"):
        monkeypatch.setenv("TM_NL_FUSE", fuse)
        tm = load(prog, device=device, precision=precision)
        g, _, _ = build_graph(sample_structures() * 2, tm.r_max, tm.species_of)
        out[fuse] = [tm.compute_graph(g, node_energy=True)]
        if tile_rows:
            for rows in tile_rows:
                tm.engine.tile_rows = rows
                for keep in (0, 1):
                    tm.engine.keep_tiles = keep
                    out[fuse].append(tm.compute_graph(g, node_energy=True))
            tm.engine.tile_rows = 0
            tm.engine.keep_tiles = -1
    return out


def _check(out, tol):
    ref = out["0"][0]
    for res in out["1"]:
        for k in ref:
            scale = np.abs(ref[k]).max() + 1e-30
            assert np.abs(res[k] - ref[k]).max() / scale < tol, k


@pytest.mark.parametrize("name", NL)
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_fused_matches_unfused(name, precision, monkeypatch):
    _check(_both(name, "cpu", precision, monkeypatch), 1e-12 if precision == "fp64" else 2e-6)


@pytest.mark.cuda
@pytest.mark.parametrize("name", NL)
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_fused_matches_unfused(name, precision, monkeypatch):
    import torch
    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")
    _check(_both(name, "cuda", precision, monkeypatch, tile_rows=(7, 40)),
           1e-12 if precision == "fp64" else 2e-6)


@pytest.mark.metal
@pytest.mark.parametrize("name", NL)
def test_metal_fused_matches_unfused(name, monkeypatch):
    if not _core.has_metal:
        pytest.skip("needs a Metal build")
    _check(_both(name, "metal", "fp32", monkeypatch), 2e-6)


@pytest.mark.metal
def test_metal_lowers_nl_gate(monkeypatch):
    if not _core.has_metal:
        pytest.skip("needs a Metal build")
    from turbomace import lowering

    calls = []
    real = _core.MetalEngine.add_op

    class Spy(_core.MetalEngine):
        def add_op(self, kind, *a):
            calls.append(kind)
            return real(self, kind, *a)

    monkeypatch.delenv("TM_NL_FUSE", raising=False)
    lowering.lower(_program("nonlinear"), engine_cls=Spy)
    assert "nl_gate" in calls and "node_div" not in calls
