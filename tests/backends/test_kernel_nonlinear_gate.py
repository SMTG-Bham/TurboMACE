"""The NonLinear interaction block's fused gate (#23): ``lower`` turns gate(node_div(m1, rho) + res) into one
``nl_gate`` op (``TM_NL_FUSE=0`` or ``lower(..., fuse=False)`` keeps the three ops) and narrows the res linear to
the blocks it writes. Results must match the unfused ops on both engines, tiled and untiled."""

import numpy as np
import pytest

from support.lowering_cases import Recorder as _Recorder
from support.devices import skip_unless_cuda, skip_unless_metal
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


# The gate in the A-operand load of the following linear (#507, TM_NL_GATE_LOAD, CPU packed kernel): the nl_gate
# stores nothing and linear_2 forms its rows chunk by chunk with the nl_gate's own arithmetic. Switches are read once
# per process or at load, and the ISA module is chosen at import, so each run is a fresh process.
_GATE_SCRIPT = r"""
import json, sys
import numpy as np
from ase.build import bulk
from support.halo_helpers import _cell, _graphs
from support.helpers import make_model
from support.model_cases import VARIANTS
from turbomace import _isa, load
from turbomace.export.mace_export import export_model
from turbomace.lowering import lower
from turbomace.model import TurboMACE

name, mode = sys.argv[1], sys.argv[2]
prog = export_model(make_model(**VARIANTS[name]))
out = {}
for p in ("fp64", "fp32"):
    if mode == "periodic":
        at = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)
        rng = np.random.default_rng(5)
        at.set_atomic_numbers(rng.choice((1, 6, 8), size=len(at)))
        at.rattle(0.08, seed=5)
        tm = load(prog, precision=p)
        e_only = tm.compute([at], forces=False, stress=False)["energy"]  # a plan without a backward pass
        res = tm.compute([at])
        eng = tm.engine
        out[p] = {k: np.asarray(res[k]).tolist() for k in ("energy", "forces", "stress")}
        out[p]["energy_only"] = np.asarray(e_only).tolist()
    else:
        tm = TurboMACE(prog, device="cpu", precision=p)
        _, dom = _graphs(_cell(), tm.r_max, tm.species_of)
        eng, _ = lower(prog, engine_cls=_isa.cpu.Engine if p == "fp64" else _isa.cpu.EngineF32)
        eng.set_halo(dom["off"], dom["send_rows"], dom["off"], dom["recv_rows"], 7,
                     lambda reverse, cols, send, recv: recv.__setitem__(slice(None), send))
        N = dom["N"]
        args = (dom["pos"], dom["species"], np.zeros(N, dtype=np.int32), dom["sender"], dom["receiver"], dom["shifts"],
                1, 1)
        e0, ne0 = np.zeros(1), np.zeros(N)
        eng.compute(*args, False, False, e0, np.zeros((N, 3)), np.zeros((1, 3, 3)), ne0)  # no backward pass
        e, f, v, ne = np.zeros(1), np.zeros((N, 3)), np.zeros((1, 3, 3)), np.zeros(N)
        eng.compute(*args, True, True, e, f, v, ne)
        out[p] = {"energy": e.tolist(), "forces": f.tolist(), "stress": v.tolist(), "node_energy": ne.tolist(),
                  "energy_only": e0.tolist(), "node_energy_only": ne0.tolist()}
    mem = eng.memory_report()
    out[p + "_gate_bytes"] = sorted(b for k, b in mem.items() if k.startswith("value ") and k.endswith(" nl_gate"))
out["isa"] = _isa.name
print("@@" + json.dumps(out))
"""

_GATE_RUNS = {}


def _gate_run(name, mode, env_add, threads):
    import json

    from support.process_helpers import python_env, run_python

    key = (name, mode, tuple(sorted(env_add.items())), threads)
    if key not in _GATE_RUNS:
        env = python_env(dict(env_add, OMP_NUM_THREADS=threads),
                         remove=("TM_NL_GATE_LOAD", "TM_LIN_KERNEL", "TM_LIN_TASKS", "TM_LIN_FIXED", "TM_NL_FUSE",
                                 "TM_PLAN", "TM_PROFILE", "TM_ISA"))
        r = run_python(_GATE_SCRIPT, name, mode, env=env)
        _GATE_RUNS[key] = json.loads(r.stdout.split("@@", 1)[1])
    return _GATE_RUNS[key]


@pytest.mark.parametrize("isa", ["base", "v3", "v4"])
@pytest.mark.parametrize("name,mode", [("nonlinear", "periodic"), ("nonlinear_mixed", "periodic"),
                                       ("nonlinear", "halo")])
def test_cpu_gate_in_linear_load_same_bits(isa, name, mode):
    """With the gate applied while linear_2 loads its rows (default) the results are the same bits as with the stored
    gate output (TM_NL_GATE_LOAD=0), fp64 and fp32, at 4 threads (and 1 and 16 on one case), per ISA module (base with TM_LIN_KERNEL=1:
    the fusion needs the packed kernel, which base runs only on request), periodic and with a domain halo (ghost
    rows skipped after the first layer), with and without a backward pass (without one, only the fused reader keeps
    the gate's inputs live in the planned arena); and the fused gate outputs have a gradient buffer but no data
    buffer."""
    extra = {"TM_ISA": isa}
    if isa == "base":
        extra["TM_LIN_KERNEL"] = "1"
    # 1 and 16 threads on one case (a fresh process takes 20-30 s); 4 threads cut the tasks differently everywhere
    threads = ("1", "4", "16") if (isa, name, mode) == ("v4", "nonlinear", "periodic") else ("4",)
    runs = {(on, t): _gate_run(name, mode, dict(extra, TM_NL_GATE_LOAD=on), t) for on in ("0", "1") for t in threads}
    if runs[("1", "4")]["isa"] != isa:
        pytest.skip(f"the {isa} module does not run on this CPU or was not built")
    for t in threads:
        on, off = runs[("1", t)], runs[("0", t)]
        for p in ("fp64", "fp32"):
            for key in off[p]:
                assert np.asarray(on[p][key]).tobytes() == np.asarray(off[p][key]).tobytes(), (isa, name, mode, t, p, key)
            # each nl_gate value: data + gradient unfused, gradient only fused (every nl_gate here feeds one linear)
            assert off[p + "_gate_bytes"] and len(on[p + "_gate_bytes"]) == len(off[p + "_gate_bytes"])
            assert [2 * b for b in on[p + "_gate_bytes"]] == off[p + "_gate_bytes"], (isa, name, mode, t, p)


def test_cpu_gate_in_linear_load_needs_the_kernel():
    """On OpenBLAS (TM_LIN_KERNEL=0) the nl_gate keeps storing its output (data and gradient buffers)."""
    off = _gate_run("nonlinear", "periodic", {"TM_LIN_KERNEL": "0", "TM_NL_GATE_LOAD": "0"}, "1")
    on = _gate_run("nonlinear", "periodic", {"TM_LIN_KERNEL": "0"}, "1")
    for p in ("fp64", "fp32"):
        assert on[p + "_gate_bytes"] == off[p + "_gate_bytes"]
        for key in off[p]:
            assert np.asarray(on[p][key]).tobytes() == np.asarray(off[p][key]).tobytes(), (p, key)


@pytest.mark.cuda
@pytest.mark.parametrize("name", NL)
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_fused_matches_unfused(name, precision, monkeypatch):
    skip_unless_cuda()
    _check(_both(name, "cuda", precision, monkeypatch, tile_rows=(7, 40)),
           1e-12 if precision == "fp64" else 2e-6)


@pytest.mark.metal
@pytest.mark.parametrize("name", NL)
def test_metal_fused_matches_unfused(name, monkeypatch):
    skip_unless_metal()
    _check(_both(name, "metal", "fp32", monkeypatch), 2e-6)


@pytest.mark.metal
def test_metal_lowers_nl_gate(monkeypatch):
    skip_unless_metal()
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
