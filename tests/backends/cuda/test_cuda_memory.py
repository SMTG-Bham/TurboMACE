"""CudaEngine.memory_report: byte counts by buffer category after an evaluation."""

import numpy as np
import pytest

from support.devices import skip_unless_cuda

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("precision", ["fp32"])
def test_memory_report_counts_engine_buffers(precision):
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    tm = load(export_model(make_model()), device="cuda", precision=precision)
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    tm.compute_graph(g)
    rep = tm.engine.memory_report()
    assert rep["n_nodes"] == len(g.positions) and rep["n_edges"] == len(g.sender)
    for key in ("node_values", "edge_values", "graph", "edge_geometry", "device_used", "device_total"):
        assert rep[key] > 0, key
    per_value = sum(v for k, v in rep.items() if k.startswith("value "))
    # node buffers share an arena by lifetime: what is allocated is at most the sum of the values
    assert rep["edge_values"] + rep["node_values"] <= per_value * 1.3
    assert 0 < rep["node_arena_used"] <= rep["node_values"]
    # Y (values[0]) holds data and gradient for every edge: at least 2 * nY * E elements
    item = 4 if precision == "fp32" else 8
    n_y = (tm.program.sh_lmax + 1) ** 2 if hasattr(tm.program, "sh_lmax") else 1
    assert rep["value 0 sph"] >= 2 * n_y * rep["n_edges"] * item
    assert np.isfinite(rep["device_used"] / rep["device_total"])


TABLE_SCRIPT = r'''
import sys
import torch
from support.helpers import make_model
from turbomace import load, set_cuda_allocator
from turbomace.export.mace_export import export_model

set_cuda_allocator("torch")
# (the widths of medium MACE-MP-0, whose products have kernels of their own)
prog = export_model(make_model(num_bessel=10, radial_MLP=(64, 64, 64), hidden="128x0e+128x1o"))
tm = load(prog, device="cuda", precision=sys.argv[1], elements=[1, 6])
report = tm.engine.memory_report()
print("TEMPORARY", torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated(), report["spline_tables"])
'''


@pytest.mark.parametrize("bspline", ["0", "1"])
@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_radial_tables_take_little_beside_themselves(precision, bspline):
    """Preparing the tables must not set the peak of a small system: 32 MiB of batches beside them. The search before
    may take as much as the tables after it."""
    skip_unless_cuda()
    from support.process_helpers import ROOT, python_env, run_python

    done = run_python(TABLE_SCRIPT, precision, cwd=ROOT, env=python_env({"TM_BSPLINE": bspline}), timeout=600)
    temporary, tables = map(int, done.stdout.split("TEMPORARY", 1)[1].split())
    assert tables > 0
    assert temporary < tables + (64 << 20)


STACK_SCRIPT = r'''
import ctypes
import sys
import numpy as np
import torch
from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model

cuda, held = ctypes.CDLL("libcuda.so.1"), ctypes.c_size_t()
torch.zeros(1, device="cuda")
if int(sys.argv[2]):
    assert cuda.cuCtxSetLimit(0, ctypes.c_size_t(int(sys.argv[2]))) == 0  # CU_LIMIT_STACK_SIZE, by the host program
tm = load(export_model(make_model()), device="cuda", precision="fp32")
res = [tm.compute(a) for a in sample_structures()[:2]]
assert cuda.cuCtxGetLimit(ctypes.byref(held), 0) == 0
print("STACK", held.value)
np.savez(sys.argv[1], *[r[k] for r in res for k in ("energy", "forces", "stress")])
'''


def test_smaller_thread_stacks_on_request(tmp_path):
    """TM_CUDA_STACK lowers CUDA's default of 1,024 bytes, which then grows with the kernels. A limit of the host
    program stays, and nothing changes without the variable."""
    skip_unless_cuda()
    from support.process_helpers import ROOT, python_env, run_python

    got = {}
    for name, stack, host in (("default", None, 0), ("small", "0", 0), ("host", "0", 2048)):
        env = python_env({} if stack is None else {"TM_CUDA_STACK": stack}, remove=("TM_CUDA_STACK",))
        env["TM_DETERMINISTIC"] = "1"
        done = run_python(STACK_SCRIPT, tmp_path / f"{name}.npz", str(host), cwd=ROOT, env=env, timeout=600)
        got[name] = int(done.stdout.split("STACK", 1)[1]), np.load(tmp_path / f"{name}.npz")
    assert got["default"][0] == 1024 and got["small"][0] < 1024 and got["host"][0] == 2048
    for name in ("small", "host"):
        for k in got["default"][1].files:
            np.testing.assert_array_equal(got[name][1][k], got["default"][1][k])


PLAN_SCRIPT = r'''
import sys
import numpy as np
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

out = {}
for name in NAMES:
    for precision in ("fp64", "fp32"):
        tm = load(export_model(make_model(**VARIANTS[name])), device="cuda", precision=precision)
        g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
        for k, v in tm.compute_graph(g, node_energy=True).items():
            out[f"{name}/{precision}/{k}"] = v
        out[f"{name}/{precision}/node_bytes"] = np.array(tm.engine.memory_report()["node_arena_used"])
        res = tm.compute_graph(g, forces=False, virial=False)  # energy only: a plan without gradients
        out[f"{name}/{precision}/energy_only"] = res["energy"]
        tm.engine.checkpointing = True  # replay layer internals before their backward
        for k, v in tm.compute_graph(g, node_energy=True).items():
            out[f"{name}/{precision}/ckpt/{k}"] = v
        out[f"{name}/{precision}/ckpt_bytes"] = np.array(tm.engine.memory_report()["node_arena_used"])
        tm.engine.checkpointing = False
        tm.engine.auto_checkpoint = 1  # W1: what an untiled call that does not fit does
        for k, v in tm.compute_graph(g, node_energy=True).items():
            out[f"{name}/{precision}/autockpt/{k}"] = v
        out[f"{name}/{precision}/autockpt_active"] = np.array(tm.engine.checkpoint_active)
        tm.engine.auto_checkpoint = 0
        tm.compute_graph(g)
        out[f"{name}/{precision}/autockpt_off"] = np.array(tm.engine.checkpoint_active)
np.savez(sys.argv[1], **out)
'''


def test_planned_buffers_are_bit_identical(tmp_path):
    """The lifetime-planned node arena and layer checkpointing change only where buffers live
    and what is recomputed: every output must equal TM_PLAN=0 (each value in its own buffers, no replay)
    bit for bit, the arena must be smaller, and checkpointing must not enlarge it."""
    from support.process_helpers import ROOT, python_env, run_python

    skip_unless_cuda()
    script = PLAN_SCRIPT.replace("NAMES", repr(("three_layers", "density", "agnesi_zbl", "nonlinear", "att",
                                                 "bias_readout_multihead")))
    results = {}
    for plan in ("1", "0"):
        path = tmp_path / f"plan{plan}.npz"
        env = python_env({"TM_PLAN": plan})
        run_python(script, path, cwd=ROOT, env=env, timeout=900)
        results[plan] = dict(np.load(path))
    planned, own = results["1"], results["0"]
    assert planned.keys() == own.keys()
    for key in planned:
        if key.endswith("node_bytes"):
            assert 0 < planned[key], key
        elif key.endswith("autockpt_active"):
            assert bool(planned[key]) and not bool(planned[key.replace("_active", "_off")]), key
        elif key.endswith("autockpt_off"):
            continue
        elif key.endswith("ckpt_bytes"):
            base = planned[key.replace("ckpt_bytes", "node_bytes")]
            assert planned[key] <= base, key
            if key.split("/")[0] in ("three_layers", "nonlinear"):
                assert planned[key] < base, key
        else:
            assert np.array_equal(planned[key], own[key]), key
            if "/ckpt/" in key:  # the replayed ops sum in another order: the default path's results to rounding
                ref = planned[key.replace("/ckpt/", "/")]
                tol = 1e-13 if "/fp64/" in key else 1e-5
                assert np.allclose(planned[key], ref, rtol=0, atol=tol * max(1.0, np.abs(ref).max())), key
            if "/autockpt/" in key:  # automatic checkpointing (W1) gives the checkpointed results
                assert np.array_equal(planned[key], planned[key.replace("/autockpt/", "/ckpt/")]), key


@pytest.mark.parametrize("precision", ["fp32"])
def test_reserve_external_makes_the_choosers_leave_room(precision):
    """engine.reserve_external: bytes the caller keeps beside the engine. Every chooser plans as if that much less
    were free, so a reservation of the whole device turns an untiled call into a tiled or checkpointed one (same results
    to rounding); without automatic checkpointing the tile chooser tiles it by itself (deterministic, same results to
    rounding), and setting it back to 0 returns to the untiled plan with the first call's bits."""
    import torch
    skip_unless_cuda()
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    tm = load(export_model(make_model()), device="cuda", precision=precision)
    e = tm.engine
    at = sample_structures()[0] * (12, 12, 12)  # 27,648 atoms: room for several 1024-row tiles
    g, cells, pbcs = build_graph([at], tm.r_max, tm.species_of)

    def run():
        r = tm.compute_graph(g, forces=True, virial=True, cells=cells, pbc=pbcs)
        rep = e.memory_report()
        return r, bool(rep["tile_rows_active"] > 0 or e.checkpoint_active)

    ref, squeezed = run()
    assert e.reserve_external == 0 and not squeezed
    _, total = torch.cuda.mem_get_info()
    e.reserve_external = total
    assert e.reserve_external == total
    res, squeezed = run()
    assert squeezed
    tol = 1e-9 if precision == "fp64" else 1e-5
    for k in [k for k in ref if np.asarray(ref[k]).dtype.kind == "f"]:
        a, r = np.asarray(res[k]), np.asarray(ref[k])
        assert np.abs(a - r).max() <= tol * max(1.0, np.abs(r).max()), k
    ckpt = e.auto_checkpoint
    e.auto_checkpoint = 0
    tiled, _ = run()
    assert e.memory_report()["tile_rows_active"] > 0
    again, _ = run()
    for k in [k for k in ref if np.asarray(ref[k]).dtype.kind == "f"]:
        a, r = np.asarray(tiled[k]), np.asarray(ref[k])
        assert np.array_equal(a, np.asarray(again[k])), k
        assert np.abs(a - r).max() <= tol * max(1.0, np.abs(r).max()), k
    e.auto_checkpoint = ckpt
    e.reserve_external = 0
    back, squeezed = run()
    assert not squeezed
    for k in [k for k in ref if np.asarray(ref[k]).dtype.kind == "f"]:
        assert np.array_equal(np.asarray(back[k]), np.asarray(ref[k])), k
    with pytest.raises(ValueError):
        e.reserve_external = -1


def test_repeated_large_compute_keeps_torch_cache_flat(monkeypatch):
    """compute() on large systems returns torch's cache before staging its inputs.

    The previous call's outputs stay in torch's cache; staging the next call's inputs into those blocks left a block
    partly in use, so the empty_cache() after the neighbour list could not return it and every later call ran with a
    forces-sized block less (0.57 GiB at 25.4M atoms: the second call at the capacity limit ran out of memory). At
    2.1M atoms the cache torch held when the engine started grew from the first call to the second; it must not.
    """
    import torch
    skip_unless_cuda()
    from ase.build import bulk

    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    tm = load(export_model(make_model()), device="cuda", precision="fp32")
    at = bulk("C", "diamond", a=3.57, cubic=True) * (64, 64, 64)  # 2,097,152 atoms: from 2^20 (large-system path)
    rng = np.random.default_rng(0)
    at.set_atomic_numbers(rng.choice([1, 6, 8], size=len(at)))
    at.rattle(0.02, seed=1)
    cached = []
    orig = tm.compute_torch

    def spy(*args, **kwargs):
        torch.cuda.synchronize()
        cached.append(torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
        return orig(*args, **kwargs)

    monkeypatch.setattr(tm, "compute_torch", spy)
    for i in range(3):
        if i:
            at.positions += 0.002 * rng.normal(size=at.positions.shape)
        tm.compute(at, forces=True, stress=True)
    assert len(cached) == 3
    assert cached[1] <= cached[0] and cached[2] <= cached[0], cached


def test_counts_graph_with_host_offload(monkeypatch):
    """A large compute() after a tiled call takes the counts-only graph also when that call used the host offload
    (round 2: the capacity limit, where it saves the stored list and graph build); TM_COUNTS_OFFLOAD=0 restores the
    earlier rule (decide from the free memory after the count pass)."""
    import types
    skip_unless_cuda()
    from turbomace.model import TurboMACE

    class Engine:
        host_offload_active = True

        def memory_report(self):
            return {"n_nodes": 1 << 21, "tile_rows_active": 4096}

    model = types.SimpleNamespace(is_cuda=True, device="cuda", engine=Engine())
    monkeypatch.delenv("TM_COUNTS_GRAPH", raising=False)
    monkeypatch.delenv("TM_COUNTS_OFFLOAD", raising=False)
    assert TurboMACE._counts_graph(model, 1 << 21, True) is True
    monkeypatch.setenv("TM_COUNTS_OFFLOAD", "0")
    assert callable(TurboMACE._counts_graph(model, 1 << 21, True))
    Engine.host_offload_active = False
    assert TurboMACE._counts_graph(model, 1 << 21, True) is True


def test_counts_graph_after_offload_falls_back_to_stored_edges(monkeypatch):
    """A compute() chunk that took the counts-only graph after a host-offload call and runs out of device memory is
    repeated once with the stored rule, and the model keeps to that rule (large systems that only fit with stored edges). Other errors, and out of memory on any other path, are raised."""
    import types
    skip_unless_cuda()
    from turbomace.model import TurboMACE

    class Engine:
        host_offload_active = True
        released = 0

        def memory_report(self):
            return {"n_nodes": 1 << 21, "tile_rows_active": 4096}

        def release_workspace(self):
            self.released += 1

    def model_with(fail):
        calls = []

        def once(atoms_list, forces, stress, node_energy, atom_virial=False):
            calls.append(TurboMACE._counts_graph(model, 1 << 21, True))
            if len(calls) <= len(fail):
                raise fail[len(calls) - 1]
            return "result"

        model = types.SimpleNamespace(is_cuda=True, device="cuda", engine=Engine(), _compute_chunk_cuda_once=once)
        return model, calls

    monkeypatch.delenv("TM_COUNTS_GRAPH", raising=False)
    monkeypatch.delenv("TM_COUNTS_OFFLOAD", raising=False)
    oom = RuntimeError("CUDA error from cudaMalloc: out of memory")
    model, calls = model_with([oom])
    assert TurboMACE._compute_chunk_cuda(model, [], True, True, False) == "result"
    assert calls[0] is True and callable(calls[1])  # counts-only first, the stored rule in the repeat
    assert model.engine.released == 1 and model._counts_offload_failed
    assert callable(TurboMACE._counts_graph(model, 1 << 21, True))  # and in later calls
    assert TurboMACE._compute_chunk_cuda(model, [], True, True, False) == "result" and len(calls) == 3

    model, calls = model_with([oom, oom])  # the repeat fails too: raised, one repeat only
    with pytest.raises(RuntimeError, match="out of memory"):
        TurboMACE._compute_chunk_cuda(model, [], True, True, False)
    assert len(calls) == 2

    model, calls = model_with([ValueError("something else")])
    with pytest.raises(ValueError):
        TurboMACE._compute_chunk_cuda(model, [], True, True, False)
    assert len(calls) == 1 and not getattr(model, "_counts_offload_failed", False)

    model, calls = model_with([oom])  # out of memory without the host offload in the history: no repeat
    model.engine.host_offload_active = False
    with pytest.raises(RuntimeError, match="out of memory"):
        TurboMACE._compute_chunk_cuda(model, [], True, True, False)
    assert len(calls) == 1 and model.engine.released == 0
