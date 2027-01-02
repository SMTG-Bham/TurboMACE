"""CPU lifetime-planned arena (F8): node and edge values share one buffer by lifetime.

The plan changes only where buffers live: every output must equal TM_PLAN=0 (each value in its own vectors)
bit for bit, in both precisions, with gradients and energy-only, and the arena must be smaller than the values.
"""


import numpy as np
import pytest

from support.process_helpers import ROOT, python_env, run_python

from support.model_cases import VARIANTS

PLAN_SCRIPT = r'''
import sys
import numpy as np
from support.helpers import sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.neighbors import build_graph

out = {}
for name, head, prog in PROGRAMS:
    kw = VARIANTS[name]
    for precision in ("fp64", "fp32"):
        tag = f"{name}/{head}/{precision}"
        tm = load(prog, precision=precision)
        g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
        feats = None
        if kw.get("embedding"):
            from support.helpers import FEATURES
            feats = FEATURES
        res = tm.compute_graph(g, forces=False, virial=False, features=feats)  # a plan without gradients
        out[f"{tag}/energy_only"] = res["energy"]
        for k, v in tm.compute_graph(g, node_energy=True, features=feats).items():
            out[f"{tag}/{k}"] = v
        rep = tm.engine.memory_report()
        out[f"{tag}/allocated"] = np.array(rep["values_allocated"])
        out[f"{tag}/logical"] = np.array(rep["node_values"] + rep["edge_values"])
        out[f"{tag}/edge_gradients"] = np.array(24 * rep["n_edges"])
        res = tm.compute_graph(g, forces=False, virial=False, features=feats)  # and back
        out[f"{tag}/energy_only2"] = res["energy"]
np.savez(sys.argv[1], **out)
'''


# TM_PLAN=0: every value in its own vectors (and no first-writer overwrite); TM_OVERWRITE=0: the planned arena
# with every gradient zeroed and accumulated (both for every variant: each op declares its own backward reads and
# overwrites); TM_ALIGN=0: the allocator of the arena, the tables and owned buffers changes addresses only.
# Every variant (the first two heads of a multihead model) runs in each setting's process, exported once here.
_RUNS = {}


def _programs():
    from support.ab_runner import model_file

    return [(name, head, model_file(name, head=head)) for name, kw in VARIANTS.items()
            for head in (kw.get("heads") or [None])[:2]]


def _run(tmp_path, env_add):
    """One fresh process per setting with every variant; the default run is shared by the switches (per worker)."""
    key = tuple(sorted(env_add.items()))
    if key not in _RUNS:
        path = tmp_path / f"plan_{'_'.join(f'{k}{v}' for k, v in env_add.items()) or 'default'}.npz"
        env = python_env(env_add, remove=("TM_PLAN", "TM_OVERWRITE", "TM_ALIGN", "TM_NODE_RUNS", "TM_NODE_BLOCK",
                                          "TM_NODE_LEAD", "TM_CONV_SEND_ROWS", "TM_EDGE_RUNS",
                                          "TM_NODE_SHARES", "TM_CONV_SUM_LATE", "TM_CONV_WAVE"))
        run_python(PLAN_SCRIPT.replace("PROGRAMS", repr(_programs())), path, cwd=ROOT, env=env, timeout=1800)
        _RUNS[key] = dict(np.load(path))
    return _RUNS[key]


@pytest.mark.parametrize("switch", ["TM_PLAN", "TM_OVERWRITE", "TM_ALIGN"])
def test_planned_arena_is_bit_identical(tmp_path, switch):
    planned, own = _run(tmp_path, {}), _run(tmp_path, {switch: "0"})
    assert planned.keys() == own.keys()
    for key in planned:
        if key.endswith("/allocated"):
            logical = planned[key.replace("allocated", "logical")]
            # buffers overlap by lifetime, also with dE/dvec, which has an array of its own without the plan
            assert 0 < planned[key] < logical + planned[key.replace("allocated", "edge_gradients")], key
            if switch == "TM_PLAN":
                assert own[key] >= own[key.replace("allocated", "logical")], key
        elif key.endswith("/logical"):
            continue
        else:
            assert np.array_equal(planned[key], own[key]), key


@pytest.mark.parametrize("switches", [
    {"TM_NODE_LEAD": "0"},  # the node operations alone
    {"TM_CONV_SEND_ROWS": "0"},  # the convolutions lead forward, and backward where no features are differentiated
    {"TM_CONV_SEND_ROWS": "1"},  # and the other way, by the blocks of receivers of their backward pass
    {"TM_EDGE_RUNS": "0", "TM_NODE_SHARES": "0"},  # the loops over the edges alone, one counter for all threads
    {"TM_CONV_SUM_LATE": "0", "TM_CONV_WAVE": "40"},  # the sender rows summed by themselves, in several waves
])
def test_node_operations_by_blocks_are_bit_identical(tmp_path, switches):
    """Consecutive operations on the nodes alone, where each thread takes a block of nodes through all of them
    (TM_NODE_RUNS), with the convolution before them where it can, also with fewer atoms than threads. Values that only
    such a run uses are not in the arena. TM_LIN_KERNEL=1: a linear layer on the BLAS, the default on Apple CPUs, takes
    all nodes at once and ends the run."""
    switches = {**switches, "TM_LIN_KERNEL": "1"}
    blocks = _run(tmp_path, {**switches, "TM_NODE_BLOCK": "3"})
    whole = _run(tmp_path, {**switches, "TM_NODE_LEAD": "1", "TM_NODE_RUNS": "0"})
    assert blocks.keys() == whole.keys()
    smaller = 0
    for key in blocks:
        if key.endswith("/allocated"):
            smaller += int(blocks[key]) < int(whole[key])
        elif not key.endswith("/logical"):
            assert np.array_equal(blocks[key], whole[key]), key
    assert smaller


THREADS_SCRIPT = r'''
import sys

import numpy as np
from support.helpers import sample_structures
from support.model_cases import variant_export
from turbomace import load

atoms = sample_structures()[0]
atoms = atoms * (1, 1, -(-24 // len(atoms)))
out = {}
for name in ("residual", "three_layers"):
    got = []
    for order in ((4, 1, 2), (1, 4, 2)):
        tm = load(variant_export(name), precision="fp32")
        for threads in order:
            tm.num_threads = threads
            r = tm.compute(atoms, stress=True)
            got.append(np.concatenate([np.ravel(r[k]) for k in ("energy", "forces", "stress")]))
    for other in got[1:]:
        np.testing.assert_array_equal(other, got[0], err_msg=name)
    out[name] = got[0]
np.savez(sys.argv[1], **out)
'''


@pytest.mark.parametrize("switches", [{}, {"TM_CONV_SEND_ROWS": "1", "TM_MORTON_MIN": "1", "TM_CONV_NUMA": "2"}])
def test_node_blocks_while_the_threads_change(tmp_path, switches):
    """A plan holds for any number of threads, which may change between two calls. Also with the blocks of near receivers
    that large systems have, and the threads in two shares."""
    got = []
    for runs in ("1", "0"):
        env = python_env({"OMP_NUM_THREADS": "4", "TM_NODE_RUNS": runs, **switches})
        run_python(THREADS_SCRIPT, tmp_path / f"{runs}.npz", cwd=ROOT, env=env, timeout=600)
        got.append(dict(np.load(tmp_path / f"{runs}.npz")))
    for name in got[0]:
        np.testing.assert_array_equal(got[0][name], got[1][name], err_msg=name)


ALIGN_SCRIPT = r'''
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

model = make_model(**VARIANTS[NAME])
for precision in ("fp64", "fp32"):
    tm = load(export_model(model), precision=precision)
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    tm.compute_graph(g)
'''


def test_arena_and_tables_are_64_byte_aligned():
    name = next(iter(VARIANTS))
    proc_env = python_env()
    proc_env["TM_DEBUG"] = "1"
    err = run_python(ALIGN_SCRIPT.replace("NAME", repr(name)), cwd=ROOT, env=proc_env, timeout=1800).stderr
    arenas = [ln for ln in err.splitlines() if "arena base" in ln]
    tables = [ln for ln in err.splitlines() if "radial: table base" in ln]
    assert arenas, err
    for ln in arenas + tables:
        assert "mod 64 = 0" in ln, ln


def test_cpu_rebuild_keeps_the_workspace_when_the_list_fits(monkeypatch):
    """The MD and relaxation drivers' rebuilds from 2^20 atoms on the CPU release the engine's workspace before
    the next neighbour list only when the list (160 bytes per edge, estimated from the last graph, plus 1 GiB) would not
    fit in the free host memory (MemAvailable capped by the cgroup limit), as on CUDA; a released arena is faulted in
    again by the next call. No estimate releases; TM_NL_RELEASE=1 always releases; below 2^20 atoms nothing is."""
    from turbomace import _driver_graph
    from turbomace import model as tmodel

    class Fake:
        def __init__(self, edges):
            self.edges, self.released = edges, 0

        def memory_report(self):
            return {"n_nodes": 1 << 21, "n_edges": self.edges}

        def release_workspace(self):
            self.released += 1

    free = tmodel._host_free_bytes()
    assert free is None or free > 0  # read from /proc on Linux
    monkeypatch.delenv("TM_NL_RELEASE", raising=False)
    monkeypatch.setattr(tmodel, "_host_free_bytes", lambda: 10 << 30)
    small, huge = Fake(1000), Fake(10 ** 9)  # a 160 GB list cannot fit in 10 GB
    for e in (small, huge):
        tmodel._release_cpu_for_list(e, 1 << 21)
    assert (small.released, huge.released) == (0, 1)
    tmodel._release_cpu_for_list(huge, 1 << 10)  # small systems: never
    assert huge.released == 1
    monkeypatch.setattr(tmodel, "_host_free_bytes", lambda: None)  # no estimate: release
    tmodel._release_cpu_for_list(small, 1 << 21)
    assert small.released == 1
    monkeypatch.setattr(tmodel, "_host_free_bytes", lambda: 10 << 30)
    monkeypatch.setenv("TM_NL_RELEASE", "1")
    tmodel._release_cpu_for_list(small, 1 << 21)
    assert small.released == 2

    class Model(tmodel.TurboMACE):  # the drivers' dispatch for a CPU model
        def __init__(self, engine):
            self.engine, self.is_cuda, self.is_metal, self.is_hip = engine, False, False, False

    monkeypatch.delenv("TM_NL_RELEASE")
    kept = Fake(1000)
    _driver_graph._release_for_rebuild(Model(kept), 1 << 21)
    assert kept.released == 0

def test_cpu_arena_regrows_with_headroom():
    """An arena that a larger graph outgrows is reallocated with 1/32 headroom, so the next rebuilds of a
    similar graph keep it (the drivers keep the workspace across rebuilds); a first allocation, and one after
    release_workspace, is exact. Results do not depend on it (the same bits from a fresh engine)."""
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model

    prog = export_model(make_model())
    small, large = sample_structures()[0], sample_structures()[0] * (2, 2, 2)
    tm = load(prog, precision="fp64")
    kw = dict(forces=True, stress=True)
    tm.compute(small, **kw)
    rep = tm.engine.memory_report()
    assert rep["arena"] == rep["arena_used"]  # first allocation: exact
    out = tm.compute(large, **kw)
    rep = tm.engine.memory_report()
    used = rep["arena_used"] // 8
    assert rep["arena"] == 8 * (used + used // 32)
    grown = rep["arena"]
    tm.compute(small, **kw)
    assert tm.engine.memory_report()["arena"] == grown  # kept
    ref = load(prog, precision="fp64").compute(large, **kw)
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(np.asarray(out[k]), np.asarray(ref[k])), k
    tm.engine.release_workspace()
    tm.compute(large, **kw)
    rep = tm.engine.memory_report()
    assert rep["arena"] == rep["arena_used"]  # after a release: exact


def test_edge_gradients_lie_in_the_arena():
    """The CPU engine keeps 32 bytes per edge, the vector and the distance, and the virial of each atom; dE/dvec has a
    place in the arena."""
    from support.helpers import sample_structures
    from support.model_cases import variant_export
    from turbomace import load
    from turbomace.neighbors import build_graph

    tm = load(variant_export("residual"), precision="fp32")
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    tm.compute_graph(g)
    assert tm.engine.memory_report()["edge_geometry"] == 32 * len(g.sender) + 72 * len(g.species)
