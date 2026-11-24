"""Invalid graph rebuilds fail before indexing and preserve the previous cache; a rebuild that fails after it
started changing the cache (an allocation failure) drops it instead (#490)."""

from dataclasses import replace
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from support.helpers import make_model
from support.devices import skip_unless_cuda
from turbomace import Graph, load
from turbomace.export.mace_export import export_model


@pytest.fixture(scope="module")
def program():
    return export_model(make_model(hidden="4x0e+4x1o", max_ell=1))


@pytest.fixture(params=[
    ("cpu", "fp64"),
    pytest.param(("cuda", "fp64"), marks=pytest.mark.cuda),
], ids=["cpu", "cuda"])
def models(request, program):
    device, precision = request.param
    if device == "cuda":
        skip_unless_cuda()
    kwargs = dict(device=device, precision=precision,
                  radial="exact" if device == "cpu" else "spline")
    return load(program, **kwargs), load(program, **kwargs)


@pytest.fixture
def graph():
    return Graph(
        positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.0],
                            [10.0, 0.0, 0.0], [11.0, 0.0, 0.1]]),
        species=np.array([0, 1, 2, 0], dtype=np.int32),
        system=np.array([0, 0, 1, 1], dtype=np.int32),
        sender=np.array([0, 1, 2, 3], dtype=np.int32),
        receiver=np.array([1, 0, 3, 2], dtype=np.int32),
        shifts=np.zeros((4, 3)), n_systems=2, version=41,
    )


@pytest.mark.parametrize("field,value,error", [
    ("species", 3, "species index out of range for atom 0"),
    ("system", -1, "system index out of range for atom 0"),
    ("sender", 4, "sender index out of range for edge 0"),
    ("receiver", -1, "receiver index out of range for edge 0"),
    ("receiver", 2, "edge 0 connects different systems"),
])
def test_invalid_rebuild_preserves_cached_graph(models, graph, field, value, error):
    model, fresh = models
    expected = fresh.compute_graph(graph, node_energy=True)
    model.compute_graph(graph, node_energy=True)
    bad_values = getattr(graph, field).copy()
    bad_values[0] = value
    malformed = replace(graph, **{field: bad_values}, version=42)
    with pytest.raises(RuntimeError, match=error):
        model.compute_graph(malformed, node_energy=True)
    # Reuse the old version: failed validation must not partially overwrite its metadata.
    actual = model.compute_graph(graph, node_energy=True)
    for key, reference in expected.items():
        np.testing.assert_array_equal(actual[key], reference)


def test_valid_rebuild_after_rejection(models, graph):
    model, fresh = models
    malformed = replace(graph, system=np.array([0, 0, 2, 2], dtype=np.int32))
    with pytest.raises(RuntimeError, match="system index out of range for atom 2"):
        model.compute_graph(malformed)
    expected = fresh.compute_graph(graph)
    actual = model.compute_graph(graph)
    for key, reference in expected.items():
        np.testing.assert_array_equal(actual[key], reference)


# malloc that fails once for a request of exactly the armed size (tm_test_fail_malloc, called through ctypes), so a
# std::bad_alloc is raised at a chosen allocation inside the engine; no product code is involved.
_FAIL_MALLOC = r'''
#define _GNU_SOURCE
#include <stddef.h>
extern void* __libc_malloc(size_t);
static volatile size_t fail_size = 0;
void tm_test_fail_malloc(size_t n) { fail_size = n; }
size_t tm_test_armed(void) { return fail_size; }
void* malloc(size_t n) {
  if (fail_size && n == fail_size) {
    fail_size = 0;
    return NULL;
  }
  return __libc_malloc(n);
}
'''

_CPU_ALLOCATION_FAILURE = r'''
import ctypes, os
import numpy as np
import torch
from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import batched_neighbor_list, build_graph

lib = ctypes.CDLL(os.environ["TM_TEST_FAIL_MALLOC"])
lib.tm_test_fail_malloc.argtypes = [ctypes.c_size_t]
lib.tm_test_armed.restype = ctypes.c_size_t
program = export_model(make_model(hidden="4x0e+4x1o", max_ell=1))
tm, fresh = load(program), load(program)
structures = sample_structures()

def run(model, pos, species, system, snd, rcv, sh, S, version, cells=None):
    N = len(pos)
    out = [np.zeros(S), np.zeros((N, 3)), np.zeros((S, 3, 3)), np.zeros(N)]
    model.engine.compute(pos, species, system, snd, rcv, sh, S, version, True, True, *out, cells=cells)
    return out

def failing(size, f):
    lib.tm_test_fail_malloc(size)
    try:
        f()
    except MemoryError:
        pass
    else:
        raise AssertionError("no allocation failure")
    assert lib.tm_test_armed() == 0, "the armed allocation was not reached"

# 1. compute with edge arrays: graph B (graph A's atoms in reverse order: the same counts) fails in the host graph
# build after the node arrays were rewritten (the serial build's N * 8-byte cursor of the edge sort). Graph A under its
# old version must then be rebuilt, not read from a half-rebuilt cache.
g, _, _ = build_graph(structures, tm.r_max, tm.species_of)
a = [np.ascontiguousarray(x) for x in (g.positions, g.species, g.system, g.sender, g.receiver, g.shifts)]
p = np.arange(len(g.positions))[::-1]
inv = np.empty_like(p)
inv[p] = np.arange(len(p))
b = [np.ascontiguousarray(x) for x in (g.positions[p], g.species[p], g.system[p], inv[g.sender].astype(np.int32),
                                        inv[g.receiver].astype(np.int32), g.shifts)]
S, N = g.n_systems, len(g.positions)
want_a, want_b = run(fresh, *a, S, 1), run(fresh, *b, S, 2)
run(tm, *a, S, 1)
failing(8 * N, lambda: run(tm, *b, S, 2))
for got, want in ((run(tm, *a, S, 1), want_a), (run(tm, *b, S, 2), want_b)):
    for x, y in zip(got, want):
        np.testing.assert_array_equal(x, y)

# 2. prepare_graph failing at its image indices after the graph was rebuilt: no owned graph remains under either
# version, and preparing again works.
pos = np.concatenate([s.positions for s in structures])
cell = np.stack([np.asarray(s.cell) for s in structures])
counts = [len(s) for s in structures]
system = np.repeat(np.arange(len(structures)), counts).astype(np.int32)
species = tm.species_of(np.concatenate([s.numbers for s in structures])).astype(np.int32)
snd, rcv, _, sh = batched_neighbor_list(torch.as_tensor(pos), torch.as_tensor(cell),
                                        torch.as_tensor(np.stack([s.pbc for s in structures])), tm.r_max,
                                        torch.as_tensor(system.astype(np.int64)), len(structures), compact=True)
snd, rcv = snd.to(torch.int32).numpy(), rcv.to(torch.int32).numpy()
sh = np.ascontiguousarray(sh.to(torch.int32).numpy())
S, E = len(structures), len(snd)
lo, hi = int(sh.min()), int(sh.max())
size = E if lo >= -1 and hi <= 1 else 3 * E if lo >= -128 and hi <= 127 else 12 * E  # ishp, ish8 or ish32
owned =lambda model, v: run(model, pos, species, system, None, None, None, S, v, cells=cell)
fresh.engine.prepare_graph(species, system, snd, rcv, sh, S, 3)
want = owned(fresh, 3)
tm.engine.prepare_graph(species, system, snd, rcv, sh, S, 3)
owned(tm, 3)
failing(size, lambda: tm.engine.prepare_graph(species, system, snd, rcv, sh, S, 4))
for v in (3, 4):
    try:
        owned(tm, v)
    except ValueError as e:
        assert "prepare_graph" in str(e), str(e)
    else:
        raise AssertionError("an owned graph without its image indices was used")
tm.engine.prepare_graph(species, system, snd, rcv, sh, S, 4)
for x, y in zip(owned(tm, 4), want):
    np.testing.assert_array_equal(x, y)
print("allocation failures rolled back")
'''


def test_cpu_allocation_failure_drops_cached_graph(tmp_path):
    """A std::bad_alloc in the middle of a CPU graph rebuild (compute) or of prepare_graph's image indices, injected
    with an LD_PRELOAD malloc, leaves the engine without a cached graph instead of a mixed one: the next call under
    the old version rebuilds, an owned graph without its image indices is refused, and the results then equal a fresh
    engine's bit for bit (#490)."""

    compiler = shutil.which(os.environ.get("CC", "cc"))
    if sys.platform != "linux" or compiler is None:
        pytest.skip("fault injection uses Linux LD_PRELOAD and a C compiler")
    source = tmp_path / "fail_malloc.c"
    source.write_text(_FAIL_MALLOC)
    library = tmp_path / "fail_malloc.so"
    built = subprocess.run([compiler, "-shared", "-fPIC", str(source), "-o", str(library)],
                           capture_output=True, text=True, timeout=60)
    assert built.returncode == 0, built.stdout + built.stderr
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, LD_PRELOAD=str(library), TM_TEST_FAIL_MALLOC=str(library), TM_PARALLEL_GRAPH="0",
               PYTHONPATH=str(root / "tests") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    result = subprocess.run([sys.executable, "-c", _CPU_ALLOCATION_FAILURE], cwd=root, env=env,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "allocation failures rolled back" in result.stdout, result.stdout + result.stderr
