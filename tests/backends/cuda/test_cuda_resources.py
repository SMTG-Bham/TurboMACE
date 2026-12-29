"""Private CUDA resource ownership and the CUDA engine's failure contract.

A failed call rolls the engine back to the state of a freshly loaded engine (no graph, graph version, prepared tables,
plan or memory-based choices; grown buffers kept) and leaves it usable, whatever failed: an out-of-memory error,
another CUDA runtime or cuBLAS error, a host exception (std::bad_alloc) or a failed NVRTC compile (the generic
kernels). Only a sticky CUDA error, which loses the process's CUDA context, makes it unusable, with an error saying a
new process is needed. The failures are injected by an LD_PRELOAD library (no product code: nothing to cost on the
per-call path) in a subprocess, so the injection never reaches the test runner's own CUDA work.
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from support.process_helpers import DL_LIBS, run_native_test
from support.devices import skip_unless_cuda

ROOT = Path(__file__).resolve().parents[3]


def test_nvrtc_and_module_cleanup_on_exception(tmp_path):
    run_native_test(tmp_path, "cuda_resources_test.cpp", flags=("-Wall", "-Wextra", "-Werror"),
                    includes=("tests/native", "cpp/src/cuda"), libs=DL_LIBS)


# One-shot failures, armed by the test through an environment variable that the interposer clears when it fires:
# cudaMalloc returns MALLOC_CODE (or throws std::bad_alloc for -1), cudaGraphLaunch returns cudaErrorInvalidValue.
# TURBOMACE_TEST_FAIL_NVRTC fails every NVRTC compile while it is set.
_INTERPOSER = r'''
#include <dlfcn.h>
#include <cstddef>
#include <cstdlib>
#include <new>
namespace {
template <class F> F next(const char* name) {
  F f = reinterpret_cast<F>(dlsym(RTLD_NEXT, name));
  if (!f) std::abort();
  return f;
}
bool take(const char* name) {
  if (!std::getenv(name)) return false;
  unsetenv(name);
  return true;
}
}  // namespace
extern "C" int cudaMalloc(void** out, size_t n) {
  if (take("TURBOMACE_TEST_FAIL_CUDA_MALLOC")) {
    *out = nullptr;
    if (MALLOC_CODE < 0) throw std::bad_alloc();
    return MALLOC_CODE;
  }
  static auto real = next<int (*)(void**, size_t)>("cudaMalloc");
  return real(out, n);
}
extern "C" int cudaGraphLaunch(void* graph, void* stream) {
  if (take("TURBOMACE_TEST_FAIL_CUDA_GRAPH_LAUNCH")) return 1;
  static auto real = next<int (*)(void*, void*)>("cudaGraphLaunch");
  return real(graph, stream);
}
extern "C" int nvrtcCompileProgram(void* program, int n, const char* const* options) {
  if (std::getenv("TURBOMACE_TEST_FAIL_NVRTC")) return 6;  // NVRTC_ERROR_COMPILATION
  static auto real = next<int (*)(void*, int, const char* const*)>("nvrtcCompileProgram");
  return real(program, n, options);
}
'''

# Shared by the subprocess scripts: device copies of a graph's inputs and outputs, kept for the whole script so that a
# retried call passes the same pointers, and one direct engine call (compute_ptr).
_PRELUDE = r'''
import os, sys
import numpy as np
import torch
from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

program = export_model(make_model(hidden="4x0e+4x1o", max_ell=1))
PRECISION = os.environ["TM_TEST_PRECISION"]

class Dev:
    def __init__(self, graph, version):
        self.graph = graph
        self.version = version
        self.args = [torch.as_tensor(np.ascontiguousarray(getattr(graph, k)), device="cuda", dtype=d)
                     for k, d in (("positions", torch.float64), ("species", torch.int32), ("system", torch.int32),
                                  ("sender", torch.int32), ("receiver", torch.int32), ("shifts", torch.float64))]
        self.N, self.E, self.S = len(graph.positions), len(graph.sender), graph.n_systems
        self.outputs = [torch.empty(shape, device="cuda", dtype=torch.float64)
                        for shape in ((self.S,), (self.N, 3), (self.S, 3, 3), (self.N,))]

def call(tm, dev, positions=None):
    ptrs = [x.data_ptr() for x in dev.args]
    if positions is not None:
        ptrs[0] = positions
    tm.engine.compute_ptr(dev.N, dev.E, dev.S, *ptrs, dev.version, True, True,
                          *(x.data_ptr() for x in dev.outputs), torch.cuda.current_stream().cuda_stream)

def run(tm, dev):
    call(tm, dev)
    torch.cuda.synchronize()
    return [x.cpu().numpy().copy() for x in dev.outputs]

structures = sample_structures()
'''


def _interposer(tmp_path, malloc_code):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if sys.platform != "linux" or compiler is None:
        pytest.skip("fault injection uses Linux LD_PRELOAD and a C++ compiler")
    source = tmp_path / "fail_cuda.cpp"
    source.write_text(_INTERPOSER)
    library = tmp_path / "fail_cuda.so"
    built = subprocess.run([compiler, "-shared", "-fPIC", f"-DMALLOC_CODE={malloc_code}", str(source), "-ldl", "-o",
                            str(library)], capture_output=True, text=True, timeout=60)
    assert built.returncode == 0, built.stdout + built.stderr
    return library


def _run_script(script, precision, library=None, **env):
    environ = dict(os.environ, PYTHONPATH=str(ROOT / "tests") + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   TM_GRAPH="1", TM_TEST_PRECISION=precision, **env)
    if library is not None:
        environ["LD_PRELOAD"] = str(library) + (":" + os.environ["LD_PRELOAD"] if os.environ.get("LD_PRELOAD") else "")
    result = subprocess.run([sys.executable, "-c", _PRELUDE + script], cwd=ROOT, env=environ,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


# The failing call and what it raises; afterwards the same engine must give a fresh engine's results bit for bit,
# for the failed call retried with the same arguments and version and for the graphs it had evaluated before.
_RECOVERY = r'''
CASE = os.environ["TM_TEST_CASE"]
tm = load(program, device="cuda", precision=PRECISION)
small_graph, _, _ = build_graph(structures, tm.r_max, tm.species_of)
large_graph, _, _ = build_graph(structures * 3, tm.r_max, tm.species_of)
small, large = Dev(small_graph, 1), Dev(large_graph, 2)
for _ in range(3):
    run(tm, small)  # direct, captured, replayed: a warmed engine with a CUDA graph
failing, variable = {"oom": (large, "TURBOMACE_TEST_FAIL_CUDA_MALLOC"),
                     "invalid_value": (large, "TURBOMACE_TEST_FAIL_CUDA_MALLOC"),
                     "bad_alloc": (large, "TURBOMACE_TEST_FAIL_CUDA_MALLOC"),
                     "replay": (small, "TURBOMACE_TEST_FAIL_CUDA_GRAPH_LAUNCH"),
                     "launch_failure": (large, "TURBOMACE_TEST_FAIL_CUDA_MALLOC")}[CASE]
torch.cuda.synchronize()
os.environ[variable] = "1"
try:
    call(tm, failing)
except (RuntimeError, MemoryError) as e:
    error = e
else:
    raise AssertionError("the injected failure was not reached")
# libc unsetenv in the interposer does not update Python's cached environment mapping.
os.environ.pop(variable, None)
message = str(error)
expected = {"oom": "out of memory", "invalid_value": "invalid argument", "bad_alloc": "bad_alloc",
            "replay": "invalid argument", "launch_failure": "unspecified launch failure"}[CASE]
assert expected in message, message
assert isinstance(error, MemoryError) == (CASE == "bad_alloc"), repr(error)
if CASE == "launch_failure":
    # a sticky code: the engine refuses every later call and says a new process is needed
    assert "start a new process" in message, message
    try:
        run(tm, small)
    except RuntimeError as e:
        assert "CUDA engine is unusable" in str(e) and "start a new process" in str(e), str(e)
    else:
        raise AssertionError("an engine whose CUDA context is lost must refuse calls")
    # (the injected code is not a real kernel fault, so this process's context still works for a new engine)
    del tm
    tm = load(program, device="cuda", precision=PRECISION)
    run(tm, small)
    print("sticky failure refused")
    sys.exit(0)
assert "start a new process" not in message, message
fresh = load(program, device="cuda", precision=PRECISION)
cpu = load(program, precision=PRECISION)
for dev in (failing, small, large, small, small, small):  # the retried call, then replays again
    got, want = run(tm, dev), run(fresh, dev)
    for a, b in zip(got, want):
        np.testing.assert_array_equal(a, b)
reference = cpu.compute_graph(large.graph, forces=True, virial=True, node_energy=True)
got = run(tm, large)
np.testing.assert_allclose(got[0], reference["energy"], rtol=2e-5, atol=2e-5)
np.testing.assert_allclose(got[1], reference["forces"], rtol=2e-5, atol=2e-5)
print("failure rolled back; engine usable")
'''


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp32"])
@pytest.mark.parametrize("case,malloc_code", [("oom", 2), ("invalid_value", 1), ("bad_alloc", -1), ("replay", 0),
                                              ("launch_failure", 719)])
def test_cuda_engine_failure_recovery(tmp_path, precision, case, malloc_code):
    """oom: cudaMalloc out of memory in a call that grows the engine's buffers; invalid_value: another (non-sticky)
    CUDA error there; bad_alloc: a host std::bad_alloc there (Python MemoryError); replay: cudaGraphLaunch failing in a
    replayed call, after the inputs were staged. Each leaves the engine usable: the retried call and later calls equal
    a fresh engine's bit for bit, and the replays resume. launch_failure: cudaErrorLaunchFailure, a sticky code, from
    cudaMalloc: the engine refuses later calls and says a new process is needed. That case checks the classification
    only (the context is not really lost); test_cuda_engine_sticky_kernel_fault has a real one."""

    skip_unless_cuda()
    library = _interposer(tmp_path, malloc_code)
    result = _run_script(_RECOVERY, precision, library, TM_TEST_CASE=case)
    marker = "sticky failure refused" if case == "launch_failure" else "failure rolled back; engine usable"
    assert marker in result.stdout, result.stdout + result.stderr


@pytest.mark.cuda
def test_cuda_engine_nvrtc_failure_uses_generic_kernels(tmp_path):
    """Every NVRTC compile failing (no kernel cache) is not an error: the convolution and symmetric contraction take
    their generic kernels and the engine gives the CPU engine's results."""

    skip_unless_cuda()
    library = _interposer(tmp_path, 0)
    script = r'''
tm = load(program, device="cuda", precision=PRECISION)
cpu = load(program, precision=PRECISION)
for graph in (build_graph(structures, tm.r_max, tm.species_of)[0], build_graph(structures * 2, tm.r_max, tm.species_of)[0]):
    got = tm.compute_graph(graph, forces=True, virial=True)
    want = cpu.compute_graph(graph, forces=True, virial=True)
    for key in want:
        np.testing.assert_allclose(got[key], want[key], rtol=2e-5, atol=2e-5)
print("generic kernels after NVRTC failures")
'''
    result = _run_script(script, "fp32", library, TURBOMACE_TEST_FAIL_NVRTC="1", TM_KERNEL_CACHE="0")
    assert "generic kernels after NVRTC failures" in result.stdout, result.stdout + result.stderr
    assert "NVRTC" in result.stderr and "failed (using the generic kernel)" in result.stderr, result.stderr


@pytest.mark.cuda
def test_cuda_engine_sticky_kernel_fault(tmp_path):
    """A real sticky error: a call whose positions pointer is not device memory makes the geometry kernel fault
    (an illegal address), which loses the process's CUDA context. The engine reports it at the latest on its next
    call, saying a new process is needed, and refuses every call after that. Opt-in (TM_TEST_GPU_FAULT=1): a real
    kernel fault is logged by the driver (an Xid in the node's kernel log) and, under MPS, can affect other clients."""

    skip_unless_cuda()
    if os.environ.get("TM_TEST_GPU_FAULT", "") != "1":
        pytest.skip("a real GPU kernel fault: set TM_TEST_GPU_FAULT=1 to run it")
    script = r'''
tm = load(program, device="cuda", precision=PRECISION)
small_graph, _, _ = build_graph(structures, tm.r_max, tm.species_of)
large_graph, _, _ = build_graph(structures * 3, tm.r_max, tm.species_of)
small, large = Dev(small_graph, 1), Dev(large_graph, 2)
run(tm, small)
torch.cuda.synchronize()
errors = []
for dev, positions in ((large, 16), (small, None), (small, None)):
    try:
        call(tm, dev, positions)  # (no torch work in between: torch would report the fault first)
    except RuntimeError as e:
        errors.append(str(e))
    else:
        errors.append(None)
assert any(e and "start a new process" in e for e in errors[:2]), errors
assert errors[2] and "CUDA engine is unusable" in errors[2] and "start a new process" in errors[2], errors
print("sticky fault refused", flush=True)
os._exit(0)  # the context is lost: skip teardown
'''
    result = _run_script(script, "fp32")
    assert "sticky fault refused" in result.stdout, result.stdout + result.stderr


@pytest.mark.cuda
def test_cuda_engine_failed_set_halo(tmp_path):
    """set_halo failing part way (cudaMalloc out of memory for the halo's index buffers) leaves no halo: the next
    evaluation is refused with an error naming set_halo instead of running with a mixed halo or none; set_halo again
    repairs it and after preparing the graph again the results equal a fresh engine's bit for bit."""

    skip_unless_cuda()
    library = _interposer(tmp_path, 2)
    script = r'''
from support.halo_helpers import _cell, _graphs

def halo_run(tm, g, arm=False):
    dev = torch.device("cuda")
    N = g["N"]
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)
    pos, species = t(g["pos"], torch.float64), t(g["species"], torch.int32)
    system = torch.zeros(N, dtype=torch.int32, device=dev)
    snd, rcv = t(g["sender"], torch.int32), t(g["receiver"], torch.int32)
    tm.engine.set_owned_rows(g["n_own"], N)
    images = torch.zeros((len(g["sender"]), 3), dtype=torch.int32, device=dev)
    version = 7
    tm.prepare_graph(species, system, snd, rcv, images, 1, version)
    cells = torch.eye(3, dtype=torch.float64, device=dev)[None].contiguous()
    width = int(tm.engine.halo_width)
    rows = max(int(g["off"][-1]), 1)
    dtype = torch.float32 if type(tm.engine).__name__.endswith("F32") else torch.float64
    sendbuf = torch.empty(rows * width, dtype=dtype, device=dev)
    recvbuf = torch.empty(rows * width, dtype=dtype, device=dev)
    send_idx, recv_idx = t(g["send_rows"], torch.int32), t(g["recv_rows"], torch.int32)

    def exchange(kind, w):
        n = int(g["off"][-1]) * w
        recvbuf[:n].copy_(sendbuf[:n])
        torch.cuda.synchronize(dev)

    def set_halo():
        tm.engine.set_halo(list(g["off"]), send_idx.data_ptr(), list(g["off"]), recv_idx.data_ptr(),
                           sendbuf.data_ptr(), recvbuf.data_ptr(), int(sendbuf.numel()), exchange)

    compute = lambda: tm.compute_torch(pos, species, system, None, None, None, 1, version, forces=True, virial=True,
                                       node_energy=True, cells=cells)
    if arm:
        torch.cuda.synchronize()
        os.environ["TURBOMACE_TEST_FAIL_CUDA_MALLOC"] = "1"
        try:
            set_halo()
        except RuntimeError as e:
            assert "out of memory" in str(e), str(e)
        else:
            raise AssertionError("the injected failure was not reached")
        os.environ.pop("TURBOMACE_TEST_FAIL_CUDA_MALLOC", None)
        try:
            compute()
        except RuntimeError as e:
            assert "set_halo" in str(e), str(e)
        else:
            raise AssertionError("an engine whose set_halo failed must refuse to evaluate")
        # A failed dispatch invalidates the owned graph. Rebuild before
        # repairing the halo and retrying with null edge arrays.
        version += 1
        tm.prepare_graph(species, system, snd, rcv, images, 1, version)
    set_halo()
    res = compute()
    torch.cuda.synchronize()
    tm.engine.clear_halo()
    tm.engine.set_owned_rows(-1, -1)
    return {k: v.cpu().numpy() for k, v in res.items()}

tm = load(program, device="cuda", precision=PRECISION)
_, dom = _graphs(_cell(), tm.r_max, tm.species_of)
got = halo_run(tm, dom, arm=True)
want = halo_run(load(program, device="cuda", precision=PRECISION), dom)
for k in want:
    np.testing.assert_array_equal(got[k], want[k], err_msg=k)
print("failed set_halo refused and repaired")
'''
    result = _run_script(script, "fp64", library)
    assert "failed set_halo refused and repaired" in result.stdout, result.stdout + result.stderr
