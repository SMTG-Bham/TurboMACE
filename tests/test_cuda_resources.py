"""Private CUDA resource ownership and fail-closed engine failure contracts."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


def test_nvrtc_and_module_cleanup_on_exception(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("needs a C++ compiler")
    root = Path(__file__).resolve().parents[1]
    executable = tmp_path / "cuda_resources_test"
    result = subprocess.run(
        [compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{root / 'tests/native'}",
         f"-I{root / 'cpp/src/cuda'}", str(root / "tests/native/cuda_resources_test.cpp"),
         "-o", str(executable)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    result = subprocess.run([str(executable)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp32", "fp64"])
@pytest.mark.parametrize("code", [2, 719], ids=["out_of_memory", "launch_failure"])
def test_cuda_engine_failure_recovery(tmp_path, precision, code):
    """An injected out-of-memory error (cudaErrorMemoryAllocation) leaves the engine usable: the same
    engine then evaluates both graphs correctly. Any other CUDA error (cudaErrorLaunchFailure here)
    fails closed and needs a reload."""
    import torch
    from turbomace import _core

    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")
    compiler = shutil.which("cc")
    if sys.platform != "linux" or compiler is None:
        pytest.skip("fault injection uses Linux LD_PRELOAD and a C compiler")
    source = tmp_path / "fail_cuda_malloc.c"
    source.write_text(r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdlib.h>
typedef int (*malloc_fn)(void**, size_t);
int cudaMalloc(void** out, size_t n) {
  if (getenv("TURBOMACE_TEST_FAIL_CUDA_MALLOC")) {
    unsetenv("TURBOMACE_TEST_FAIL_CUDA_MALLOC");
    *out = NULL;
    return CODE;
  }
  static malloc_fn real_malloc = NULL;
  if (!real_malloc) real_malloc = (malloc_fn)dlsym(RTLD_NEXT, "cudaMalloc");
  if (!real_malloc) abort();
  return real_malloc(out, n);
}
''')
    library = tmp_path / "fail_cuda_malloc.so"
    built = subprocess.run([compiler, "-shared", "-fPIC", f"-DCODE={code}", str(source), "-ldl", "-o",
                            str(library)],
                           capture_output=True, text=True, timeout=60)
    assert built.returncode == 0, built.stdout + built.stderr
    script = r'''
import os
import numpy as np
import torch
from helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

program = export_model(make_model(hidden="4x0e+4x1o", max_ell=1))
tm = load(program, device="cuda", precision=PRECISION)
structures = sample_structures()
small, _, _ = build_graph(structures, tm.r_max, tm.species_of)
small.version = 1
for _ in range(3):
    tm.compute_graph(small, node_energy=True)  # warmed/captured engine before failed growth
large, _, _ = build_graph(structures * 3, tm.r_max, tm.species_of)
args = [torch.as_tensor(np.ascontiguousarray(getattr(large, k)), device="cuda", dtype=d)
        for k, d in (("positions", torch.float64), ("species", torch.int32),
                     ("system", torch.int32), ("sender", torch.int32),
                     ("receiver", torch.int32), ("shifts", torch.float64))]
N, E, S = len(large.positions), len(large.sender), large.n_systems
outputs = [torch.empty(shape, device="cuda", dtype=torch.float64)
           for shape in ((S,), (N, 3), (S, 3, 3), (N,))]
torch.cuda.synchronize()
os.environ["TURBOMACE_TEST_FAIL_CUDA_MALLOC"] = "1"
try:
    tm.engine.compute_ptr(N, E, S, *(x.data_ptr() for x in args), 2, True, True,
                          *(x.data_ptr() for x in outputs), torch.cuda.current_stream().cuda_stream)
except RuntimeError as error:
    assert "cudaMalloc" in str(error), str(error)
else:
    raise AssertionError("the injected native allocation failure was not reached")
# libc unsetenv in the interposer does not update Python's cached environment mapping.
os.environ.pop("TURBOMACE_TEST_FAIL_CUDA_MALLOC", None)
cpu = load(program, precision=PRECISION)
if CODE == 2:  # out of memory: the same engine stays usable and rebuilds what the failed call touched
    engine = tm
    actual = engine.compute_graph(small, node_energy=True)
    reference = cpu.compute_graph(small, node_energy=True)
    for key in actual:
        np.testing.assert_allclose(actual[key], reference[key], rtol=2e-5, atol=2e-5)
else:
    try:
        tm.compute_graph(small)
    except RuntimeError as error:
        assert "unusable" in str(error) and "reload" in str(error), str(error)
    else:
        raise AssertionError("partially mutated engine must fail closed")
    del tm
    torch.cuda.synchronize()
    engine = load(program, device="cuda", precision=PRECISION)
actual = engine.compute_graph(large, node_energy=True)
reference = cpu.compute_graph(large, node_energy=True)
for key in actual:
    np.testing.assert_allclose(actual[key], reference[key], rtol=2e-5, atol=2e-5)
print("allocation failure contained; engine succeeds")
'''.replace("PRECISION", repr(precision)).replace("CODE", str(code))
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, LD_PRELOAD=str(library) + (":" + os.environ["LD_PRELOAD"] if os.environ.get("LD_PRELOAD") else ""),
               PYTHONPATH=str(root / "tests") + os.pathsep + os.environ.get("PYTHONPATH", ""), TM_GRAPH="1")
    result = subprocess.run([sys.executable, "-c", script], cwd=root, env=env,
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "allocation failure contained; engine succeeds" in result.stdout
