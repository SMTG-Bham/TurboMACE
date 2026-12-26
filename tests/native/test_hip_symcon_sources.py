"""Execute emitted DFS programs as scalar C++. HIPRTC/device execution is tested separately."""
import ctypes
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="HIP preparation requires Linux")


@pytest.fixture(scope="module")
def emitter(tmp_path_factory):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if not compiler:
        pytest.skip("C++ compiler required")
    folder = tmp_path_factory.mktemp("symcon")
    spec = spec_from_file_location("hip_generic_ops", ROOT / "build_tools/hip_generic_ops.py")
    ops = module_from_spec(spec)
    spec.loader.exec_module(ops)
    source = ops.transform("cuda_symcon.cu", (ROOT / "cpp/src/cuda/cuda_symcon.cu").read_text())
    (folder / "symcon_emit.inc").write_text("".join(ops._function(source, sig) for sig in (
        "  std::vector<std::pair<int, int>> dfs_parts(", "  std::string gen_part_dfs(")))
    target = folder / "generate"
    subprocess.run([compiler, "-std=c++17", "-I", str(folder), str(ROOT / "tests/native/hip_symcon_emit.cpp"),
                    "-o", str(target)], check=True, timeout=60)
    return compiler, target


def kernels(emitter, tmp_path, dtype, nodes, budget, agnostic):
    compiler, target = emitter
    precision = "fp64" if dtype == np.float64 else "fp32"
    output = subprocess.check_output([target, precision, str(nodes), str(budget), str(int(agnostic))],
                                     timeout=10, text=True)
    parts = output.split("// part\n")[1:]
    assert len(parts) == (2 if budget == 8 else 8)
    code = ["#define __global__", "#define __launch_bounds__(x)",
            "struct Id { int x; } blockIdx{0}, blockDim{128}, threadIdx{0};"]
    for i, part in enumerate(parts):
        name = "symcon_fwd_jit" if i < len(parts) // 2 else "symcon_bwd_jit"
        assert name in part
        code.append(part.replace(name, f"part_{i}"))
    code.append('extern "C" void replay(int n, int* z, int* slot, fp* x, fp* go, fp* y, fp* gx, '
                'fp* c0, fp* c1, int ovw) {')
    for i in range(len(parts)):
        args = "y, c0, c1" if i < len(parts) // 2 else "go, gx, c0, c1, ovw"
        code.append(f"for (threadIdx.x=0; threadIdx.x<128; ++threadIdx.x) part_{i}(n,3,z,slot,x,{args});")
    lib = tmp_path / "kernels.so"
    subprocess.run([compiler, "-std=c++17", "-x", "c++", "-shared", "-fPIC", "-o", str(lib), "-"],
                   input="\n".join(code + ["}"]), text=True, timeout=60, check=True)
    replay = ctypes.CDLL(str(lib)).replay
    replay.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 8 + [ctypes.c_int]
    replay.restype = None
    return replay


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nodes", [1, 2])
@pytest.mark.parametrize("budget,agnostic", [(8, False), (2, False), (2, True)])
def test_emitted_symcon_against_polynomial(emitter, tmp_path, dtype, nodes, budget, agnostic):
    replay = kernels(emitter, tmp_path, dtype, nodes, budget, agnostic)
    z = np.array([0, 0, 1, 0, 1], dtype=np.int32)
    slot = np.array([1, 0], dtype=np.int32)
    c0 = np.arange(1, 13, dtype=dtype).reshape(2, 2, 3)
    c1 = c0 + 13
    for n in (1, 3, 5):
        x = np.arange(9*n, dtype=dtype).reshape(3, n, 3) % 7 - 3
        go = np.arange(6*n, dtype=dtype).reshape(2, n, 3) % 5 - 2
        a, b, _ = x
        which = np.full(n, slot[0]) if agnostic else slot[z[:n]]
        u, v = c0[which, 0], c0[which, 1]
        w, t = c1[which, 0], c1[which, 1]
        expected = np.stack([u*a + v*a*b, w*a*b*a + t*b])
        gradient = np.stack([(u + v*b)*go[0] + 2*w*a*b*go[1],
                             v*a*go[0] + (w*a*a + t)*go[1], np.zeros_like(a)])
        for overwrite in (True, False):
            y = np.full_like(go, np.nan)
            gx = np.full_like(x, np.nan if overwrite else 7)
            arrays = (z, slot, x, go, y, gx, c0, c1)
            replay(n, *(arr.ctypes.data for arr in arrays), int(overwrite))
            np.testing.assert_array_equal(y, expected)
            np.testing.assert_array_equal(gx, gradient if overwrite else gradient + 7)
