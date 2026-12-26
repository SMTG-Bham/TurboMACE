"""Run the Gaudi backend's generated TPC-C kernels on the CPU, through the intrinsics in tests/native/tpc_shim.hpp."""

import ctypes
import re
import shutil
import subprocess
import os
from pathlib import Path

import numpy as np
import pytest

NATIVE = Path(__file__).resolve().parents[1] / "native"


class _Tensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("d0", ctypes.c_int64), ("d1", ctypes.c_int64)]


def _signature(source):
    """Tensor names, scalar names and the set of floating-point scalars in a kernel."""
    args = [a.split() for a in re.search(r"void main\((.*?)\)\s*\{", source, re.S).group(1).split(",")]
    tensors = [name for kind, name in args if kind == "tensor"]
    scalars = [name for kind, name in args if kind in ("int", "float")]
    assert len(tensors) + len(scalars) == len(args), args
    return tensors, scalars, {name for kind, name in args if kind == "float"}


class Kernels:
    """The kernels ``sources`` (name -> TPC-C source), compiled together into one library in ``directory``."""

    def __init__(self, directory, sources):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            pytest.skip("a C++ compiler is required to run the generated kernels")
        self.signatures = {}
        code = ['#include <bit>', '#include "tpc_shim.hpp"']
        for name, src in sources.items():
            tensors, scalars, floats = _signature(src)
            self.signatures[name] = tensors, scalars
            # The Synapse launch interface packs float parameters as int32 bit patterns.
            call = [f"t[{i}]" for i in range(len(tensors))]
            call += [f"std::bit_cast<float>(k[{i}])" if key in floats else f"k[{i}]"
                     for i, key in enumerate(scalars)]
            code.append(f"namespace ns_{name} {{\n{src.replace('void main(', 'void kernel(', 1)}}}\n"
                        f'extern "C" int run_{name}(const tensor* t, const int* k, int space) {{\n'
                        f"    shim_space = space; shim_bad_reads = 0;\n"
                        f"    ns_{name}::kernel({', '.join(call)});\n    return shim_bad_reads;\n}}")
        path, library = Path(directory) / "kernels.cpp", Path(directory) / "libkernels.so"
        path.write_text("\n".join(code))
        flags = ["-std=c++20", "-O1", "-w", "-fno-strict-aliasing", "-fPIC", "-shared", f"-I{NATIVE}"]
        build = subprocess.run([compiler, *flags, str(path), "-o", str(library)], capture_output=True, text=True, timeout=600)
        assert build.returncode == 0, build.stderr[:4000]
        self.library = ctypes.CDLL(str(library))

    def run(self, name, space, **arguments):
        """Run a kernel over ``space`` index-space members. Tensors are C-ordered arrays (rows, lanes) or (lanes,),
        float32 or int32, written in place. Pass float scalar parameters as int32 bit patterns."""
        tensors, scalars = self.signatures[name]
        assert set(arguments) == set(tensors) | set(scalars), (name, tensors, scalars)
        packed = []
        for key in tensors:
            a = arguments[key]
            assert a.dtype in (np.float32, np.int32) and a.flags.c_contiguous and a.ndim in (1, 2), (name, key)
            packed.append(_Tensor(a.ctypes.data, a.shape[-1], a.shape[0] if a.ndim == 2 else 1))
        bad = getattr(self.library, f"run_{name}")(
            (_Tensor * len(packed))(*packed), (ctypes.c_int * len(scalars))(*[int(arguments[k]) for k in scalars]),
            int(space))
        assert bad == 0, f"{name}: {bad} scalar loads outside their tensor"
