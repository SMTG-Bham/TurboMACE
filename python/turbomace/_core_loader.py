"""Choose the baseline extension module of a wheel built with ``TURBOMACE_CUDA_MODULE``.

The Linux wheels carry two baseline modules: ``_core`` (CPU only) and ``_core_cuda`` (the same module with the
CUDA engine). ``_core_cuda`` needs the NVIDIA driver (``libcuda.so.1``) and the CUDA runtime, cuBLAS and cuFFT,
which come from the ``nvidia-*-cu12`` packages of the ``cuda12`` extra (also installed by a CUDA build of PyTorch)
or from a CUDA toolkit on the library path. When it imports, it is registered as ``turbomace._core``, so every
``from . import _core`` gets the CUDA build; otherwise the CPU-only ``_core`` is used and the reason is kept in
:data:`cuda_unavailable_reason`. Source builds have no ``_core_cuda`` and are unaffected.

Only one of the two modules is ever loaded in a process: they define the same nanobind types.
"""

import ctypes
import glob
import importlib
import importlib.util
import os
import sys

#: Why ``_core_cuda`` is present but was not loaded (``None`` when it was loaded or is not in this installation).
cuda_unavailable_reason = None

# The libraries _core_cuda links, in load order (cuBLAS needs cuBLASLt), with the nvidia-* package directory each
# comes from. libnvrtc is optional (loaded with dlopen by the engine): preloading it lets that find it by soname.
_NVIDIA_LIBS = (
    ("cuda_runtime", "libcudart.so.12"),
    ("cublas", "libcublasLt.so.12"),
    ("cublas", "libcublas.so.12"),
    ("cufft", "libcufft.so.11"),
    ("cuda_nvrtc", "libnvrtc.so.12"),
)


def _nvidia_lib_dirs(package):
    dirs = []
    for entry in sys.path:
        d = os.path.join(entry, "nvidia", package, "lib")
        if os.path.isdir(d):
            dirs.append(d)
    return dirs


def _preload_nvidia_libs():
    """Load the CUDA libraries into the global namespace: a copy already loaded or on the library path first
    (PyTorch's, a toolkit's), then the one in the ``nvidia-*`` packages."""
    for package, soname in _NVIDIA_LIBS:
        try:
            ctypes.CDLL(soname, mode=ctypes.RTLD_GLOBAL)
            continue
        except OSError:
            pass
        for d in _nvidia_lib_dirs(package):
            for path in sorted(glob.glob(os.path.join(d, soname + "*"))):
                try:
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                    break
                except OSError:
                    continue
            else:
                continue
            break


def load_core():
    """Register ``_core_cuda`` as ``turbomace._core`` when this installation has it and it loads."""
    global cuda_unavailable_reason
    if "turbomace._core" in sys.modules or importlib.util.find_spec("turbomace._core_cuda") is None:
        return
    if os.environ.get("TM_CUDA_MODULE", "1") == "0":
        cuda_unavailable_reason = "TM_CUDA_MODULE=0 is set"
        return
    _preload_nvidia_libs()
    try:
        mod = importlib.import_module("turbomace._core_cuda")
    except ImportError as e:
        sys.modules.pop("turbomace._core_cuda", None)
        msg = str(e)
        if "libcuda.so" in msg:
            cuda_unavailable_reason = "the NVIDIA driver (libcuda.so.1) was not found"
        else:
            cuda_unavailable_reason = (f"{msg}; install the CUDA libraries with "
                                       "pip install \"turbomace[cuda12]\" (or a CUDA build of PyTorch)")
        return
    sys.modules["turbomace._core"] = mod
    setattr(sys.modules["turbomace"], "_core", mod)
