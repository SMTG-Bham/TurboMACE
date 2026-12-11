"""Choose the baseline extension module of a wheel built with ``TURBOMACE_CUDA_MODULE``.

The Linux wheels carry two baseline modules: ``_core`` (CPU only) and ``_core_cuda`` (the same module with the
CUDA engine). ``_core_cuda`` needs the NVIDIA driver (``libcuda.so.1``) and the CUDA 13 runtime, cuBLAS and
cuFFT, which come with PyPI's default (CUDA 13) PyTorch, which the CUDA engine needs anyway, or from a CUDA 13
toolkit on the library path. When it imports, it is registered as ``turbomace._core``, so every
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

# The libraries _core_cuda links, in load order (cuBLAS needs cuBLASLt). libnvrtc is optional (loaded with dlopen by
# the engine): preloading it lets that find it by soname.
_NVIDIA_LIBS = ("libcudart.so.13", "libcublasLt.so.13", "libcublas.so.13", "libcufft.so.12", "libnvrtc.so.13")


def _nvidia_lib_dirs():
    """The library directories of NVIDIA's pip packages: nvidia/cu13/lib (the CUDA 13 packages PyTorch depends on)
    and nvidia/<component>/lib (the older layout)."""
    dirs = []
    for entry in sys.path:
        dirs += [d for d in sorted(glob.glob(os.path.join(entry, "nvidia", "*", "lib"))) if os.path.isdir(d)]
    return dirs


def _preload_nvidia_libs():
    """Load the CUDA libraries into the global namespace: a copy already loaded or on the library path first
    (PyTorch's, a toolkit's), then the one in the ``nvidia-*`` packages."""
    dirs = None
    for soname in _NVIDIA_LIBS:
        try:
            ctypes.CDLL(soname, mode=ctypes.RTLD_GLOBAL)
            continue
        except OSError:
            pass
        if dirs is None:
            dirs = _nvidia_lib_dirs()
        for d in dirs:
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
            cuda_unavailable_reason = (f"{msg}; the CUDA engine needs a CUDA 13 build of PyTorch "
                                       "(PyPI's default on Linux) or a CUDA 13 toolkit on the library path")
        return
    sys.modules["turbomace._core"] = mod
    setattr(sys.modules["turbomace"], "_core", mod)
