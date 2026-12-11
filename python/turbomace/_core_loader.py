"""Choose the baseline extension module of a wheel built with ``TURBOMACE_CUDA_MODULE``.

The Linux wheels carry a CPU-only ``_core`` and the same module with the CUDA engine for each CUDA major:
``_core_cuda13`` and ``_core_cuda12``. The CUDA engine needs PyTorch, and a CUDA module needs the NVIDIA driver
(``libcuda.so.1``) and the runtime, cuBLAS and cuFFT of its CUDA major, which come with a CUDA build of PyTorch
(the ``nvidia`` packages it depends on) or from a toolkit on the library path. The module that matches the installed
PyTorch's CUDA major is tried first. When one imports, it is registered as ``turbomace._core``, so every
``from . import _core`` gets the CUDA build; otherwise the CPU-only ``_core`` is used and the reason is kept in
:data:`cuda_unavailable_reason`. Source builds have no CUDA module of this kind and are unaffected.

Only one of these modules is ever loaded in a process: they define the same nanobind types.
"""

import ctypes
import glob
import importlib
import importlib.util
import os
import re
import sys

#: Why a CUDA module is present but was not loaded (``None`` when one was loaded or none is installed).
cuda_unavailable_reason = None

# The libraries each CUDA module links, in load order (cuBLAS needs cuBLASLt). libnvrtc is optional (loaded with
# dlopen by the engine): preloading it lets that find it by soname.
_NVIDIA_LIBS = {
    "13": ("libcudart.so.13", "libcublasLt.so.13", "libcublas.so.13", "libcufft.so.12", "libnvrtc.so.13"),
    "12": ("libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12", "libcufft.so.11", "libnvrtc.so.12"),
}


def _nvidia_lib_dirs():
    """The library directories of NVIDIA's pip packages: nvidia/cu13/lib (CUDA 13) and nvidia/<component>/lib (CUDA
    12)."""
    dirs = []
    for entry in sys.path:
        dirs += [d for d in sorted(glob.glob(os.path.join(entry, "nvidia", "*", "lib"))) if os.path.isdir(d)]
    return dirs


def _torch_cuda_major():
    """The CUDA major of the installed PyTorch, read from torch/version.py without importing torch."""
    mod = sys.modules.get("torch")
    if mod is not None:
        version = getattr(getattr(mod, "version", None), "cuda", None)
        return version.split(".")[0] if version else None
    try:
        spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    for d in spec.submodule_search_locations:
        try:
            with open(os.path.join(d, "version.py"), encoding="utf-8") as f:
                m = re.search(r"""^cuda\s*(?::\s*[^=]+)?=\s*['"](\d+)""", f.read(), re.M)
        except OSError:
            continue
        return m.group(1) if m else None
    return None


def _preload(major, dirs):
    """Load the CUDA libraries of one major into the global namespace: a copy already loaded or on the library path
    first (PyTorch's, a toolkit's), then the one in the ``nvidia`` packages."""
    for soname in _NVIDIA_LIBS[major]:
        try:
            ctypes.CDLL(soname, mode=ctypes.RTLD_GLOBAL)
            continue
        except OSError:
            pass
        for d in dirs:
            path = os.path.join(d, soname)
            if os.path.exists(path):
                try:
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                    break
                except OSError:
                    continue


def load_core():
    """Register a CUDA module as ``turbomace._core`` when this installation has one and it loads."""
    global cuda_unavailable_reason
    if "turbomace._core" in sys.modules:
        return
    majors = [m for m in ("13", "12") if importlib.util.find_spec("turbomace._core_cuda" + m) is not None]
    if not majors:
        return
    if os.environ.get("TM_CUDA_MODULE", "1") == "0":
        cuda_unavailable_reason = "TM_CUDA_MODULE=0 is set"
        return
    torch_major = _torch_cuda_major()
    if torch_major in majors:
        majors = [torch_major]  # never pair the engine with another CUDA major than PyTorch's
    dirs = _nvidia_lib_dirs()
    errors = []
    for major in majors:
        name = "turbomace._core_cuda" + major
        _preload(major, dirs)
        try:
            mod = importlib.import_module(name)
        except ImportError as e:
            sys.modules.pop(name, None)
            if "libcuda.so" in str(e):
                cuda_unavailable_reason = "the NVIDIA driver (libcuda.so.1) was not found"
                return
            errors.append(f"CUDA {major}: {e}")
            continue
        sys.modules["turbomace._core"] = mod
        setattr(sys.modules["turbomace"], "_core", mod)
        return
    cuda_unavailable_reason = ("; ".join(errors) + ". The CUDA engine needs a CUDA 12 or 13 build of PyTorch "
                               "(PyPI's default on Linux is CUDA 13) or a CUDA toolkit on the library path")
