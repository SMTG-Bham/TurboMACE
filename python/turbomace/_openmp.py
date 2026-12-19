"""Select one LLVM OpenMP runtime for the macOS Python extension before loading it."""

import sys

_runtime = None


def loaded_openmp_images() -> list[str]:
    """Distinct LLVM OpenMP libraries actually mapped by dyld in this process."""
    import ctypes
    import os

    dyld = ctypes.CDLL(None)
    count = dyld._dyld_image_count
    count.restype = ctypes.c_uint32
    name = dyld._dyld_get_image_name
    name.argtypes = [ctypes.c_uint32]
    name.restype = ctypes.c_char_p
    images = (name(i) for i in range(count()))
    return sorted({os.path.realpath(os.fsdecode(path)) for path in images
                   if path and os.path.basename(path) == b"libomp.dylib"})


def share_torch_openmp():
    """Expose a single runtime to the extension's dynamically bound OpenMP calls."""
    global _runtime
    if sys.platform != "darwin" or "turbomace._core" in sys.modules:
        return
    import ctypes
    import os
    from importlib.util import find_spec

    # The extension can live apart from the Python sources in an editable install.
    core = find_spec("turbomace._core")
    if core is None or not core.origin:
        return
    fallback = os.path.join(os.path.dirname(core.origin), "_openmp_fallback.dylib")
    if not os.path.isfile(fallback):
        return
    for entry in sys.path:
        if not isinstance(entry, str):
            continue
        lib = os.path.join(entry or os.curdir, "torch", "lib", "libomp.dylib")
        if os.path.isfile(lib):
            try:
                _runtime = ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                break
            return
    # Conda torch can use a system libomp without bundling one in torch/lib.
    loaded = loaded_openmp_images()
    _runtime = ctypes.CDLL(loaded[0] if len(loaded) == 1 else fallback, mode=ctypes.RTLD_GLOBAL)
