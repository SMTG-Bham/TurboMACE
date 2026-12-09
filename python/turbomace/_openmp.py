"""One OpenMP runtime per process on macOS.

PyTorch's macOS wheels bundle their own ``libomp.dylib`` (``torch/lib``) with the install name of Homebrew's
libomp, which a TurboMACE build from source links. Imported in the order turbomace, then torch, the process holds two
copies, and the second to start aborts it ("OMP: Error #15"). Loading torch's copy before the extension makes dyld
resolve the extension's libomp to it, so both use one runtime. torch is located, not imported.
"""

import sys


def share_torch_openmp():
    """Load PyTorch's bundled libomp, if there is one, before ``turbomace._core`` (macOS only; otherwise a no-op)."""
    if sys.platform != "darwin" or "turbomace._core" in sys.modules:
        return
    import ctypes
    import importlib.util
    import os

    try:
        spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        return
    if spec is None or not spec.submodule_search_locations:
        return
    for root in spec.submodule_search_locations:
        lib = os.path.join(root, "lib", "libomp.dylib")
        if os.path.exists(lib):
            try:
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass
            return
