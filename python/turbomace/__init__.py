"""TurboMACE: fast standalone inference for MACE interatomic potentials.

The package exports a trained mace-torch model to a ``.tmace`` op program
(:mod:`turbomace.export`), loads it into a C++ engine (:func:`load`) and evaluates energies,
forces and stresses from ASE, torch-sim or plain torch tensors.

Attributes
----------
Graph
    Batched neighbour graph in the engine's input convention.
Program
    Architecture-independent op program describing a model.
TurboMACE
    A loaded model that evaluates energies, forces and stresses.
MultiGPU
    Batch independent structures across CUDA or HIP devices with ``compute``.
    CUDA also supports ``relax``, ``md`` and ``pimd``.
load
    Load a ``.tmace`` file or :class:`Program` into a :class:`TurboMACE`.
TurboMACEWarning
    Warning category for slower fallbacks and unmet spline-accuracy targets.
next_graph_version
    Process-wide source of neighbour-graph versions, for code that builds graphs itself and reuses them.
set_cuda_allocator
    Allocate the CUDA engines' device buffers with ``cudaMalloc`` (default) or PyTorch's caching allocator.
"""

import atexit as _atexit
import sys as _sys

from ._openmp import share_torch_openmp as _share_torch_openmp

_share_torch_openmp()  # before anything loads _core

from ._core_loader import load_core as _load_core

_load_core()  # wheels: the CUDA build of _core when the NVIDIA driver and libraries load

from ._cuda_alloc import set_cuda_allocator
from ._graph_version import next_graph_version
from ._warn import TurboMACEWarning
from .dispersion import Dispersion
from .model import Graph, TurboMACE, load
from .multi_gpu import MultiGPU
from .program import Program

def _drain_nvrtc():
    """Wait for NVRTC compiles still running on background threads (CUDA first-call prefetch): one running when the
    process exits crashes or spins in libnvrtc, whose statics are destroyed before the extension's."""
    core = _sys.modules.get("turbomace._core")
    drain = getattr(core, "_nvrtc_drain", None)
    if drain is not None:
        drain()


_atexit.register(_drain_nvrtc)

__all__ = ["Dispersion", "Graph", "MultiGPU", "Program", "TurboMACE", "TurboMACEWarning", "load", "next_graph_version",
           "set_cuda_allocator",
           "SumModel", "Committee", "Electrostatics", "FourierD3", "Vibrations", "VibrationResult", "VibrationStats", "Phonons", "PhononResult", "PhononStats"]
__version__ = "0.1.0"


def __getattr__(name):
    # Preserve optional ASE/torch dependencies for ordinary native inference.
    if name == "Electrostatics":
        from .electrostatics import Electrostatics
        return Electrostatics
    if name == "FourierD3":
        from .fourier_d3 import FourierD3
        return FourierD3
    if name == "SumModel":
        from .composition import SumModel
        return SumModel
    if name == "Committee":
        from .committee import Committee
        return Committee
    if name in ("Vibrations", "VibrationResult", "VibrationStats"):
        from . import vibrations
        return getattr(vibrations, name)
    if name in ("Phonons", "PhononResult", "PhononStats"):
        from . import phonons
        return getattr(phonons, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
