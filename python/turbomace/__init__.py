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
load
    Load a ``.tmace`` file or :class:`Program` into a :class:`TurboMACE`.
TurboMACEWarning
    Warning category for slower fallbacks and unmet spline-accuracy targets.
"""

from ._warn import TurboMACEWarning
from .model import Graph, TurboMACE, load
from .program import Program

__all__ = ["Graph", "Program", "TurboMACE", "TurboMACEWarning", "load"]
__version__ = "0.1.0"
