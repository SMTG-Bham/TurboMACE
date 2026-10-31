"""Distributed evaluation and dynamics of one large structure over many GPUs (#39).

:class:`Grid` splits a periodic cell into a 3D grid of domains, :class:`DistributedAtoms` holds each rank's
atoms, :class:`DomainSystem` evaluates the structure with ghosts exchanged between neighbouring domains
(``Comm``: NCCL point to point, or gloo through the host for tests with more ranks than GPUs).
"""

from .comm import Comm
from .driver import DomainSystem, checkpoint, md, restart
from .grid import DIRECTIONS, Grid, choose_grid
from .system import DistributedAtoms

__all__ = ["Comm", "DIRECTIONS", "DistributedAtoms", "DomainSystem", "Grid", "checkpoint", "choose_grid", "md",
           "restart"]
