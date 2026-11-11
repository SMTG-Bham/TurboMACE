"""Distributed evaluation and dynamics of one large structure over many GPUs (#39).

:class:`Grid` splits a periodic cell into a 3D grid of domains, :class:`DistributedAtoms` holds each rank's
atoms, :class:`DomainSystem` evaluates the structure with ghosts exchanged between neighbouring domains
(``Comm``: NCCL point to point, or gloo through the host for tests with more ranks than GPUs; :func:`init_from_slurm`
starts the job). :mod:`turbomace.domain_decomposition.io` converts structure files (GROMACS ``.gro``, PDB) into
blocks every rank reads its part of.

``turbomace.md.MD(..., domains=)`` and ``turbomace.relax.Relaxation(..., domains=)`` (#44) run here
(:mod:`turbomace.domain_decomposition.md`, :mod:`turbomace.domain_decomposition.relax`); :func:`run_md` is the
lower-level MD loop on a :class:`DomainSystem`. Those modules import the MD and relaxation packages, so they load
on first use.
"""

from .comm import Comm, init_from_slurm
from .driver import DomainSystem, checkpoint, restart
from .grid import DIRECTIONS, Grid, choose_grid
from .system import DistributedAtoms

__all__ = ["Comm", "DIRECTIONS", "DistributedAtoms", "DomainSystem", "Grid", "checkpoint", "choose_grid",
           "init_from_slurm", "restart", "run_md"]


def __getattr__(name):
    """:func:`run_md` from :mod:`turbomace.domain_decomposition.md`, imported on first use."""
    if name == "run_md":
        from .md import run_md

        return run_md
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
