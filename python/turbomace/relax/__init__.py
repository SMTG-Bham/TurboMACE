"""Batched structure relaxation (fixed or variable cell) on the TurboMACE engine.

``Relaxation(model, optimizer=LBFGS(), cell=ExpCell()).run(structures)``; see :class:`Relaxation`. The optimisers are in
:mod:`turbomace.relax.optimizers` (the line-search ones in :mod:`turbomace.relax.linesearch`), the cell filters
in :mod:`turbomace.relax.filters` and the cell variable and its gradients in :mod:`turbomace.relax.cell`. Basin hopping
and minima hopping (:mod:`turbomace.search`) are re-exported here (``from turbomace.relax import BasinHopping, search``).
"""

from ..constraints import (Constraint, ExternalForce, FixAtoms, FixBondLengths, FixCartesian, FixCom, FixInternals, FixSymmetry,
                           FixedLine, FixedPlane, Hookean)
from .driver import RelaxResult, RelaxStats, Relaxation
from .filters import CellFilter, ExpCell, FrechetCell, NoCell, StrainCell, UnitCell
from .gpmin import GPMin
from .hessian import RFO, TrustRegionQuasiNewton
from .linesearch import BFGSLineSearch, ConjugateGradient, LBFGSLineSearch, LineSearchOptimizer
from .optimizers import BFGS, FIRE, FIRE2, LBFGS, CellAwareBFGS, GradientDescent, MDMin, Optimizer, StepContext
from .precon import Exp, PreconFIRE, PreconLBFGS, Preconditioner

_SEARCH = ("BasinHopping", "MinimaHopping", "SearchResult", "search")


def __getattr__(name):
    """Global search (built on :func:`relax` and :class:`turbomace.md.MD`) from :mod:`turbomace.search`."""
    if name in _SEARCH:
        from .. import search as _search

        return getattr(_search, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["BFGS", "BFGSLineSearch", "BasinHopping", "CellAwareBFGS", "CellFilter", "ConjugateGradient", "Constraint", "Exp",
           "ExpCell", "ExternalForce", "FIRE", "GPMin", "GradientDescent", "RFO", "TrustRegionQuasiNewton",
           "FIRE2", "FixAtoms", "FixBondLengths", "FixCartesian", "FixCom", "FixInternals", "FixSymmetry", "FixedLine", "FixedPlane",
           "FrechetCell", "Hookean", "LBFGS", "LBFGSLineSearch", "LineSearchOptimizer", "MDMin", "MinimaHopping", "NoCell",
           "Optimizer", "PreconFIRE", "PreconLBFGS", "Preconditioner", "RelaxResult", "RelaxStats", "SearchResult",
           "StepContext", "StrainCell", "UnitCell", "Relaxation", "search"]
