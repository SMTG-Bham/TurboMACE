"""Batched structure relaxation (fixed or variable cell) on the TurboMACE engine.

``relax(structures, model, optimizer=LBFGS(), cell=ExpCell())``; see :func:`relax`. The optimisers are in
:mod:`turbomace.relax.optimizers` (the line-search ones in :mod:`turbomace.relax.linesearch`), the cell filters
in :mod:`turbomace.relax.filters` and the cell variable and its gradients in :mod:`turbomace.relax.cell`.
"""

from ..constraints import (Constraint, ExternalForce, FixAtoms, FixBondLengths, FixCartesian, FixCom, FixSymmetry,
                           FixedLine, FixedPlane, Hookean)
from .driver import RelaxResult, RelaxStats, relax
from .filters import CellFilter, ExpCell, FrechetCell, NoCell, StrainCell, UnitCell
from .linesearch import BFGSLineSearch, LBFGSLineSearch, LineSearchOptimizer
from .optimizers import BFGS, FIRE, FIRE2, LBFGS, MDMin, Optimizer, StepContext
from .precon import Exp, PreconFIRE, PreconLBFGS, Preconditioner

__all__ = ["BFGS", "BFGSLineSearch", "CellFilter", "Constraint", "Exp", "ExpCell", "ExternalForce", "FIRE", "FIRE2",
           "FixAtoms", "FixBondLengths", "FixCartesian", "FixCom", "FixSymmetry", "FixedLine", "FixedPlane", "FrechetCell",
           "Hookean", "LBFGS", "LBFGSLineSearch", "LineSearchOptimizer", "MDMin", "NoCell", "Optimizer", "PreconFIRE",
           "PreconLBFGS", "Preconditioner", "RelaxResult", "RelaxStats", "StepContext", "StrainCell", "UnitCell", "relax"]
