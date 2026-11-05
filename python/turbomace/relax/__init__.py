"""Batched structure relaxation (fixed or variable cell) on the TurboMACE engine.

``relax(structures, model, optimizer=LBFGS(), cell=ExpCell())``; see :func:`relax`. The optimisers are in
:mod:`turbomace.relax.optimizers`, the cell filters in :mod:`turbomace.relax.filters` and the cell variable and its
gradients in :mod:`turbomace.relax.cell`. Basin hopping and minima hopping (:mod:`turbomace.search`) are
re-exported here (``from turbomace.relax import BasinHopping, search``).
"""

from .driver import RelaxResult, RelaxStats, relax
from .filters import CellFilter, ExpCell, NoCell
from .optimizers import BFGS, FIRE, FIRE2, LBFGS, Optimizer

_SEARCH = ("BasinHopping", "MinimaHopping", "SearchResult", "search")


def __getattr__(name):
    """Global search (built on :func:`relax` and :func:`turbomace.md.md`) from :mod:`turbomace.search`."""
    if name in _SEARCH:
        from .. import search as _search

        return getattr(_search, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["BasinHopping", "BFGS", "CellFilter", "ExpCell", "FIRE", "FIRE2", "LBFGS", "MinimaHopping", "NoCell",
           "Optimizer", "RelaxResult", "RelaxStats", "SearchResult", "relax", "search"]
