"""Global minimum search on the TurboMACE engine: basin hopping and minima hopping over many walkers at once.

``search(structures, model, method=BasinHopping(temperature=100, step=0.5), steps=200, seed=0)`` runs one walker per
structure; every trial relaxes the trial structures of all walkers in one batched :class:`turbomace.relax.Relaxation` call
(and, for :class:`MinimaHopping`, runs their escape MD in batched :class:`turbomace.md.MD` calls). See
:mod:`turbomace.search.base` (the driver and how to add a method), :mod:`turbomace.search.basin` (Wales and Doye
1997), :mod:`turbomace.search.minima` (Goedecker 2004) and the global search guide (``docs/guide/search.md``).
"""

from .base import LOG_DTYPE, GlobalSearch, SearchResult, search
from .basin import BasinHopping
from .minima import MinimaHopping

__all__ = ["BasinHopping", "GlobalSearch", "LOG_DTYPE", "MinimaHopping", "SearchResult", "search"]
