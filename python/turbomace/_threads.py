"""The OpenMP thread count of a model's host-side work."""

from __future__ import annotations

import os
import sys
import warnings
from contextlib import nullcontext

from ._warn import TurboMACEWarning

_NONE = nullcontext()
_checked = False


def _count(name):
    """The thread count in an environment variable, 0 without one (of a list such as ``8,1`` the first)."""
    try:
        return int(os.environ.get(name, "").split(",")[0])
    except ValueError:
        return 0


def warn_if_lowered(stacklevel=3):
    """Warn once if PyTorch has replaced ``OMP_NUM_THREADS`` by a smaller ``MKL_NUM_THREADS``.

    With MKL, ``import torch`` sets the OpenMP count of the process to MKL's. Batch systems and job scripts often set
    ``MKL_NUM_THREADS=1``, and everything here that runs on the host then takes one core of the many it was given.
    """
    global _checked
    if _checked or "torch" not in sys.modules:
        return
    from . import _core

    asked, mkl = _count("OMP_NUM_THREADS"), _count("MKL_NUM_THREADS")
    if not 0 < mkl < asked or _core.num_threads() != mkl:
        return
    _checked = True
    warnings.warn(f"PyTorch has set OpenMP to {mkl} thread(s) because of MKL_NUM_THREADS={mkl}, although "
                  f"OMP_NUM_THREADS={asked}. Unset MKL_NUM_THREADS to run on {asked} threads",
                  TurboMACEWarning, stacklevel=stacklevel)


def omp_threads(model):
    """Context manager that runs the host neighbour search or host dispersion of ``model`` with the threads of its engine.

    The engine applies :attr:`~turbomace.model.TurboMACE.num_threads` itself around its calls; the neighbour search
    and the host dispersion run outside the engine, so they enter this block. It sets the calling thread's OpenMP
    count on entry and restores it on exit (``turbomace._core.OmpThreads``): to ``num_threads``, or to the count
    that the engine found fastest, as another one would end its idle threads and start them again. Before the
    engine's first call, and for every non-CPU model, it is a shared no-op object and costs nothing.
    """
    engine = getattr(model, "engine", None)
    n = getattr(engine, "host_threads", 0) or getattr(engine, "num_threads", 0)
    if n and n > 0:
        from . import _core

        return _core.OmpThreads(int(n))
    return _NONE
