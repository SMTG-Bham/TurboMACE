"""The OpenMP thread count of a model's host-side work (#505)."""

from __future__ import annotations

from contextlib import nullcontext

_NONE = nullcontext()


def omp_threads(model):
    """Context manager that runs the host neighbour search or host dispersion of ``model`` with its ``num_threads``.

    The engine applies :attr:`~turbomace.model.TurboMACE.num_threads` itself around its calls; the neighbour search
    and the host dispersion run outside the engine, so they enter this block. With ``num_threads`` 0 (the default,
    and every non-CPU model) it is a shared no-op object and costs nothing; otherwise it sets the calling thread's
    OpenMP count on entry and restores it on exit (``turbomace._core.OmpThreads``).
    """
    n = getattr(getattr(model, "engine", None), "num_threads", 0)
    if n and n > 0:
        from . import _core

        return _core.OmpThreads(int(n))
    return _NONE
