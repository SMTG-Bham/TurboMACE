"""The OpenMP thread count of a model's host-side work."""

from __future__ import annotations

from contextlib import nullcontext

_NONE = nullcontext()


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
