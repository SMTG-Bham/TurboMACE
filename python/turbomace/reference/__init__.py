"""Pure-torch reference executor of a TurboMACE op program, for validation only.

:class:`ReferenceExecutor` and :func:`compute` evaluate a :class:`~turbomace.program.Program` op by op with
torch autograd, in the engine's layouts. They are the golden reference the C++ backends are tested against,
are slow, and must never be on a fast path. torch is imported only when one of these names is first used.
"""

__all__ = ["ReferenceExecutor", "compute"]


def __getattr__(name):
    if name in __all__:
        from . import executor

        return getattr(executor, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
