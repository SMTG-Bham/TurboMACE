"""Pure-torch reference executor of a TurboMACE op program, for validation and the training path.

:class:`ReferenceExecutor`, :func:`compute` and :func:`compute_atoms` evaluate a :class:`~turbomace.program.Program` op by op with
torch autograd, in the engine's layouts. They are the golden reference the C++ backends are tested against,
are slow, and must never be on a fast path. :class:`turbomace.training.TrainableProgram` runs the executor with
the weights as torch parameters (#516). torch is imported only when one of these names is first used.
"""

__all__ = ["ReferenceExecutor", "compute", "compute_atoms", "AlchemicalReference"]


def __getattr__(name):
    if name == "AlchemicalReference":
        from .alchemical import AlchemicalReference

        return AlchemicalReference
    if name in __all__:
        from . import executor

        return getattr(executor, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
