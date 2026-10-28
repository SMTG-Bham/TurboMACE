"""Warning category for fallbacks and degraded modes."""


class TurboMACEWarning(UserWarning):
    """A fallback or degraded mode is in use.

    Results stay correct, but the engine is probably slower than it could be (for example the
    exact radial MLP instead of spline tables, generic CUDA kernels instead of the NVRTC-specialised
    ones, or a baseline-ISA CPU module). Each message is emitted once per model. Turn them into
    errors with ``warnings.simplefilter("error", turbomace.TurboMACEWarning)`` or silence them with
    ``warnings.simplefilter("ignore", turbomace.TurboMACEWarning)``.
    """
