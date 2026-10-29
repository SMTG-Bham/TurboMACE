"""Warning category for fallbacks and unmet accuracy targets."""


class TurboMACEWarning(UserWarning):
    """A fallback is in use or a sampled spline-accuracy target was missed.

    A kernel or radial fallback can make the engine slower (for example the
    exact radial MLP instead of spline tables, generic CUDA kernels instead of the NVRTC-specialised
    ones, or a baseline-ISA CPU module). An accuracy notice reports the achieved sampled
    stored-table error; it does not guarantee energy or force accuracy. Each distinct message
    is emitted once per model. Turn notices into
    errors with ``warnings.simplefilter("error", turbomace.TurboMACEWarning)`` or silence them with
    ``warnings.simplefilter("ignore", turbomace.TurboMACEWarning)``.
    """
