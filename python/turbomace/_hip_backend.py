"""Lazy loading of the optional native HIP backend, without importing PyTorch."""

from importlib import import_module


def load_backend():
    """Return the HIP extension or explain why it cannot provide inference."""
    try:
        backend = import_module("turbomace._hip")
    except ModuleNotFoundError as exc:
        if exc.name == "turbomace._hip":
            raise RuntimeError("the optional TurboMACE HIP extension is not installed; "
                               "build with TURBOMACE_HIP=ON and an AMD HIP toolchain") from exc
        raise RuntimeError(f"could not load the optional TurboMACE HIP extension: {exc}") from exc
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(f"could not load the optional TurboMACE HIP extension: {exc}") from exc
    if not getattr(backend, "has_inference", False):
        raise NotImplementedError("this HIP extension does not implement inference; rebuild the "
                                  "optional extension from the same TurboMACE version")
    if not all(callable(getattr(backend, name, None)) for name in ("HipEngine", "HipEngineF32")):
        raise RuntimeError("the HIP extension advertises inference but lacks HipEngine/HipEngineF32; "
                           "rebuild it from the same TurboMACE version")
    return backend
