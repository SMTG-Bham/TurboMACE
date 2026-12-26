"""Lazy loading of the optional native HIP backend.

PyTorch is imported first when it is installed, so that both use one HIP runtime; it is never required."""

from importlib import import_module
from importlib.util import find_spec
import sys
from functools import wraps


def _import_torch_first():
    """Import an installed PyTorch before the native HIP extension.

    `_hip` links the system ROCm `libamdhip64`/`libhsa-runtime64`. When PyTorch is already loaded, those sonames
    resolve to its bundled copies and the process has one HIP runtime. Loading `_hip` first adds a second runtime,
    and whichever opens the device first leaves the other with no GPU. Importing is enough; Torch is not
    initialized here, and a missing or unimportable PyTorch is not an error.
    """
    if "torch" in sys.modules:
        return
    try:
        # A CPU-only wheel has no native HIP module. Report its absence without loading PyTorch.
        if find_spec("turbomace._hip") is not None and find_spec("torch") is not None:
            import_module("torch")
    except Exception:  # noqa: BLE001 - optional; host-array HIP inference does not need Torch
        pass


def load_backend():
    """Return the HIP extension or explain why it cannot provide inference."""
    _import_torch_first()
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


def canonical_device(device):
    """Torch calls ROCm devices cuda:N; native HIP selection remains hip:N."""
    torch = sys.modules.get("torch")
    if device.startswith("cuda") and torch is not None and getattr(torch.version, "hip", None):
        return "hip" + device[4:]
    return device


def serialized(method):
    """Serialize every model entry, including host/resident feature preparation.

    Direct engine controls remain an advanced caller-serialized interface.
    """
    @wraps(method)
    def call(model, *args, **kwargs):
        if not model.is_hip:
            return method(model, *args, **kwargs)
        from ._hip_torch import exclusive
        with exclusive(model):
            return method(model, *args, **kwargs)
    return call


def initialize_loaded_torch():
    """When ROCm Torch is already imported, initialize it before native HIP ownership.

    Do not import Torch for host-array users or require a ROCm Torch installation.
    """
    torch = sys.modules.get("torch")
    if torch is not None and getattr(torch.version, "hip", None) and find_spec("turbomace._hip") is not None:
        torch.cuda.init()


def resident_backend(model, torch, *capabilities):
    """Fail before accessing a resident pointer or any NVIDIA helper."""
    backend = load_backend()
    for name in capabilities + ("has_resident",):
        if not getattr(backend, name, False) or getattr(backend, "resident_api_version", 0) != 1:
            method = "prepare_graph" if name == "has_prepared_graph" else name
            raise NotImplementedError(f"this HIP extension lacks {method} ({name}); rebuild the optional extension")
    if not getattr(torch.version, "hip", None):
        raise RuntimeError("HIP resident tensors require a ROCm PyTorch build")
    key = (id(backend), torch.version.hip, model.device)
    if model.__dict__.get("_hip_runtime_key") == key:
        return torch.device("cuda", int(model.device.split(":")[1]))
    device = int(model.device.split(":")[1])
    check_tensor_runtime(backend, torch, device)
    model._hip_runtime_key = key
    return torch.device("cuda", device)


def check_tensor_runtime(backend, torch, device):
    """Shared guard for resident model calls and standalone cell-list searches."""
    if not getattr(torch.version, "hip", None):
        raise RuntimeError("HIP resident tensors require a ROCm PyTorch build")
    if not torch.cuda.is_initialized():
        raise RuntimeError("import and initialize ROCm PyTorch before constructing a resident HIP model")
    if not torch.cuda.is_available():
        raise RuntimeError("ROCm PyTorch cannot access an AMD GPU")
    if device < 0 or device >= backend.device_count() or device >= torch.cuda.device_count():
        raise ValueError("HIP native and ROCm tensor device indices are incompatible")
    version = int(backend.runtime_version())
    runtime = (version // 10000000, version // 100000 % 100)
    try:
        torch_version = tuple(int(x) for x in torch.version.hip.split(".")[:2])
    except (ValueError, AttributeError):
        raise RuntimeError("cannot identify the ROCm PyTorch runtime") from None
    if runtime != torch_version:
        raise RuntimeError(f"HIP native runtime {runtime} is incompatible with ROCm PyTorch {torch_version}")
