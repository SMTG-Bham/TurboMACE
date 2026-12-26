"""Device guards shared by the optional ROCm simulation frontends."""
from __future__ import annotations

import os


def require_opt_in(switch, frontend):
    if os.environ.get(switch) != "1":
        raise NotImplementedError(f"the HIP backend requires {switch}=1 to try experimental {frontend}")


def simulation_device(model, torch, frontend):
    from ._hip_backend import resident_backend

    if (model.dispersion is not None or model.is_polar or model.is_les
            or getattr(model, "_head_id", None) is not None):
        raise NotImplementedError(f"HIP {frontend} needs a single-head short-range model without dispersion")
    return resident_backend(model, torch, "has_caller_streams", "has_prepared_graph", "has_experimental_neighbors")


def species_indices(model, numbers):
    """Look up species on the caller device, falling back to host diagnostics on errors."""
    import torch

    if numbers.dtype not in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        raise TypeError("atomic numbers must be integers")
    table = torch.as_tensor(model._z2idx, device=numbers.device)
    idx = numbers.to(torch.int64)
    species = table[idx.clamp(0, len(table) - 1)]
    if bool(((idx < 0) | (idx >= len(table)) | (species < 0)).any()):
        model.species_of(numbers.cpu().numpy())  # raises the same diagnostics as ASE
    return species.contiguous()


def release_for_retry(model):
    """Fence caller-stream work and invalidate state before abandoning an owned graph."""
    from ._batching import _release_device_workspace

    # A resident call runs on a caller stream. Wait for that call before
    # releasing any buffer that may still be visible to a queued kernel.
    model.engine.synchronize()
    _release_device_workspace("hip", model)
    model._prepared = None
    model._hip_hx_keep = None
