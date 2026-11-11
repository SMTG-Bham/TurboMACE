"""Memory-budget estimates and allocation-failure recognition shared by model and workflow drivers."""

_BYTES_PER_ATOM = {"fp32": 2.4e6, "fp64": 4.8e6}  # CUDA working set per atom for auto max_atoms
_DEFAULT_CPU_MAX_ATOMS = 4096


def _is_oom(exc: BaseException) -> bool:
    import torch

    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _auto_max_atoms(dev, kind, tm):
    if kind == "cpu":  # also host-tensor models with their own device (Gaudi: default_max_atoms)
        return int(getattr(tm, "default_max_atoms", _DEFAULT_CPU_MAX_ATOMS))
    import torch

    free, _ = torch.cuda.mem_get_info(dev)
    per_atom = _BYTES_PER_ATOM["fp32" if getattr(tm, "precision", "fp64") == "fp32" else "fp64"]
    return int(max(256, min(1 << 17, 0.8 * free / per_atom)))
