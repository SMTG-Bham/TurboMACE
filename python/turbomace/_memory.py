"""Memory-budget estimates and allocation-failure recognition shared by model and workflow drivers."""

from ._env import env_off

# CUDA working set per atom for the automatic ``max_atoms`` of batched relaxation and MD, measured on an A100-80 with
# MACE-OMAT-0 medium and mixed 2-40 atom structures (~70 edges per atom with a 0.5 A skin): fp32 0.205 MB, fp64 about
# 0.85 MB; 3.0e5 and 1.2e6 leave about 45% for denser neighbour lists.
_BYTES_PER_ATOM = {"fp32": 3.0e5, "fp64": 1.2e6}
_DEFAULT_CPU_MAX_ATOMS = 4096


def _is_oom(exc: BaseException) -> bool:
    import torch

    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _bytes_per_atom(tm) -> float:
    return _BYTES_PER_ATOM["fp32" if getattr(tm, "precision", "fp64") in ("fp32", "mixed") else "fp64"]


def _auto_max_atoms(dev, kind, tm):
    if kind == "cpu":  # also host-tensor models with their own device (Gaudi: default_max_atoms)
        return int(getattr(tm, "default_max_atoms", _DEFAULT_CPU_MAX_ATOMS))
    if kind == "hip":
        from ._hip_backend import load_backend

        backend = load_backend()
        query = getattr(backend, "mem_get_info", None)
        if not callable(query):
            raise RuntimeError("HIP automatic batching requires a rebuilt HIP extension with mem_get_info")
        index = int(str(dev).split(":", 1)[1]) if ":" in str(dev) else 0
        free, _ = query(index)
        # Initial bound for the untiled generic path, not an AMD working-set
        # measurement: leave 20% free and budget four times the CUDA estimate.
        # A fixed 4096-atom cap would split roomy batches and add launch/host
        # overhead. Allocation failures determine the actual fit by retry.
        return int(max(1, min(1 << 17, 0.8 * free / (4 * _bytes_per_atom(tm)))))
    import torch

    free, _ = torch.cuda.mem_get_info(dev)
    return int(max(256, min(1 << 17, 0.8 * free / _bytes_per_atom(tm))))


def share_workspace(models):
    """Let CUDA models that are evaluated one after the other keep one workspace between them: the node values, the edge
    geometry and the tile buffers of the largest, instead of one for each (``TM_SHARE_WORKSPACE=0``). Engines of fp64 and
    of fp32 (also mixed) share separately, as do devices."""
    if env_off("TM_SHARE_WORKSPACE"):
        return
    first = {}
    for m in models:
        engine = getattr(m, "engine", None)
        if getattr(m, "is_cuda", False) and hasattr(engine, "share_workspace"):
            other = first.setdefault((type(engine), str(m.device)), engine)
            if other is not engine:
                engine.share_workspace(other)
