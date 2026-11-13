"""Memory-budget estimates and allocation-failure recognition shared by model and workflow drivers."""

# CUDA working set per atom for the automatic ``max_atoms`` of batched relaxation and MD. Measured on an A100-80 with
# MACE-OMAT-0 medium and mixed 2-40 atom structures (~70 edges per atom with a 0.5 A skin; one engine call with forces and
# virial for 2k-70k atoms, device memory taken per atom, job 61295275): fp32 0.205 MB (0.21 at 8k to 64k atoms), fp64 about
# 0.85 MB (the 64k-atom batch does not fit); 3.0e5 and 1.2e6 leave about 45% for denser neighbour lists. They were 2.4e6 and
# 4.8e6 (and fp32 was never used: the model had no ``precision`` attribute), which held the budget at ~13.5k atoms; larger
# batches relax 2048 structures 6-9% (fp32) and 2-5% (fp64) faster, 4096 structures 16-68% (jobs 61297027).
_BYTES_PER_ATOM = {"fp32": 3.0e5, "fp64": 1.2e6}
_DEFAULT_CPU_MAX_ATOMS = 4096


def _is_oom(exc: BaseException) -> bool:
    import torch

    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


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
        # A fixed 4096-atom cap split roomy MI210 batches and added launch/host
        # overhead. Allocation failures determine the actual fit by retry.
        per_atom = 4 * _BYTES_PER_ATOM["fp32" if getattr(tm, "precision", "fp64") == "fp32" else "fp64"]
        return int(max(1, min(1 << 17, 0.8 * free / per_atom)))
    import torch

    free, _ = torch.cuda.mem_get_info(dev)
    per_atom = _BYTES_PER_ATOM["fp32" if getattr(tm, "precision", "fp64") == "fp32" else "fp64"]
    return int(max(256, min(1 << 17, 0.8 * free / per_atom)))
