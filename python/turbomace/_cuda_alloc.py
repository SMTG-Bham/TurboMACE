"""The device allocator of the CUDA engines' buffers (#501)."""

import os

_FROM_ENV = [False]


def set_cuda_allocator(allocator: str = "cuda") -> None:
    """Choose where the CUDA engines allocate their device buffers.

    Parameters
    ----------
    allocator : str, optional
        ``"cuda"`` (default): ``cudaMalloc`` and ``cudaFree``. ``"torch"``: PyTorch's caching allocator on the current
        device and stream, so the engines and torch share one pool (blocks one side frees, the other reuses without
        ``torch.cuda.empty_cache()``). Buffers already allocated go back to the allocator they came from. The engines'
        memory choices still read the driver's free memory, which does not count torch's cached blocks.
    """
    from . import _core

    setter = getattr(_core, "_set_device_allocator", None)
    if setter is None:
        raise RuntimeError("this TurboMACE extension was built without CUDA")
    if allocator == "cuda":
        setter(None, None)
    elif allocator == "torch":
        import torch

        setter(lambda n: torch.cuda.caching_allocator_alloc(n), torch.cuda.caching_allocator_delete)
    else:
        raise ValueError(f"allocator must be 'cuda' or 'torch', not {allocator!r}")


def allocator_from_env() -> None:
    """``TM_CUDA_ALLOCATOR=torch`` (or ``cuda``): applied once, when the first CUDA model is loaded."""
    if _FROM_ENV[0]:
        return
    _FROM_ENV[0] = True
    name = os.environ.get("TM_CUDA_ALLOCATOR", "")
    if name:
        set_cuda_allocator(name)
