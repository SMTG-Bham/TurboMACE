"""Short-range ROCm domain checks and host-staged halo installation."""
from __future__ import annotations

from contextlib import contextmanager
import math


@contextmanager
def collective_setup(comm, phase):
    """Propagate local failures before any peer can enter the next exchange."""
    import torch

    if comm.size == 1:
        yield
        return
    failed = torch.zeros(1, dtype=torch.int32, device="cpu")
    try:
        yield
    except Exception:
        comm.allreduce(failed.fill_(1), "max")
        raise
    if comm.allreduce(failed, "max").item():
        raise RuntimeError(f"HIP {phase} failed on another domain rank")


def rank_device(requested):
    """Resolve a path's GPU choice before loading a native engine on this rank."""
    import torch
    from .._hip_sim import require_opt_in

    require_opt_in("TM_HIP_DOMAINS", "HIP domain decomposition")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("HIP domains require ROCm PyTorch and a visible AMD device")
    current = torch.cuda.current_device()
    requested = torch.device(str(requested).replace("hip", "cuda", 1))
    if requested.index not in (None, current):
        raise ValueError("HIP domains need the current device of this rank")
    return torch.device("cuda", current)


def tensor_device(model):
    """The model uses hip:N. ROCm PyTorch exposes this card as cuda:N."""
    import torch
    from .._hip_backend import resident_backend
    from .._hip_sim import require_opt_in

    require_opt_in("TM_HIP_DOMAINS", "HIP domain decomposition")
    if model.dispersion is not None or model.is_polar or model.is_les or model.is_field:
        raise NotImplementedError("HIP domains require a short-range model without dispersion")
    device = resident_backend(model, torch, "has_caller_streams", "has_prepared_graph",
                              "has_experimental_neighbors", "has_experimental_halo")
    if torch.cuda.current_device() != device.index:
        raise ValueError("HIP domain model must use the current device of this rank")
    return device


def validate(model, atoms, comm, transport, overlap, polar, budget):
    import torch
    from .._hip_sim import require_opt_in

    if getattr(comm, "backend", None) != "gloo":
        require_opt_in("TM_HIP_DOMAINS", "HIP domain decomposition")
        raise ValueError("HIP domains need a gloo process group for host-staged transfers")
    with collective_setup(comm, "configuration"):
        require_opt_in("TM_HIP_DOMAINS", "HIP domain decomposition")
        if transport not in (None, "host") or overlap or polar is not None:
            raise NotImplementedError("HIP domains support synchronous host staging for short-range models")
        if not math.isfinite(budget) or budget < 0:
            raise ValueError("HIP halo_buffer_mb must be finite and nonnegative")
        if tensor_device(model) != atoms.device:
            raise ValueError("HIP domain atoms must be on the model's ROCm device")
        if atoms.rank != comm.rank or atoms.grid.P != comm.size:
            raise ValueError("HIP domain grid and atom rank must match the process group")
        values = torch.tensor([budget, model.engine.halo_width, int(model.precision == "fp32"),
                               *atoms.grid.dims, atoms.grid.cutoff],
                              dtype=torch.float64, device="cpu")
    if comm.size > 1:
        # A different feature dtype or number of chunks would deadlock point-to-point transfers.
        low, high = comm.allreduce(torch.stack([-values, values]), "max")
        if not torch.equal(-low, high):
            raise ValueError("HIP halo budget, feature width, precision, grid and cutoff must agree across ranks")


def install(domain, forces, stress):
    import torch

    tm, dev = domain.tm, domain.pos.device
    try:
        with collective_setup(domain.comm, "halo installation"):
            if tm._prepared is None or tm._prepared[0] != domain.version:
                raise ValueError("HIP domain graph was replaced, call build() on all ranks")
            if not domain._alone:
                send, recv = domain._bufs
                tm.engine.set_halo(domain.send_off, domain._send_idx.data_ptr(),
                                   domain.recv_off, domain._recv_idx.data_ptr(),
                                   send.data_ptr(), recv.data_ptr(), domain._halo_cap,
                                   domain._exchange, torch.cuda.current_stream(dev).cuda_stream)
        if domain.comm.size > 1:
            # Derivative requests change which reverse exchanges the engine runs.
            mode = int(bool(forces)) + 2 * int(bool(stress))
            lo, hi = domain.comm.allreduce(torch.tensor([-mode, mode], device="cpu"), "max").tolist()
            if -lo != hi:
                raise ValueError("HIP domain force and stress requests must agree across ranks")
    except Exception:
        # The old graph may have been replaced on only one rank. Invalidate
        # every rank so the next build migrates atoms across cut planes first.
        domain.close()
        raise
