"""Process set-up and neighbour-only communication for the distributed driver.

:func:`init_from_slurm` starts ``torch.distributed`` with one process per GPU (under ``srun`` or ``torchrun``), or on
the CPU with one gloo process per domain (``device="cpu"``: typically one per socket, #577).

``Comm.exchange`` moves one variable-size segment per direction: segment ``d`` goes to ``send_rank[d]`` and
segment ``d`` arrives from ``recv_rank[d]``. Between any two ranks the segments are posted in direction order
on both sides, so messages pair up without tags; a rank's segments to itself are copied locally.

With NCCL the tensors stay on the GPU (``batch_isend_irecv``). With gloo (for tests with more ranks than GPUs:
NCCL refuses two ranks on one device) they are staged through host memory.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

__all__ = ["Comm", "connect_timeout", "init_from_slurm"]


_CONNECT_TIMEOUT_S = 1800.0


def connect_timeout(value=None) -> float:
    """Seconds the ranks wait for each other when the job starts (``init_from_slurm``): ``value``, else
    ``TM_DD_CONNECT_TIMEOUT``, else 30 minutes."""
    v = value if value is not None else os.environ.get("TM_DD_CONNECT_TIMEOUT", "").strip() or _CONNECT_TIMEOUT_S
    try:
        t = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"TM_DD_CONNECT_TIMEOUT / connect_timeout must be a number of seconds, not {v!r}") from None
    if not t > 0:
        raise ValueError(f"TM_DD_CONNECT_TIMEOUT / connect_timeout must be positive, not {v!r}")
    return t


_CPU_RANKS = False  # init_from_slurm(device="cpu") started this process's ranks on the CPU


def cpu_ranks() -> bool:
    """Whether this process's ranks run on the CPU: started with ``init_from_slurm("gloo", device="cpu")``, or a
    gloo group without a visible GPU."""
    import torch
    import torch.distributed as dist

    if _CPU_RANKS:
        return True
    return (dist.is_available() and dist.is_initialized() and dist.get_backend() == "gloo"
            and not torch.cuda.is_available())


def init_from_slurm(backend: str = "nccl", connect_timeout_s: Optional[float] = None, device: Optional[str] = None):
    """Initialise ``torch.distributed`` and select this process's GPU. ``RANK``/``WORLD_SIZE``/``LOCAL_RANK``
    (torchrun, or set by hand) take precedence; otherwise Slurm's (``srun -n P``, one task per GPU on a node).
    Returns ``(rank, world_size, device)``.

    ``device="cpu"`` (with ``backend="gloo"``) runs the ranks on the CPU: no GPU is selected, and each process
    evaluates its domain with a CPU model, typically one process per socket with its threads bound to it (for
    example ``srun -n 2 -c 48 --cpu-bind=cores`` on a two-socket node, ``OMP_NUM_THREADS=48``,
    ``OMP_PLACES=cores``, ``OMP_PROC_BIND=close``). ``None`` (default): this process's GPU.

    On ROCm, use ``init_from_slurm("gloo", device="hip")``. This returns
    ``cuda:<index>`` for PyTorch tensors. Load the TurboMACE model on
    ``hip:<index>`` using the same rank-local index.

    The ranks first meet at ``MASTER_ADDR:MASTER_PORT`` (rank 0 hosts the store). On newly allocated nodes the first
    ``import torch``/``turbomace`` from a slow shared file system can take minutes, so they wait up to
    ``connect_timeout_s`` (default ``TM_DD_CONNECT_TIMEOUT``, else 30 minutes) for each other, instead of
    ``torch.distributed``'s 10 minutes. The timeout of later collectives stays torch's default, so a hang in the run is still reported after
    10 minutes. Under torchrun (``TORCHELASTIC_RUN_ID``) its agent hosts the store and this does not apply."""
    import datetime

    import torch
    import torch.distributed as dist

    env = os.environ
    explicit = "RANK" in env and "WORLD_SIZE" in env
    rank = int(env["RANK"] if explicit else env.get("SLURM_PROCID", "0"))
    size = int(env["WORLD_SIZE"] if explicit else env.get("SLURM_NTASKS", "1"))
    local = int(env.get("LOCAL_RANK", rank) if explicit else env.get("SLURM_LOCALID", rank))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29517")
    hip = device == "hip"
    if device is not None and device != "cpu" and not hip:
        raise ValueError(f"device must be None, 'cpu' or 'hip', got {device!r}")
    if hip:
        if backend != "gloo":
            raise ValueError("HIP ranks need backend='gloo' for host-staged transfers")
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("HIP ranks require ROCm PyTorch and a visible AMD device")
        count = torch.cuda.device_count()
        if local < 0 or (count > 1 and local >= count):
            raise ValueError("HIP local rank exceeds visible devices, select one GPU per process")
    if device == "cpu":
        if backend != "gloo":
            raise ValueError("CPU ranks need backend='gloo'")
    else:
        device = f"cuda:{local % max(torch.cuda.device_count(), 1)}"
        torch.cuda.set_device(device)
    if not dist.is_initialized():
        kw = dict(rank=rank, world_size=size)
        if device != "cpu" and not hip:
            kw["device_id"] = torch.device(device)
        if "TORCHELASTIC_RUN_ID" in env:  # torchrun's agent already serves the store at MASTER_PORT
            dist.init_process_group(backend, **kw)
        else:
            wait = datetime.timedelta(seconds=connect_timeout(connect_timeout_s))
            store = dist.TCPStore(env["MASTER_ADDR"], int(env["MASTER_PORT"]), size, rank == 0, timeout=wait)
            dist.init_process_group(backend, store=store, **kw)
    # A failed rendezvous must not change the device, and a new GPU job replaces an earlier CPU job.
    global _CPU_RANKS
    _CPU_RANKS = device == "cpu"
    return rank, size, device


class Comm:
    def __init__(self, group=None):
        import torch.distributed as dist

        self.group = group
        self.rank = dist.get_rank(group)
        self.size = dist.get_world_size(group)
        self.backend = dist.get_backend(group)
        self.nccl = self.backend == "nccl"

    def _global(self, r: int) -> int:
        import torch.distributed as dist

        return r if self.group is None else dist.get_global_rank(self.group, r)

    def exchange(self, sends: Sequence, send_rank: Sequence[int], recvs: Sequence, recv_rank: Sequence[int]):
        """Post ``sends[d] -> send_rank[d]`` and ``recvs[d] <- recv_rank[d]`` for every direction ``d`` and wait.

        ``recvs[d]`` are preallocated tensors of the right size (empty segments are skipped)."""
        import torch
        import torch.distributed as dist

        ops, stage = [], []
        for d, (t, r) in enumerate(zip(sends, send_rank)):
            if r == self.rank:
                continue
            if t.numel():
                src = t if self.nccl else t.detach().cpu()
                ops.append(dist.P2POp(dist.isend, src.contiguous(), self._global(r), self.group))
        for d, (t, r) in enumerate(zip(recvs, recv_rank)):
            if r == self.rank:
                continue
            if t.numel():
                dst = t if self.nccl else torch.empty(t.shape, dtype=t.dtype)
                ops.append(dist.P2POp(dist.irecv, dst, self._global(r), self.group))
                if not self.nccl:
                    stage.append((t, dst))
        # a rank's segments to itself: direction d's send pairs with the receive of the same direction
        for d, (t, r) in enumerate(zip(sends, send_rank)):
            if r == self.rank and t.numel():
                recvs[d].copy_(t)
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        for t, host in stage:
            t.copy_(host)
        if self.nccl and ops:
            torch.cuda.current_stream().synchronize()

    def allreduce(self, t, op: Optional[str] = "sum"):
        """In-place reduction of a tensor (on the device, or through the host with gloo)."""
        import torch.distributed as dist

        rop = {"sum": dist.ReduceOp.SUM, "max": dist.ReduceOp.MAX, "min": dist.ReduceOp.MIN}[op]
        if self.nccl or t.device.type == "cpu":
            dist.all_reduce(t, op=rop, group=self.group)
            return t
        host = t.detach().cpu()
        dist.all_reduce(host, op=rop, group=self.group)
        t.copy_(host)
        return t
