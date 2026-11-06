"""Process set-up and neighbour-only communication for the distributed driver (#39).

:func:`init_from_slurm` starts ``torch.distributed`` with one process per GPU (under ``srun`` or ``torchrun``).

``Comm.exchange`` moves one variable-size segment per direction: segment ``d`` goes to ``send_rank[d]`` and
segment ``d`` arrives from ``recv_rank[d]``. Between any two ranks the segments are posted in direction order
on both sides, so messages pair up without tags; a rank's segments to itself are copied locally.

With NCCL the tensors stay on the GPU (``batch_isend_irecv``). With gloo (for tests with more ranks than GPUs:
NCCL refuses two ranks on one device) they are staged through host memory.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

__all__ = ["Comm", "init_from_slurm"]


def init_from_slurm(backend: str = "nccl"):
    """Initialise ``torch.distributed`` and select this process's GPU. ``RANK``/``WORLD_SIZE``/``LOCAL_RANK``
    (torchrun, or set by hand) take precedence; otherwise Slurm's (``srun -n P``, one task per GPU on a node).
    Returns ``(rank, world_size, device)``."""
    import torch
    import torch.distributed as dist

    env = os.environ
    explicit = "RANK" in env and "WORLD_SIZE" in env
    rank = int(env["RANK"] if explicit else env.get("SLURM_PROCID", "0"))
    size = int(env["WORLD_SIZE"] if explicit else env.get("SLURM_NTASKS", "1"))
    local = int(env.get("LOCAL_RANK", rank) if explicit else env.get("SLURM_LOCALID", rank))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29517")
    device = f"cuda:{local % max(torch.cuda.device_count(), 1)}"
    torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group(backend, rank=rank, world_size=size, device_id=torch.device(device))
    return rank, size, device


class Comm:
    def __init__(self, group=None):
        import torch.distributed as dist

        self.group = group
        self.rank = dist.get_rank(group)
        self.size = dist.get_world_size(group)
        self.nccl = dist.get_backend(group) == "nccl"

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
