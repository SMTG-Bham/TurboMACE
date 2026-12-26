"""HCCL transport for Gaudi2 domain rows (#433). Gloo still distributes the ID and handles reductions."""
from __future__ import annotations

import ctypes as ct
import weakref

import numpy as np

from .runtime import GaudiError


def _bind(lib):
    vp, u64, i32 = ct.c_void_p, ct.c_uint64, ct.c_int32
    lib.tmg_compute_stream.restype = vp
    lib.tmg_hccl_id_size.restype = u64
    lib.tmg_hccl_id.argtypes = [vp]
    lib.tmg_hccl_init.argtypes = [ct.POINTER(vp), vp, i32, i32]
    lib.tmg_hccl_destroy.argtypes = [vp]
    lib.tmg_hccl_exchange.argtypes = [vp, vp, i32, i32, u64, u64, vp, vp, u64, vp, vp]


def _check(rc, operation):
    if rc:
        msg = {-1: "inconsistent self-copy counts", -2: "device copy failed"}.get(rc, f"status {rc}")
        raise GaudiError(f"HCCL {operation} failed with {msg}")


def _release(rt, handle):
    if not rt._closed:
        try:
            rt.sync()
        finally:
            _check(rt.L.tmg_hccl_destroy(handle), "destroy")


def _identifier(lib, comm):
    """Collectively validate the optional library before anyone enters hcclCommInitRank."""
    import torch
    import torch.distributed as dist

    try:
        _bind(lib)
        size = lib.tmg_hccl_id_size()
    except AttributeError:
        size = 0
    bounds = comm.allreduce(torch.tensor([size, -size], dtype=torch.int64), "max")
    if not size or bounds[0] != -bounds[1]:
        raise GaudiError("HCCL requires matching Gaudi libraries built with TURBOMACE_GAUDI_HCCL=ON on every rank")
    raw = torch.zeros(size, dtype=torch.uint8)
    rc = lib.tmg_hccl_id(raw.data_ptr()) if comm.rank == 0 else 0
    if comm.allreduce(torch.tensor([int(rc != 0)]), "max")[0]:
        raise GaudiError("HCCL unique ID creation failed on rank 0")
    dist.broadcast(raw, src=comm._global(0), group=comm.group)
    return raw


class _HcclHalo:
    """One communicator per DomainSystem. Reuse it as the neighbour lists change."""

    def __init__(self, rt, comm):
        if comm.nccl:
            raise ValueError("Gaudi HCCL exchange requires a gloo group for host communication")
        raw = _identifier(rt.L, comm)
        self.rt, self.rank = rt, comm.rank
        self.handle = ct.c_void_p()
        _check(rt.L.tmg_hccl_init(ct.byref(self.handle), raw.data_ptr(), comm.size, comm.rank), "init")
        self._finalize = weakref.finalize(self, _release, rt, self.handle)
        self.stream = rt.L.tmg_compute_stream()
        self.calls = 0

    def close(self):
        self._finalize()

    def configure(self, send_rank, recv_rank, send_off, recv_off):
        """Store per-direction ranks and row offsets, including empty directions, in grid order."""
        self.dirs = len(send_rank)
        if len(recv_rank) != self.dirs:
            raise ValueError("HCCL send and receive directions must match")

        def side(peers, offsets):
            r = np.ascontiguousarray(peers, dtype=np.int32)
            o = np.ascontiguousarray(offsets, dtype=np.int64)
            if (r.shape != (self.dirs,) or o.shape != (self.dirs + 1,) or o[0] or np.any(o[1:] < o[:-1])):
                raise ValueError("invalid HCCL direction offsets")
            return o, r

        self.send = side(send_rank, send_off)
        self.recv = side(recv_rank, recv_off)

    def exchange(self, backward, width, send, recv):
        """Post transfers on the stream shared with the pack and scatter kernels. Only addresses cross into C."""
        if not self._finalize.alive or self.rt._closed:
            raise GaudiError("HCCL exchange on a closed communicator")
        (so, dst), (ro, src) = (self.recv, self.send) if backward else (self.send, self.recv)
        rc = self.rt.L.tmg_hccl_exchange(self.handle, self.stream, self.rank, self.dirs, width,
                                         send, so.ctypes.data, dst.ctypes.data, recv, ro.ctypes.data, src.ctypes.data)
        _check(rc, "exchange")
        self.calls += 1
