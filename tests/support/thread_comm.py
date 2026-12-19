"""Ranks of a domain-decomposed run as threads of one process, for CPU tests of the distributed driver.

:class:`ThreadComm` has the interface of :class:`turbomace.domain_decomposition.Comm` (``rank``, ``size``, ``nccl``,
``exchange`` and ``allreduce``) over a mailbox shared by the threads; :func:`run_ranks` runs one function per rank
(:func:`run_ok` re-raises the first failure).
"""

import threading
import time

import torch


class _Shared:
    def __init__(self, size):
        self.size = size
        self.barrier = threading.Barrier(size)
        self.lock = threading.Lock()
        self.slots = {}
        self.inbox = {}  # (src, dst) -> messages in posting order


class ThreadComm:
    """``Comm`` over threads. ``exchange`` pairs the non-empty segments between two ranks in direction order, as the
    point-to-point messages of ``Comm.exchange`` do, and copies a rank's segments to itself locally; a received
    segment of another shape than the one posted raises."""

    nccl = False

    def __init__(self, rank, shared):
        self.rank, self.size, self._s = rank, shared.size, shared

    def exchange(self, sends, send_rank, recvs, recv_rank):
        s = self._s
        with s.lock:
            for t, r in zip(sends, send_rank):
                if r != self.rank and t.numel():
                    s.inbox.setdefault((self.rank, int(r)), []).append(t.detach().clone())
        for d, (t, r) in enumerate(zip(sends, send_rank)):
            if r == self.rank and t.numel():
                recvs[d].copy_(t)
        s.barrier.wait()
        with s.lock:
            for t, r in zip(recvs, recv_rank):
                if r != self.rank and t.numel():
                    msg = s.inbox[(int(r), self.rank)].pop(0)
                    if msg.shape != t.shape:
                        raise RuntimeError(f"rank {self.rank} expected {tuple(t.shape)} from rank {r}, "
                                           f"got {tuple(msg.shape)}")
                    t.copy_(msg)
        s.barrier.wait()
        if self.rank == 0 and any(s.inbox.values()):  # every message posted was received
            raise RuntimeError("unmatched messages left in the mailbox")
        s.barrier.wait()

    def allreduce(self, t, op="sum"):
        s = self._s
        s.slots[self.rank] = t.detach().clone()
        s.barrier.wait()
        parts = [s.slots[r] for r in range(self.size)]  # rank order: every rank gets the same result
        out = parts[0]
        for p in parts[1:]:
            out = {"sum": torch.add, "max": torch.maximum, "min": torch.minimum}[op](out, p)
        s.barrier.wait()
        t.copy_(out)
        return t


def run_ranks(size, fn, *args):
    """``fn(rank, comm, *args)`` on ``size`` threads; returns the results by rank and the exceptions by rank. Once a
    rank has raised, the barrier is broken (after a grace period, so ranks leaving a collective that completed are
    not caught by it) and the others stop at their next collective (``BrokenBarrierError``)."""
    shared = _Shared(size)
    results, errors = {}, {}

    def main(rank):
        try:
            results[rank] = fn(rank, ThreadComm(rank, shared), *args)
        except BaseException as exc:  # noqa: BLE001 - returned to the caller
            errors[rank] = exc

    threads = [threading.Thread(target=main, args=(r,), daemon=True) for r in range(size)]
    for t in threads:
        t.start()
    start, failed = time.monotonic(), None
    while any(t.is_alive() for t in threads):
        for t in threads:
            t.join(0.02)
        if errors and failed is None:
            failed = time.monotonic()
        if failed is not None and time.monotonic() - failed > 0.5:
            shared.barrier.abort()
        assert time.monotonic() - start < 120, "a rank hung"
    return results, errors


def run_ok(size, fn, *args):
    """:func:`run_ranks` that re-raises the first rank's own failure (not the broken barriers it caused)."""
    results, errors = run_ranks(size, fn, *args)
    real = [e for e in errors.values() if not isinstance(e, threading.BrokenBarrierError)]
    if real or errors:
        raise (real or list(errors.values()))[0]
    return [results[r] for r in range(size)]
