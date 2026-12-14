"""Shared-memory halo between the CPU ranks of one node (#577).

On the CPU, :class:`~turbomace.domain_decomposition.driver.DomainSystem` runs one process per domain, typically one
per socket, and the engine's halo callback moves the packed rows of each layer to the neighbours. Through gloo that
costs a TCP round trip over loopback per message and copies through the kernel: 5-10% of a call on a two-socket node.
When every rank of the group is on one node, :class:`ShmHalo` moves the rows through shared memory instead:

- **Outbox per rank.** Each rank maps one file in ``/dev/shm`` (``64`` bytes of header, then two buffers of
  ``cap`` bytes) and every peer's. A rank copies the segments its peers need into its own outbox, at the same
  offsets as in the engine's buffer, then publishes the exchange's sequence number in its header. A receiver waits
  for the numbers of its neighbours and copies its segments straight out of their outboxes. One copy on each side,
  and both run on the rank's own threads (``torch`` copies), with no kernel or socket in between.
- **Two buffers, no acknowledgement.** Exchange ``n`` uses buffer ``n % 2``. A rank writes buffer ``n % 2`` again
  only at exchange ``n + 2``, after it has seen every neighbour publish ``n + 1``, which each does only after it has
  finished reading exchange ``n``. So the sequence numbers alone order the reuse.
- **Pairing as in** :meth:`Comm.exchange`: between two ranks, the ``k``-th non-empty segment one sends is the
  ``k``-th non-empty segment the other receives (direction order). It is checked once per build, sizes included.
- **Ordering.** The data copies finish (the parallel region's barrier) before the header store, and loads are not
  reordered with older loads on x86-64 (TSO). On other architectures the transport is off.
- **Lifetime.** Each file is unlinked as soon as every rank has mapped it, so nothing is left in ``/dev/shm``
  after the run, even after a crash.

``TM_DD_SHM=0`` keeps gloo. The transport is also off when the ranks span more than one node, when ``/dev/shm`` is
missing, or with one rank.
"""

from __future__ import annotations

import mmap
import os
import platform
import socket
import time
import uuid
from typing import List, Optional, Sequence, Tuple

import numpy as np

_HEADER = 64  # bytes before the two buffers: the published sequence number (int64) at offset 0
_SHM_DIR = "/dev/shm"


def _host_id() -> str:
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            boot = f.read().strip()
    except OSError:
        boot = ""
    return f"{socket.gethostname()}/{boot}"


def shm_wanted() -> bool:
    """Whether this process may use the shared-memory halo (``TM_DD_SHM``, the architecture, ``/dev/shm``)."""
    if os.environ.get("TM_DD_SHM", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False  # the ordering argument relies on x86-64 TSO
    return os.path.isdir(_SHM_DIR) and os.access(_SHM_DIR, os.W_OK)


class _Map:
    """One mapped outbox file: ``seq`` (int64 view of the header) and the two data buffers as bytes."""

    def __init__(self, path: str, size: int, create: bool):
        flags = os.O_RDWR | (os.O_CREAT | os.O_EXCL if create else 0)
        fd = os.open(path, flags, 0o600)
        try:
            if create:
                os.ftruncate(fd, size)
            self.mm = mmap.mmap(fd, size)
        finally:
            os.close(fd)
        self.seq = np.frombuffer(self.mm, dtype=np.int64, count=1, offset=0)
        self.size = size

    def data(self, parity: int, cap: int) -> np.ndarray:
        return np.frombuffer(self.mm, dtype=np.uint8, count=cap, offset=_HEADER + parity * cap)

    def close(self):
        self.seq = None
        try:
            self.mm.close()
        except BufferError:  # a view still exported: the mapping goes with the last reference
            pass


class ShmHalo:
    """Shared-memory transport for the CPU halo callback of one :class:`DomainSystem` (collective set-up)."""

    def __init__(self, comm):
        import torch.distributed as dist

        self.comm = comm
        self.rank, self.size = comm.rank, comm.size
        self.on = False
        self.cap = 0
        self.gen = 0
        self.n = 0  # exchanges done (the next one publishes n + 1)
        self.maps: List[Optional[_Map]] = []
        self.wait_s = 0.0  # spent waiting for neighbours to publish
        self.copy_s = 0.0  # spent copying into the outbox and out of the neighbours'
        info = [None] * self.size
        mine = (_host_id(), shm_wanted(), uuid.uuid4().hex[:12] if self.rank == 0 else None)
        dist.all_gather_object(info, mine, group=comm.group)
        self.key = f"{os.getuid()}-{info[0][2]}"
        self.on = self.size > 1 and len({h for h, _, _ in info}) == 1 and all(w for _, w, _ in info)

    # ------------------------------------------------------------------ set-up (each build)
    def setup(self, send_off: Sequence[int], send_rank: Sequence[int], recv_off: Sequence[int],
              recv_rank: Sequence[int], max_row_bytes: int) -> bool:
        """Pair this rank's segments with its peers' and size the outboxes (collective). ``max_row_bytes``: the
        widest message row (columns x element size) any exchange will use. Returns whether the transport is on."""
        import torch.distributed as dist

        if not self.on:
            return False
        nd = len(send_rank)
        so, ro = [int(x) for x in send_off], [int(x) for x in recv_off]
        rows = max(so[-1], ro[-1], 1)
        meta = (so, [int(r) for r in send_rank], ro, [int(r) for r in recv_rank], int(rows * max_row_bytes))
        allm = [None] * self.size
        dist.all_gather_object(allm, meta, group=self.comm.group)
        me = self.rank

        def runs(off, ranks):  # remote segments of one buffer as merged row ranges [a, b)
            out = []
            for d in range(nd):
                if ranks[d] != me and off[d + 1] > off[d]:
                    if out and out[-1][1] == off[d]:
                        out[-1][1] = off[d + 1]
                    else:
                        out.append([off[d], off[d + 1]])
            return [tuple(x) for x in out]

        def reads(my_off, my_ranks, peer_index):
            """My receive segments from each peer, paired in order with that peer's sends to me:
            (my row offset, peer, peer row offset, rows). ``peer_index`` picks the peer's offsets and ranks."""
            out = []
            for p in sorted({int(r) for r in my_ranks if r != me}):
                mine_seg = [(my_off[d], my_off[d + 1] - my_off[d]) for d in range(nd)
                            if my_ranks[d] == p and my_off[d + 1] > my_off[d]]
                p_off, p_ranks = peer_index(allm[p])
                theirs = [(p_off[d], p_off[d + 1] - p_off[d]) for d in range(nd)
                          if p_ranks[d] == me and p_off[d + 1] > p_off[d]]
                if [n for _, n in mine_seg] != [n for _, n in theirs]:
                    raise RuntimeError(f"shared-memory halo: rank {me} and rank {p} disagree on their segments "
                                       f"({[n for _, n in mine_seg]} against {[n for _, n in theirs]})")
                out += [(a, p, b, n) for (a, n), (b, _) in zip(mine_seg, theirs)]
            return out

        # kind 0: I send owned rows (send_off) to send_rank; I receive ghost rows (recv_off) from recv_rank, out of
        # each peer's outbox at its send_off. kind 1: the reverse (ghost gradients out, owned additions in).
        self.out_runs = (runs(so, meta[1]), runs(ro, meta[3]))
        self.in_reads = (reads(ro, meta[3], lambda m: (m[0], m[1])), reads(so, meta[1], lambda m: (m[2], m[3])))
        # a rank's segments to itself, as Comm.exchange pairs them: direction d's send with direction d's receive
        self.self_pairs = ([(so[d], so[d + 1], ro[d]) for d in range(nd) if meta[1][d] == me and so[d + 1] > so[d]],
                           [(ro[d], ro[d + 1], so[d]) for d in range(nd) if meta[3][d] == me and ro[d + 1] > ro[d]])
        nb = {int(r) for r in list(send_rank) + list(recv_rank) if r != me}
        self.neighbours = sorted(p for p in nb if any(
            (meta[1][d] == p and so[d + 1] > so[d]) or (meta[3][d] == p and ro[d + 1] > ro[d]) for d in range(nd)))
        need = max(m[4] for m in allm)
        if need > self.cap:  # (every rank sees the same need: grow together)
            self._remap(need)
        return True

    def _remap(self, cap: int):
        import torch.distributed as dist

        cap = (cap + 63) // 64 * 64
        old = self.maps
        self.gen += 1
        path = lambda r: f"{_SHM_DIR}/turbomace-dd-{self.key}-g{self.gen}-r{r}"  # noqa: E731
        size = _HEADER + 2 * cap
        maps: List[Optional[_Map]] = [None] * self.size
        maps[self.rank] = _Map(path(self.rank), size, create=True)
        maps[self.rank].seq[0] = self.n  # sequence numbers carry over: every rank has done the same exchanges
        try:
            dist.barrier(group=self.comm.group)
            for r in range(self.size):
                if r != self.rank:
                    maps[r] = _Map(path(r), size, create=False)
            dist.barrier(group=self.comm.group)
        finally:
            try:
                os.unlink(path(self.rank))  # every rank has it mapped (or failed): nothing stays in /dev/shm
            except OSError:
                pass
        for m in old:
            if m is not None:
                m.close()
        self.maps, self.cap = maps, cap

    def close(self):
        for m in self.maps:
            if m is not None:
                m.close()
        self.maps, self.cap = [], 0

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ one exchange (the engine's callback)
    def exchange(self, kind: int, cols: int, send: np.ndarray, recv: np.ndarray, timeout_s: float = 600.0):
        import torch

        t0 = time.perf_counter()
        n = self.n + 1
        par = n & 1
        snd, rcv = torch.from_numpy(send), torch.from_numpy(recv)
        mine = self.maps[self.rank]
        out = torch.from_numpy(mine.data(par, self.cap).view(send.dtype))
        for a, b in self.out_runs[kind]:
            out[a * cols:b * cols].copy_(snd[a * cols:b * cols])
        for a, b, c in self.self_pairs[kind]:  # segments to this rank itself
            rcv[c * cols:(c + b - a) * cols].copy_(snd[a * cols:b * cols])
        mine.seq[0] = n  # publish (after the copies' parallel region has joined)
        t1 = time.perf_counter()
        deadline = None
        for p in self.neighbours:
            seq = self.maps[p].seq
            k = 0
            while seq[0] < n:
                k += 1
                if k & 0xFFFF == 0:
                    now = time.monotonic()
                    if deadline is None:
                        deadline = now + timeout_s
                    elif now > deadline:
                        raise TimeoutError(f"shared-memory halo: rank {p} did not publish exchange {n} in "
                                           f"{timeout_s:.0f} s (rank {self.rank})")
        t2 = time.perf_counter()
        views = {}
        for a, p, b, rows in self.in_reads[kind]:
            v = views.get(p)
            if v is None:
                v = views[p] = torch.from_numpy(self.maps[p].data(par, self.cap).view(send.dtype))
            rcv[a * cols:(a + rows) * cols].copy_(v[b * cols:(b + rows) * cols])
        self.n = n
        t3 = time.perf_counter()
        self.wait_s += t2 - t1
        self.copy_s += (t1 - t0) + (t3 - t2)


__all__ = ["ShmHalo", "shm_wanted"]
