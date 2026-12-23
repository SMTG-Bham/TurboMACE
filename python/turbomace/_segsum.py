"""Deterministic per-group sums for the batched drivers (an ``index_add_`` that gives the same bits every run).

On CUDA, ``index_add_`` (like ``scatter_add_`` and ``index_put_(accumulate=True)``) accumulates with floating-point
atomics, whose order changes from run to run, so a per-system sum differs in its last bits between identical runs.
The optimisers and integrators feed these sums back every step, and over hundreds of steps two identical batched
relaxations drifted to different minima (MACE-OMAT-0, 256 structures, L-BFGS with ExpCell: 100-150 final energies
differed, by up to 1842 eV in a collapsing structure) and MD trajectories diverged.

:class:`Segments` is a plan for summing rows into ``n`` groups given each row's group: on CUDA the rows are put in
group order (a stable argsort of the index once per plan, on the host when the caller has a host copy
(:meth:`Segments.from_host`); none when the index is sorted) and every group is reduced by ``torch.segment_reduce``
over its contiguous run of rows, which uses no atomics, so the order of the additions is fixed and the result is
the same every run. A multi-column value ``(N, k...)`` of more than ``_DIRECT_ROWS`` rows, or with more than
``_DIRECT_GROUP`` rows per group, is transposed to ``k``
runs of ``N`` and reduced as ``k * n`` segments of one flat array, so every column of every group is one segment
reduced by a thread block. Nothing synchronises with the host, so the sums can be captured into CUDA graphs
(:mod:`turbomace._graphed`). A group's sum depends only on its own rows, in their original order. On the CPU
``index_add_`` is sequential and deterministic already and is kept, so CPU results are unchanged bit for bit; integer
values also keep ``index_add_`` (integer atomics are exact).

On ``mps`` (the float32 state of Metal models) there is no ``segment_reduce``, and ``index_add_`` both uses
atomics and is slow. The plan is then
two gathers and two ``sum`` reductions over a padded layout (:func:`_mps_plan`): each group's rows, in their order, are
cut into chunks of ``C`` rows, every chunk is summed, and every group sums its chunks; a padding index points at an
appended zero row. Gathers and reductions over a dimension have a fixed order, so the sums repeat bit for bit.

``TM_DET_SUM=0`` restores ``index_add_`` on CUDA and mps (atomics, not reproducible; A/B only).
"""

from __future__ import annotations

import os

import numpy as np
import torch

_ENABLED = not os.environ.get("TM_DET_SUM", "").strip().startswith("0")
# Multi-column values up to this many rows go to segment_reduce directly (one thread per group and column, looping
# over the group's rows: no transpose, the cheapest launch); larger ones are transposed, so long groups are reduced
# by thread blocks instead of single threads (1M rows x 9 columns in one group: 207 ms direct, 0.84 ms transposed).
_DIRECT_ROWS = 32768
# and up to this many rows per group on average: 5000 rows x 3 columns in one group take 230 us direct, 15 us transposed
# (B200).
_DIRECT_GROUP = 1280


class Segments:
    """Plan for the sums of rows into ``n`` groups, row ``r`` going to group ``index[r]`` (int64, on the rows'
    device). ``sorted=True`` promises that ``index`` is non-decreasing (no argsort). A ready plan is ``offsets``
    (``n + 1`` non-decreasing offsets into the rows in group order, on the device) with ``perm`` (the rows in group
    order, or ``None`` when ``index`` is sorted); :meth:`from_host` makes one from a host copy of the index. Build a
    plan once per index and reuse it: on CUDA a plan from a device index costs a sort and a search."""

    __slots__ = ("index", "n", "perm", "offsets", "_flat", "_gather")

    def __init__(self, index: torch.Tensor, n: int, *, sorted: bool = False, offsets: torch.Tensor = None,
                 perm: torch.Tensor = None):
        self.index, self.n = index, int(n)
        self.perm = self.offsets = self._gather = None
        self._flat = {}
        if _ENABLED and index.device.type == "mps":  # one host copy of the index (or the counts) per plan
            if offsets is not None and perm is None:
                counts = np.diff(offsets.cpu().numpy().astype(np.int64))
                self._gather = _mps_plan(None, counts, self.n, index.device)
            else:
                h = index.cpu().numpy().astype(np.int64)
                if perm is not None:
                    h = h[perm.cpu().numpy()]
                self._gather = _mps_plan(None if sorted or perm is not None else h, np.bincount(h, minlength=self.n)
                                         if h.size else np.zeros(self.n, dtype=np.int64), self.n, index.device,
                                         None if perm is None else perm.cpu().numpy())
            return
        if not (_ENABLED and index.is_cuda):
            return
        if offsets is not None:  # a ready plan: rows perm (None: already in group order) and group offsets
            self.perm = perm
        else:
            idx = index
            if not sorted:
                self.perm = torch.argsort(index, stable=True)
                idx = index.index_select(0, self.perm)
            offsets = torch.searchsorted(idx, torch.arange(self.n + 1, dtype=idx.dtype, device=idx.device))
        self.offsets = offsets.to(torch.int64)

    @classmethod
    def from_host(cls, index: torch.Tensor, host_index, n: int) -> "Segments":
        """The plan of ``index`` from a host (NumPy) copy of it: sorted and searched on the host, so the device
        does no sort (the drivers build their row indices on the host)."""
        if _ENABLED and index.device.type == "mps":
            plan = cls.__new__(cls)
            plan.index, plan.n, plan.perm, plan.offsets, plan._flat = index, int(n), None, None, {}
            h = np.asarray(host_index, dtype=np.int64)
            plan._gather = _mps_plan(h, np.bincount(h, minlength=int(n)) if h.size else np.zeros(int(n), np.int64),
                                     int(n), index.device)
            return plan
        if not (_ENABLED and index.is_cuda):
            return cls(index, n)
        h = np.asarray(host_index, dtype=np.int64)
        perm = None
        if h.size > 1 and not bool((h[1:] >= h[:-1]).all()):
            p = np.argsort(h, kind="stable")
            h, perm = h[p], torch.from_numpy(p).to(index.device)
        offsets = torch.from_numpy(np.searchsorted(h, np.arange(n + 1)).astype(np.int64)).to(index.device)
        return cls(index, n, offsets=offsets, perm=perm)

    @property
    def deterministic(self) -> bool:
        """Whether floating-point sums take the fixed-order path (CUDA, mps) instead of ``index_add_``."""
        return self.offsets is not None or self._gather is not None

    def _flat_offsets(self, N, k):
        key = (N, k)
        o = self._flat.get(key)
        if o is None:
            dev = self.offsets.device
            o = (torch.arange(k, dtype=torch.int64, device=dev)[:, None] * N + self.offsets[None, :-1]).reshape(-1)
            o = torch.cat([o, o.new_full((1,), k * N)])
            if not torch.cuda.is_current_stream_capturing():  # a capture's tensors stay with its graph
                self._flat[key] = o
        return o

    def sum(self, values: torch.Tensor) -> torch.Tensor:
        """Per-group sums ``(n, ...)`` of the rows of ``values`` ``(N, ...)`` (zero for an empty group)."""
        shape = (self.n,) + tuple(values.shape[1:])
        if self._gather is not None:
            return _mps_sum(self._gather, values, shape)
        if self.offsets is None or not values.is_floating_point():
            return values.new_zeros(shape).index_add_(0, self.index, values)
        N = values.shape[0]
        if N == 0 or self.n == 0 or values[0].numel() == 0:
            return values.new_zeros(shape)
        v = values if self.perm is None else values.index_select(0, self.perm)
        if values.dim() == 1 or N <= min(_DIRECT_ROWS, _DIRECT_GROUP * self.n):
            return torch.segment_reduce(v, "sum", offsets=self.offsets, axis=0, unsafe=True)
        k = values[0].numel()
        flat = v.reshape(N, k).t().contiguous().view(-1)
        out = torch.segment_reduce(flat, "sum", offsets=self._flat_offsets(N, k), axis=0, unsafe=True)
        return out.view(k, self.n).t().reshape(shape)

    def sum_columns(self, values: torch.Tensor) -> torch.Tensor:
        """``sum(values.t()).t()`` for ``values`` ``(k, N)`` with one column per line: ``(k, n)``. Every column of every
        group is one segment, so a few long groups cost no more than many short ones."""
        k, N = values.shape
        if self._gather is not None or self.offsets is None or N == 0 or self.n == 0 or k == 0:
            return self.sum(values.t()).t()
        v = values if self.perm is None else values.index_select(1, self.perm)
        return torch.segment_reduce(v.reshape(-1), "sum", offsets=self._flat_offsets(N, k), axis=0,
                                    unsafe=True).view(k, self.n)

    def add_(self, out: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """``out.index_add_(0, index, values)``, deterministic on CUDA (``out += sum``; ``out`` has ``n`` rows)."""
        if self._gather is not None:
            return out.add_(self.sum(values))
        if self.offsets is None or not values.is_floating_point():
            return out.index_add_(0, self.index, values)
        return out.add_(self.sum(values))


def _mps_plan(host_index, counts, n, device, perm=None):
    """Gather plan of :class:`Segments` on mps: ``(g1, g2, n_rows)``. Rows in group order (``host_index`` unsorted:
    a stable argsort; ``perm`` given: those rows; else already in order) are cut, group by group, into chunks of ``C``
    rows; ``g1`` ``(chunks, C)`` holds each chunk's rows, ``g2`` ``(n, M)`` each group's chunks, both padded with the
    index of an appended zero row. ``C`` (a power of two) minimises the padded size ``chunks * C + n * M``.
    ``(None, None, N)`` when every row is in one group (a plain ``sum``)."""
    counts = np.asarray(counts, dtype=np.int64)
    N = int(counts.sum())
    h = host_index
    if perm is None and h is not None and h.size > 1 and not bool((h[1:] >= h[:-1]).all()):
        perm = np.argsort(h, kind="stable")
    if n == 1 and perm is None:
        return None, None, N
    best = None
    for C in (1 << k for k in range(11)):
        per = -(-counts // C)
        size = int(per.sum()) * C + n * int(per.max(initial=0))
        if best is None or size < best[0]:
            best = (size, C, per)
    _, C, per = best
    n_chunks, M = int(per.sum()), int(per.max(initial=0))
    rows = np.arange(N, dtype=np.int64) if perm is None else np.asarray(perm, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]) if n else np.zeros(0, np.int64)
    # chunk q of group s covers rows starts[s] + q C ... + min(C, counts[s] - q C)
    grp = np.repeat(np.arange(n), per)
    q = np.arange(n_chunks) - np.repeat(np.cumsum(per) - per, per)
    lo = starts[grp] + q * C
    hi = np.minimum(lo + C, starts[grp] + counts[grp])
    col = np.arange(C)[None, :]
    pos = lo[:, None] + col
    g1 = np.where(pos < hi[:, None], rows[np.minimum(pos, max(N - 1, 0))] if N else N, N)
    cid = (np.cumsum(per) - per)[:, None] + np.arange(M)[None, :]
    g2 = np.where(np.arange(M)[None, :] < per[:, None], cid, n_chunks)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.int64)).to(device)  # noqa: E731
    return t(g1), t(g2), N


def _mps_sum(plan, values, shape):
    """Per-group sums of ``values`` with an mps gather plan (:func:`_mps_plan`)."""
    g1, g2, N = plan
    tail = tuple(values.shape[1:])
    if values.shape[0] != N:
        raise ValueError(f"Segments: {values.shape[0]} rows for a plan of {N}")
    if g1 is None:
        return values.sum(0, keepdim=True)
    if g2.shape[1] == 0:
        return values.new_zeros(shape)
    pad = torch.cat([values, values.new_zeros((1,) + tail)])
    c = pad[g1].sum(1)
    c = torch.cat([c, c.new_zeros((1,) + tail)])
    return c[g2].sum(1)


def segment_sum(values: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    """Per-group sums ``(n, ...)`` of ``values`` with a one-off :class:`Segments` plan."""
    return Segments(index, n).sum(values)


def index_add_(out: torch.Tensor, index: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Deterministic ``out.index_add_(0, index, values)`` with a one-off plan (the CPU keeps ``index_add_``)."""
    if not (_ENABLED and (index.is_cuda or index.device.type == "mps")):
        return out.index_add_(0, index, values)
    return Segments(index, out.shape[0]).add_(out, values)
