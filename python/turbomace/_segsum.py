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
the same every run. A multi-column value ``(N, k...)`` of more than ``_DIRECT_ROWS`` rows is transposed to ``k``
runs of ``N`` and reduced as ``k * n`` segments of one flat array, so every column of every group is one segment
reduced by a thread block. Nothing synchronises with the host, so the sums can be captured into CUDA graphs
(:mod:`turbomace._graphed`). A group's sum depends only on its own rows, in their original order. On the CPU
``index_add_`` is sequential and deterministic already and is kept, so CPU results are unchanged bit for bit; integer
values also keep ``index_add_`` (integer atomics are exact).

``TM_DET_SUM=0`` restores ``index_add_`` on CUDA (atomics, not reproducible; A/B only).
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


class Segments:
    """Plan for the sums of rows into ``n`` groups, row ``r`` going to group ``index[r]`` (int64, on the rows'
    device). ``sorted=True`` promises that ``index`` is non-decreasing (no argsort). A ready plan is ``offsets``
    (``n + 1`` non-decreasing offsets into the rows in group order, on the device) with ``perm`` (the rows in group
    order, or ``None`` when ``index`` is sorted); :meth:`from_host` makes one from a host copy of the index. Build a
    plan once per index and reuse it: on CUDA a plan from a device index costs a sort and a search."""

    __slots__ = ("index", "n", "perm", "offsets", "_flat")

    def __init__(self, index: torch.Tensor, n: int, *, sorted: bool = False, offsets: torch.Tensor = None,
                 perm: torch.Tensor = None):
        self.index, self.n = index, int(n)
        self.perm = self.offsets = None
        self._flat = {}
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
        """Whether floating-point sums take the fixed-order path (CUDA) instead of ``index_add_``."""
        return self.offsets is not None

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
        if self.offsets is None or not values.is_floating_point():
            return values.new_zeros(shape).index_add_(0, self.index, values)
        N = values.shape[0]
        if N == 0 or self.n == 0 or values[0].numel() == 0:
            return values.new_zeros(shape)
        v = values if self.perm is None else values.index_select(0, self.perm)
        if values.dim() == 1 or N <= _DIRECT_ROWS:
            return torch.segment_reduce(v, "sum", offsets=self.offsets, axis=0, unsafe=True)
        k = values[0].numel()
        flat = v.reshape(N, k).t().contiguous().view(-1)
        out = torch.segment_reduce(flat, "sum", offsets=self._flat_offsets(N, k), axis=0, unsafe=True)
        return out.view(k, self.n).t().reshape(shape)

    def add_(self, out: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """``out.index_add_(0, index, values)``, deterministic on CUDA (``out += sum``; ``out`` has ``n`` rows)."""
        if self.offsets is None or not values.is_floating_point():
            return out.index_add_(0, self.index, values)
        return out.add_(self.sum(values))


def segment_sum(values: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    """Per-group sums ``(n, ...)`` of ``values`` with a one-off :class:`Segments` plan."""
    return Segments(index, n).sum(values)


def index_add_(out: torch.Tensor, index: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Deterministic ``out.index_add_(0, index, values)`` with a one-off plan (the CPU keeps ``index_add_``)."""
    if not (_ENABLED and index.is_cuda):
        return out.index_add_(0, index, values)
    return Segments(index, out.shape[0]).add_(out, values)
