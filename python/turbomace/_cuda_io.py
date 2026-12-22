"""Packed host <-> device transfers of the host-array CUDA calls (``TurboMACE.compute``, ``compute_graph`` and the
ASE calculator).

A call used to copy every input array (positions, cell, species, system, edge arrays) with its own pageable
``torch.as_tensor`` and read every output with its own synchronising ``.cpu()``: 6-8 transfers in and 3-4 out per call,
each 10-40 us of host time at small N. :class:`CudaIO` packs all inputs into one page-locked staging buffer (one
host-to-device copy), keeps the outputs in one device buffer that is read back with one copy, and holds both buffers
between calls so their addresses are stable (the engine's static-IO graph replay needs that).

The buffers belong to one model and are reused by every call, so a model is not safe to call from several threads at
once (it never was: the engine owns one workspace). ``TM_PACKED_IO=0`` restores the per-array transfers (A/B).
"""

from __future__ import annotations

import os

import numpy as np

from ._env import env_get

_ALIGN = 16


def enabled() -> bool:
    v = env_get("TM_PACKED_IO")  # (per call: the fast reader, #746)
    return v is None or v.strip() != "0"


def _views_cached() -> bool:
    return os.environ.get("TM_IO_VIEWS", "") != "0"


def _round(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


class CudaIO:
    """Page-locked staging, persistent device buffers and the packed copies for one CUDA model."""

    def __init__(self, device):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self._in_host = self._in_dev = self._out_host = self._out_dev = None
        self._in_np = self._out_np = None
        self._ev = None  # recorded after each host-to-device copy: the staging buffer is rewritten only after it
        # the views of the last layout. Consecutive calls on structures of one size (an ASE run, a loop over
        # compute()) ask for the same dtypes and shapes, and making the views again was most of the host time of
        # stage() and outputs() (about 15 small tensor operations per call). TM_IO_VIEWS=0 makes them every call (A/B).
        self._stage_key = self._stage_views = None
        self._out_key = self._out_views = None
        self._fetch_n = self._fetch_slices = None

    # ---- inputs ----------------------------------------------------------------------------------------------------

    def _grow_in(self, nbytes: int) -> None:
        torch = self.torch
        if self._in_dev is None or self._in_dev.numel() < nbytes:
            cap = _round(max(nbytes + nbytes // 4, 4096))
            # Keep the previous slots and all their views together if growth fails.
            host = torch.empty(cap, dtype=torch.uint8, pin_memory=True)
            dev = torch.empty(cap, dtype=torch.uint8, device=self.device)
            self._in_host, self._in_np, self._in_dev = host, host.numpy(), dev
            self._stage_key = self._stage_views = None  # (views of the old buffers)

    def stage(self, arrays, stream=None, cached=None):
        """Copy host arrays to the device in one transfer; return one device tensor per array (same dtype and shape).

        ``arrays`` is a sequence of NumPy arrays (``None`` entries give ``None``). The tensors are views of one
        persistent buffer that the next call overwrites: use them within the call. ``stream`` is the current stream
        of the device and ``cached`` the value of ``_views_cached()``, when the caller has them already.
        """
        torch = self.torch
        key = tuple(None if a is None else (a.dtype, a.shape) for a in arrays)
        if key == self._stage_key and (_views_cached() if cached is None else cached):
            # the last call's layout: its views (same buffers, same bytes)
            host_views, src, dst, out = self._stage_views
            self._ev.synchronize()
            for a, h in zip(arrays, host_views):
                if h is not None:
                    h[...] = a
            dst.copy_(src, non_blocking=True)
            self._ev.record(torch.cuda.current_stream(self.device) if stream is None else stream)
            return list(out)
        offs, pos = [], 0
        for a in arrays:
            offs.append(pos)
            if a is not None:
                pos += _round(a.nbytes)
        if self._ev is not None:
            self._ev.synchronize()
        self._grow_in(max(pos, 1))
        host = self._in_np
        host_views = []
        for a, o in zip(arrays, offs):
            if a is not None and a.nbytes:
                h = host[o:o + a.nbytes].view(a.dtype).reshape(a.shape)
                h[...] = a
                host_views.append(h)
            else:
                host_views.append(None)
        src, dst = self._in_host[:pos], self._in_dev[:pos]
        dst.copy_(src, non_blocking=True)
        if self._ev is None:
            self._ev = torch.cuda.Event()
        # A caller may have switched devices since this model's previous upload.
        self._ev.record(torch.cuda.current_stream(self.device) if stream is None else stream)
        out = []
        for a, o in zip(arrays, offs):
            if a is None:
                out.append(None)
                continue
            n = a.nbytes
            out.append(self._in_dev[o:o + n].view(self._tdtype(a.dtype)).view(a.shape))
        self._stage_key, self._stage_views = key, (host_views, src, dst, out)
        return list(out)

    def slots(self, arrays):
        """Pinned host views of the staging buffer for the given ``(shape, dtype)`` entries, for an engine call that
        copies them itself (``compute_io``): ``(host views, device tensors, host address, device address, bytes)``.
        The views share the buffer that :meth:`stage` fills, so they are valid until the next :meth:`stage` or
        :meth:`slots` (which may grow it); nothing is copied here."""
        torch = self.torch
        offs, pos = [], 0
        for shape, dt in arrays:
            offs.append(pos)
            pos += _round(int(np.prod(shape)) * np.dtype(dt).itemsize)
        if self._ev is not None:
            self._ev.synchronize()  # (a stage() copy still reading the buffer)
        self._grow_in(max(pos, 1))
        host, dev = [], []
        for (shape, dt), o in zip(arrays, offs):
            n = int(np.prod(shape)) * np.dtype(dt).itemsize
            host.append(self._in_np[o:o + n].view(dt).reshape(shape))
            dev.append(self._in_dev[o:o + n].view(self._tdtype(dt)).view(shape))
        return host, dev, self._in_host.data_ptr(), self._in_dev.data_ptr(), pos

    def out_slots(self):
        """The layout of the last :meth:`outputs` as pinned host views ``{name: ndarray}`` (read them after the engine's
        copy back, see :meth:`slots`), with the host and device addresses and the bytes to copy."""
        hv = {k: self._out_np[o:o + c].reshape(shape) for k, (o, c, shape) in self._layout.items()}
        return hv, self._out_host.data_ptr(), self._out_dev.data_ptr(), 8 * self._total

    def _tdtype(self, dt):
        torch = self.torch
        return {np.dtype(np.float64): torch.float64, np.dtype(np.float32): torch.float32,
                np.dtype(np.int32): torch.int32, np.dtype(np.int64): torch.int64,
                np.dtype(np.bool_): torch.bool, np.dtype(np.uint8): torch.uint8}[np.dtype(dt)]

    # ---- outputs ---------------------------------------------------------------------------------------------------

    def outputs(self, N: int, S: int, forces: bool, virial: bool, node_energy: bool = False, cached=None):
        """Device views ``(energy (S,), forces (N, 3) or None, virial (S, 3, 3) or None)`` of the persistent output
        buffer, plus the element count that :meth:`fetch` reads back."""
        torch = self.torch
        key = (N, S, forces, virial, node_energy)
        if key == self._out_key and (_views_cached() if cached is None else cached):
            return dict(self._out_views)
        parts = [("e", S, (S,))]
        if forces:
            parts.append(("f", 3 * N, (N, 3)))
        if virial:
            parts.append(("w", 9 * S, (S, 3, 3)))
        if node_energy:
            parts.append(("n", N, (N,)))
        total = sum(_round(8 * n) // 8 for _, n, _ in parts)
        # Build a complete replacement before publishing either buffer. A
        # retry of the previous layout may still use its cached copy slices.
        dev = self._out_dev
        grow = dev is None or dev.numel() < total
        if grow:
            cap = max(total + total // 4, 512)
            host = torch.empty(cap, dtype=torch.float64, pin_memory=True)
            dev = torch.empty(cap, dtype=torch.float64, device=self.device)
        views, off, layout = {}, 0, {}
        for name, n, shape in parts:
            views[name] = dev[off:off + n].view(shape)
            layout[name] = (off, n, shape)
            off += _round(8 * n) // 8
        if grow:
            self._out_host, self._out_np, self._out_dev = host, host.numpy(), dev
            self._fetch_n = self._fetch_slices = None
        self._layout, self._total = layout, off
        self._out_key, self._out_views = key, views
        return dict(views)

    def fetch(self, stream=None, cached=None):
        """One device-to-host copy of the outputs of the last :meth:`outputs`; returns ``{name: ndarray}`` (copies).
        ``stream`` and ``cached`` as in :meth:`stage`."""
        torch = self.torch
        n = self._total
        if n != self._fetch_n or not (_views_cached() if cached is None else cached):
            self._fetch_n, self._fetch_slices = n, (self._out_host[:n], self._out_dev[:n])
        dst, src = self._fetch_slices
        # A callback between launch and collection can change the current
        # stream. Enqueue the copy on the stream that produced the data.
        current = torch.cuda.current_stream(self.device)
        if stream is None or stream == current:
            dst.copy_(src, non_blocking=True)
            current.synchronize()
        else:
            with torch.cuda.stream(stream):
                dst.copy_(src, non_blocking=True)
            stream.synchronize()
        return {k: self._out_np[o:o + c].reshape(shape).copy() for k, (o, c, shape) in self._layout.items()}


class GraphIndexCache:
    """The index arrays (species, system, sender, receiver) of the last ``compute_graph`` graph with a non-negative
    version, kept on the device so that later calls of that version copy only the positions and shifts.

    A non-negative ``Graph.version`` promises unchanged topology, species and systems (the engine reuses its graph
    metadata on the same promise), so the key is the version with the atom, edge and system counts; positions and
    Cartesian shifts are read every call and never cached. One entry: any other key, a negative version or a failed
    call drops it (its device memory with it).
    """

    def __init__(self):
        self.key = self.arrays = None

    @staticmethod
    def make_key(version, n_atoms: int, n_edges: int, n_systems: int):
        """The cache key of a graph, or ``None`` for a negative version (rebuilt every call: nothing to keep)."""
        version = int(version)
        return None if version < 0 else (version, int(n_atoms), int(n_edges), int(n_systems))

    def get(self, key):
        """The arrays stored under ``key``, or ``None`` (and the entry is dropped) when they are not."""
        if key is not None and key == self.key:
            return self.arrays
        self.clear()
        return None

    def put(self, key, arrays) -> None:
        """Keep ``arrays`` (own allocations, not views of a staging buffer) for ``key``; a ``None`` key keeps
        nothing."""
        if key is None:
            self.clear()
        else:
            self.key, self.arrays = key, tuple(arrays)

    def clear(self) -> None:
        self.key = self.arrays = None
