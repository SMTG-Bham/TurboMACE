"""CUDA-graph replay of small pure tensor functions (W4).

The batched drivers' per-step device work is many tiny kernels (the relaxation L-BFGS step with 20 stored pairs
is about 400 launches), so a step can be bound by the host's kernel launches, not by the GPU.
:func:`graphed` wraps a pure function of tensors: the first call with a given signature (shapes, strides, dtypes,
device and the non-tensor arguments) runs it and also captures it into a CUDA graph; later calls with that signature
copy the inputs into the graph's buffers, replay it and return copies of its outputs. The kernels are the same, so the
results are the same bit for bit; only the launch cost changes. CPU tensors, tensors that need gradients and calls
made while a stream is being captured run the function directly. ``TM_PY_GRAPH=0`` turns the replay off (A/B).

Callers whose shapes change often (the relaxation driver's batch after every refill) pad their arguments to
:func:`bucket` sizes with :func:`pad0` (rows that belong to no live system, systems with neutral values) and cut
the outputs back, so a few captured graphs serve a whole run (``TM_PY_GRAPH_PAD=0``: no padding, A/B).
"""

from __future__ import annotations

import functools
import os
import threading
import weakref
from collections import OrderedDict

import torch

_ENABLED = not os.environ.get("TM_PY_GRAPH", "").strip().startswith("0")


def capture(fn, side, pool, warm=None, generator=None):
    """A CUDA graph of ``fn()`` captured on the stream ``side`` into the memory pool ``pool``.

    ``side`` first waits for the current stream of its device, which waits for ``side`` afterwards. ``warm``, when
    given, runs on ``side`` just before the capture (lazy per-stream state such as cuBLAS workspaces); ``generator``
    is a CUDA generator whose state the graph advances on replay (``torch.randn`` inside ``fn``). The capture is
    ``thread_local`` (``MultiGPU`` captures from several threads). Shared by :func:`graphed`, the MD step graphs
    (:mod:`turbomace.md._stepgraph`) and the path-integral step graphs (:mod:`turbomace.pimd.driver`), both through
    :class:`RunPool`; each keeps its own keying and replay."""
    cur = torch.cuda.current_stream(side.device)
    side.wait_stream(cur)
    graph = torch.cuda.CUDAGraph()
    if generator is not None:
        graph.register_generator_state(generator)
    with torch.cuda.stream(side):
        if warm is not None:
            warm()
        graph.capture_begin(pool=pool, capture_error_mode="thread_local")
        try:
            fn()
        finally:
            graph.capture_end()
    cur.wait_stream(side)
    return graph


class RunPool:
    """The stream and the memory pool that the graphs of one run are captured with (:func:`run_pool`)."""

    def __init__(self, device):
        self.side, self.handle, self.bytes = torch.cuda.Stream(device), torch.cuda.graph_pool_handle(), 0
        self.warm = set()  # the threads whose lazy state for this stream exists (cuBLAS workspaces)
        # torch refuses a capture into a pool whose graphs are all gone and keeps the pool's blocks: a graph that is
        # never replayed keeps it open.
        self.keeper = self.capture(lambda: torch.zeros(1, device=device))

    def capture(self, fn, **kw):
        """:func:`capture` with this stream and pool."""
        before = torch.cuda.memory_reserved(self.side.device)
        graph = capture(fn, self.side, self.handle, **kw)
        self.bytes += max(torch.cuda.memory_reserved(self.side.device) - before, 0)
        return graph


_POOLS = {}  # (device, the stream that launches the graphs): the pools that no run holds
_KEEP_BYTES = 128 << 20  # torch.cuda.empty_cache() cannot return the memory of an open pool, so a larger one is let go


def run_pool(owner, device):
    """A :class:`RunPool` that no other run holds, until ``owner`` is deleted.

    With a pool and streams of its own, each run would leave its blocks (some 70 MiB, whatever the number of atoms) in
    torch's cache and allocate new ones. The graphs of the next run take the place of the last one's. A pool goes only to
    runs that launch on the same stream, so that the graphs that share its memory never run at the same time."""
    spare = _POOLS.setdefault((device, torch.cuda.current_stream(device)), [])
    try:
        pool = spare.pop()
    except IndexError:
        pool = RunPool(device)
    weakref.finalize(owner, lambda: pool.bytes <= _KEEP_BYTES and spare.append(pool))
    return pool


def _clone(out):
    if isinstance(out, torch.Tensor):
        return out.clone()
    if isinstance(out, tuple):
        return tuple(_clone(o) for o in out)
    if isinstance(out, list):
        return [_clone(o) for o in out]
    return out


class _Graphed:
    def __init__(self, fn, max_entries):
        self.fn, self.max_entries = fn, max_entries
        self.cache = OrderedDict()
        self.lock = threading.Lock()  # MultiGPU runs one driver per device in threads
        self.pools = {}
        self.sides = {}  # (device, thread): the capturing stream
        functools.update_wrapper(self, fn)

    def __call__(self, *args, **kwargs):
        if kwargs:
            return self.fn(*args, **kwargs)
        tensors = [a for a in args if isinstance(a, torch.Tensor)]
        if (not _ENABLED or not tensors or not tensors[0].is_cuda or any(t.requires_grad for t in tensors)
                or torch.version.hip is not None or torch.cuda.is_current_stream_capturing()):
            return self.fn(*args)
        key = tuple((tuple(a.shape), a.stride(), a.dtype, a.device) if isinstance(a, torch.Tensor) else a
                    for a in args) + (threading.get_ident(),)
        with self.lock:
            entry = self.cache.get(key)
            if entry is not None:
                self.cache.move_to_end(key)
        if entry is None:  # first call with this signature: run it, and capture it for the next calls
            out = self.fn(*args)
            self._capture(key, args, tensors[0].device)
            return out
        graph, static, out, _ = entry
        for s, a in zip(static, args):
            if isinstance(s, torch.Tensor):
                s.copy_(a)
        graph.replay()
        return _clone(out)

    def _capture(self, key, args, device):
        static = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
        side_key = (device, threading.get_ident())
        side = self.sides.get(side_key)
        warm = side is None
        if warm:
            side = self.sides[side_key] = torch.cuda.Stream(device)
        with self.lock:
            live = any(e[3] == device for e in self.cache.values())
        pool = self.pools.get(device)
        if pool is None or not live:
            # The cache is shared by every device: evictions for another device can destroy this device's last
            # graph, and torch refuses a capture into a pool with no live graph while its blocks are still cached
            # (``use_count > 0``). A device without a cached graph starts a fresh pool.
            pool = self.pools[device] = torch.cuda.graph_pool_handle()
        result = []
        # once per stream, a warm-up call: lazy per-stream state such as cuBLAS workspaces
        graph = capture(lambda: result.append(self.fn(*static)), side, pool,
                        warm=(lambda: self.fn(*static)) if warm else None)
        entry = (graph, static, result[0], device)
        with self.lock:
            self.cache[key] = entry
            while len(self.cache) > self.max_entries:
                self.cache.popitem(last=False)
        return entry


def graphed(fn=None, *, max_entries: int = 64):
    """Decorator: replay ``fn`` (a pure function of its arguments) as a CUDA graph per call signature."""
    if fn is None:
        return lambda f: _Graphed(f, max_entries)
    return _Graphed(fn, max_entries)


def bucket(n: int, steps: int = 8) -> int:
    """``n`` rounded up to ``m 2^e`` with ``m`` in ``steps .. 2 steps - 1`` (``steps`` a power of two; at most
    ``1 / steps`` more; at least 16): the padded sizes that let calls whose shapes change (the relaxation driver's
    batch after each refill) share a few captured graphs."""
    if n <= 16:
        return 16
    e = max(n.bit_length() - steps.bit_length(), 0)
    return -(-n >> e) << e


def padding_on(t: torch.Tensor) -> bool:
    """Whether to pad a call on ``t`` to :func:`bucket` sizes: only when it would be replayed as a CUDA graph
    (``TM_PY_GRAPH_PAD=0`` turns the padding off, A/B)."""
    return _ENABLED and _PAD and t.is_cuda and torch.version.hip is None


_PAD = not os.environ.get("TM_PY_GRAPH_PAD", "").strip().startswith("0")


def pad0(t: torch.Tensor, total: int, fill=None, dim: int = 0) -> torch.Tensor:
    """``t`` extended along ``dim`` to ``total`` with zeros, or with copies of ``fill`` (broadcast to one slice)."""
    n = t.shape[dim]
    if n == total:
        return t
    shape = list(t.shape)
    shape[dim] = total - n
    extra = t.new_zeros(shape) if fill is None else fill.to(t).expand(shape).clone()
    return torch.cat([t, extra], dim)


# buckets per octave of the padded relaxation shapes: rows (at most 50% padding) and systems (at most 2x, tiny
# tensors); coarse buckets need few captures per run
ROW_STEPS = 2
SYS_STEPS = 1
