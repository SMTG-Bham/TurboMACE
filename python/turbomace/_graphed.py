"""CUDA-graph replay of small pure tensor functions (W4).

The batched drivers' per-step device work is many tiny kernels (the relaxation L-BFGS step with 20 stored pairs
is about 400 launches), so a step can be bound by the host's kernel launches, not by the GPU.
:func:`graphed` wraps a pure function of tensors: the first call with a given signature (shapes, strides, dtypes,
device and the non-tensor arguments) runs it and also captures it into a CUDA graph; later calls with that signature
copy the inputs into the graph's buffers, replay it and return copies of its outputs. The kernels are the same, so the
results are the same bit for bit; only the launch cost changes. CPU tensors, tensors that need gradients and calls
made while a stream is being captured run the function directly. ``TM_PY_GRAPH=0`` turns the replay off (A/B).
"""

from __future__ import annotations

import functools
import os
import threading
from collections import OrderedDict

import torch

_ENABLED = not os.environ.get("TM_PY_GRAPH", "").strip().startswith("0")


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
                or torch.cuda.is_current_stream_capturing()):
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
        graph, static, out = entry
        for s, a in zip(static, args):
            if isinstance(s, torch.Tensor):
                s.copy_(a)
        graph.replay()
        return _clone(out)

    def _capture(self, key, args, device):
        static = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
        cur = torch.cuda.current_stream(device)
        side_key = (device, threading.get_ident())
        side = self.sides.get(side_key)
        warm = side is None
        if warm:
            side = self.sides[side_key] = torch.cuda.Stream(device)
        side.wait_stream(cur)
        pool = self.pools.get(device)
        if pool is None:
            pool = self.pools[device] = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(side):
            if warm:  # once per stream: lazy per-stream state such as cuBLAS workspaces
                self.fn(*static)
            graph.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                out = self.fn(*static)
            finally:
                graph.capture_end()
        cur.wait_stream(side)
        entry = (graph, static, out)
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
