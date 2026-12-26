"""Connect a compact ROCm search to the graph it built, without retaining its edges."""
from __future__ import annotations

import weakref

from ._hip_torch import exclusive, integer, require_dispersion, tensor


class _Search:
    """Identify one search and reject stale or edited buffers before passing their addresses."""

    def __init__(self, cells, stream, n, edges, limit, stored):
        self.n = n
        self.edges = edges
        self.receivers = n if limit < 0 else min(n, int(limit))
        self.systems = int(cells["n_systems"])
        self.cutoff = float(cells["cutoff"])
        self.self_interaction = bool(cells["self_interaction"])
        self.stored = stored is not None
        self.length = cells["bin_start"].numel()
        fields = ["system", "tab", "bin_id", "wrap", "xw", "order", "bin_start"]
        if not self.stored:
            fields.append("counts")
        self.buffers = {key: (weakref.ref(cells[key]), cells[key]._version) for key in fields}
        if stored is not None:
            self.pairs = [(weakref.ref(value), value._version) for value in stored]
            stored[0]._tm_hip_search = self
        self.event = stream.record_event()

    def check(self, cells, stream):
        if (cells.get("n_systems") != self.systems or cells.get("cutoff") != self.cutoff or
                cells.get("self_interaction") != self.self_interaction or cells.get("n_edges") != self.edges):
            raise ValueError("HIP cell list metadata changed after search")
        for key, (ref, version) in self.buffers.items():
            value = cells.get(key)
            if value is None or value is not ref() or value._version != version:
                raise ValueError(f"HIP cell list {key} changed after search")
        stream.wait_event(self.event)


def record(cells, stream, n, edges, limit, stored=None):
    cells["n_edges"] = edges
    cells["_hip_search"] = _Search(cells, stream, n, edges, limit, stored)


def edge_source(sender, receiver, shifts, system, stream):
    """Remember provenance across prepare_graph, without extending any tensor lifetime."""
    import torch

    source = getattr(sender, "_tm_hip_search", None)
    if not isinstance(source, _Search):
        return None
    stream.wait_event(source.event)
    if any(t is not ref() or t._version != version
           for t, (ref, version) in zip((sender, receiver, shifts), source.pairs)):
        return None
    systems = source.buffers["system"][0]()
    if systems is None or not torch.equal(system, systems):
        return None
    return source


def attach(model, cells, graph=None):
    """Install a stored-edge cell list or prepare a degree-only graph in one locked call."""
    import torch
    from ._hip_backend import resident_backend
    from ._memory import _is_oom

    require_dispersion(model)
    with exclusive(model), torch.no_grad():
        device = resident_backend(model, torch, "has_experimental_regen", "has_prepared_graph", "has_caller_streams")
        source = cells.get("_hip_search")
        if not isinstance(source, _Search) or source.stored != (graph is None):
            raise ValueError("use the original HIP search's cells dictionary and matching counts_only mode")
        if not model.engine.regen_edges:
            raise ValueError("set engine.regen_edges = 1 before preparing a HIP cell list")
        stream = torch.cuda.current_stream(device)
        source.check(cells, stream)
        n, e, s, length = source.n, source.edges, source.systems, source.length
        if not n or not e or not s or max(n, e, s, length) >= 2**31 - 1:
            raise ValueError("HIP regeneration needs a nonempty graph with sizes below INT32_MAX")
        inputs = []
        if graph is not None:
            species, system, systems, version = graph
            version = integer(version, "version", nonnegative=False)
            if version < 0 or integer(systems, "n_systems") != s:
                raise ValueError("HIP counts-only preparation needs a nonnegative version and matching system count")
            inputs = [tensor(torch, species, "species", device, torch.int32, (n,)),
                      tensor(torch, system, "system", device, torch.int32, (n,)),
                      tensor(torch, cells["counts"], "counts", device, torch.int64, (n,))]
            if not torch.equal(system, cells["system"]):
                raise ValueError("HIP counts-only system indices differ from the search")
        else:
            if (model._prepared is None or model._prepared[1:] != (n, e, s)
                    or source is not getattr(model, "_hip_edge_source", None)):
                raise ValueError("HIP set_cell_list needs the matching stored graph from prepare_graph")
            version = model._prepared[0]
        i64, i32 = torch.int64, torch.int32
        fields = (("system", i64, (n,)), ("tab", torch.uint8, (240 * s,)), ("bin_id", i64, (n,)),
                  ("wrap", i32, (n, 3)), ("xw", torch.float64, (n, 3)), ("order", i64, (n,)),
                  ("bin_start", i64, (length,)))
        buffers = [tensor(torch, cells[key], key, device, dtype, shape) for key, dtype, shape in fields]
        for value in inputs + buffers:
            value.record_stream(stream)
        model._prepared = model._hip_edge_source = None
        model._prepared_counts = False
        try:
            ptrs = [t.data_ptr() for t in inputs] if inputs else [0, 0, 0]
            model.engine._prepare_cells(n, e, s, *ptrs, *(t.data_ptr() for t in buffers), length, source.cutoff,
                                        source.self_interaction, source.receivers, version, stream.cuda_stream)
        except RuntimeError as exc:
            if _is_oom(exc):
                raise torch.cuda.OutOfMemoryError(f"HIP cell-list allocation failed ({exc})") from exc
            raise
        model._hip_pending_stream = stream
        model._prepared = (version, n, e, s)
        model._prepared_counts = graph is not None
