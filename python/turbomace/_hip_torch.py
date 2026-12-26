"""ROCm-only resident boundary; native host-array evaluation does not import this module."""
from contextlib import contextmanager
import operator
import sys
import threading
import numpy as np


def integer(value, name, *, nonnegative=True):
    torch = sys.modules.get("torch")
    if isinstance(value, (bool, np.bool_)) or (torch is not None and isinstance(value, torch.Tensor)):
        raise TypeError(f"{name} must be a host integer")
    try:
        result = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be a host integer") from None
    if nonnegative and not 0 <= result <= 2147483647:
        raise ValueError(f"{name} must be nonnegative and fit int32")
    if not -(1 << 63) <= result < (1 << 63):
        raise ValueError(f"{name} must fit int64")
    return result


def tensor(torch, value, name, device, dtype, shape=None, *, output=False):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.device != device:
        raise ValueError(f"{name} must be on {device}, got {value.device}")
    if value.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}")
    if value.layout != torch.strided or not value.is_contiguous() or value.is_neg() or value.is_conj():
        raise ValueError(f"{name} must be a contiguous strided tensor without view bits")
    if shape is not None and tuple(value.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    if output and value.requires_grad:
        raise ValueError(f"{name} must not require gradients")
    # A caching allocator allocation may be larger than this tensor's logical storage.
    storage = value.untyped_storage()
    offset, size = value.data_ptr() - storage.data_ptr(), value.numel() * value.element_size()
    if size and (offset < 0 or offset > storage.nbytes() or size > storage.nbytes() - offset):
        raise ValueError(f"{name} exceeds its tensor storage")
    return value


def no_alias(reads, writes):
    def span(t):
        return t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()
    def overlap(a, b):
        lo, hi = span(a)
        left, right = span(b)
        return lo < hi and left < right and lo < right and left < hi
    for index, value in enumerate(writes):
        if any(overlap(value, other) for other in reads + writes[:index]):
            raise ValueError("HIP output buffers must not overlap inputs or each other")


@contextmanager
def exclusive(model):
    # setdefault is atomic under Python's GIL; hold this across Torch calls which release it.
    lock = model.__dict__.setdefault("_hip_call_lock", threading.RLock())
    if not lock.acquire(False):
        raise RuntimeError("one HIP model does not support concurrent calls")
    try:
        yield
    finally:
        lock.release()


def _embedding(model, torch, system, S, features, device):
    """The canonical embedding algebra on ROCm tensors, using float64 weights.

    Feature value/category validation reads a scalar on the caller stream. Warm
    cached-topology evaluation can remain asynchronous; first/new/default-negative
    topology setup and explicit geometry checks may copy metadata or synchronize.
    """
    if model._hx_id is None:
        return None, False, []
    from .embedding import DEFAULTS
    spec, raw = model.program.meta["embedding"], features or {}
    weights = model.__dict__.setdefault("_hip_embedding_weights", {})
    def weight(key):
        if key not in weights:
            weights[key] = torch.as_tensor(model.program.tensors[key], dtype=torch.float64, device=device).contiguous()
        if device.type == "cuda":
            weights[key].record_stream(torch.cuda.current_stream(device))
        return weights[key]
    def act(x, item):
        f = item["fn"]
        value = {"silu": torch.nn.functional.silu, "tanh": torch.tanh, "abs": torch.abs,
                 "sigmoid": torch.sigmoid, "identity": lambda x: x}[f](x)
        return item["cst"] * value
    per_system = model._hx_per_system
    N = system.numel()
    rows = S if per_system else N
    need_gather = not per_system and any(f["per"] == "graph" for f in spec["features"])
    if need_gather and bool(((system < 0) | (system >= S)).any().item()):
        raise ValueError("system indices are outside n_systems")
    parts, keep = [], []
    for f in spec["features"]:
        name, count = f["name"], S if f["per"] == "graph" else N
        width = 1 if f["type"] == "categorical" else model.program.tensors[f["w1"]].shape[0]
        value = raw.get(name)
        if value is None:
            if name not in DEFAULTS:
                raise ValueError(f"model needs feature '{name}'")
            value = torch.full((count, width), DEFAULTS[name], dtype=torch.float64, device=device)
        elif isinstance(value, torch.Tensor):
            if value.device.type != "cpu" and value.device != device:
                raise ValueError(f"feature '{name}' must be on {device} or CPU")
            if value.is_complex() or value.layout != torch.strided or value.is_neg() or value.is_conj():
                raise ValueError(f"feature '{name}' must contain real resolved strided values")
            if value.device.type == "cuda":
                tensor(torch, value, f"feature '{name}'", device, value.dtype)
                value.record_stream(torch.cuda.current_stream(device))
            keep.append(value)
            value = value.to(device=device, dtype=torch.float64)
        else:
            value = torch.as_tensor(value, dtype=torch.float64, device=device)
        if value.ndim == 0 and count == width == 1:
            value = value.reshape(1, 1)
        elif f["per"] != "graph" and value.ndim == 1 and value.numel() == count * width:
            value = value.reshape(count, width)
        if value.ndim == 0 or value.shape[0] != count or value.numel() != count * width:
            raise ValueError(f"feature '{name}' needs {count} rows with {width} values")
        value = value.reshape(count, width)
        if not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"feature '{name}' must be finite")
        if f["type"] == "categorical":
            index = value[:, 0] + f["offset"]
            table = weight(f["table"])
            if bool(((index != index.floor()) | (index < 0) | (index >= len(table))).any().item()):
                raise ValueError(f"feature '{name}' categorical index is out of range")
            part = table[index.to(torch.int64)]
        else:
            h = value @ weight(f["w1"]) + (weight(f["b1"]) if "b1" in f else 0.0)
            part = act(h, f["act"]) @ weight(f["w2"]) + (weight(f["b2"]) if "b2" in f else 0.0)
        if not per_system and f["per"] == "graph":
            part = part[system.to(torch.int64)]
        parts.append(part)
    x = torch.cat(parts, dim=-1) if parts else torch.empty((rows, 0), device=device, dtype=torch.float64)
    return act(x @ weight(spec["proj"]), spec["proj_act"]).contiguous(), per_system, keep


def require_dispersion(model):
    if getattr(model, "dispersion", None) is None:
        return False
    if not getattr(model, "_hip_dispersion", False):
        raise NotImplementedError("HIP resident dispersion needs TM_HIP_DISPERSION=1 at model load")
    return True


def compute(model, positions, species, system, sender, receiver, shifts, n_systems, version,
            forces, virial, features, node_energy, check_geometry, cells, out, *, pbc=None, host_cells=None,
            total_charges=None, total_spins=None, external_fields=None, atomic_numbers=None):
    dispersion = require_dispersion(model)
    import torch
    from ._hip_backend import resident_backend
    with exclusive(model), torch.no_grad():
        device = resident_backend(model, torch, "has_caller_streams")
        S, version = integer(n_systems, "n_systems"), integer(version, "version", nonnegative=False)
        tensor(torch, positions, "positions", device, torch.float64)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("positions must have shape (N, 3)")
        N = integer(positions.shape[0], "atom count")
        if N and not S:
            raise ValueError("n_systems must be positive for nonempty positions")
        tensor(torch, species, "species", device, torch.int32, (N,))
        tensor(torch, system, "system", device, torch.int32, (N,))
        owned = sender is None and receiver is None and shifts is None
        if owned:
            resident_backend(model, torch, "has_prepared_graph")
            prepared = model._prepared
            if prepared is None or prepared[0] != version or prepared[1] != N or prepared[3] != S:
                raise ValueError("prepared graph version or atom/system count changed")
            E = prepared[2]
        else:
            tensor(torch, sender, "sender", device, torch.int32)
            if sender.ndim != 1:
                raise ValueError("sender must have shape (E,)")
            E = integer(sender.numel(), "edge count")
            tensor(torch, receiver, "receiver", device, torch.int32, (E,))
            image = isinstance(shifts, torch.Tensor) and shifts.dtype == torch.int32
            tensor(torch, shifts, "shifts", device, torch.int32 if image else torch.float64, (E, 3))
        image = owned or shifts.dtype == torch.int32
        if not N and E:
            raise ValueError("an empty graph cannot contain edges")
        if image:
            resident_backend(model, torch, "has_prepared_graph")
            tensor(torch, cells, "cells", device, torch.float64, (S, 3, 3))
        reads = [x for x in (positions, species, system, sender, receiver, shifts, cells if image else None)
                 if x is not None]
        if out is None:
            outputs = [torch.empty((S,), device=device, dtype=torch.float64),
                       torch.empty((N, 3), device=device, dtype=torch.float64) if forces else None,
                       torch.empty((S, 3, 3), device=device, dtype=torch.float64) if virial else None]
        else:
            if not isinstance(out, (tuple, list)) or len(out) not in (3, 4):
                raise ValueError("out must be (energy, forces, virial[, node_energy])")
            outputs = list(out[:3])
        for name, value, shape, need in zip(("energy", "forces", "virial"), outputs,
                                           ((S,), (N, 3), (S, 3, 3)), (True, forces, virial)):
            if (value is None) != (not need):
                raise ValueError(f"out {name} must be None exactly when not requested")
            if need:
                tensor(torch, value, f"out {name}", device, torch.float64, shape, output=True)
        ne = out[3] if out is not None and len(out) == 4 else (
            torch.empty((N,), device=device, dtype=torch.float64) if node_energy else None)
        if (ne is None) != (not node_energy):
            raise ValueError("out node_energy must be None exactly when not requested")
        if ne is not None:
            tensor(torch, ne, "out node_energy", device, torch.float64, (N,), output=True)
        writes = [x for x in outputs + [ne] if x is not None]
        # Include caller feature storage in alias checks, before any output may be written.
        feature_inputs = [x for x in (features or {}).values() if isinstance(x, torch.Tensor) and x.device == device]
        for value in feature_inputs:
            tensor(torch, value, "resident feature", device, value.dtype)
        polar = getattr(model, "is_polar", False)
        if polar or dispersion:
            hcells = cells if host_cells is None else host_cells
            extras = (hcells, pbc, total_charges, total_spins, external_fields)
            for t in extras + (atomic_numbers,):
                if isinstance(t, torch.Tensor) and t.device.type != "cpu":
                    tensor(torch, t, "resident system input", device, t.dtype)
                    reads.append(t)
        no_alias(reads + feature_inputs, writes)
        if polar:
            from .polar import set_inputs

            set_inputs(model.engine, S, *extras)
        stream = torch.cuda.current_stream(device)
        # Register ownership before embedding can queue any consumer and then fail
        # on a later feature. An engine completion event cannot retain Torch storage.
        for value in reads + writes + feature_inputs:
            if value.device.type == "cuda":
                value.record_stream(stream)
        model.engine.wait_stream(stream.cuda_stream)
        needs_fence = True
        try:
            if dispersion:
                # Validate the whole batch and set charges before any result can be written.
                prepared_dispersion = model._dispersion_state.prepare(
                    species, system, S, version, hcells, pbc, atomic_numbers, total_charges)
            hx, per_system, keep = _embedding(model, torch, system, S, features, device)
            if hx is not None:
                model._hx_cache = None  # a later host call must upload its own rows again
                model.engine.set_input_ptr(model._hx_id, hx.data_ptr(), hx.numel(), per_system)
                model._hip_hx_keep = hx
            ptr = lambda t: 0 if t is None else t.data_ptr()
            for value in keep + ([hx] if hx is not None else []):
                if value.device.type == "cuda":
                    value.record_stream(stream)
            model.engine.compute_ptr(N, E, S, ptr(positions), ptr(species), ptr(system), ptr(sender),
                                     ptr(receiver), ptr(shifts), version, forces, virial,
                                     ptr(outputs[0]), ptr(outputs[1]), ptr(outputs[2]), ptr(ne), stream.cuda_stream,
                                     ptr(cells) if image else 0)
            needs_fence = False
            model._hip_pending_stream = stream  # keep caller stream wrapper alive for explicit checks
            if not owned:
                model._prepared = None
            if check_geometry:
                model.engine.check_geometry()
            if dispersion:
                # The engine's event covers short-range inference only. Extend it
                # through every scatter, including partial submissions on failure.
                needs_fence = True
                contexts, cell_h, pbc_h = prepared_dispersion
                for s, context in enumerate(contexts):
                    context.compute_ptr(ptr(positions), cell_h[s], pbc_h[s].tolist(), ptr(outputs[0]) + 8 * s,
                                        ptr(outputs[1]), ptr(outputs[2]) + 72 * s if virial else 0,
                                        ptr(ne), 0, stream.cuda_stream, True)
            model._flush_notices()
        finally:
            if needs_fence:
                # Also fence partial embedding work if pointer validation or submission failed.
                model.engine.record_stream(stream.cuda_stream)
        result = {"energy": outputs[0]}
        if forces:
            result["forces"] = outputs[1]
        if virial:
            result["dE_dstrain"] = outputs[2]
        if node_energy:
            result["node_energy"] = ne
        if polar:
            result.update(model._polar_outputs_torch(positions, system, N, S))
        return result


def prepare_graph(model, species, system, sender, receiver, shifts, n_systems, version):
    require_dispersion(model)
    import torch
    from ._hip_backend import resident_backend
    with exclusive(model):
        device = resident_backend(model, torch, "has_prepared_graph", "has_caller_streams")
        S, version = integer(n_systems, "n_systems"), integer(version, "version", nonnegative=False)
        if version < 0:
            raise ValueError("prepare_graph needs a nonnegative version")
        tensor(torch, species, "species", device, torch.int32)
        tensor(torch, sender, "sender", device, torch.int32)
        if species.ndim != 1 or sender.ndim != 1:
            raise ValueError("species and sender must be one-dimensional")
        N, E = integer(species.numel(), "atom count"), integer(sender.numel(), "edge count")
        if (N and not S) or (not N and E):
            raise ValueError("invalid HIP graph counts")
        for name, value, shape in (("system", system, (N,)), ("receiver", receiver, (E,)),
                                    ("image_shifts", shifts, (E, 3))):
            tensor(torch, value, name, device, torch.int32, shape)
        stream = torch.cuda.current_stream(device)
        from ._hip_counts import edge_source

        model._prepared = None
        model._prepared_counts = False
        model._hip_edge_source = edge_source(sender, receiver, shifts, system, stream)
        model.engine.wait_stream(stream.cuda_stream)
        for value in (species, system, sender, receiver, shifts):
            value.record_stream(stream)
        model.engine.prepare_graph(N, E, S, species.data_ptr(), system.data_ptr(), sender.data_ptr(),
                                   receiver.data_ptr(), shifts.data_ptr(), version, stream.cuda_stream)
        model._hip_pending_stream = stream
        model._prepared = (version, N, E, S)
