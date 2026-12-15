"""Fixed-background updates for two-interaction CUDA models."""
import numpy as np
import torch

from ._repeated import _MP, _MPA
from .neighbors import build_graph


def _region(graph, active):
    """Return affected energies, input atoms and edges needed to differentiate them."""
    s, r = graph.sender, graph.receiver
    sites = np.zeros(len(graph.positions), dtype=bool)
    sites[active] = True
    for _ in range(2):
        sites[r[sites[s]]] = True
    # The second interaction reads sites' first-hop neighbours. Only
    # these neighbours and sites need complete first-layer edge rows.
    inner = sites.copy()
    inner[s[sites[r]]] = True
    edges = inner[r]
    needed = inner.copy()
    needed[s[edges]] = True
    return sites, np.flatnonzero(needed), edges


def prepare(model, atoms, mobile, limit):
    from .model import Graph

    if (model.dispersion is not None or not model.engine._repeated_allowed or model.takes_system_inputs
            or model._hx_id is not None or model._head_id is not None or model.r_max != 6.
            or " ".join(op.op for op in model.program.ops) not in (_MP, _MPA)):
        raise ValueError("local updates require a supported two-interaction MP-0 or MPA-0 model")
    n = len(atoms)
    active = np.asarray(mobile)
    if (active.ndim != 1 or active.dtype.kind not in "iu" or not len(active)
            or np.any(active < 0) or np.any(active >= n) or len(np.unique(active)) != len(active)):
        raise ValueError("mobile must contain distinct in-range integer atom indices")
    if (isinstance(limit, (bool, np.bool_)) or not isinstance(limit, (int, float, np.integer, np.floating))
            or not 0 < limit <= model.r_max):
        raise ValueError("max_displacement must be positive and no greater than the model cutoff")
    limit = float(limit)
    active = active.astype(np.intp, copy=True)
    # Two endpoints can approach by twice the per-atom displacement.
    graph, *_ = build_graph([atoms], model.r_max + 2 * limit + 1.e-9, model.species_of)
    origin = graph.positions[active]
    sites, ix, edges = _region(graph, active)
    partial = len(ix) * 4 < 3 * n and edges.any()
    if partial:
        ids = np.empty(n, dtype=np.int32)
        ids[ix] = np.arange(len(ix), dtype=np.int32)
        small = Graph(graph.positions[ix], graph.species[ix], graph.system[ix],
                      ids[graph.sender[edges]], ids[graph.receiver[edges]], graph.shifts[edges], 1)
        full = model.compute_graph(model.device_graph(graph, repeated=False))
        device = model.device_graph(small, repeated=False)
        weights = torch.as_tensor(sites[ix], device=device.positions.device, dtype=torch.float64)
        rows = ids[active]
        device.positions = small.positions
    else:
        device = model.device_graph(graph, repeated=False)
        device.positions = graph.positions.copy()
        rows = active

    def local():
        try:
            model.engine._set_repeated_weights(weights.data_ptr(), len(ix))
            return model.compute_graph(device)
        finally:
            model.engine._set_repeated_weights(0, 0)

    if partial:
        # Hold the complement's contribution, including its forces on
        # atoms on both sides of the boundary. Recompute the rest per call.
        base = local()
        held = full["forces"].copy()
        held[ix] -= base["forces"]
        energy = full["energy"] - base["energy"]
        virial = full["dE_dstrain"] - base["dE_dstrain"]

    def evaluate(positions):
        x = np.asarray(positions)
        if x.shape != origin.shape or x.dtype.kind not in "fiu":
            raise ValueError("expected real Cartesian positions with shape (len(mobile), 3)")
        x = np.asarray(x, dtype=np.float64)
        if not np.all(np.linalg.norm(x - origin, axis=1) <= limit):
            raise ValueError("nonfinite positions or motion exceeds max_displacement")
        if model.dispersion is not None or not model.engine._repeated_allowed:
            raise ValueError("this model no longer supports local updates")
        device.positions[rows] = x
        if not partial:
            return model.compute_graph(device)
        current = local()
        forces = held.copy()
        forces[ix] += current["forces"]
        return dict(energy=energy + current["energy"], forces=forces,
                    dE_dstrain=virial + current["dE_dstrain"])

    return evaluate
