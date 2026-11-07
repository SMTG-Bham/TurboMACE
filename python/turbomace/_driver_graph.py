"""Neighbour-graph ownership and shift lifetime shared by MD and relaxation drivers."""

import torch

from ._graph_version import next_graph_version
from .neighbors import batched_neighbor_list, image_shifts, skin_reference


def _image_shift_engine(tm, shifts_idx):
    """CPU and compact CUDA graphs keep image indices in the engine; Metal and stand-ins use vectors."""
    from .model import TurboMACE

    return isinstance(tm, TurboMACE) and not tm.is_metal and (not tm.is_cuda or shifts_idx.dtype == torch.int32)


def _release_for_rebuild(tm, n_atoms):
    """Free a large engine's workspace so the next neighbour list can fit alongside it."""
    from .model import _CUDA_RELEASE_CACHE_ATOMS, TurboMACE, _release_for_list

    if isinstance(tm, TurboMACE) and not tm.is_metal and n_atoms >= _CUDA_RELEASE_CACHE_ATOMS:
        if tm.is_cuda:
            _release_for_list(tm.engine, n_atoms, tm.device)  # kept when the list fits beside it (W2)
        else:
            tm.engine.release_workspace()


def build_graph(tm, pos, cell, pbc, system, n_systems, r_list, *, fixed_cell=False):
    """Build a skin graph after its caller drops the old one. Preparation stays inside the caller's OOM guard.

    A fixed cell can cache Cartesian shift vectors; a moving one retains integer images. The engine-owned
    graph path releases all Python edge arrays after preparation in :func:`graph_inputs`.
    """
    _release_for_rebuild(tm, len(pos))
    snd, rcv, esys, images = batched_neighbor_list(pos, cell, pbc, r_list, system, n_systems, compact=True)
    dev = pos.device
    return {"sender": snd.to(dev), "receiver": rcv.to(dev), "esys": esys.to(dev), "shifts_idx": images.to(dev),
            "version": next_graph_version(), "ref": skin_reference(pos, cell, pbc, system),
            "fixed_cell": fixed_cell}


def graph_inputs(tm, graph, species, system, cell, n_systems, own=True):
    """``(edges, extra kwargs)`` for ``compute_torch``, preparing engine ownership at most once per graph.

    ``own=False`` keeps the edges with the caller: the engine holds one prepared graph, so a caller alternating
    between several graphs on one model (the path-integral force microbatches) passes them explicitly."""
    if own and "shifts_idx" in graph and _image_shift_engine(tm, graph["shifts_idx"]):
        images = graph["shifts_idx"]
        if images.dtype != torch.int32:
            images = images.to(torch.int32).contiguous()
        tm.prepare_graph(species, system, graph["sender"], graph["receiver"], images, n_systems, graph["version"])
        for name in ("sender", "receiver", "shifts_idx", "esys"):
            del graph[name]
    if "sender" not in graph:
        return (None, None, None), {"cells": cell.contiguous()}
    if "shifts" not in graph:
        shifts = image_shifts(graph["shifts_idx"], cell, graph["esys"])
        if graph["fixed_cell"]:
            graph["shifts"] = shifts
            del graph["shifts_idx"], graph["esys"]
    else:
        shifts = graph["shifts"]
    return (graph["sender"], graph["receiver"], shifts), {}
