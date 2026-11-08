"""Neighbour-graph ownership and shift lifetime shared by MD and relaxation drivers."""

import os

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


def _regen_cells(tm, n_atoms):
    """True when the skin graph keeps the search's cell list for per-tile edge regeneration (large CUDA systems,
    as :meth:`TurboMACE.compute`). Only with ``TM_MD_REGEN=1``: at 10M atoms it measured 4% slower than storing
    the edges."""
    from .model import _CUDA_RELEASE_CACHE_ATOMS, TurboMACE

    if os.environ.get("TM_MD_REGEN", "") != "1" or not isinstance(tm, TurboMACE) or not tm.is_cuda:
        return False
    mode = int(getattr(tm.engine, "regen_edges", 0))
    return mode == 1 or (mode < 0 and n_atoms >= _CUDA_RELEASE_CACHE_ATOMS)


def _release_cached(tm, n_atoms):
    """Give torch's cached neighbour-search blocks back before a large engine sizes its buffers (cudaMalloc cannot
    use them), as :meth:`TurboMACE.compute` does; ``TM_MD_EMPTY_CACHE=0`` keeps them."""
    from .model import _CUDA_RELEASE_CACHE_ATOMS, TurboMACE

    if (n_atoms >= _CUDA_RELEASE_CACHE_ATOMS and isinstance(tm, TurboMACE) and tm.is_cuda
            and os.environ.get("TM_MD_EMPTY_CACHE", "") != "0"):
        torch.cuda.empty_cache()


def build_graph(tm, pos, cell, pbc, system, n_systems, r_list, *, fixed_cell=False, cache=None):
    """Build a skin graph after its caller drops the old one. Preparation stays inside the caller's OOM guard.

    A fixed cell can cache Cartesian shift vectors; a moving one retains integer images. The engine-owned
    graph path releases all Python edge arrays after preparation in :func:`graph_inputs`.

    ``cache`` (``{"nl": {}, "ref": {}}``, only with ``fixed_cell`` and the same cells, periodicity and ``system`` at every
    call, as in one MD batch) keeps the host-side preparation of the search and of the skin reference between rebuilds.
    """
    _release_for_rebuild(tm, len(pos))
    cells = {} if _regen_cells(tm, len(pos)) else None
    from .model import TurboMACE

    engine_graph = isinstance(tm, TurboMACE) and tm.is_cuda  # the engine takes image indices: no per-edge system
    snd, rcv, esys, images = batched_neighbor_list(pos, cell, pbc, r_list, system, n_systems, compact=True, cells=cells,
                                                   with_system=not engine_graph,
                                                   prep=cache["nl"] if cache is not None else None)
    dev = pos.device
    out = {"sender": snd.to(dev), "receiver": rcv.to(dev), "esys": None if esys is None else esys.to(dev),
           "shifts_idx": images.to(dev),
           "version": next_graph_version(),
           "ref": skin_reference(pos, cell, pbc, system, cache["ref"] if cache is not None else None),
           "fixed_cell": fixed_cell}
    if cells:
        out["cells"] = cells
    return out


def graph_inputs(tm, graph, species, system, cell, n_systems):
    """``(edges, extra kwargs)`` for ``compute_torch``, preparing engine ownership at most once per graph."""
    if "shifts_idx" in graph and _image_shift_engine(tm, graph["shifts_idx"]):
        images = graph["shifts_idx"]
        if images.dtype != torch.int32:
            images = images.to(torch.int32).contiguous()
        tm.prepare_graph(species, system, graph["sender"], graph["receiver"], images, n_systems, graph["version"])
        cells = graph.pop("cells", None)
        if cells:  # the search's cell list: fully tiled plans regenerate each tile's edges instead of storing them
            tm.set_cell_list(cells)
        del cells
        for name in ("sender", "receiver", "shifts_idx", "esys"):
            del graph[name]
        _release_cached(tm, len(species))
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
