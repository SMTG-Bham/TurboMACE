"""Neighbour-graph ownership and shift lifetime shared by MD and relaxation drivers."""

import os
import weakref

import numpy as np
import torch

from ._graph_version import next_graph_version
from ._env import env_is, env_off
from ._threads import omp_threads
from .neighbors import _host_cell_lin, batched_neighbor_list, image_shifts, skin_reference


def _image_shift_engine(tm, shifts_idx):
    """CPU, Metal and compact CUDA graphs keep image indices in the engine; stand-ins use vectors."""
    from .model import TurboMACE

    return isinstance(tm, TurboMACE) and (tm.is_metal or not tm.is_cuda or shifts_idx.dtype == torch.int32)


def _metal_search(tm):
    """Metal models build their skin graph with the GPU neighbour search (``prepare_graph_search``);
    ``TM_METAL_GRAPH=0`` keeps the host list and the host-sorted ``prepare_graph``."""
    from .model import TurboMACE

    return isinstance(tm, TurboMACE) and tm.is_metal and os.environ.get("TM_METAL_GRAPH", "") != "0"


def _release_for_rebuild(tm, n_atoms, per_atom=0):
    """Free a large engine's workspace so the next neighbour list can fit alongside it.

    A CUDA engine keeps its workspace when the list fits beside it (W2), unless an evaluation after an earlier
    rebuild of a batch this large ran out of memory (``tm._rebuild_release_atoms``, set by :func:`note_rebuild_oom`):
    then every later rebuild from that size releases it.
    ``TM_REBUILD_LEARN=0`` keeps the rule of the list size alone (A/B)."""
    from .model import _CUDA_RELEASE_CACHE_ATOMS, TurboMACE, _release_cpu_for_list, _release_for_list

    if isinstance(tm, TurboMACE) and not tm.is_metal and n_atoms >= _CUDA_RELEASE_CACHE_ATOMS:
        if tm.is_cuda:
            learned = getattr(tm, "_rebuild_release_atoms", None)
            if learned is not None and n_atoms >= learned and not env_off("TM_REBUILD_LEARN"):
                tm.engine.release_workspace()
                return
            _release_for_list(tm.engine, n_atoms, tm.device, per_atom)  # kept when the list fits beside it (W2)
        elif getattr(tm, "is_hip", False):
            from ._hip_sim import release_for_retry

            release_for_retry(tm)
        else:
            _release_cpu_for_list(tm.engine, n_atoms)  # the same rule in host memory


def note_rebuild_oom(tm, n_atoms):
    """An engine call right after a skin rebuild of ``n_atoms`` ran out of device memory: later rebuilds of batches
    this large release the engine's workspace before the search (:func:`_release_for_rebuild`)."""
    from .model import _CUDA_RELEASE_CACHE_ATOMS, TurboMACE

    if isinstance(tm, TurboMACE) and tm.is_cuda and n_atoms >= _CUDA_RELEASE_CACHE_ATOMS:
        prev = getattr(tm, "_rebuild_release_atoms", None)
        tm._rebuild_release_atoms = n_atoms if prev is None else min(prev, n_atoms)


def _release_for_optimizer(tm, n_atoms):
    """Free a large CUDA engine's workspace before the optimiser of a relaxation batch takes its first step. The engine
    sizes its arena and tiles to what is free after the first evaluation (15% margin), while the L-BFGS step captures its
    graph with temporaries of several vectors times the history (2.1M atoms fp32: out of memory at the capture, with
    79.2 GiB in use and 15 GiB held by torch); the next evaluation plans around what the optimiser holds. From 2^20
    atoms; `TM_OPT_RELEASE=0` keeps the workspace (A/B). Returns whether it released (the relax driver also calls it
    when the optimiser step runs out of memory, then repeats the step).
    """
    from .model import _CUDA_RELEASE_CACHE_ATOMS, TurboMACE

    if (isinstance(tm, TurboMACE) and tm.is_cuda and n_atoms >= _CUDA_RELEASE_CACHE_ATOMS
            and os.environ.get("TM_OPT_RELEASE", "") != "0"):
        tm.engine.release_workspace()
        return True
    return False


_RESERVE_QUANTUM = 256 << 20  # the reservation moves in these steps, so small changes do not re-plan the engine


def optimizer_work_bytes(opt, rows, n_sys=1, dense_rows=0):
    """Device bytes a relaxation optimiser's state and step temporaries take on ``rows`` packed rows, from its
    state tags; measured at 2.16M atoms (one row vector = 24 bytes per row): the graph-captured L-BFGS step with
    ``memory=20`` grew torch's pool by about 400 row vectors over its first two steps (~130 vectors of temporaries
    besides the 2 x 20 history), FIRE by 8 and FIRE 2.0 by 6. Here: 6 + 4 per ``row`` tag + 10 m per ``hist_row`` tag,
    and a dense Hessian (BFGS) three times over; an optimiser's ``work_vectors(rows)``, when it gives a number,
    replaces the row-vector count (the lean L-BFGS step from 2^20 rows)."""
    tags = list(opt.tags.values())
    m = int(getattr(opt, "m", 0) or getattr(opt, "memory", 0) or 0)
    own = getattr(opt, "work_vectors", None)
    vecs = own(int(rows)) if own is not None else None
    if vecs is None:
        vecs = 6 + 4 * tags.count("row") + 10 * m * tags.count("hist_row")
    dense = 3 * n_sys * (3 * dense_rows) ** 2 * 8 if "dense" in tags else 0
    return vecs * 24 * int(rows) + dense


class EngineReserve:
    """Keeps a large CUDA engine's memory choosers clear of what the driver will still allocate: before each
    evaluation of a batch, ``engine.reserve_external`` is what the driver expects to need (``need``) less what torch's
    pool has grown since the batch started (what the driver has already taken is no longer in the free memory the
    engine measures, so it is not counted twice). The first evaluation of a batch plans around the whole need; once
    the optimiser has taken its memory the reservation drops to zero and the engine plans once more. From 2^20 atoms
    on CUDA TurboMACE models; ``TM_ENGINE_RESERVE=0`` turns it off (the drivers then release the workspace as before)."""

    def __init__(self, tm, device):
        from .model import TurboMACE

        self.on = (isinstance(tm, TurboMACE) and tm.is_cuda and device.type == "cuda"
                   and os.environ.get("TM_ENGINE_RESERVE", "") != "0")
        self.tm, self.device, self.key, self.need, self.base = tm, device, None, 0, 0

    def active(self, n_atoms):
        from .model import _CUDA_RELEASE_CACHE_ATOMS

        return self.on and n_atoms >= _CUDA_RELEASE_CACHE_ATOMS

    def update(self, key, n_atoms, need):
        """Call before an evaluation; ``key`` identifies the batch (a new key restarts the count)."""
        if not self.active(n_atoms):
            self.set(0)
            return
        # Bookkeeping must not keep the old batch's device tensors alive through a retry or refill.
        if self.key is None or self.key() is not key:
            self.key, self.need, self.base = weakref.ref(key), int(need), torch.cuda.memory_reserved(self.device)
        taken = torch.cuda.memory_reserved(self.device) - self.base
        self.set(max(0, self.need - taken))

    def set(self, nbytes):
        if not self.on:
            return
        q = -(-int(nbytes) // _RESERVE_QUANTUM) * _RESERVE_QUANTUM
        if self.tm.engine.reserve_external != q:
            self.tm.engine.reserve_external = q

    def close(self):
        self.key = None
        self.set(0)


def _regen_cells(tm, n_atoms, gate=True):
    """True when the skin graph keeps the search's cell list for per-tile edge regeneration (large CUDA systems,
    as :meth:`TurboMACE.compute`); ``TM_MD_REGEN=0`` never. See :func:`_counts_only` for the counts-only graph.

    ``gate`` (the drivers): ``TM_MD_REGEN=0`` and anything but a CUDA or HIP :class:`TurboMACE` give ``False`` before the
    engine is read. :meth:`TurboMACE.compute` passes ``False`` for its own CUDA model: the plan's ``regen_edges``
    alone decides (1 always, negative from ``_CUDA_RELEASE_CACHE_ATOMS`` atoms, and from ``_TILED_LIST_ATOMS`` where the
    call will run in tiles, :func:`_in_tiles`)."""
    from .model import _CUDA_RELEASE_CACHE_ATOMS, _TILED_LIST_ATOMS, TurboMACE

    if gate and (env_off("TM_MD_REGEN") or not isinstance(tm, TurboMACE)
                 or not (tm.is_cuda or getattr(tm, "is_hip", False))):
        return False
    mode = int(getattr(tm.engine, "regen_edges", 0))
    if mode >= 0:
        return mode == 1
    return n_atoms >= _CUDA_RELEASE_CACHE_ATOMS or (n_atoms >= _TILED_LIST_ATOMS and _in_tiles(tm.engine, n_atoms))


def _in_tiles(engine, n_atoms, rep=None):
    """Whether a call with ``n_atoms`` atoms runs in tiles, as far as that is known before its neighbour list: the
    caller has set ``engine.tile_rows``, or the last call was tiled and about this size. ``rep``: its memory report."""
    rows = int(getattr(engine, "tile_rows", 0))
    if rows > 0:
        return rows < n_atoms
    try:
        rep = engine.memory_report() if rep is None else rep
        return int(rep.get("tile_rows_active", 0)) > 0 and n_atoms // 2 <= int(rep.get("n_nodes", 0)) <= 2 * n_atoms
    except Exception:  # noqa: BLE001 - no history
        return False


# From this many atoms the plan is always tiled (the untiled limit is about 1.2M atoms fp32), so the skin graph is
# counts-only from the first rebuild: no edge arrays, the engine regenerates every tile's edges from the cell list.
_MD_COUNTS_ATOMS = 1 << 21


def _counts_only(tm, n_atoms):
    """The ``counts_only`` argument of the skin search: ``False`` (stored edges), ``True`` or a callable of the edge
    count (decided after the count pass). ``TM_MD_REGEN=1`` always, ``0`` never, ``TM_COUNTS_GRAPH=0`` never;
    HIP uses counts for all sizes when regeneration is enabled. CUDA default: from 2^21 atoms (always tiled) always, from 2^20 as :meth:`TurboMACE.compute` decides (the last call
    was tiled, or the stored list and graph, 36 bytes per edge, would not fit). The stored list is no faster than
    regenerating it, and its arena stays allocated beside the search; the stored path cannot run MD beyond about 16M atoms (W1)."""
    if not _regen_cells(tm, n_atoms) or env_off("TM_COUNTS_GRAPH"):
        return False
    if getattr(tm, "is_hip", False) or env_is("TM_MD_REGEN", "1") or n_atoms >= _MD_COUNTS_ATOMS:
        return True
    return tm._counts_graph(n_atoms, True)


def _release_cached(tm, species):
    """Give torch's cached neighbour-search blocks back before a large engine sizes its buffers (cudaMalloc cannot
    use them), as :meth:`TurboMACE.compute` does; ``TM_MD_EMPTY_CACHE=0`` keeps them."""
    from .model import _FREE_CACHE_ATOMS, TurboMACE

    if (isinstance(tm, TurboMACE) and tm.is_cuda and len(species) >= _FREE_CACHE_ATOMS
            and os.environ.get("TM_MD_EMPTY_CACHE", "") != "0"):
        torch.cuda.empty_cache()


def build_graph(tm, pos, cell, pbc, system, n_systems, r_list, *, fixed_cell=False, cache=None, ws=None):
    """Build a skin graph after its caller drops the old one. Preparation stays inside the caller's OOM guard.

    A fixed cell can cache Cartesian shift vectors; a moving one retains integer images. The engine-owned
    graph path releases all Python edge arrays after preparation in :func:`graph_inputs`.

    ``cache`` (``{"nl": {}, "ref": {}}``, only with ``fixed_cell`` and the same cells, periodicity and ``system`` at every
    call, as in one MD batch) keeps the host-side preparation of the search and of the skin reference between rebuilds.

    ``ws`` (a dict; the drivers' :class:`~turbomace._evaluation.BatchedEvaluator` passes one): receives the search's
    uploaded bin table, so the skin reference keeps views of its frames and inverses instead of copies (round 2).
    """
    from .model import _COUNTS_SEARCH_BYTES_PER_ATOM, TurboMACE

    if _metal_search(tm):  # the search runs when the graph is handed to the engine (graph_inputs knows the species)
        return {"version": next_graph_version(),
                "ref": skin_reference(pos, cell, pbc, system, cache["ref"] if cache is not None else None),
                "fixed_cell": fixed_cell,
                "metal_search": (pos.detach().clone(), cell.detach().clone() if torch.is_tensor(cell) else cell, pbc,
                                 float(r_list))}
    cells = {} if _regen_cells(tm, len(pos)) else None
    held = _held_search(tm, pos, n_systems, r_list, cache, ws) if cells is None else None
    if held is not None:  # the engine searches when it takes the graph (graph_inputs knows the species)
        ws["tab_out"] = held[4]
        return {"version": next_graph_version(), "fixed_cell": fixed_cell,
                "ref": skin_reference(pos, cell, pbc, system, cache["ref"], tab=held[4]),
                "engine_search": (pos, cell, pbc, system, float(r_list), held, cache["nl"])}
    counts_only = _counts_only(tm, len(pos)) if cells is not None else False
    _release_for_rebuild(tm, len(pos), _COUNTS_SEARCH_BYTES_PER_ATOM if counts_only is True else 0)
    engine_graph = isinstance(tm, TurboMACE) and (tm.is_cuda or getattr(tm, "is_hip", False))  # compact images
    ws = ws if engine_graph else None  # (edges that the engine copies at once; anything else keeps its own arrays)
    # one host copy of the cells and flags serves the search and the skin reference (the reference took its
    # determinants and inverses on the device: ~37 launches and a sync; TM_SKIN_HOST=0); fixed-cell MD keeps both in
    # ``cache`` instead. The drivers build ``system`` themselves, so the search skips its range check, which also lets
    # batches up to 4096 atoms take its fused path (4 launches and one sync instead of ~30 and two; TM_NL_TRUSTED=0).
    # The determinants and inverses of the host cells are taken once for both (stacked LAPACK: the same per-matrix
    # values the search computed itself), and cells and flags come over in one copy.
    host, lin = None, None
    if cache is None and pos.is_cuda and torch.is_tensor(cell) and not env_off("TM_SKIN_HOST"):
        S = cell.reshape(-1, 3, 3).shape[0]
        c64 = cell.detach().reshape(-1).to(torch.float64)
        if torch.is_tensor(pbc) and pbc.device == cell.device:
            both = torch.cat([c64, pbc.detach().reshape(-1).to(torch.float64)]).cpu().numpy()
            cell_h, pbc_h = both[:9 * S], both[9 * S:] != 0
        else:
            cell_h = c64.cpu().numpy()
            pbc_h = np.asarray(pbc.detach().cpu().numpy() if torch.is_tensor(pbc) else pbc, dtype=bool)
        cell_h = np.ascontiguousarray(cell_h.reshape(S, 3, 3))
        lin = _host_cell_lin(cell_h)
        host = (cell_h, np.broadcast_to(pbc_h.reshape(-1, 3), (S, 3)).copy(), lin)
    with omp_threads(tm):  # a CPU model's num_threads; a shared no-op otherwise
        snd, rcv, esys, images = batched_neighbor_list(pos, cell if host is None else host[0],
                                                       pbc if host is None else host[1], r_list, system, n_systems,
                                                       compact=True, cells=cells, with_system=not engine_graph,
                                                       counts_only=counts_only,
                                                       prep=cache["nl"] if cache is not None else None,
                                                       trusted_system=os.environ.get("TM_NL_TRUSTED", "") != "0",
                                                       lin=lin if lin is not None and lin[1] is not None else None,
                                                       ws=ws)
    counts_done = cells is not None and cells.get("counts") is not None  # the search may have decided itself
    if cells is not None and not counts_done and (not env_is("TM_MD_REGEN", "1") or
                                                  (getattr(tm, "is_hip", False) and not snd.numel())):
        cells = None  # stored edges: no regeneration (the default; the cell list is dropped with the search)
    dev = pos.device
    out = {"version": next_graph_version(),
           "ref": skin_reference(pos, cell, pbc, system, cache["ref"] if cache is not None else None, host=host,
                                 tab=ws.get("tab_out") if ws is not None else None),
           "fixed_cell": fixed_cell}
    if counts_done:  # no edge arrays: the engine gets the degrees and regenerates every tile's edges
        out["cells"] = cells
        out["counts_only"] = True
        return out
    out.update({"sender": snd.to(dev), "receiver": rcv.to(dev), "esys": None if esys is None else esys.to(dev),
                "shifts_idx": images.to(dev)})
    if cells:
        out["cells"] = cells
    return out


def _held_search(tm, pos, n_systems, r_list, cache, ws):
    """The prepared search in ``cache`` when the engine can repeat it itself (``engine.prepare_graph_search``: the graph
    of the separate search, edge for edge, without its edge arrays and second synchronisation), else ``None``: rebuilds
    of a small, fully periodic fixed-cell CUDA batch after its first list. ``TM_NL_ENGINE=0`` turns it off."""
    from .model import _ENGINE_SEARCH_MAX_ATOMS, TurboMACE

    if (cache is None or ws is None or not 0 < len(pos) <= _ENGINE_SEARCH_MAX_ATOMS or not isinstance(tm, TurboMACE)
            or not tm.is_cuda or env_is("TM_NL_ENGINE", "0") or not hasattr(tm.engine, "prepare_graph_search")
            or not pos.is_cuda or pos.dtype != torch.float64 or not pos.is_contiguous()):
        return None
    held = cache["nl"].get("search")
    return held if held is not None and held[0] == (float(r_list), len(pos), int(n_systems), False) else None


def _engine_search(tm, graph, species, system32, n_systems):
    """Hand the graph of a :func:`_held_search` to the engine. When the engine declines (a list it does not take, or
    an error in the positions, which the ordinary search reports), search as usual and leave the edges in ``graph``."""
    pos, cell, pbc, system, r_list, held, cache = graph.pop("engine_search")
    ids = cache.get("ids")  # host copies; a batch keeps its species and systems, and _version counts writes to them
    if (ids is None or ids[0] is not species or ids[1] is not system32
            or ids[2] != (species._version, system32._version)):
        ids = cache["ids"] = (species, system32, (species._version, system32._version),
                              species.cpu().numpy(), system32.cpu().numpy())
    _, safe, _, total_bins, tab = held
    if tm._prepare_search(pos, safe, tab, total_bins, ids[3], ids[4], n_systems, graph["version"], cutoff=r_list):
        return True
    snd, rcv, _, images = batched_neighbor_list(pos, cell, pbc, r_list, system, n_systems, compact=True,
                                                with_system=False, prep=cache, trusted_system=True)
    graph.update(sender=snd, receiver=rcv, esys=None, shifts_idx=images)
    return False


def _order_kw(tm, positions):
    """``positions=`` for a CPU or CUDA engine's spatial node order; nothing for other engines or stand-ins, whose
    ``prepare_graph`` need not take the keyword."""
    orders = getattr(tm, "is_cuda", False) or getattr(tm, "device", None) == "cpu"
    return {"positions": positions} if positions is not None and orders else {}


def graph_inputs(tm, graph, species, system, cell, n_systems, own=True, positions=None):
    """``(edges, extra kwargs)`` for ``compute_torch``, preparing engine ownership at most once per graph.

    ``positions`` (the list's positions) let a CPU or CUDA engine order the atoms spatially.
    ``own=False`` keeps the edges with the caller: the engine holds one prepared graph, so a caller alternating
    between several graphs on one model (the path-integral force microbatches) passes them explicitly."""
    if "metal_search" in graph:  # Metal: the GPU search at the positions of the rebuild
        pos0, cell0, pbc0, r_list = graph.pop("metal_search")
        if own:  # the search's output becomes the engine's graph; no edge arrays leave the GPU
            tm.prepare_graph_search(pos0, species, system, cell0, pbc0, n_systems, graph["version"], cutoff=r_list)
            return (None, None, None), {"cells": cell.contiguous()}
        from .neighbors import metal_neighbor_list

        mapping, _, images = metal_neighbor_list(pos0, cell0, pbc0, r_list, system)
        graph.update(sender=mapping[0].to(torch.int32).contiguous(), receiver=mapping[1].to(torch.int32).contiguous(),
                     esys=None, shifts_idx=images.to(torch.int32).contiguous())
    if graph.get("counts_only"):  # counts-only graph (``_counts_only``): prepared once, then the engine owns it
        if not own:
            raise NotImplementedError("a counts-only graph has no edges to "
                                      "pass explicitly; use fewer, larger microbatches (max_atoms) or TM_MD_REGEN=0")
        cells = graph.get("cells")
        if cells is not None:
            tm.prepare_graph_counts(species, system, cells, n_systems, graph["version"], **_order_kw(tm, positions))
            del graph["cells"], cells
            _release_cached(tm, species)
        return (None, None, None), {"cells": cell.contiguous()}
    if "engine_search" in graph and _engine_search(tm, graph, species, system, n_systems):
        return (None, None, None), {"cells": cell.contiguous()}
    if own and "shifts_idx" in graph and _image_shift_engine(tm, graph["shifts_idx"]):
        images = graph["shifts_idx"]
        if images.dtype != torch.int32:
            images = images.to(torch.int32).contiguous()
        tm.prepare_graph(species, system, graph["sender"], graph["receiver"], images, n_systems, graph["version"],
                         **_order_kw(tm, positions))
        cells = graph.get("cells")
        if cells:  # the search's cell list: fully tiled plans regenerate each tile's edges instead of storing them
            tm.set_cell_list(cells)
        graph.pop("cells", None)
        del cells
        for name in ("sender", "receiver", "shifts_idx", "esys"):
            del graph[name]
        _release_cached(tm, species)
    if "sender" not in graph:
        return (None, None, None), {"cells": cell.contiguous()}
    if "shifts" not in graph:
        esys = graph["esys"]
        if esys is None:  # compact CUDA searches omit this; explicit microbatches still need Cartesian shifts
            esys = system[graph["sender"].long()]
        shifts = image_shifts(graph["shifts_idx"], cell, esys)
        if graph["fixed_cell"]:
            graph["shifts"] = shifts
            del graph["shifts_idx"], graph["esys"]
    else:
        shifts = graph["shifts"]
    return (graph["sender"], graph["receiver"], shifts), {}
