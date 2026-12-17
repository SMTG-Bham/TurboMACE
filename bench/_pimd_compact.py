"""CUDA experiment for #797. Requires Triton. Imported only by the benchmark and its CUDA tests."""

from contextlib import contextmanager
import os
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from turbomace._driver_graph import _regen_cells, build_graph
from turbomace.neighbors import batched_neighbor_list
from turbomace._graph_version import next_graph_version
from turbomace.pimd.forces import BeadForces


@triton.jit
def _screen(X, Cell, S, R, Sys, Images, Cut2, Masks, Counts,
            edges, tiles, first, atoms, walkers, start, stop):
    # A warp screens a tile. The high bit is an ordinary mask bit.
    tile = tl.program_id(0)
    bead = first + tile // tiles
    lane = tl.arange(0, 32)
    e = (tile % tiles) * 32 + lane
    w = tl.load(Sys + e, e < edges, 0)
    system = bead * walkers + w
    valid = (e < edges) & (system >= start) & (system < stop)
    s = bead * atoms + tl.load(S + e, valid, 0)
    r = bead * atoms + tl.load(R + e, valid, 0)
    im = 3 * e.to(tl.int64)
    i = tl.load(Images + im, valid, 0).to(tl.float64)
    j = tl.load(Images + im + 1, valid, 0).to(tl.float64)
    k = tl.load(Images + im + 2, valid, 0).to(tl.float64)
    d2 = tl.full((32,), 0, tl.float64)
    for axis in tl.static_range(3):
        row = Cell + 9 * w + axis
        shift = (i * tl.load(row, valid, 0.) + j * tl.load(row + 3, valid, 0.)
                 + k * tl.load(row + 6, valid, 0.))
        dx = tl.load(X + 3 * r + axis, valid, 0.) - tl.load(X + 3 * s + axis, valid, 0.) + shift
        d2 += dx * dx
    # Keep nonfinite pairs for the ordinary model checks.
    keep = valid & ~(d2 > tl.load(Cut2))
    tl.store(Masks + tile, tl.sum(keep.to(tl.uint32) << lane.to(tl.uint32), 0))
    tl.store(Counts + tile, tl.sum(keep.to(tl.int32), 0))


@triton.jit
def _write(S, R, Sys, Images, Masks, Ends, SO, RO, WO, IO,
           tiles, first, atoms, walkers, start, base):
    tile = tl.program_id(0)
    bead = first + tile // tiles
    lane = tl.arange(0, 32)
    e = (tile % tiles) * 32 + lane
    mask = tl.load(Masks + tile).to(tl.uint32)
    keep = ((mask >> lane.to(tl.uint32)) & 1) != 0
    index = tl.load(Ends + tile - 1, tile > 0, 0) + tl.cumsum(keep.to(tl.int32), 0) - 1
    offset = bead * atoms - base
    tl.store(SO + index, tl.load(S + e, keep, 0) + offset, keep)
    tl.store(RO + index, tl.load(R + e, keep, 0) + offset, keep)
    tl.store(WO + index, tl.load(Sys + e, keep, 0) + bead * walkers - start, keep)
    for axis in tl.static_range(3):
        value = tl.load(Images + 3 * e.to(tl.int64) + axis, keep, 0)
        tl.store(IO + 3 * index.to(tl.int64) + axis, value, keep)


def _fits(edges, beads, atoms, walkers):
    # Conservative int32 bound even if *all* candidates survive. Limit scratch
    # for the mask, count and inclusive prefix independently of free GPU RAM.
    return (max(edges, atoms, walkers) * beads < 2**31
            and ((edges + 31) // 32) * beads * 12 <= 64 << 20)


def _compact(adapter, p, x):
    (start, stop), (r0, r1) = p["s"], p["r"]
    s, r, w, images = adapter._centroid
    first, last = start // adapter.W, (stop - 1) // adapter.W
    edges = s.numel()
    tiles = (edges + 31) // 32
    size = tiles * (last - first + 1)
    if (not x.is_cuda or x.dtype != torch.float64 or adapter.cells.dtype != torch.float64
            or not _fits(edges, adapter.P, adapter.A, adapter.W)
            or not all(a.is_contiguous() for a in (x, adapter.cells, s, r, w, images))):
        return build_graph(adapter.tm, x[r0:r1].contiguous(), p["cells"], p["pbc"], p["system"],
                           stop - start, adapter.r_list, fixed_cell=True)
    with torch.cuda.device(x.device):
        if size:
            cache = getattr(adapter, "_screen_cache", None)
            if cache is None or cache[0].shape[1] < size:
                cache = (torch.empty((3, size), device=x.device, dtype=torch.int32),
                         x.new_tensor((adapter.r_list + 1e-12 * max(1., adapter.r_list)) ** 2))
                adapter._screen_cache = cache
            (masks, counts, ends), cut2 = cache[0][:, :size], cache[1]
            _screen[(size,)](x, adapter.cells, s, r, w, images, cut2, masks, counts, edges,
                             tiles, first, adapter.A, adapter.W, start, stop, num_warps=1)
            torch.cumsum(counts, dim=0, dtype=torch.int32, out=ends)
            count = int(ends[-1])  # one scalar readback per non-empty microbatch
        else:
            count = 0
        # Only scratch can be reused. The engine may take ownership of a graph.
        out = torch.empty(6 * count, dtype=torch.int32, device=x.device)
        so, ro, wo, io = out.split([count, count, count, 3 * count])
        if count:
            _write[(size,)](s, r, w, images, masks, ends, so, ro, wo, io,
                            tiles, first, adapter.A, adapter.W, start, r0, num_warps=1)
    return {"version": next_graph_version(), "sender": so, "receiver": ro, "esys": wo,
            "shifts_idx": io.view(-1, 3), "fixed_cell": True,
            "ref": {"mode": "free", "pos": x[r0:r1].clone()}}


def _buffered(adapter, state, x):
    """Keep a second, larger list around the reference centroids between full rebuilds."""
    if (not adapter.centroid_lists or adapter.P < 2 or not adapter.A
            or adapter.P * adapter.A >= 1 << 20 or _regen_cells(adapter.tm, adapter.P * adapter.A)):
        return None
    q = x.view(adapter.P, adapter.A, 3)
    cache = getattr(adapter, "_outer", None)
    if cache is not None:
        centre, radius, edges = cache
        # Includes the movement of the centroid. Wrapping into a different
        # image may invalidate the shell early, which is always safe.
        if float(torch.linalg.vector_norm(q - centre, dim=-1).amax()) < radius:
            adapter._hits += 1
            return edges
        adapter._outer = None
    centre = q.mean(0)
    spread = float(torch.linalg.vector_norm(q - centre, dim=-1).amax())
    if not spread <= adapter.r_list / 4:
        return None
    radius = min(spread + .75, adapter.r_list / 4)
    cutoff = adapter.r_list + 2 * radius + 1e-12 * max(1., adapter.r_list)
    try:
        edges = batched_neighbor_list(centre, state.cells, adapter.pbc[:adapter.W], cutoff,
                                      state.walker, adapter.W, compact=True, trusted_system=True)
    except RuntimeError as exc:
        if "coincident atoms" not in str(exc):
            raise
        return None
    adapter._outer = (centre, radius, edges)
    adapter._hits = getattr(adapter, "_hits", 0)
    return edges


@contextmanager
def path(mode):
    """Scoped experimental switch for a single-process benchmark."""
    fn = _compact if mode in ("compact", "buffered") else BeadForces._shared_graph
    search = _buffered if mode == "buffered" else BeadForces._centroid_list
    with patch.dict(os.environ, TM_PIMD_CENTROID="0" if mode == "plain" else "1"):
        with patch.object(BeadForces, "_shared_graph", fn), patch.object(BeadForces, "_centroid_list", search):
            yield
