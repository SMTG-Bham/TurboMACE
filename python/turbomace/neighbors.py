"""Neighbour lists for ``ase.Atoms``, in the graph convention of the engine.

Use the native C++ host list, vesin, CUDA or the experimental HIP cell search.
"""

from __future__ import annotations

import math
import os
from typing import Callable, Sequence

import numpy as np

from ._graph_version import next_graph_version
from ._env import env_get, env_off, env_set
from ._memory import _is_oom



def _single_nl(atoms, cutoff: float, backend: str = "native", images: bool = False, *, hip_device=None):
    """Full neighbour list: (i, j, S) with vec = pos[j] - pos[i] + S @ cell.

    Returns int64 ``i``, ``j`` and float64 ``S``. With ``images=True`` (not for the ``"cuda"``
    backend) the arrays are returned as the search made them, without a copy where it can be avoided:
    int32 ``i``, ``j`` and int32 integer image indices ``S`` of shape ``(E, 3)``.
    """
    if backend == "hip":
        return _hip_nl_numpy(atoms, cutoff, images=images, device=hip_device)
    if backend == "cuda":
        return _cuda_nl_numpy(atoms, cutoff)
    if backend == "native":
        from . import _core

        pbc = [bool(b) for b in atoms.pbc]
        cell = np.ascontiguousarray(atoms.cell.array, dtype=np.float64)
        i, j, S = _core.neighbor_list(np.ascontiguousarray(atoms.positions, dtype=np.float64),
                                      cell, pbc, float(cutoff))
        if images:
            return (np.asarray(i, dtype=np.int32), np.asarray(j, dtype=np.int32),
                    np.asarray(S, dtype=np.int32).reshape(-1, 3))
        return (np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64),
                np.asarray(S, dtype=np.float64).reshape(-1, 3))
    i, j, S = _vesin_nl(atoms.positions, atoms.cell.array, atoms.pbc, cutoff)
    if images:
        # vesin's integer shifts are exact; a float or wider shift array is rounded to int32
        return (i.astype(np.int32, copy=False), j.astype(np.int32, copy=False),
                np.rint(S).astype(np.int32) if S.dtype.kind == "f" else S.astype(np.int32, copy=False))
    return i.astype(np.int64), j.astype(np.int64), S.astype(np.float64)


def _vesin_nl(positions, cell, pbc, cutoff: float):
    """vesin's full list of one structure, as it returns it: ``(i, j, S)`` with ``vec = pos[j] - pos[i] + S @ cell``."""
    from vesin import NeighborList

    pos = np.asarray(positions, dtype=np.float64)
    pbc = np.asarray(pbc, dtype=bool).reshape(3)
    cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    if not pbc.any():
        cell = np.zeros((3, 3))
    nl = NeighborList(cutoff=float(cutoff), full_list=True)
    return nl.compute(points=pos, box=cell, periodic=bool(pbc.all()) if pbc.all() or not pbc.any() else pbc,
                      quantities="ijS")


#: Names of the neighbour-list builders the ASE calculator and the torch-sim model take as ``neighbor_backend``.
NEIGHBOR_BACKENDS = ("native", "vesin", "cuda", "hip")


def check_neighbor_backend(backend: str) -> str:
    """Validate a ``neighbor_backend`` argument (one of :data:`NEIGHBOR_BACKENDS`), returned as given."""
    if backend not in NEIGHBOR_BACKENDS:
        raise ValueError(f"neighbor_backend must be one of {', '.join(map(repr, NEIGHBOR_BACKENDS))}, "
                         f"got {backend!r}")
    return backend


def torchsim_neighbor_list(backend: str):
    """The neighbour list ``backend`` (see :data:`NEIGHBOR_BACKENDS`) with the signature of torch-sim's lists.

    ``"cuda"`` is :func:`cuda_neighbor_list` and ``"hip"`` is :func:`hip_neighbor_list`. ``"native"`` (the C++ list, systems searched in parallel) and
    ``"vesin"`` (one call per system) search on the host and return their tensors on the device of ``positions``.
    Every function takes ``(positions, cell, pbc, cutoff, system_idx)`` and returns ``(mapping, system_mapping,
    shifts_idx)`` as :func:`cuda_neighbor_list` describes.
    """
    if check_neighbor_backend(backend) == "cuda":
        return cuda_neighbor_list
    if backend == "hip":
        return hip_neighbor_list

    def host_neighbor_list(positions, cell, pbc, cutoff, system_idx):
        import torch

        dev = positions.device
        # Copy to the host before widening: PyTorch 2.14 returns wrong values for an mps tensor converted to the CPU and
        # float64 in one ``to``.
        pos = positions.detach().cpu().to(torch.float64).contiguous()
        cells = torch.as_tensor(cell).detach().cpu().to(torch.float64).reshape(-1, 3, 3)
        pbcs = torch.as_tensor(pbc).detach().cpu().to(torch.bool).reshape(-1, 3)
        sysidx = system_idx.detach().to(device="cpu", dtype=torch.int64)
        n_systems = int(cells.shape[0])
        if pbcs.shape[0] == 1 and n_systems != 1:
            pbcs = pbcs.expand(n_systems, 3)
        if backend == "native":
            snd, rcv, esys, shifts = batched_neighbor_list(pos, cells, pbcs, float(cutoff), sysidx, n_systems)
        else:
            sysi = sysidx.numpy()
            order = np.argsort(sysi, kind="stable")
            bounds = np.searchsorted(sysi[order], np.arange(n_systems + 1))
            parts = []
            for s in range(n_systems):
                idx = order[bounds[s]:bounds[s + 1]]
                if len(idx):
                    i, j, S = _vesin_nl(pos.numpy()[idx], cells[s].numpy(), pbcs[s].numpy(), cutoff)
                    parts.append((idx[np.asarray(i, dtype=np.int64)], idx[np.asarray(j, dtype=np.int64)],
                                  np.full(len(i), s, dtype=np.int64), np.asarray(S, dtype=np.float64).reshape(-1, 3)))
            if not parts:
                e = np.zeros(0, dtype=np.int64)
                parts = [(e, e, e, np.zeros((0, 3)))]
            snd, rcv, esys, shifts = (torch.from_numpy(np.concatenate(a)) for a in zip(*parts))
        mapping = torch.stack([snd.to(torch.int64), rcv.to(torch.int64)])
        return mapping.to(dev), esys.to(device=dev, dtype=torch.int64), shifts.round().to(device=dev,
                                                                                          dtype=torch.int64)

    host_neighbor_list.__name__ = host_neighbor_list.__qualname__ = f"{backend}_neighbor_list"
    return host_neighbor_list


# per-system search frame; the layout mirrors turbomace::NlSys (240 bytes) in cuda_neighbors.hpp

_NLSYS = np.dtype([("cell", "f8", 9), ("cinv", "f8", 9), ("fmin", "f8", 3), ("fscale", "f8", 3),
                   ("bin_off", "i8"), ("n", "i4", 3), ("reach", "i4", 3), ("periodic", "i4", 3),
                   ("pad", "i4")])
assert _NLSYS.itemsize == 240


def _nl_raise(flags: int, bad_pair: int, N: int) -> None:
    """Raise the error that the search's flag bits (``err``) and ``bad_pair`` name, if any."""
    if flags & 1:
        raise RuntimeError("neighbour list: nonfinite position")
    if flags & 2:
        raise RuntimeError("neighbour list: periodic wrap count exceeds int32 range")
    if flags & 16:
        raise RuntimeError("neighbour list: nonfinite wrapped or image position")
    if flags & 4:
        raise RuntimeError(f"neighbour list: coincident atoms {bad_pair // N} and {bad_pair % N}")
    if flags & 8:
        raise RuntimeError("neighbour list: image shift exceeds int32 range")


def _nl_table_numpy(frame, cinv, pbc_np, fmin_h, fmax_h, used, cutoff: float, N: int):
    """The search's bin table with numpy (``TM_NL_TABLE=0``; the reference of :func:`_nl_table`)."""
    S = cinv.shape[0]
    # bin grid per system: half-cutoff bins along the lattice directions (a full cutoff scans about
    # 6.5x more candidates than needed); the number of bins is capped by the number of atoms
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        h = 1.0 / np.linalg.norm(cinv, axis=1)  # distance between lattice planes, (S, 3)
        extent = np.where(used[:, None], np.where(pbc_np, 1.0, np.maximum(fmax_h - fmin_h, 0.0)), 0.0)
        length = extent * h
    if not (np.isfinite(h).all() and (h > 0).all() and np.isfinite(length).all()):
        raise RuntimeError("neighbour list: coordinate range cannot represent a finite search box")
    n = np.clip(np.floor(length / (cutoff / 2.0)), 1, 1024).astype(np.int64)
    total = float(n.prod(axis=1).sum())
    max_bins = 8.0 * N + 64.0 * S
    if total > max_bins:
        n = np.maximum(1, (n * np.cbrt(max_bins / total)).astype(np.int64))
    width = length / n
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        reach = np.where(width > 0, np.ceil(cutoff / width), 1.0)
    reach = np.where(pbc_np, np.maximum(reach, 1.0), np.clip(reach, 1.0, n))
    # at most 2^20 bins on each side, and at most 2^31 - 1 bin offsets scanned per atom, (2 reach + 1) per
    # direction multiplied (the Metal kernel counts them in int)
    if (reach > (1 << 20)).any() or ((2.0 * reach + 1.0).prod(axis=1) > 2**31 - 1).any():
        raise RuntimeError("neighbour list: periodic image count exceeds integer range")
    scaled = ~pbc_np & (extent > 0) & (n > 1)
    fscale = np.where(scaled, n / np.where(scaled, extent, 1.0), 0.0)
    nbins = n.prod(axis=1)
    tab = np.zeros(S, dtype=_NLSYS)
    tab["cell"], tab["cinv"] = frame.reshape(S, 9), cinv.reshape(S, 9)
    tab["fmin"] = np.where(used[:, None] & ~pbc_np, fmin_h, 0.0)
    tab["fscale"], tab["n"], tab["reach"], tab["periodic"] = fscale, n, reach.astype(np.int64), pbc_np
    tab["bin_off"] = np.concatenate([[0], np.cumsum(nbins)[:-1]])
    total_bins = int(nbins.sum())
    return tab, total_bins


def _nl_table(frame, cinv, pbc_np, fmin_h, fmax_h, used, cutoff: float, N: int):
    """``(tab, total_bins)``: one ``_NLSYS`` row per system and the number of bins.

    ``frame``/``cinv`` (S, 3, 3), ``pbc_np`` (S, 3) bool, ``fmin_h``/``fmax_h`` (S, 3) the fractional extent of the atoms
    on non-periodic axes, ``used`` (S,) bool: systems with atoms. Built by ``_core.nl_table`` in one call (about
    40 small numpy operations cost 0.15-0.25 ms per rebuild), operation for operation the numpy code of
    :func:`_nl_table_numpy`, so the table is bit-identical; ``TM_NL_TABLE=0`` uses the numpy code (A/B)."""
    from . import _core

    if os.environ.get("TM_NL_TABLE", "") == "0" or not hasattr(_core, "nl_table"):
        return _nl_table_numpy(frame, cinv, pbc_np, fmin_h, fmax_h, used, cutoff, N)
    S = cinv.shape[0]
    tab = np.zeros(S, dtype=_NLSYS)
    args = (np.ascontiguousarray(frame, dtype=np.float64), np.ascontiguousarray(cinv, dtype=np.float64),
            np.ascontiguousarray(pbc_np, dtype=bool).view(np.uint8), np.ascontiguousarray(fmin_h, dtype=np.float64),
            np.ascontiguousarray(fmax_h, dtype=np.float64), np.ascontiguousarray(used, dtype=bool).view(np.uint8),
            float(cutoff), int(N))
    raw = tab.view(np.uint8)
    code, total_bins = _core.nl_table(*args, 0.0, raw)
    if code == 3:  # more bins than 8 N + 64 S: scale them down by numpy's cube root, as the numpy code does
        code, total_bins = _core.nl_table(*args, float(np.cbrt((8.0 * N + 64.0 * S) / float(total_bins))), raw)
    if code == 1:
        raise RuntimeError("neighbour list: coordinate range cannot represent a finite search box")
    if code == 2:
        raise RuntimeError("neighbour list: periodic image count exceeds integer range")
    return tab, int(total_bins)


_HOST_EXTENT_MAX_ATOMS = 16384  # the host pass is O(N); the device read it replaces costs about 0.5 ms at any size
# ``_core.nl_extent`` is one block (it takes up to 2^18 atoms). It beats torch's parallel reductions for searches of a
# few thousand atoms (clusters, C60 crystals, slabs) and no longer does at about 15000, so it is used for the small sizes.
_KERNEL_EXTENT_MAX_ATOMS = 4096
# above 4096 atoms ``nl_extent`` runs a multi-block kernel (TM_NL_EXTENT_MB, default on), which serves any size
_KERNEL_EXTENT_MB_MAX_ATOMS = 1 << 30


def _kernel_extent_max(core) -> int:
    """Largest search that reads its extent with ``_core.nl_extent`` (TM_NL_EXTENT_MB=0: the one-block limit)."""
    if getattr(core, "nl_extent_mb", False) and os.environ.get("TM_NL_EXTENT_MB", "") != "0":
        return _KERNEL_EXTENT_MB_MAX_ATOMS
    return _KERNEL_EXTENT_MAX_ATOMS


def _extent_exact(cinv, pbc_np) -> bool:
    """Whether every coordinate whose extent the search reads is a single product: on each non-periodic axis ``j`` of
    each system, column ``j`` of the inverse frame has one non-zero entry, so ``f_j = sum_i x_i cinv[i, j]`` is that
    product and two exact zeros whatever the order or contraction of the sum. Then NumPy, the ``nl_extent`` kernel and
    torch's ``einsum`` give the same ``f_j`` bit for bit, and with it the same bin table and edges."""
    return not (~pbc_np & ((cinv != 0).sum(axis=1) != 1)).any()


def _host_extent(host_extent, cinv, pbc_np, N: int, S: int):
    """``(fmin, fmax, used)`` of the GPU search's non-periodic branch, taken from host positions, or ``None``.

    ``host_extent`` is ``(positions (N, 3) float64, counts (S,))`` with the atoms grouped by system in order, as
    :meth:`TurboMACE.compute` has them. The search read this extent on the device: about seven small launches and a
    synchronisation, 0.5 ms per call for a molecule, a cluster or a slab. The host values are used only when they are
    the device's values bit for bit, so the bin table and the edges do not change: on every axis whose extent is read
    (the non-periodic ones) the coordinate ``f_j = sum_i x_i cinv[i, j]`` must be a single product, the other two terms
    exact zeros. That holds without a periodic axis (the frame is the identity) and for a slab whose non-periodic
    lattice vector is orthogonal to the others. Anything else returns ``None`` and the device computes the extent as
    before, as it does above ``_HOST_EXTENT_MAX_ATOMS`` atoms, where the host pass would cost more than the device's.
    ``TM_NL_HOST_EXTENT=0`` always returns ``None`` (A/B)."""
    if N > _HOST_EXTENT_MAX_ATOMS or os.environ.get("TM_NL_HOST_EXTENT", "") == "0":
        return None
    pos_h, counts = host_extent
    counts = np.asarray(counts, dtype=np.int64)
    if pos_h.shape != (N, 3) or pos_h.dtype != np.float64 or counts.shape != (S,) or int(counts.sum()) != N:
        return None
    if not _extent_exact(cinv, pbc_np):
        return None
    used = counts > 0
    with np.errstate(over="ignore", invalid="ignore"):
        if S == 1:
            f = pos_h if not pbc_np.any() else pos_h @ cinv[0]  # (no periodic axis: the frame is the identity)
            fmin, fmax = f.min(axis=0)[None], f.max(axis=0)[None]
        else:
            f = np.einsum("ni,nij->nj", pos_h, np.repeat(cinv, counts, axis=0))
            starts = (np.cumsum(counts) - counts)[used]
            fmin, fmax = np.full((S, 3), np.inf), np.full((S, 3), -np.inf)
            fmin[used], fmax[used] = np.minimum.reduceat(f, starts, axis=0), np.maximum.reduceat(f, starts, axis=0)
    return fmin, fmax, used


def _check_cutoff(cutoff: float) -> None:
    """The cutoff check of the GPU searches (CUDA, Metal)."""
    if not (math.isfinite(cutoff) and cutoff > 0 and math.isfinite(cutoff * cutoff) and cutoff * cutoff > 0):
        raise RuntimeError("neighbour list: cutoff and its square must be finite and positive")


def _check_cells(cell_np, N: int) -> None:
    """The cell checks of the GPU searches: some cell when there are atoms, and finite values."""
    if int(cell_np.shape[0]) == 0 and N:
        raise ValueError("neighbour list: system_idx must be in [0, number of cells)")
    if not np.isfinite(cell_np).all():
        raise RuntimeError("neighbour list: cell must contain only finite values")


_DEPENDENT = "neighbour list: singular cell (the periodic cell vectors are linearly dependent)"


def _det(cells):
    """``np.linalg.det`` of a cell or stack of cells, NaN where a cell has a nonfinite entry: some LAPACKs (OpenBLAS
    0.3.34 on arm64) return 0.0 for a matrix holding a NaN, which would make a nonfinite cell look singular."""
    cells = np.asarray(cells)
    with np.errstate(over="ignore", invalid="ignore"):
        det = np.linalg.det(cells)
    return np.where(np.isfinite(cells).all(axis=(-2, -1)), det, np.nan)


def _open_frame(cell, pbc):
    """The search frame of one partially periodic cell that is singular: ``cell`` (3, 3) with every non-periodic
    row replaced by a unit vector orthogonal to the periodic rows (a slab: the unit normal of its two periodic rows; a
    wire: two unit vectors orthogonal to its periodic row and to each other), as the native search (``neighbors.cpp``
    ``open_frame``) completes it. The searches use it only for the fractional coordinates of the wrap and the bins: the
    image shifts along non-periodic directions are zero, so the edges are those of any invertible cell with the same
    periodic rows. Raises ``RuntimeError`` when the cell is periodic in all three directions ("singular cell") or its
    periodic rows are themselves dependent."""
    rows = [[float(v) for v in r] for r in np.asarray(cell, dtype=np.float64).reshape(3, 3)]
    act = [k for k in range(3) if pbc[k]]
    if len(act) == 3:
        raise RuntimeError("neighbour list: singular cell")

    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

    def unit(a):
        n = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
        return [v / n for v in a] if 0.0 < n < math.inf else None

    if len(act) == 2:
        comp = [unit(cross(rows[act[0]], rows[act[1]]))]
    else:
        a, comp = unit(rows[act[0]]), [None]
        if a is not None:
            t = [0.0, 0.0, 0.0]
            t[min(range(3), key=lambda c: abs(a[c]))] = 1.0  # the axis least aligned with the periodic row
            u = unit(cross(a, t))
            comp = [u, None if u is None else unit(cross(a, u))]
    if any(c is None for c in comp):
        raise RuntimeError(_DEPENDENT)
    for k, c in zip([k for k in range(3) if not pbc[k]], comp):
        rows[k] = c
    frame = np.array(rows)
    with np.errstate(all="ignore"):
        if not abs(np.linalg.det(frame)) > 1e-12:
            raise RuntimeError(_DEPENDENT)
    return frame


def _open_frames(cell_h, pbc_h):
    """Host cells ``(S, 3, 3)`` with every partially periodic one that the searches find singular replaced by its search
    frame (:func:`_open_frame`), where it has one; ``cell_h`` itself when none is. For the MD driver's failure paths,
    which judge a structure's cell as the searches do."""
    pbc_h = np.asarray(pbc_h, dtype=bool).reshape(-1, 3)
    det = _det(cell_h)
    out = cell_h
    for s in np.flatnonzero(np.isfinite(det) & ~(np.abs(det) > 1e-12) & pbc_h.any(1) & ~pbc_h.all(1)):
        try:
            f = _open_frame(cell_h[s], pbc_h[s])
        except RuntimeError:
            continue
        out = cell_h.copy() if out is cell_h else out
        out[s] = f
    return out


def _search_frames(cell_np, pbc_np, lin=None, per_system=False):
    """``(frame, cinv)`` of the GPU searches: the cell itself where something is periodic (it must be invertible, but
    for a partially periodic cell that is singular along its open directions: :func:`_open_frame`), else the identity,
    and the inverse of that frame.

    The determinants and inverses are stacked LAPACK calls (the same per-matrix results as one call per system); ``lin``
    gives the caller's ``(det, cinv)`` of every cell instead (CUDA drivers), ``per_system`` one call per system
    (CUDA's ``TM_NL_PREP=0`` A/B path).
    """
    S = int(cell_np.shape[0])
    per = pbc_np.any(axis=1)
    frame, cinv = cell_np.copy(), np.empty_like(cell_np)
    if per_system:
        for s in range(S):
            if per[s]:
                det = _det(cell_np[s])
                if not np.isfinite(det):
                    raise RuntimeError("neighbour list: nonfinite cell determinant")
                if not abs(det) > 1e-12:
                    frame[s] = _open_frame(cell_np[s], pbc_np[s])
                    cinv[s] = np.linalg.inv(frame[s])
                else:
                    cinv[s] = np.linalg.inv(cell_np[s])
            else:
                frame[s], cinv[s] = np.eye(3), np.eye(3)
        per = per[:0]
    else:
        frame[~per] = np.eye(3)
        cinv[~per] = np.eye(3)
    if per.any():
        cp = cell_np[per]
        if lin is not None:  # the caller's stacked LAPACK results of every cell (the same per-matrix values)
            det = np.where(np.isfinite(cp).all(axis=(1, 2)), lin[0][per], np.nan)
        else:
            det = _det(cp)
        nonfinite = ~np.isfinite(det)
        bad = nonfinite | ~(np.abs(det) > 1e-12)
        if bad.any():
            # in system order: a nonfinite determinant or a singular cell periodic in all three directions raises; a
            # partially periodic singular cell takes its open frame
            idx = np.flatnonzero(per)
            for k in np.flatnonzero(bad):
                if nonfinite[k]:
                    raise RuntimeError("neighbour list: nonfinite cell determinant")
                frame[idx[k]] = _open_frame(cell_np[idx[k]], pbc_np[idx[k]])
            good = idx[~bad]
            if good.size:
                cinv[good] = lin[1][good] if lin is not None and lin[1] is not None else np.linalg.inv(cp[~bad])
            cinv[idx[bad]] = np.linalg.inv(frame[idx[bad]])
        else:
            cinv[per] = lin[1][per] if lin is not None else np.linalg.inv(cp)
    if not np.isfinite(cinv).all():
        raise RuntimeError("neighbour list: nonfinite inverse cell")
    return frame, cinv


def _nl_cell_pbc(cell, pbc, cpu_first: bool):
    """Checked ``(cell (S, 3, 3), pbc (S, 3))`` host arrays of a torch-sim style neighbour-list call: float64 row-vector
    cells (``(3, 3)`` is one system) and bool flags (``(3,)`` applies to every system).

    A tensor cell is converted to float64 on its device and then copied (CUDA), or copied first (``cpu_first``: mps has
    no float64).
    """
    import torch

    if torch.is_tensor(cell):
        c = cell.detach()
        c = c.cpu().to(torch.float64) if cpu_first else c.to(torch.float64).cpu()
    cell_np = np.ascontiguousarray(c.numpy() if torch.is_tensor(cell) else np.asarray(cell, dtype=np.float64))
    if cell_np.shape == (3, 3):
        cell_np = cell_np[None]
    if cell_np.ndim != 3 or cell_np.shape[1:] != (3, 3):
        raise ValueError("cell must have shape (3, 3) or (n_systems, 3, 3)")
    S = cell_np.shape[0]
    pbc_arr = np.asarray(pbc.detach().cpu().numpy() if torch.is_tensor(pbc) else pbc, dtype=bool)
    if pbc_arr.shape == (3,):
        pbc_arr = np.tile(pbc_arr, (S, 1))
    if pbc_arr.shape != (S, 3):
        raise ValueError("pbc must have shape (3,) or (n_systems, 3)")
    return cell_np, pbc_arr


def _host_search_table(cell_np, pbc_np, cutoff: float, N: int, host_extent):
    """``(table as uint8, total_bins)`` of the GPU search, made on the host for the engine's own search
    (``engine.prepare_graph_search``): the table :func:`_cuda_nl_search` uploads, or ``None`` when it needs the
    device (:func:`_host_extent`)."""
    _check_cells(cell_np, N)
    S = int(cell_np.shape[0])
    frame, cinv = _search_frames(cell_np, pbc_np)
    if pbc_np.all():
        fmin_h = fmax_h = np.zeros((S, 3))
        used = np.ones(S, dtype=bool)
    else:
        ext = _host_extent(host_extent, cinv, pbc_np, N, S)
        if ext is None:
            return None
        fmin_h, fmax_h, used = ext
        if not (np.isfinite(fmin_h[used]).all() and np.isfinite(fmax_h[used]).all()):
            raise RuntimeError("neighbour list: nonfinite position")
    tab, total_bins = _nl_table(frame, cinv, pbc_np, fmin_h, fmax_h, used, cutoff, N)
    return tab.view(np.uint8), total_bins


def _cuda_nl_core(pos, cell_np, pbc_np, cutoff: float, sysidx, self_interaction: bool = False, cells=None,
                  receiver_limit: int = -1, counts_only: bool = False, prep=None,
                  trusted_system: bool = False, lin=None, host_extent=None, ws=None):
    """:func:`_cuda_nl_search`, with a CUDA out-of-memory error from the native code raised as
    ``torch.cuda.OutOfMemoryError`` (as ``TurboMACE.compute_torch`` does), so callers that back off on
    OOM (torch-sim's autobatchers, ``turbomace.relax``) recognise it."""
    import torch

    try:
        if cells is not None and getattr(torch.version, "hip", None):
            # Retained search buffers need mutation counters even inside a driver's inference_mode.
            with torch.inference_mode(False), torch.no_grad():
                for field in ("_hip_search", "counts", "n_edges", "ghost_counts", "receiver_limit"):
                    cells.pop(field, None)
                if trusted_system and sysidx.is_inference():
                    sysidx = sysidx.clone()
                return _cuda_nl_search(pos, cell_np, pbc_np, cutoff, sysidx, self_interaction, cells,
                                       receiver_limit, counts_only, prep, trusted_system, lin, host_extent, ws)
        return _cuda_nl_search(pos, cell_np, pbc_np, cutoff, sysidx, self_interaction, cells, receiver_limit, counts_only,
                               prep, trusted_system, lin, host_extent, ws)
    except RuntimeError as exc:
        if _is_oom(exc) and not isinstance(exc, torch.cuda.OutOfMemoryError):
            backend = "HIP" if getattr(torch.version, "hip", None) else "CUDA"
            raise torch.cuda.OutOfMemoryError(f"{backend} out of memory in the TurboMACE neighbour list ({exc})") from exc
        raise


def _cuda_nl_search(pos, cell_np, pbc_np, cutoff: float, sysidx, self_interaction: bool = False, cells=None,
                    receiver_limit: int = -1, counts_only: bool = False, prep=None, trusted_system: bool = False,
                    lin=None, host_extent=None, ws=None):
    """Cell-list neighbour search on the GPU. Returns ``(snd, rcv, shift)`` int32 CUDA tensors.

    ``host_extent``: ``(positions, counts)`` on the host with the atoms grouped by system in order; lets the search of
    a structure with a non-periodic axis skip its device read of the atoms' extent (:func:`_host_extent`).

    ``cells``: a dict that receives the cell list the search used (``tab``, ``bin_id``, ``wrap``, ``xw``,
    ``order``, ``bin_start``, ``system``, ``cutoff``, ``self_interaction``), so the engine can regenerate a
    receiver's edges in the same order later (``engine.regen_edges``).

    ``counts_only`` (needs ``cells``; a bool, or a callable of the edge count that returns one): skip the fill pass and the edge arrays, return ``(None, None, None)`` and put the
    search's per-atom degree (``counts``, int64, input order: also the receiver degree of this symmetric list) and the
    edge count (``n_edges``) in ``cells``; the engine builds its graph from them (``prepare_graph_counts``) and
    regenerates every edge from the cell list. With ``receiver_limit`` (a domain's owned atoms first)
    ``counts`` holds the receiver degrees (all neighbours of an owned atom, 0 for the rest) and ``ghost_counts`` each
    owned atom's neighbours past the limit (one more count pass).

    ``lin``: ``(det, cinv)``, the caller's stacked ``np.linalg.det`` and ``np.linalg.inv`` of every cell in ``cell_np``
    (the drivers' rebuilds share them with the skin reference); LAPACK gives each matrix the same result in any
    stack, so the edges are those of a search without it.

    ``ws``: a dict that receives the uploaded bin table of this search as ``ws["tab_out"]`` (``None`` until it
    exists), so the drivers' skin reference can keep views of its frames and inverses
    (``_skin_reference_host``).

    ``pos`` is a float64 CUDA tensor ``(N, 3)``, ``cell_np`` the row-vector cells ``(S, 3, 3)`` and
    ``pbc_np`` the periodic flags ``(S, 3)`` as host numpy arrays, ``sysidx`` the system of every atom
    (int64 CUDA tensor, any order). The edge ``k`` runs from atom ``snd[k]`` to ``rcv[k]`` with the
    vector ``pos[rcv] - pos[snd] + shift @ cell``.
    """
    import torch

    hip = bool(getattr(torch.version, "hip", None))
    if hip:
        from ._hip_backend import check_tensor_runtime, load_backend

        _core = load_backend()
        if not getattr(_core, "has_experimental_neighbors", False):
            raise NotImplementedError("this HIP extension lacks the experimental neighbour search")
        check_tensor_runtime(_core, torch, pos.device.index)
        if counts_only is not False and not hasattr(_core, "_nl_receiver_counts"):
            raise NotImplementedError("rebuild the HIP extension for counts-only neighbour search")
    else:
        from . import _core
        if not getattr(_core, "has_cuda", False):
            raise RuntimeError("turbomace was built without CUDA support (no nvcc at build time)")
    _check_cutoff(cutoff)
    dev = pos.device
    if ws is not None:
        ws["tab_out"] = None  # set below once this search has its table
    N, S = int(pos.shape[0]), int(cell_np.shape[0])
    _check_cells(cell_np, N)
    all_periodic = bool(pbc_np.all())
    key = (float(cutoff), N, S, bool(self_interaction))
    # a caller that repeats the search of the same cells (prep: fixed-cell MD rebuilds) keeps the host-side preparation
    cached = prep.get("search") if prep is not None and cells is None and all_periodic and N else None
    if cached is not None and cached[0] != key:
        cached = None
    if cached is None:
        # frames: the cell itself where something is periodic (it must be invertible), else the identity
        # (stacked LAPACK calls: the same per-matrix results as one call per system, without a Python loop that cost
        # about 1 ms per rebuild of a relaxation batch of ~100 systems; TM_NL_PREP=0: one call per system, A/B)
        frame, cinv = _search_frames(cell_np, pbc_np, lin=lin, per_system=env_off("TM_NL_PREP"))
        if N == 0:
            return (torch.empty(0, dtype=torch.int32, device=dev), torch.empty(0, dtype=torch.int32, device=dev),
                    torch.empty((0, 3), dtype=torch.int32, device=dev))
    with torch.cuda.device(dev):
        current = torch.cuda.current_stream(dev)
        stream = current.cuda_stream
        if hip:
            # The final fill is asynchronous. Retain caller storage on this
            # stream, including cached metadata allocated on an earlier one.
            pos.record_stream(current)
            sysidx.record_stream(current)
        if cached is not None:
            safe, bad_sys, total_bins, tab_t = cached[1:]
        else:
            # The range of system_idx is checked after the kernels (together with their error flags): the
            # kernels and the indexing below use a clamped copy so that a bad index cannot fault the device.
            if trusted_system:  # the caller built system_idx itself (compute()): in range by construction
                safe, bad_sys = sysidx, None
            else:
                safe = sysidx.clamp(0, max(S - 1, 0))
                bad_sys = ((sysidx < 0) | (sysidx >= S)).any()
            if all_periodic:  # every axis wraps into [0, 1): nothing to learn from the positions
                fmin_h = fmax_h = np.zeros((S, 3))
                used = np.ones(S, dtype=bool)
            else:  # non-periodic axes are binned over the extent of the atoms
                ext = _host_extent(host_extent, cinv, pbc_np, N, S) if host_extent is not None else None
                if ext is not None:  # the caller's host positions give the same values without the device
                    fmin_h, fmax_h, used = ext
                elif (N <= _kernel_extent_max(_core) and hasattr(_core, "nl_extent") and _extent_exact(cinv, pbc_np)
                      and os.environ.get("TM_NL_EXTENT_KERNEL", "") != "0"):
                    # positions that live on the device (the drivers' rebuilds): one kernel and one read instead of
                    # the torch chain below, with its values where each coordinate is a single product
                    cinv_t = torch.from_numpy(cinv).to(dev)
                    ext_t = torch.empty(7 * S + 1, dtype=torch.int64, device=dev)
                    _core.nl_extent(N, pos.data_ptr(), safe.data_ptr(), cinv_t.data_ptr(), S, ext_t.data_ptr(), stream)
                    meta = ext_t.cpu().numpy()  # synchronises
                    if meta[7 * S]:
                        raise RuntimeError("neighbour list: nonfinite position")
                    fmin_h = meta[:3 * S].view(np.float64).reshape(S, 3)
                    fmax_h = meta[3 * S:6 * S].view(np.float64).reshape(S, 3)
                    used = meta[6 * S:7 * S] > 0
                else:
                    cinv_t = torch.from_numpy(cinv).to(dev)
                    f = torch.einsum("ni,nij->nj", pos, cinv_t[safe])
                    idx = safe[:, None].expand(-1, 3)
                    inf = torch.full((S, 3), float("inf"), dtype=torch.float64, device=dev)
                    fmin = inf.scatter_reduce(0, idx, f, "amin", include_self=True)
                    fmax = (-inf).scatter_reduce(0, idx, f, "amax", include_self=True)
                    count = torch.bincount(safe, minlength=S)
                    meta = torch.cat([fmin.flatten(), fmax.flatten(), count.double()]).cpu().numpy()  # synchronises
                    fmin_h, fmax_h, count_h = meta[:3 * S].reshape(S, 3), meta[3 * S:6 * S].reshape(S, 3), meta[6 * S:]
                    used = count_h > 0
                if not (np.isfinite(fmin_h[used]).all() and np.isfinite(fmax_h[used]).all()):
                    raise RuntimeError("neighbour list: nonfinite position")
            tab, total_bins = _nl_table(frame, cinv, pbc_np, fmin_h, fmax_h, used, cutoff, N)
            tab_t = torch.from_numpy(tab.view(np.uint8)).to(dev)
            if prep is not None and cells is None and all_periodic:
                prep["search"] = (key, safe, bad_sys, total_bins, tab_t)
        if ws is not None:  # the skin reference reads the frames and inverses from this table (_skin_reference_host)
            ws["tab_out"] = tab_t
        if hip:
            safe.record_stream(current)
            tab_t.record_stream(current)
        fused = (not hip and bad_sys is None and cells is None and counts_only is False
                 and hasattr(_core, "nl_prep_small") and os.environ.get("TM_NL_FUSE_SMALL", "1") != "0")
        radix = False
        if (fused and 4096 < N <= 131072 and 0 < total_bins <= 16777216 and S == 1
                and hasattr(_core, "_nl_radix")):
            capability = torch.cuda.get_device_capability(dev)
            # Rebuilding a large, fixed-cell native list retains the search
            # table. Stable radix order preserves the row order within bins.
            large = N <= 65536 and prep is not None and prep.get("sm80_rebuild", False)
            radix = capability == (10, 0) or (capability == (8, 0) and (N <= 8192 or large))
        if fused and (N <= 4096 or radix):
            # Byte offsets in one allocation on the caller's stream. Pad
            # the four int64 rows and the three doubles per atom to 256-byte
            # strides. The final three int32 wraps per atom need no padding.
            step = (8 * N + 255) & ~255
            work = torch.empty(7 * step + 12 * N, dtype=torch.uint8, device=dev)
            bin_id_ptr = work.data_ptr()
            order_ptr, counts_ptr, starts_ptr = bin_id_ptr + step, bin_id_ptr + 2 * step, bin_id_ptr + 3 * step
            xw_ptr, wrap_ptr = bin_id_ptr + 4 * step, bin_id_ptr + 7 * step
            bin_start = torch.empty(total_bins + 1, dtype=torch.int64, device=dev)
            status = torch.empty(4, dtype=torch.int64, device=dev)
            sp_ = status.data_ptr()
            if radix:
                # Stable bin order and the same status/scan contract as the small list.
                status.zero_()
                _core.nl_assign(N, pos.data_ptr(), safe.data_ptr(), tab_t.data_ptr(), bin_id_ptr,
                                wrap_ptr, xw_ptr, sp_, stream)
                args = (N, total_bins, bin_id_ptr, counts_ptr, starts_ptr,
                        order_ptr, bin_start.data_ptr(), sp_)
                size = _core._nl_radix(*args, 0, 0, stream)
                scratch = torch.empty(size, dtype=torch.uint8, device=dev)
                _core._nl_radix(*args, scratch.data_ptr(), size, stream)
                del scratch  # no later pass needs the sort workspace on this stream
            else:
                _core.nl_prep_small(N, pos.data_ptr(), safe.data_ptr(), tab_t.data_ptr(), total_bins, bin_id_ptr,
                                    wrap_ptr, xw_ptr, order_ptr, bin_start.data_ptr(), sp_, stream)
            common = (N, pos.data_ptr(), safe.data_ptr(), tab_t.data_ptr(), bin_id_ptr, wrap_ptr,
                      xw_ptr, order_ptr, bin_start.data_ptr(), float(cutoff), bool(self_interaction))
            _core.nl_pairs(False, *common, counts_ptr, 0, 0, 0, sp_, sp_ + 16, stream, int(receiver_limit))
            _core.nl_scan(N, counts_ptr, starts_ptr, sp_, stream)
            st = status.cpu().numpy()  # (one synchronisation)
            _nl_raise(int(st[0]), int(st[2]), N)
            n_edges = int(st[1])
            snd = torch.empty(n_edges, dtype=torch.int32, device=dev)
            rcv = torch.empty(n_edges, dtype=torch.int32, device=dev)
            shift = torch.empty((n_edges, 3), dtype=torch.int32, device=dev)
            if n_edges:
                _core.nl_pairs(True, *common, starts_ptr, snd.data_ptr(), rcv.data_ptr(), shift.data_ptr(),
                               sp_, sp_ + 16, stream, int(receiver_limit))
            del work  # all uses have been enqueued on the allocating stream
            return snd, rcv, shift
        # assign atoms to bins, sort them (stable, so the order inside a bin is the atom order)
        bin_id = torch.empty(N, dtype=torch.int64, device=dev)
        wrap = torch.empty((N, 3), dtype=torch.int32, device=dev)
        xw = torch.empty((N, 3), dtype=torch.float64, device=dev)
        err = torch.zeros(1, dtype=torch.int32, device=dev)
        bad = torch.full((1,), 1 << 62, dtype=torch.int64, device=dev)
        assign = _core._nl_assign if hip else _core.nl_assign
        pairs = _core._nl_pairs if hip else _core.nl_pairs
        assign(N, pos.data_ptr(), safe.data_ptr(), tab_t.data_ptr(), bin_id.data_ptr(),
               wrap.data_ptr(), xw.data_ptr(), err.data_ptr(), stream, *((S,) if hip else ()))
        order = torch.argsort(bin_id, stable=True)
        bin_start = torch.searchsorted(bin_id[order], torch.arange(total_bins + 1, dtype=torch.int64, device=dev))
        counts = torch.empty(N, dtype=torch.int64, device=dev)
        common = (N, pos.data_ptr(), safe.data_ptr(), tab_t.data_ptr(), bin_id.data_ptr(), wrap.data_ptr(),
                  xw.data_ptr(), order.data_ptr(), bin_start.data_ptr(), float(cutoff), bool(self_interaction))
        pairs(False, *common, counts.data_ptr(), 0, 0, 0, err.data_ptr(), bad.data_ptr(), stream,
              int(receiver_limit), *((S, total_bins, 0) if hip else ()))
        offsets = torch.cumsum(counts, 0)
        parts = [err[0].to(torch.int64), offsets[-1], bad[0]] + ([] if bad_sys is None else [bad_sys.to(torch.int64)])
        status = torch.stack(parts).cpu().numpy()
        flags, n_edges, bad_pair = int(status[0]), int(status[1]), int(status[2])  # (one synchronisation)
        if len(status) > 3 and status[3]:
            raise ValueError("neighbour list: system_idx must be in [0, number of cells)")
        if flags & 1:
            raise RuntimeError("neighbour list: nonfinite position")
        if flags & 2:
            raise RuntimeError("neighbour list: periodic wrap count exceeds int32 range")
        if flags & 16:
            raise RuntimeError("neighbour list: nonfinite wrapped or image position")
        if flags & 4:
            raise RuntimeError(f"neighbour list: coincident atoms {bad_pair // N} and {bad_pair % N}")
        if flags & 8:
            raise RuntimeError("neighbour list: image shift exceeds int32 range")
        if callable(counts_only):  # decided from the edge count, which only the count pass knows
            counts_only = bool(counts_only(n_edges)) and cells is not None
        counts_only = bool(counts_only) and n_edges > 0
        if counts_only:
            if cells is None:
                raise ValueError("counts_only needs a cells dict")
            extra = {}
            if hip:
                if max(N, S, total_bins + 1, n_edges) >= 2**31 - 1:
                    raise ValueError("HIP counts-only graph sizes must stay below INT32_MAX")
                # The forward count validated all geometry. Reuse its storage for incoming degrees,
                # testing each candidate in the exact order of operands of the sender's pair test.
                # Periodic image rounding at the cutoff need not give symmetric degrees.
                _core._nl_receiver_counts(False, *common, counts.data_ptr(), 0, 0, 0, err.data_ptr(),
                                          bad.data_ptr(), stream, int(receiver_limit), S, total_bins, 0)
                extra["receiver_limit"] = int(receiver_limit)
            elif 0 <= receiver_limit < N:
                # A domain: the pass above counted each atom's neighbours below the limit, its edges as a
                # sender. A receiver's edges come from all its neighbours (the pair test is symmetric), so count again
                # without the limit: owned atoms receive that many, ghosts none, and an owned atom with neighbours
                # past the limit has a ghost sender (a boundary row). The edge count is the same sum either way.
                full = torch.empty_like(counts)
                _core.nl_pairs(False, *common, full.data_ptr(), 0, 0, 0, err.data_ptr(), bad.data_ptr(),
                               stream, -1)
                lim = int(receiver_limit)
                ghost = full - counts
                full[lim:] = 0
                ghost[lim:] = 0
                counts, extra = full, dict(ghost_counts=ghost)
            cells.update(tab=tab_t, bin_id=bin_id, wrap=wrap, xw=xw, order=order, bin_start=bin_start, system=safe,
                         cutoff=float(cutoff), self_interaction=bool(self_interaction), n_systems=S, counts=counts,
                         n_edges=n_edges, **extra)
            if hip:
                from ._hip_counts import record

                record(cells, current, N, n_edges, receiver_limit)
            return None, None, None
        if hip and not 0 <= n_edges < 2**31:
            raise ValueError("HIP neighbour list must fit int32 edge ids")
        snd = torch.empty(n_edges, dtype=torch.int32, device=dev)
        rcv = torch.empty(n_edges, dtype=torch.int32, device=dev)
        shift = torch.empty((n_edges, 3), dtype=torch.int32, device=dev)
        if n_edges:
            starts = offsets - counts
            pairs(True, *common, starts.data_ptr(), snd.data_ptr(), rcv.data_ptr(), shift.data_ptr(),
                  err.data_ptr(), bad.data_ptr(), stream, int(receiver_limit),
                  *((S, total_bins, n_edges) if hip else ()))
        if cells is not None:
            cells.update(tab=tab_t, bin_id=bin_id, wrap=wrap, xw=xw, order=order, bin_start=bin_start, system=safe,
                         cutoff=float(cutoff), self_interaction=bool(self_interaction), n_systems=S)
            if hip and n_edges:
                from ._hip_counts import record

                record(cells, current, N, n_edges, receiver_limit, (snd, rcv, shift))
        return snd, rcv, shift


def cuda_neighbor_list(positions, cell, pbc, cutoff, system_idx, self_interaction: bool = False):
    """Batched neighbour list on the GPU, with the signature of torch-sim's neighbour lists.

    A cell list with half-cutoff bins along the lattice directions; the systems of a batch may be in
    any order and have different cells. It is deterministic (same inputs give the same edges in the
    same order) and works for periodic, partially periodic and non-periodic systems, including cells
    shorter than the cutoff. Pass it as ``TorchSimModel(..., neighbor_list_fn=cuda_neighbor_list)``.

    Parameters
    ----------
    positions : torch.Tensor
        Atomic positions ``(N, 3)`` on a CUDA device (any float dtype; evaluated in float64).
    cell : torch.Tensor
        Row-vector cells ``(S, 3, 3)`` or ``(3, 3)``. Ignored (may be zero) for a system without
        periodic directions.
    pbc : torch.Tensor or sequence of bool
        Periodic flags ``(3,)`` (all systems) or ``(S, 3)``.
    cutoff : float or torch.Tensor
        Neighbour cutoff in the units of ``positions``; pairs with ``|d| < cutoff`` are listed.
    system_idx : torch.Tensor
        System of every atom ``(N,)``, values in ``[0, S)``, in any order. Atoms of different systems
        are never paired.
    self_interaction : bool, optional
        Also list each atom paired with itself (zero shift). Periodic self-images are always listed.

    Returns
    -------
    mapping : torch.Tensor
        ``(2, E)`` int64: sender ``mapping[0]`` and receiver ``mapping[1]`` of each edge. Both
        directions of every pair are listed.
    system_mapping : torch.Tensor
        ``(E,)`` int64: system of each edge.
    shifts_idx : torch.Tensor
        ``(E, 3)`` int64 integer lattice shifts: the edge vector is
        ``positions[mapping[1]] - positions[mapping[0]] + shifts_idx @ cell[system]``.

    Raises
    ------
    RuntimeError
        If turbomace was built without CUDA, the cutoff is not finite and positive, a cell or position
        is not finite, a periodic cell is singular, two atoms coincide exactly (also across a periodic
        image), or a periodic wrap or image shift does not fit into int32.
    torch.cuda.OutOfMemoryError
        If the GPU runs out of memory (also for allocations inside the native search).
    ValueError
        If the shapes are wrong, ``positions`` is not on a CUDA device or ``system_idx`` is out of range.
    """
    import torch

    pos, cell_np, pbc_arr, sysidx = _cuda_nl_args(positions, cell, pbc, system_idx)
    snd, rcv, shift = _cuda_nl_core(pos, cell_np, pbc_arr, float(cutoff), sysidx, bool(self_interaction))
    mapping = torch.stack([snd, rcv]).to(torch.int64)
    return mapping, sysidx[mapping[0]], shift.to(torch.int64)


def hip_neighbor_list(positions, cell, pbc, cutoff, system_idx, self_interaction: bool = False):
    """Experimental deterministic cell-list search on a ROCm PyTorch device.

    Arguments and return shapes follow :func:`cuda_neighbor_list`. Use a
    ROCm tensor for positions. The current PyTorch stream owns the search.
    The small system table and allocation counts cross the host boundary.
    The stable sort, bin offsets, pair enumeration and returned tensors
    stay on the selected AMD GPU. Requires a matching HIP extension.
    """
    import torch

    if not getattr(torch.version, "hip", None):
        raise RuntimeError("HIP neighbour search requires a ROCm PyTorch build")
    if not torch.is_tensor(positions) or not positions.is_cuda:
        raise ValueError("HIP neighbour search requires ROCm positions on the GPU")
    pos, cell_np, pbc_arr, sysidx = _cuda_nl_args(positions, cell, pbc, system_idx)
    snd, rcv, shift = _cuda_nl_core(pos, cell_np, pbc_arr, float(cutoff), sysidx, bool(self_interaction))
    mapping = torch.stack([snd, rcv]).to(torch.int64)
    return mapping, sysidx[mapping[0]], shift.to(torch.int64)


def _cuda_nl_args(positions, cell, pbc, system_idx):
    """Checked ``(pos float64, cell (S,3,3) numpy, pbc (S,3) numpy, system int64)`` for the GPU search."""
    import torch

    if not torch.is_tensor(positions) or not positions.is_cuda:
        raise ValueError("positions must be a CUDA tensor")
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    dev = positions.device
    pos = positions.detach().to(torch.float64).contiguous()
    cell_np, pbc_arr = _nl_cell_pbc(cell, pbc, cpu_first=False)  # float64 on the device, then the host copy
    sysidx = system_idx.detach().to(device=dev, dtype=torch.int64).contiguous()
    if sysidx.shape != (pos.shape[0],):
        raise ValueError("system_idx must have shape (N,)")
    return pos, cell_np, pbc_arr, sysidx


def _retry_search(exc):
    """Geometry errors at a synthetic centre may be absent at the real coordinates."""
    message = str(exc)
    return (message.startswith("neighbour list: coincident atoms ")
            or message in ("neighbour list: periodic wrap count exceeds int32 range",
                           "neighbour list: image shift exceeds int32 range",
                           "neighbour list: nonfinite wrapped or image position"))


def _cuda_nl_device(atoms, cutoff: float, *, positions=None):
    """``(snd, rcv, shift)``: the GPU list of one ``ase.Atoms`` as the search leaves it (int32 CUDA tensors, ``shift``
    ``(E, 3)`` integer images), with ``vec = pos[rcv] - pos[snd] + shift @ cell``."""
    import torch

    if positions is None:
        positions = atoms.positions
    pos = torch.as_tensor(np.ascontiguousarray(positions, dtype=np.float64), device="cuda")
    cell = np.asarray(atoms.cell.array, dtype=np.float64)[None]
    pbc = np.asarray(atoms.pbc, dtype=bool)[None]
    sysidx = torch.zeros(len(atoms), dtype=torch.int64, device="cuda")
    # (system 0 for every atom: in range by construction, so up to 4096 atoms take the fused small search, #762)
    return _cuda_nl_core(pos, cell, pbc, float(cutoff), sysidx, trusted_system=True)


def _host_lists(snd, rcv, shift):
    """``(i, j, S)`` numpy arrays (int64, int64, float64) of the device list of :func:`_cuda_nl_device`."""
    return (snd.cpu().numpy().astype(np.int64), rcv.cpu().numpy().astype(np.int64),
            shift.cpu().numpy().astype(np.float64))


def _hip_nl_numpy(atoms, cutoff, *, images, device):
    """Keep the ASE skin record on the host after a search on the model's card."""
    import torch

    if not getattr(torch.version, "hip", None):
        raise RuntimeError("HIP neighbour search requires a ROCm PyTorch build")
    with torch.cuda.device(torch.cuda.current_device() if device is None else device):
        result = _cuda_nl_device(atoms, cutoff)
        if images:
            return tuple(t.cpu().numpy() for t in result)
        return _host_lists(*result)


def _cuda_nl_numpy(atoms, cutoff: float):
    """``(i, j, S)`` numpy arrays of one ``ase.Atoms`` from the GPU list (the ``"cuda"`` backend)."""
    return _host_lists(*_cuda_nl_device(atoms, cutoff))


# ------------------------------------------------------------------ Metal (Apple GPU) cell-list search
_METAL_SEARCH = {}


def _metal_search():
    """The process's ``_core.MetalNeighborSearch`` (its buffers are reused from search to search)."""
    from . import _core

    if not getattr(_core, "has_metal", False) or not hasattr(_core, "MetalNeighborSearch"):
        raise RuntimeError("turbomace was built without the Metal device graph (macOS Metal backend)")
    if "search" not in _METAL_SEARCH:
        import atexit

        _METAL_SEARCH["search"] = _core.MetalNeighborSearch(0)
        atexit.register(_METAL_SEARCH.clear)  # released before the extension is torn down
    return _METAL_SEARCH["search"]


def _metal_table(pos_h, cell_np, pbc_np, cutoff: float, sys_h):
    """``(tab, total_bins)``: the host bin table of the Metal search, as :func:`_cuda_nl_search` builds it (frames,
    inverse cells, the atoms' extent along non-periodic axes, :func:`_nl_table`). ``pos_h`` (N, 3) and ``sys_h`` (N,)
    are host arrays (``pos_h`` may be ``None`` when every axis is periodic), ``cell_np`` (S, 3, 3), ``pbc_np``
    (S, 3) bool."""
    _check_cutoff(cutoff)
    S, N = int(cell_np.shape[0]), int(sys_h.shape[0])
    _check_cells(cell_np, N)
    frame, cinv = _search_frames(cell_np, pbc_np)
    if sys_h.size and (sys_h.min() < 0 or sys_h.max() >= S):
        raise ValueError("neighbour list: system_idx must be in [0, number of cells)")
    used = np.bincount(sys_h, minlength=S)[:S] > 0
    if pbc_np.all():  # every axis wraps into [0, 1): nothing to learn from the positions
        fmin = fmax = np.zeros((S, 3))
    else:  # non-periodic axes are binned over the extent of the atoms
        with np.errstate(over="ignore", invalid="ignore"):
            f = np.einsum("ni,nij->nj", np.asarray(pos_h, dtype=np.float64), cinv[sys_h])
        if not np.isfinite(f).all():
            raise RuntimeError("neighbour list: nonfinite position")
        fmin, fmax = np.full((S, 3), np.inf), np.full((S, 3), -np.inf)
        np.minimum.at(fmin, sys_h, f)
        np.maximum.at(fmax, sys_h, f)
    return _nl_table(frame, cinv, pbc_np, fmin, fmax, used, cutoff, N)


def _metal_search_args(pos, cell_np, pbc_np, cutoff: float, sysidx):
    """``(N, S, total_bins, positions, system, table)`` of one Metal search: positions as the engine reads them (a
    ``(buffer, offset)`` pair of a float32 MPS tensor, after ``torch.mps.synchronize()``, or a float64 host array),
    the system index and the bin table as host arrays."""
    import torch

    N, S = int(pos.shape[0]), int(cell_np.shape[0])
    sys_h = np.ascontiguousarray(sysidx.detach().cpu().numpy() if torch.is_tensor(sysidx) else sysidx,
                                 dtype=np.int32)
    if pos.device.type == "mps":
        pos = pos.detach()
        if pos.dtype != torch.float32 or not pos.is_contiguous():
            pos = pos.to(torch.float32).contiguous()
        torch.mps.synchronize()  # the search reads the buffer in place
        ref = (pos.untyped_storage().data_ptr(), pos.storage_offset() * pos.element_size())
        pos_h = None if bool(pbc_np.all()) else pos.cpu().numpy()
    else:
        ref = np.ascontiguousarray(pos.detach().cpu().numpy(), dtype=np.float64)
        pos_h = ref
    tab, total_bins = _metal_table(pos_h, cell_np, pbc_np, float(cutoff), sys_h)
    return N, S, int(total_bins), ref, sys_h, tab.view(np.uint8), pos  # (pos keeps the float32 copy alive)


def _metal_nl_search(pos, cell_np, pbc_np, cutoff: float, sysidx, self_interaction: bool = False):
    """Cell-list neighbour search on the Apple GPU. Returns ``(snd, rcv, shift)`` int32 tensors on ``pos``'s device
    (``mps``, or the CPU for host positions), receivers in input atom order; the edge ``k`` runs from ``snd[k]`` to
    ``rcv[k]`` with the vector ``pos[rcv] - pos[snd] + shift @ cell``.

    ``pos`` is an ``(N, 3)`` tensor: float32 on ``mps`` (read in place) or a float64 CPU tensor (rounded to
    float32: Apple GPUs have no float64); ``cell_np`` (S, 3, 3) and ``pbc_np`` (S, 3) host numpy arrays, ``sysidx``
    the system of every atom. The pair test is ``|pos[r] - pos[s] + n @ cell| < cutoff`` in float32, the geometry
    the Metal engine evaluates, so pairs within about a float32 rounding of the cutoff may differ from the float64
    host list (such edges carry no weight in the model).
    """
    import torch

    if int(pos.shape[0]) == 0:
        dev = pos.device
        return (torch.empty(0, dtype=torch.int32, device=dev), torch.empty(0, dtype=torch.int32, device=dev),
                torch.empty((0, 3), dtype=torch.int32, device=dev))
    N, S, total_bins, ref, sys_h, tab, _pos = _metal_search_args(pos, cell_np, pbc_np, cutoff, sysidx)
    nl = _metal_search()
    E = nl.count(N, S, total_bins, ref, sys_h, tab, float(cutoff), bool(self_interaction))
    dev = pos.device
    snd = torch.empty(E, dtype=torch.int32, device=dev)
    rcv = torch.empty(E, dtype=torch.int32, device=dev)
    shift = torch.empty((E, 3), dtype=torch.int32, device=dev)
    if E:
        if dev.type == "mps":
            torch.mps.synchronize()  # the outputs' allocations, before the search writes into them
            r = lambda t: (t.untyped_storage().data_ptr(), t.storage_offset() * t.element_size())  # noqa: E731
            nl.fill(r(snd), r(rcv), r(shift))
        else:
            nl.fill_host(snd.numpy(), rcv.numpy(), shift.numpy())
    return snd, rcv, shift


def metal_neighbor_list(positions, cell, pbc, cutoff, system_idx, self_interaction: bool = False):
    """Batched neighbour list on the Apple GPU (Metal), with the signature of torch-sim's neighbour lists and
    of :func:`cuda_neighbor_list`.

    The same cell list as the CUDA search (half-cutoff bins along the lattice directions, any cells, partially
    periodic systems, cells shorter than the cutoff), deterministic, in float32 (see :func:`_metal_nl_search`).
    ``positions`` is float32 on ``mps`` or a CPU tensor; the outputs live on its device.

    Returns
    -------
    mapping : torch.Tensor
        ``(2, E)`` int64: sender ``mapping[0]`` and receiver ``mapping[1]``; both directions of every pair.
    system_mapping : torch.Tensor
        ``(E,)`` int64: system of each edge.
    shifts_idx : torch.Tensor
        ``(E, 3)`` int64 integer lattice shifts: the edge vector is
        ``positions[mapping[1]] - positions[mapping[0]] + shifts_idx @ cell[system]``.
    """
    import torch

    if not torch.is_tensor(positions) or positions.device.type not in ("mps", "cpu"):
        raise ValueError("positions must be an mps or CPU tensor")
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    cell_np, pbc_arr = _nl_cell_pbc(cell, pbc, cpu_first=True)
    sysidx = system_idx.detach().cpu().to(torch.int64)
    if sysidx.shape != (positions.shape[0],):
        raise ValueError("system_idx must have shape (N,)")
    snd, rcv, shift = _metal_nl_search(positions, cell_np, pbc_arr, float(cutoff), sysidx, bool(self_interaction))
    mapping = torch.stack([snd, rcv]).to(torch.int64)
    dev = positions.device
    return mapping, sysidx.to(dev)[mapping[0]], shift.to(torch.int64)


def skin_reference(pos, cell, pbc, system, cache=None, host=None, tab=None):
    """Reference data for the Verlet-skin rule, taken when a neighbour list is built (torch tensors).

    Parameters
    ----------
    pos : torch.Tensor
        Positions ``(N, 3)``, float64.
    cell : torch.Tensor
        Row-vector cells ``(S, 3, 3)``, float64.
    pbc : torch.Tensor
        Periodic flags ``(3,)`` or ``(S, 3)``.
    system : torch.Tensor
        System of every atom ``(N,)``, int64.

    Returns
    -------
    dict
        ``mode`` is ``"strain"`` (periodic and every cell invertible: the strain bound applies),
        ``"free"`` (nothing periodic: the cell is irrelevant) or ``"cell_must_match"`` (periodic
        with a singular cell: any cell change rebuilds). ``pos`` and ``cell`` are copies, ``cinv``
        the inverse cells and ``frac`` the fractional positions (``None`` unless ``"strain"``).
        Building it synchronises with the device a few times; it is meant for rebuild steps only.

    ``host``: ``(cell, pbc[, lin])``: float64 ``(S, 3, 3)`` and bool ``(S, 3)`` numpy copies of ``cell`` and ``pbc``, which
    the caller already holds (the drivers' rebuilds). The determinants and inverses are then taken on the host
    with stacked LAPACK calls (as the neighbour search does) and uploaded: no device synchronisation and two copies and
    one ``einsum`` instead of about 37 small launches. The inverses round differently from ``torch.linalg.inv_ex``,
    so the skin bound (and a rebuild decision at an exact tie) can differ at rounding level; ``TM_SKIN_HOST=0`` keeps
    the device path (A/B). ``lin`` (``_host_cell_lin`` of the cells) is shared with the search when given.
    ``tab``: the search's bin table of this rebuild (``batched_neighbor_list(..., ws=)`` leaves it in
    ``ws["tab_out"]``); see :func:`_skin_reference_host`. With ``cache``, a periodic reference keeps no copy of the
    positions either (``TM_SKIN_TABLE=0``: it does).
    """
    import torch

    if cache is not None and "ref" in cache and cache["system"] is system:
        mode, cell_c, cinv = cache["ref"]
        keep_pos = mode != "strain" or env_off("TM_SKIN_TABLE")  # (the strain rule reads frac)
        out = {"pos": pos.clone() if keep_pos else None, "cell": cell_c, "system": system, "cinv": cinv, "frac": None,
               "mode": mode}
        if mode == "strain":
            out["frac"] = torch.einsum("ni,nij->nj", pos, cinv[system])
        return out
    if host is not None and not env_off("TM_SKIN_HOST"):
        out = _skin_reference_host(pos, cell, system, *host, tab=tab)
    else:
        out = _skin_reference(pos, cell, pbc, system)
    if cache is not None:
        cache["ref"], cache["system"] = (out["mode"], out["cell"], out["cinv"]), system
    return out


def _host_cell_lin(cell_h):
    """``(det, cinv)`` of host cells ``(S, 3, 3)`` with stacked LAPACK calls; ``cinv`` is ``None`` when one is exactly
    singular. Shared by the search and the skin reference of a rebuild."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        det = np.linalg.det(cell_h)
        try:
            cinv = np.linalg.inv(cell_h)
        except np.linalg.LinAlgError:
            cinv = None
    return det, cinv


def _skin_reference_host(pos, cell, system, cell_h, pbc_h, lin=None, tab=None):
    """:func:`_skin_reference` with the decisions and inverses taken from host copies of the cells (same modes);
    ``lin``: :func:`_host_cell_lin` of ``cell_h`` when the caller has it.

    ``tab``: the neighbour search's bin table on the device (``_NLSYS`` rows), uploaded by the search of this rebuild
    from the same host cells and inverses (round 2). When every system is periodic its rows hold exactly ``cell``
    and the inverses of ``lin``, so the reference keeps views of them: no copy of the positions or the cells and no
    upload of the inverses, only the ``einsum`` of the fractional positions. The values are those of the other path bit
    for bit; ``pos`` is ``None`` then (the strain rule does not read it). ``TM_SKIN_TABLE=0`` copies as before (A/B)."""
    import torch

    S = cell_h.shape[0]
    if (tab is not None and S and pos.shape[0] and lin is not None and lin[1] is not None
            and not env_off("TM_SKIN_TABLE") and not env_off("TM_NL_PREP")
            and bool(np.asarray(pbc_h).all()) and tab.device == cell.device and cell.dtype == torch.float64
            and tuple(cell.shape) == (S, 3, 3) and tab.dtype == torch.uint8 and tab.numel() == S * _NLSYS.itemsize):
        det, cinv = lin
        with np.errstate(invalid="ignore"):
            ok = bool(np.isfinite(cinv).all() and np.abs(det).min() > 1e-12)
        if ok:
            rows = tab.view(torch.float64).view(S, _NLSYS.itemsize // 8)
            cell_v = rows[:, 0:9].unflatten(1, (3, 3))  # the frames: the cells themselves, all systems being periodic
            cinv_v = rows[:, 9:18].unflatten(1, (3, 3))
            return {"pos": None, "cell": cell_v, "system": system, "cinv": cinv_v, "mode": "strain",
                    "frac": torch.einsum("ni,nij->nj", pos, cinv_v[system])}
    out = {"pos": pos.clone(), "cell": cell.clone(), "system": system, "cinv": None, "frac": None}
    periodic = bool(np.asarray(pbc_h).any())
    if not S:
        return dict(out, mode="free") if not periodic or not pos.shape[0] else dict(out, mode="cell_must_match")
    if not periodic:
        return dict(out, mode="free")
    det, cinv = lin if lin is not None else _host_cell_lin(cell_h)
    with np.errstate(invalid="ignore"):
        bad = cinv is None or not (np.isfinite(cinv).all() and np.abs(det).min() > 1e-12)
    if pos.shape[0] and bad:
        return dict(out, mode="cell_must_match")
    if cinv is None:  # no atoms and a singular cell: the device path's result (rare)
        return _skin_reference(pos, cell, torch.as_tensor(pbc_h), system)
    cinv_t = torch.from_numpy(np.ascontiguousarray(cinv)).to(device=cell.device, dtype=cell.dtype)
    return dict(out, mode="strain", cinv=cinv_t, frac=torch.einsum("ni,nij->nj", pos, cinv_t[system]))


def _skin_reference(pos, cell, pbc, system):
    import torch

    out = {"pos": pos.clone(), "cell": cell.clone(), "system": system, "cinv": None, "frac": None}
    if env_off("TM_NL_PREP"):  # A/B: one host read per decision
        if not bool(torch.as_tensor(pbc).any()):
            return dict(out, mode="free")
        det = torch.linalg.det(cell).abs()
        cinv, info = torch.linalg.inv_ex(cell)
        if (pos.shape[0] and (not bool((info == 0).all()) or not bool(torch.isfinite(cinv).all())
                              or float(det.min()) <= 1e-12)):
            return dict(out, mode="cell_must_match")
        if not cell.shape[0]:
            return dict(out, mode="free")
        return dict(out, mode="strain", cinv=cinv, frac=torch.einsum("ni,nij->nj", pos, cinv[system]))
    periodic = torch.as_tensor(pbc).any()
    if not cell.shape[0]:
        return dict(out, mode="free") if not bool(periodic) or not pos.shape[0] else dict(out, mode="cell_must_match")
    det = torch.linalg.det(cell).abs()
    cinv, info = torch.linalg.inv_ex(cell)
    # one host read for both decisions (each bool() of a device tensor is a synchronisation)
    bad = (info != 0).any() | ~torch.isfinite(cinv).all() | (det.min() <= 1e-12)
    periodic_h, bad_h = torch.stack([periodic.to(bad.device), bad]).tolist()
    if not periodic_h:
        return dict(out, mode="free")
    if pos.shape[0] and bad_h:
        return dict(out, mode="cell_must_match")
    return dict(out, mode="strain", cinv=cinv, frac=torch.einsum("ni,nij->nj", pos, cinv[system]))


def carried_reference(frac, system, cinv, cell0, cell, list_cutoff, out=None):
    """The affinely deformed reference positions ``f0 C`` ``(N, 3)`` and ``max eps * list_cutoff`` (0-d) of
    :func:`skin_bound`, from the fractional positions, inverse cells and cells of a reference, as new
    tensors or written into ``out``. One kernel on CUDA."""
    import torch

    from . import _core

    arrays = (frac, system, cinv, cell0, cell)
    if (frac.is_cuda and torch.version.hip is None and hasattr(_core, "_cuda_md_reference")
            and system.dtype == torch.int64 and all(t.dtype == torch.float64 for t in arrays if t is not system)):
        arrays = [t.contiguous() for t in arrays]
        affine, strain = (torch.empty_like(arrays[0]), frac.new_empty(())) if out is None else out
        with torch.cuda.device(frac.device):
            _core._cuda_md_reference(frac.shape[0], cell.shape[0], list_cutoff, *(t.data_ptr() for t in arrays),
                                     affine.data_ptr(), strain.data_ptr(), torch.cuda.current_stream().cuda_stream)
        return affine, strain
    affine = torch.einsum("ni,nij->nj", frac, cell[system])
    strain = torch.linalg.matrix_norm(torch.matmul(cinv, cell - cell0)).amax() * list_cutoff
    if out is None:
        return affine, strain
    return tuple(x.copy_(y) for x, y in zip(out, (affine, strain)))


def skin_bound(pos, cell, ref, list_cutoff: float, fixed_cell: bool = False):
    """Largest amount by which a pair left out of a neighbour list can have closed (0-d tensor).

    Every pair that was not in the list had a length of at least ``list_cutoff`` (the model cutoff
    plus the skin) when ``ref`` was taken (:func:`skin_reference`). Its vector has changed by at
    most ``eps |d0| + 2u``, with ``u`` the largest displacement relative to the affinely deformed
    reference positions (``x - f0 C``) and ``eps = ||C0^-1 (C - C0)||_F`` the strain (the Frobenius
    norm bounds the spectral one). The list is still complete for the model cutoff while
    ``skin_bound(...) < skin``. Without periodic directions the bound is ``2 max|x - x0|``; with a
    periodic singular cell any cell change gives ``inf``. NaN inputs give NaN, which never passes
    ``< skin``. The same rule, on the host, is :class:`SkinGraphBuilder`.

    Computed on the device of ``pos`` without synchronising. ``fixed_cell=True`` promises that ``cell`` is the
    one ``ref`` was taken with for as long as ``ref`` is used: the affine reference positions and the strain term
    are then evaluated once and kept in ``ref`` (the same values, so the same bound bit for bit, from about a
    third of the kernel launches; the MD and relaxation drivers' per-step check).
    """
    import torch

    mode = ref["mode"]
    if pos.shape[0] == 0:
        return torch.zeros((), dtype=pos.dtype, device=pos.device)
    if mode == "strain" and fixed_cell:
        fixed = ref.get("fixed")
        if fixed is None:
            affine = torch.einsum("ni,nij->nj", ref["frac"], cell[ref["system"]])
            eps = torch.linalg.matrix_norm(torch.matmul(ref["cinv"], cell - ref["cell"])).amax()
            fixed = ref["fixed"] = (affine, eps * list_cutoff, list_cutoff)
        if fixed[2] == list_cutoff:
            u = torch.linalg.vector_norm(pos - fixed[0], dim=-1).amax()
            return 2.0 * u + fixed[1]
    if mode == "strain":
        affine, strain = carried_reference(ref["frac"], ref["system"], ref["cinv"], ref["cell"], cell, list_cutoff)
        return 2.0 * torch.linalg.vector_norm(pos - affine, dim=-1).amax() + strain
    bound = 2.0 * torch.linalg.vector_norm(pos - ref["pos"], dim=-1).amax()
    if mode == "cell_must_match":
        bound = torch.where((cell != ref["cell"]).any(), torch.full_like(bound, float("inf")), bound)
    return bound


def skin_bound_host(pos, cell, ref, list_cutoff: float, fixed_cell: bool = False) -> float:
    """:func:`skin_bound` as a Python float (the same value), for a caller that decides on the host. On the CPU the
    cases of most MD steps (a fixed cell after its first check, or no periodic direction) skip PyTorch, whose fixed
    cost per operation counts for small structures."""
    import torch

    if pos.device.type == "cpu" and pos.dtype == torch.float64 and pos.is_contiguous():
        from . import _core

        fixed = ref.get("fixed") if ref["mode"] == "strain" and fixed_cell else None
        if fixed is not None and fixed[2] == list_cutoff:
            return 2.0 * _core._md_max_norm(pos.numpy(), fixed[0].numpy()) + float(fixed[1])
        if ref["mode"] == "free":
            return 2.0 * _core._md_max_norm(pos.numpy(), ref["pos"].numpy())
    return float(skin_bound(pos, cell, ref, list_cutoff, fixed_cell=fixed_cell))


def image_shifts(shifts_idx, cell, esys, chunk: int = 1 << 22):
    """Cartesian image shifts ``shifts_idx[e] @ cell[esys[e]]`` of every edge, float64 ``(E, 3)``.

    Evaluated in chunks of ``chunk`` edges so that the per-edge cell gather never needs more than about
    ``72 * chunk`` bytes (all edges at once is 72 bytes per edge, 15 GiB for 3M atoms of an oxide).
    ``shifts_idx`` may be the int32 indices of ``batched_neighbor_list(..., compact=True)``.
    """
    import torch

    out = torch.empty((shifts_idx.shape[0], 3), dtype=torch.float64, device=shifts_idx.device)
    for a in range(0, shifts_idx.shape[0], chunk):
        b = min(a + chunk, shifts_idx.shape[0])
        # integer shifts convert to float64 exactly, so int32 (compact) and float64 indices agree bit for bit
        out[a:b] = torch.einsum("ej,ejk->ek", shifts_idx[a:b].to(cell.dtype), cell[esys[a:b].long()])
    return out


def batched_neighbor_list(positions, cell, pbc, cutoff: float, system_idx, n_systems: int, compact: bool = False,
                          cells=None, receiver_limit: int = -1, with_system: bool = True,
                          counts_only: bool = False, prep=None, trusted_system: bool = False, lin=None,
                          host_extent=None, ws=None):
    """Full neighbour list of a batch of systems with TurboMACE's own lists.

    With ROCm PyTorch this uses :func:`hip_neighbor_list` for GPU tensors. NVIDIA CUDA tensors use
    :func:`cuda_neighbor_list`. On the CPU the native C++ list is called once
    per system. The edge vector is ``positions[receiver] - positions[sender] + shifts_idx @ cell[sys]``.

    Parameters
    ----------
    positions : torch.Tensor
        ``(N, 3)`` float64.
    cell : torch.Tensor
        ``(S, 3, 3)`` float64 row-vector cells.
    pbc : torch.Tensor
        ``(S, 3)`` bool.
    cutoff : float
        List cutoff (model cutoff plus skin).
    system_idx : torch.Tensor
        ``(N,)`` int64 system of every atom.
    n_systems : int
        Number of systems ``S`` (host integer).
    cells : dict, optional
        CUDA or HIP with ``compact``: filled with the cell list of the search (for ``engine.regen_edges``).
    receiver_limit : int, optional
        Keep only edges whose receiver index is below it (a domain's owned atoms first, ghosts after them);
        default all. CUDA and HIP apply it with ``compact``; the CPU list filters after the search (#178).
    counts_only : bool, optional
        CUDA or HIP with ``compact`` and ``cells``: only count each atom's neighbours (no edge arrays, no fill pass); returns
        four ``None`` and puts the degrees in ``cells["counts"]``. Empty HIP lists return arrays.
    with_system : bool, optional
        With ``compact`` on CUDA, ``False`` skips the per-edge system array (4 bytes per edge) and returns ``None``
        in its place (callers that give the engine only senders, receivers and image indices).
    compact : bool, optional
        On CUDA, return ``edge_system`` and ``shifts_idx`` as the int32 arrays of the native search
        instead of int64 / float64 (12 instead of 32 bytes per edge, and no wide temporaries: about
        100 bytes per edge at peak otherwise). :func:`image_shifts` accepts either.
    prep : dict, optional
        With ``compact`` on CUDA: a dict the caller keeps between searches of the *same* cells, periodicity and
        ``system_idx`` (the MD driver's fixed-cell rebuilds). The host-side preparation of the search (cell
        checks, inverse cells, the bin tables, the clamped system index) is done once and kept in it; the edges are
        those of a search without it.
    host_extent : tuple, optional
        With ``compact`` on CUDA: ``(positions, counts)`` as host NumPy arrays, the atoms grouped by system in
        order. A structure with a non-periodic axis then takes the extent of its atoms from them instead of
        reading it on the device (same edges; see ``_host_extent``).
    ws : dict, optional
        With ``compact`` on CUDA: receives the search's uploaded bin table as ``ws["tab_out"]``
        (see ``_cuda_nl_search``).

    Returns
    -------
    sender, receiver : torch.Tensor
        ``(E,)`` int32.
    edge_system : torch.Tensor
        ``(E,)`` int64 (int32 with ``compact`` on CUDA).
    shifts_idx : torch.Tensor
        ``(E, 3)`` float64 integer image shifts (int32 with ``compact`` on CUDA).

    On ``mps`` tensors (a float32 Metal batch) the search runs on the Apple GPU (:func:`metal_neighbor_list`) and
    returns int32 ``edge_system`` and ``shifts_idx`` on the device, as ``compact`` on CUDA.
    """
    import torch

    dev = positions.device
    if dev.type == "cuda" and compact:
        if prep is not None and "args" in prep and prep["args"][0].data_ptr() == positions.data_ptr():
            pos, cell_np, pbc_arr, sysidx = prep["args"]
        else:
            pos, cell_np, pbc_arr, sysidx = _cuda_nl_args(positions, cell, pbc, system_idx)
            if prep is not None:
                prep.clear()
                prep["args"] = (pos, cell_np, pbc_arr, sysidx)
        snd, rcv, shift = _cuda_nl_core(pos, cell_np, pbc_arr, float(cutoff), sysidx, cells=cells,
                                        receiver_limit=receiver_limit, counts_only=counts_only, prep=prep,
                                        trusted_system=trusted_system, lin=lin, host_extent=host_extent, ws=ws)
        if cells is not None:
            cells["positions"] = pos
        del pos
        if snd is None:  # counts-only: the degrees are in cells["counts"]
            return None, None, None, None
        return snd, rcv, (sysidx.to(torch.int32).index_select(0, snd) if with_system else None), shift
    if dev.type == "mps":  # the Metal search: int32 outputs on the device (no float64 there)
        cell_np = np.ascontiguousarray(cell.detach().cpu().to(torch.float64).numpy() if torch.is_tensor(cell)
                                       else np.asarray(cell, dtype=np.float64)).reshape(-1, 3, 3)
        pbc_np = np.asarray(torch.as_tensor(pbc).cpu().numpy(), dtype=bool).reshape(-1, 3)
        if pbc_np.shape[0] == 1 and n_systems != 1:
            pbc_np = np.repeat(pbc_np, n_systems, axis=0)
        sysidx = system_idx.detach().cpu().to(torch.int64)
        snd, rcv, shift = _metal_nl_search(positions, cell_np[:n_systems], pbc_np[:n_systems], float(cutoff), sysidx)
        esys = sysidx.to(torch.int32).index_select(0, snd.cpu().long()).to(dev) if with_system else None
        return snd, rcv, esys, shift
    if dev.type == "cuda":
        search = hip_neighbor_list if getattr(torch.version, "hip", None) else cuda_neighbor_list
        mapping, sys_map, shifts_idx = search(positions, cell, pbc, cutoff, system_idx)
        return (mapping[0].to(torch.int32).contiguous(), mapping[1].to(torch.int32).contiguous(),
                sys_map, shifts_idx.to(torch.float64))
    from . import _core

    pos = positions.detach().cpu().numpy()
    cells = cell.detach().cpu().numpy()
    pbcs = torch.as_tensor(pbc).cpu().numpy().reshape(-1, 3)
    if pbcs.shape[0] == 1 and n_systems != 1:
        pbcs = np.repeat(pbcs, n_systems, axis=0)
    sysi = system_idx.detach().cpu().numpy()
    order = np.argsort(sysi, kind="stable")
    bounds = np.searchsorted(sysi[order], np.arange(n_systems + 1))
    if (not env_off("TM_NL_PAR") and bounds[-1] > bounds[0] and len(pos) < 2**31
            and pos.dtype == np.float64 and pos.ndim == 2 and pos.shape[1] == 3
            and cells.dtype == np.float64 and cells.ndim == 3 and cells.shape[1:] == (3, 3)
            and cells.shape[0] >= n_systems and pbcs.shape[0] >= n_systems and pbcs.dtype.kind in "bui"):
        # One native call: systems under 256 atoms are searched in parallel, one per thread. The same
        # edges in the same order and the same error (the lowest failing system) as the loop below
        # (TM_NL_PAR=0), which other inputs also take.
        i, j, S, eoff = _core.neighbor_list_batch(
            np.ascontiguousarray(pos[order]), np.ascontiguousarray(cells[:n_systems]),
            np.ascontiguousarray(pbcs[:n_systems] != 0, dtype=np.uint8), float(cutoff),
            np.ascontiguousarray(bounds, dtype=np.int64))
        snd_, rcv_ = order[i], order[j]
        esys_ = np.repeat(np.arange(n_systems, dtype=np.int64), np.diff(eoff))
        if receiver_limit >= 0:  # only edges into atoms 0 .. receiver_limit-1 (domain decomposition: no ghosts)
            keep = rcv_ < receiver_limit
            snd_, rcv_, esys_, S = snd_[keep], rcv_[keep], esys_[keep], S[keep]
        return (torch.from_numpy(snd_.astype(np.int32)), torch.from_numpy(rcv_.astype(np.int32)),
                torch.from_numpy(esys_), torch.from_numpy(S.astype(np.float64)))
    snd, rcv, esys, sh = [], [], [], []
    for s in range(n_systems):
        idx = order[bounds[s]:bounds[s + 1]]
        if not len(idx):
            continue
        i, j, S = _core.neighbor_list(np.ascontiguousarray(pos[idx]), np.ascontiguousarray(cells[s]),
                                      [bool(b) for b in pbcs[s]], float(cutoff))
        i, j = np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64)
        snd.append(idx[i])
        rcv.append(idx[j])
        esys.append(np.full(len(i), s, dtype=np.int64))
        sh.append(np.asarray(S, dtype=np.float64).reshape(-1, 3))
    if not snd:
        e = np.zeros(0, dtype=np.int64)
        snd, rcv, esys, sh = [e], [e], [e], [np.zeros((0, 3))]
    snd, rcv, esys, sh = (np.concatenate(x) for x in (snd, rcv, esys, sh))
    if receiver_limit >= 0:
        keep = rcv < receiver_limit
        snd, rcv, esys, sh = snd[keep], rcv[keep], esys[keep], sh[keep]
    return (torch.from_numpy(snd.astype(np.int32)), torch.from_numpy(rcv.astype(np.int32)),
            torch.from_numpy(esys), torch.from_numpy(sh))


def build_graph(atoms_list: Sequence, cutoff: float, species_of: Callable, backend: str = "native",
                images: bool = False):
    """Build one batched engine graph for a list of structures.

    Each structure gets a full neighbour list within ``cutoff``; atoms of later structures are
    offset in the concatenated arrays, so edges never connect different structures. An edge
    runs from sender ``i`` to receiver ``j`` with vector ``pos[j] - pos[i] + shift``.

    Parameters
    ----------
    atoms_list : sequence of ase.Atoms
        Structures to batch. An empty sequence gives a graph with zero systems and empty
        cell and periodicity lists. A single zero-atom structure still counts as one system.
    cutoff : float
        Neighbour cutoff in Angstrom.
    species_of : callable
        Maps an array of atomic numbers to model element indices, for example
        :meth:`~turbomace.model.TurboMACE.species_of`.
    backend : str, optional
        ``"native"`` (default) uses the C++ host list. Select ``"cuda"`` for :func:`cuda_neighbor_list`,
        ``"hip"`` for :func:`hip_neighbor_list` on the current ROCm device, or ``"vesin"`` for vesin.
        GPU searches copy the result to host arrays for this interface.
    images : bool, optional
        Keep the neighbour list's int32 indices and integer image indices (``Graph.shifts`` is then an
        int32 ``(E, 3)`` array, to be passed to the engine with the returned ``cells``), instead of forming
        Cartesian float64 shifts here. For the CPU engine only (``TurboMACE.compute`` sets it there; the
        engine forms the shifts as ``n . cell``); ignored for ``backend="cuda"``. Default ``False``.

    Returns
    -------
    graph : Graph
        Batched graph with float64 positions and shifts (Angstrom; int32 image indices if ``images``),
        int32 indices and ``version=-1`` (so the engine rebuilds its cached metadata on every call).
    cells : list of numpy.ndarray
        Float64 cell matrix of shape ``(3, 3)`` of each structure.
    pbcs : list of numpy.ndarray
        Boolean periodic-boundary flags of shape ``(3,)`` of each structure.
    """
    from .model import Graph

    if len(atoms_list) == 0:
        check_neighbor_backend(backend)
        shift_type = np.int32 if images and backend != "cuda" else np.float64
        empty = Graph(positions=np.empty((0, 3)), species=np.empty(0, dtype=np.int32),
                      system=np.empty(0, dtype=np.int32), sender=np.empty(0, dtype=np.int32),
                      receiver=np.empty(0, dtype=np.int32), shifts=np.empty((0, 3), dtype=shift_type),
                      n_systems=0, version=-1)
        return empty, [], []

    batch = _native_batch_nl(atoms_list, cutoff) if backend == "native" else None
    if batch is not None:
        return _build_graph_batch(atoms_list, species_of, images, batch, Graph)
    if images and backend != "cuda":
        return _build_graph_images(atoms_list, cutoff, species_of, backend, Graph)
    pos, sp, sysi, snd, rcv, shifts, cells, pbcs = [], [], [], [], [], [], [], []
    off = 0
    for s, at in enumerate(atoms_list):
        n = len(at)
        i, j, S = _single_nl(at, cutoff, backend)
        cell = np.asarray(at.cell.array, dtype=np.float64)
        # vesin: vector = pos[j] - pos[i] + S @ cell; MACE: vec = pos[recv] - pos[send] + shift
        # -> receiver = j, sender = i
        pos.append(np.asarray(at.positions, dtype=np.float64))
        sp.append(species_of(at.numbers))
        sysi.append(np.full(n, s, dtype=np.int32))
        snd.append(i + off)
        rcv.append(j + off)
        shifts.append(S @ cell)
        cells.append(cell)
        pbcs.append(np.asarray(at.pbc, dtype=bool))
        off += n
    g = Graph(
        positions=np.concatenate(pos), species=np.concatenate(sp), system=np.concatenate(sysi),
        sender=np.concatenate(snd).astype(np.int32), receiver=np.concatenate(rcv).astype(np.int32),
        shifts=np.concatenate(shifts), n_systems=len(atoms_list), version=-1)
    return g, cells, pbcs


def _native_batch_nl(atoms_list, cutoff):
    """The native lists of a batch of two or more structures in one ``_core.neighbor_list_batch`` call.

    Returns ``(positions, cells, i, j, S, edge_offsets)`` (int32 ``i``, ``j`` indexing the concatenated
    positions, int32 image indices ``S``), or ``None`` when the per-structure loop of :func:`build_graph` should
    run instead: ``TM_NL_PAR=0``, fewer than two structures, an empty structure, or any error. The batch call
    returns each structure's ``_core.neighbor_list`` in structure order, so the edges, their order and the image
    indices are those of the loop; on an error the loop runs again and raises its own error in its own order
    (the list of an earlier structure, or ``species_of``, may fail first).
    """
    if env_off("TM_NL_PAR") or len(atoms_list) < 2:
        return None
    try:
        from . import _core

        counts = np.fromiter((len(at) for at in atoms_list), dtype=np.int64, count=len(atoms_list))
        if not counts.all():
            return None
        pos = np.concatenate([np.asarray(at.positions, dtype=np.float64) for at in atoms_list])
        cells = np.stack([np.asarray(at.cell.array, dtype=np.float64) for at in atoms_list])
        pbc = np.array([at.pbc for at in atoms_list], dtype=bool).reshape(-1, 3).astype(np.uint8)
        off = np.zeros(len(atoms_list) + 1, dtype=np.int64)
        np.cumsum(counts, out=off[1:])
        i, j, S, eoff = _core.neighbor_list_batch(pos, cells, pbc, float(cutoff), off)
    except Exception:  # noqa: BLE001 - the loop reproduces the error, in its own order
        return None
    return pos, cells, i, j, np.asarray(S).reshape(-1, 3), eoff


def _build_graph_batch(atoms_list, species_of, images, batch, Graph):
    """:func:`build_graph` from :func:`_native_batch_nl`'s lists: the same arrays as its per-structure loop.

    With ``images`` the int32 indices and image indices go to the graph as they are (the arrays of
    :func:`_build_graph_images`); otherwise the indices are the same int32 values and each structure's shifts are
    ``S_s @ cell_s`` on that structure's float64 image indices, the product the loop forms.
    """
    pos, cells_arr, i, j, S, eoff = batch
    sp = species_of(np.concatenate([at.numbers for at in atoms_list]))
    sysi = np.repeat(np.arange(len(atoms_list), dtype=np.int32), [len(at) for at in atoms_list])
    cells = list(cells_arr)
    pbcs = [np.asarray(at.pbc, dtype=bool) for at in atoms_list]
    if images:
        shifts = S
    else:
        Sf = S.astype(np.float64)
        shifts = np.concatenate([Sf[eoff[s]:eoff[s + 1]] @ cells[s] for s in range(len(atoms_list))])
    g = Graph(positions=pos, species=sp, system=sysi, sender=i, receiver=j, shifts=shifts,
              n_systems=len(atoms_list), version=-1)
    return g, cells, pbcs


def _build_graph_images(atoms_list, cutoff, species_of, backend, Graph):
    """:func:`build_graph` with ``images=True``: int32 indices and image indices from the list to the engine.

    Each edge array is filled once into its final buffer (no concatenation for one structure); the
    engine forms the Cartesian shifts from the image indices and the cells.
    """
    pos, sp, sysi, cells, pbcs, lists = [], [], [], [], [], []
    offs = []
    off = 0
    for s, at in enumerate(atoms_list):
        n = len(at)
        lists.append(_single_nl(at, cutoff, backend, images=True))
        pos.append(np.asarray(at.positions, dtype=np.float64))
        sp.append(species_of(at.numbers))
        sysi.append(np.full(n, s, dtype=np.int32))
        cells.append(np.asarray(at.cell.array, dtype=np.float64))
        pbcs.append(np.asarray(at.pbc, dtype=bool))
        offs.append(off)
        off += n
    if len(lists) == 1:
        snd, rcv, img = lists[0]
    else:
        total = sum(len(l[0]) for l in lists)
        snd, rcv = np.empty(total, dtype=np.int32), np.empty(total, dtype=np.int32)
        img = np.empty((total, 3), dtype=np.int32)
        e0 = 0
        for (i, j, S), o in zip(lists, offs):
            e1 = e0 + len(i)
            np.add(i, o, out=snd[e0:e1], casting="unsafe")
            np.add(j, o, out=rcv[e0:e1], casting="unsafe")
            img[e0:e1] = S
            e0 = e1
    g = Graph(
        positions=np.concatenate(pos), species=np.concatenate(sp), system=np.concatenate(sysi),
        sender=snd, receiver=rcv, shifts=img, n_systems=len(atoms_list), version=-1)
    return g, cells, pbcs


# ``skin="auto"``, the default of turbomace.md, turbomace.relax and the ASE calculator. A wider skin means fewer
# list rebuilds and more pairs in every evaluation. On CUDA an engine call of under about a thousand atoms is limited
# by its launches, not by its pairs, so the wider skin is nearly free there and saves the rebuilds: with MACE-OMAT-0
# medium on an A100, 1.0 A against 0.5 A is faster per MD step up to about 1000 atoms and slower beyond.
# Other devices keep 0.5 A: their evaluation time follows the pairs.
AUTO_SKIN_ATOMS = 1024
# Try progressively larger margins after an immediate fixed-cell miss.
# The upper bound caps the extra graph storage for an unrelated new frame.
ASE_WIDER_SKINS = (0.625, 0.75, 1.0, 1.25)
ASE_INNER_DELAY = 15  # number of ordinary calls before trying a shorter list
ASE_INNER_LIMIT = 2048  # exclusive upper bound for the smaller ASE trial
AUTO_SKIN_SMALL, AUTO_SKIN_LARGE = 1.0, 0.5


def check_skin(skin):
    """Validate a ``skin`` argument: ``"auto"`` or a finite, non-negative number (returned as given)."""
    if isinstance(skin, str):
        if skin != "auto":
            raise ValueError("skin must be 'auto' or a finite non-negative number")
        return skin
    if not math.isfinite(skin) or skin < 0:
        raise ValueError("skin must be finite and non-negative")
    return skin


def resolve_skin(skin, n_atoms: int, cuda: bool) -> float:
    """The Verlet skin in Angstrom for calls of ``n_atoms`` atoms: ``skin`` itself unless it is ``"auto"``, which is
    1.0 on a CUDA model below ``AUTO_SKIN_ATOMS`` atoms per engine call and 0.5 otherwise."""
    if isinstance(skin, str):
        check_skin(skin)
        return AUTO_SKIN_SMALL if cuda and n_atoms < AUTO_SKIN_ATOMS else AUTO_SKIN_LARGE
    return float(skin)


# skin="auto" where the engine reads only the edges inside the cutoff (TM_SKIN_ROWS, by default on these GPUs from 8
# atoms): a wide skin then costs a call little and saves most rebuilds. The average row stays below 200 edges, so few or
# none pass the 256 of the engine's own search.
PACKED_SKIN, PACKED_SKIN_NEIGHBOURS = 2.0, 200
PACKED_SKIN_GPUS = (8, 0), (10, 0)


def _mp_program(model) -> bool:
    """Whether ``model`` runs the operations of MP-0 or MPA-0 with spline radial functions."""
    from ._repeated import _MP, _MPA
    from .model import TurboMACE

    return (type(model) is TurboMACE and model.radial == "spline" and getattr(model, "dispersion", None) is None
            and " ".join(op.op for op in model.program.ops) in (_MP, _MPA))


def _packs_rows(model, n: int, numbers) -> bool:
    """Whether the engine can leave the skin's edges out of calls of ``n`` atoms with the atomic ``numbers`` (its
    ``packs_rows``). MP-0 and MPA-0 always can, which saves preparing the engine before the first list."""
    from .dispersion import Dispersion
    from .model import TurboMACE

    if type(model) is not TurboMACE or model.radial != "spline":
        return False
    correction = getattr(model, "dispersion", None)
    # D2 and D3 find their pairs without the model's list. Those of D4 and the three-body term need the room
    if correction is not None and not (isinstance(correction, Dispersion) and correction.model != "d4"
                                       and not correction.resolved_parameters["s9"]):
        return False
    if _mp_program(model):
        return True
    packs = getattr(getattr(model, "engine", None), "packs_rows", None)
    return packs is not None and packs(n, model.species_of(np.unique(np.asarray(numbers, dtype=int))).tolist())


def _wide_fits(model, n: int, device) -> bool:
    """Whether the GPU has room for calls of ``n`` atoms with a wide list, which take up to a quarter more memory: 80%
    of the free memory must hold 512 MiB and the bytes per atom of automatic batches, more than twice what an atom of
    MPA-0 takes. A size that had room once is not asked again, as the engine may still hold its memory."""
    from ._memory import _bytes_per_atom
    from .model import _free_bytes

    room = model.__dict__.setdefault("_wide_room", {})
    if n > room.get(str(device), 0):
        if n * _bytes_per_atom(model) + (512 << 20) > 0.8 * _free_bytes(device):
            return False
        room[str(device)] = n
    return True


def packed_skin(model, n: int, cells, pbc, device=None, atoms=None, numbers=()) -> float:
    """The automatic skin in Angstrom for calls of ``n`` atoms whose lists have the active edges first, or 0 for the
    usual width (:func:`resolve_skin`). ``cells`` is the cell of the one structure, or with ``atoms``, their numbers of
    atoms, those of all structures of a batched run. ``device`` is the model's own unless given. ``numbers`` are the
    atomic numbers of the run: models other than MP-0 and MPA-0 are prepared for them to tell."""
    import torch

    if (not 8 <= n <= 65536 or not np.all(pbc) or torch.version.hip is not None
            or (env_set("TM_DETERMINISTIC") and not env_off("TM_DETERMINISTIC"))
            or any(env_off(name) for name in ("TM_SKIN_ROWS", "TM_JIT", "TM_CONV_ATOMIC"))):
        return 0.0
    if device is None:
        device = torch.device("cuda", model._cuda_index())
    if not env_set("TM_SKIN_ROWS") and torch.cuda.get_device_capability(device) not in PACKED_SKIN_GPUS:
        return 0.0
    if atoms is not None and np.any(np.asarray(atoms) <= 0):
        return 0.0  # an empty member has no volume per atom
    if not _packs_rows(model, n, numbers):
        return 0.0
    if not _wide_fits(model, n, device):
        return 0.0
    sphere = PACKED_SKIN_NEIGHBOURS * np.min(np.abs(np.linalg.det(cells)) / (n if atoms is None else atoms))
    # A compressed cell may already exceed the row budget at the cutoff.
    # Zero leaves the choice of ordinary padding to the caller.
    return max(0.0, min(PACKED_SKIN, (sphere * 0.75 / np.pi) ** (1 / 3) - model.r_max))


def call_atoms(sizes, budget: int, max_systems=None) -> int:
    """The most atoms one engine call of a batched run holds: its largest ``max_systems`` structures (all of them
    when ``None``), capped at the atom budget. ``skin="auto"`` goes by this number."""
    ns = sorted(sizes, reverse=True)
    return min(sum(ns if max_systems is None else ns[:max_systems]), budget)


def _same_flags(a, b) -> bool:
    """Check the atomic numbers and periodic flags on each call. Comparing bytes is faster
    for short arrays. For large integer arrays NumPy avoids two full byte copies."""
    a = np.asarray(a)
    if (a.shape == b.shape and a.dtype == b.dtype and a.dtype.kind in "biu"
            and (a.size < 16384 or a.dtype.kind == "b" or type(b) is not np.ndarray)):
        return a.tobytes() == b.tobytes()
    return bool(np.array_equal(a, b))


class _SkinRecord(dict):
    """The record of :class:`SkinGraphBuilder`'s current list. A GPU search (``"cuda"`` backend) keeps its device arrays
    as ``dev`` (int32 ``snd``, ``rcv``, ``(E, 3)`` images), which the ASE fast path hands to the engine as they are;
    the host ``i``, ``j`` and ``S`` (int64, int64, float64, as :func:`_single_nl` returns them) are copied from them on
    the first read only. A host search stores its own int32 ``i``, ``j`` and integer images ``S``
    (``_single_nl(..., images=True)``, #168)."""

    def __missing__(self, key):
        if key == "frac" and self.get("lazy_frac", False):
            # Only strain checks need the fractional search centre.
            self[key] = self["pos"] @ self["cinv"]
            return self[key]
        if key in ("i", "j", "S") and "dev" in self:
            self["i"], self["j"], self["S"] = _host_lists(*self["dev"])
            return self[key]
        raise KeyError(key)

    def n_edges(self) -> int:
        return int(self["dev"][0].shape[0]) if "dev" in self else len(self["i"])

    def engine_edges(self, device_index: int):
        """``(sender, receiver, images)`` for the engine's ``prepare_graph``: the device arrays when they are on CUDA
        device ``device_index``, else host int32 arrays (made once per list) for a staging copy."""
        dev = self.get("dev")
        if dev is not None and dev[0].device.index == device_index:
            return dev
        if "S32" not in self:
            # a host search keeps its own int32 arrays and integer images (#168): no copy then
            self["i32"], self["j32"] = self["i"].astype(np.int32, copy=False), self["j"].astype(np.int32, copy=False)
            S = self["S"] if self["S"].dtype.kind in "iu" else np.rint(self["S"])
            self["S32"] = np.ascontiguousarray(S.astype(np.int32, copy=False).reshape(-1, 3))
        return self["i32"], self["j32"], self["S32"]


def _device_lists_on() -> bool:
    """``TM_ASE_DEVICE_LIST``: the skin list of the ``"cuda"`` backend stays on the device for the ASE calculator's CUDA
    fast path (default on; ``0`` copies it to the host and back at every rebuild, as before #762, for A/B; the same
    edges in the same order either way)."""
    return os.environ.get("TM_ASE_DEVICE_LIST", "") != "0"


class SkinGraphBuilder:
    """Reuse one neighbour list across calls while no pair can have entered the cutoff (Verlet skin).

    The list is built out to ``cutoff + skin`` and stored as integer image vectors, so the shifts
    are recomputed from the *current* cell and the list survives a changing cell (barostat, cell
    filter). Pairs beyond ``cutoff`` contribute exactly zero, so reuse is exact (up to summation
    order) as long as the rule below holds.

    **Rule.** Let ``C0`` be the cell and ``f0`` the fractional positions at the last rebuild, ``C``
    and ``x`` the current cell and positions, ``u = max_i |x_i - f0_i C|`` the displacement relative
    to the affinely deformed reference positions, and ``eps = ||C0^-1 (C - C0)||_2`` the strain.
    Every pair that was *not* in the list had a length ``>= cutoff + skin`` at the rebuild, and its
    vector changed by at most ``eps`` times its old length plus ``2u``. Its length is therefore
    ``>= (cutoff + skin)(1 - eps) - 2u``, which is ``>= cutoff`` when ``2u + eps (cutoff + skin) <=
    skin``. If this fast check fails for a full-rank periodic cell, a second bound uses the
    smallest singular value of the deformation and subtracts the common translation from the
    residual displacements. Both operations preserve the lower bound on pair distances.

    The list is also rebuilt when the number of atoms, the atomic numbers or the periodic flags
    change, when ``skin <= 0``, and when the cell is singular and any direction is periodic (a slab's
    zero c vector) and the cell changed, because the rule needs ``C0^-1``; while such a cell
    stays exactly the same the rule is ``2 max|x - x0| < skin``. Without periodic directions the cell
    is ignored and the rule reduces to ``2 max|x - x0| < skin``.

    Parameters
    ----------
    cutoff : float
        Model cutoff in Angstrom.
    species_of : callable
        Maps atomic numbers to model element indices.
    skin : float or "auto", optional
        Skin in Angstrom (default 0.5). ``0`` rebuilds on every call. ``"auto"`` takes the skin from the
        size of each structure (:func:`resolve_skin`: 1.0 on a CUDA model under 1024 atoms, else 0.5).
    backend : str, optional
        Neighbour-list backend, as in :func:`build_graph`.
    cuda : bool, optional
        Whether the model that evaluates the graphs is on CUDA; only ``skin="auto"`` reads it.

    Attributes
    ----------
    n_builds : int
        Number of neighbour-list builds so far.
    device_lists : int
        With the ``"cuda"`` backend, structures of up to this many atoms keep the search's device arrays instead of
        host copies (default 0: none; the ASE calculator sets it where its CUDA fast path hands them to the engine).
    version : int
        Graph version of the current list (changes only on a rebuild; ``-1`` if ``skin <= 0``).
    skin : float
        The skin in use (with ``"auto"``: that of the last structure, 1.0 before the first).
    wider : callable or None
        ``wider(n, cell, pbc, numbers=...)``: a wider skin that ``"auto"`` takes for a structure, 0 for none (default
        ``None``; the ASE calculator sets :func:`packed_skin` for its CUDA model).
    """

    def __init__(self, cutoff: float, species_of: Callable, skin=0.5,
                 backend: str = "native", cuda: bool = False):
        check_skin(skin)
        self.cutoff = float(cutoff)
        self._auto, self._cuda = isinstance(skin, str), bool(cuda)
        self.skin = AUTO_SKIN_SMALL if self._auto else float(skin)
        self.species_of = species_of
        self.backend = backend
        self.hip_device = None
        self.n_builds = 0
        self.version = -1
        self.device_lists = 0
        self.wider = None
        self._ref = None
        self._reused = False  # the last call took the list of the one before
        self._kept = None  # TurboMACE._keep_list: the list as the CPU engine takes it
        self._ase_midpoint_used = False

    def __copy__(self):
        """The same settings without the list: a copy builds its own on its first call (#980). Graph versions come
        from a process-wide counter, so lists of two copies never share one."""
        new = type(self).__new__(type(self))
        new.__dict__.update(self.__dict__)
        new.n_builds, new.version, new._ref = 0, -1, None
        new._reused, new._kept = False, None
        new._ase_midpoint_used = False
        new.__dict__.pop("_small_motion", None)
        return new

    def _size_skin(self, numbers, cell, pbc):
        """``skin="auto"``: the skin of this structure's next list."""
        if self._auto:
            n = len(numbers)
            self.skin = resolve_skin("auto", n, self._cuda)
            if self.wider is not None:
                self.skin = max(self.skin, self.wider(n, cell, pbc, numbers=numbers))

    def reusable(self, atoms) -> bool:
        """Whether the stored list is still valid for ``atoms`` under the rule in the class docstring."""
        ref = self._ref
        if ref is None or self.skin <= 0:
            return False
        if (len(atoms) != ref["n"] or not _same_flags(atoms.numbers, ref["numbers"])
                or not _same_flags(atoms.pbc, ref["pbc"])):
            return False
        pos = np.asarray(atoms.positions, dtype=np.float64)
        full_cell = isinstance(ref["cinv"], np.ndarray)
        eps = 0.0
        if full_cell:
            cell = np.asarray(atoms.cell.array, dtype=np.float64)
            same_cell = cell.tobytes() == ref["cell"].tobytes()
            if ref["condition"] * np.sqrt(np.finfo(float).eps) >= 1:
                return False
            radius = self.cutoff + self.skin
            if same_cell:
                reference_pos = ref["pos"]
                if (pos.flags.c_contiguous and reference_pos.flags.c_contiguous
                        and np.isfinite(radius)):
                    from . import _core

                    guard = ref["roundoff"] * (radius + ref["position_scale"] + self.skin)
                    limit = self.skin - guard
                    if (self._auto and self._cuda and 2048 <= len(pos) <= 65536
                            and "dev" in ref and "radii2" not in ref and limit > 0.):
                        # An outer ASE list can be valid even after one site
                        # moves past half the skin. Test both nominal bounds.
                        if _core._skin_fixed_motion(pos, reference_pos, limit):
                            return True
                        state = _core._skin_centred(pos, reference_pos, self.skin, limit, ref["roundoff"])
                        if state:
                            return state > 0
                    elif _core._skin_small_motion(pos, reference_pos, limit):
                        return True
            else:
                if (64 <= len(pos) <= 8192 and "radii2" not in ref and pos.flags.c_contiguous
                        and cell.flags.c_contiguous and ref["frac"].flags.c_contiguous
                        and ref["cinv"].flags.c_contiguous and ref["cell"].flags.c_contiguous):
                    from . import _core

                    if _core._skin_strain_motion(pos, ref["frac"], cell, ref["cinv"], ref["cell"],
                                                 self.cutoff, self.skin, ref["condition"], ref["position_scale"],
                                                 ref["roundoff"]):
                        return True
                reference_pos = ref["frac"] @ cell
                dm = ref["cinv"] @ (cell - ref["cell"])
                eps = float(np.sqrt((dm * dm).sum()))
        else:
            # A singular periodic reference permits only a fixed cell. Without
            # periodic directions the cell does not affect relative positions.
            if ref["cinv"] is False and not np.array_equal(atoms.cell.array, ref["cell"]):
                return False
            reference_pos = ref["pos"]

        disp = pos - reference_pos
        squared = disp * disp
        if len(disp) >= 256:
            r2 = squared[:, 0] + squared[:, 1] + squared[:, 2]
        else:
            r2 = squared.sum(axis=1)
        u2 = 2.0 * np.sqrt(r2.max(initial=0.0))
        if not full_cell:
            return bool(u2 < self.skin)
        if not np.isfinite(u2) or not np.isfinite(eps):
            return False
        # ||F|| <= 1 + ||F-I||. The reference positions and residual bound the
        # coordinate scale for roundoff in the inverse, norms and singular values.
        guard = ref["roundoff"] * ((radius + ref["position_scale"]) * (1 + eps) + u2)
        if u2 + eps * radius + guard < self.skin:
            return True

        # Subtracting a common translation preserves every pair vector. Distinct
        # atoms contribute at most the two largest residual lengths. Self-images
        # have zero relative displacement.
        relative = 0.0
        if len(pos) > 1:
            centred = disp - disp.mean(axis=0)
            norms2 = np.einsum("ij,ij->i", centred, centred)
            relative = np.sqrt(np.partition(norms2, -2)[-2:]).sum()
        if (1 - eps) * radius - relative > self.cutoff + guard:
            return True
        if same_cell:
            return False
        try:
            largest, _, stretch = np.linalg.svd(ref["cinv"] @ cell, compute_uv=False)
        except np.linalg.LinAlgError:
            return False
        return bool(stretch > largest * np.sqrt(np.finfo(float).eps)
                    and stretch * radius - relative > self.cutoff + guard)

    def _fixed_cell_bound(self, atoms):
        """The list holds while twice the largest displacement stays below this and the cell is the one of ``atoms``:
        the first bound of :meth:`reusable`. ``None`` if the list was made in another cell."""
        ref = self._ref
        if np.asarray(atoms.cell.array, dtype=np.float64).tobytes() != ref["cell"].tobytes():
            return None
        if not isinstance(ref["cinv"], np.ndarray):
            return self.skin
        if ref["condition"] * np.sqrt(np.finfo(float).eps) >= 1 or not np.isfinite(self.cutoff + self.skin):
            return None
        return self._ase_limit(ref, self.skin)

    def __call__(self, atoms):
        """Return ``(graph, cell, pbc)`` for one structure, like :func:`build_graph`.

        Parameters
        ----------
        atoms : ase.Atoms
            The structure.

        Returns
        -------
        graph : Graph
            Single-system graph with the current positions and shifts. Its ``version`` is unchanged
            while the list is reused, so the engine keeps its cached graph metadata. Its sender,
            receiver and shift arrays are shared between the graphs of one list (and one cell):
            treat them as read-only.
        cell : list of numpy.ndarray
            One float64 ``(3, 3)`` cell matrix, in a list for compatibility with :func:`build_graph`.
        pbc : list of numpy.ndarray
            One boolean ``(3,)`` array of periodic flags.
        """
        from .model import Graph

        cell, pbc, pos = self._refresh(atoms)
        ref = self._ref
        # The int32 index arrays and the Cartesian shifts are made once per list (the shifts again only
        # when the cell changes) and shared by every graph of that list: per call they cost 60 ms at 8M
        # edges. Callers must not modify them.
        if "i32" not in ref:
            ref["i32"], ref["j32"] = ref["i"].astype(np.int32, copy=False), ref["j"].astype(np.int32, copy=False)
        if ref.get("shift_cell") is None or not np.array_equal(ref["shift_cell"], cell):
            ref["shifts"], ref["shift_cell"] = ref["S"].astype(np.float64) @ cell, cell.copy()
        g = Graph(positions=pos, species=ref["species"], system=np.zeros(len(atoms), dtype=np.int32),
                  sender=ref["i32"], receiver=ref["j32"], shifts=ref["shifts"], n_systems=1,
                  version=self.version)
        return g, [cell], [pbc]

    def topology(self, atoms):
        """Like :meth:`__call__` for the CUDA fast path: ``(ref, cell, pbc, pos)`` where ``ref`` holds the current list
        (its edges for the engine from ``ref.engine_edges(device)``: the GPU search's device arrays, or host int32
        arrays) and the host int32 ``species`` and ``system``; ``ref["version"]`` is the graph version of the engine-owned
        graph (integer images), not :attr:`version` of :meth:`__call__`'s graph (Cartesian shifts): the engine keeps one
        graph and rebuilds it only for a new version, so a call of the other path between two fast calls (per-atom
        stresses or energies) must not reuse it (#762). Nothing is copied per call while the list is reused."""
        cell, pbc, pos = self._refresh(atoms)
        ref = self._ref
        if "system" not in ref:
            ref["system"] = np.zeros(len(atoms), dtype=np.int32)
        if "version" not in ref:
            ref["version"] = next_graph_version() if self.skin > 0 else -1
        return ref, cell, pbc, pos

    def _ase_topology(self, atoms):
        """Check the narrow list first when its displacement budget fits inside the outer one."""
        ref = self._ref
        # A widened list can use the same fixed-cell hit path as a contained
        # list. Outside this fast path the nominal skin remains conservative.
        inner = ref.get("inner") if ref is not None else None
        if ref is not None and "contained" in ref:
            if env_get("TM_DETERMINISTIC") not in (None, "", "0"):
                self._ref = ref = inner = None
            else:
                inner = ref
        if isinstance(inner, dict) and inner.get("contained") and self._auto:
            pos = np.asarray(atoms.positions, dtype=np.float64)
            cell = np.asarray(atoms.cell.array, dtype=np.float64)
            pbc = np.asarray(atoms.pbc, dtype=bool)
            if (len(pos) == ref["n"] and pos.flags.c_contiguous
                    and cell.tobytes() == ref["cell"].tobytes()
                    and _same_flags(pbc, ref["pbc"]) and _same_flags(atoms.numbers, ref["numbers"])
                    and env_get("TM_DETERMINISTIC") in (None, "", "0")
                    and self._small_motion(pos, inner["pos"], inner["contained"])):
                if "shell" in inner:
                    inner = self._ase_checked_shell(inner, pos)
                return inner, cell, pbc, pos
        # Only fixed-cell hits can use a shell. Neither topology() nor
        # the ordinary inner-list test may authorise this shorter list.
        if ref is not None and "shell" in ref:
            del ref["shell"]
            ref["inner"] = None
        if ref is not None and ref.pop("try_wider", False):
            expanded = self._ase_widen(atoms, ref)
            if expanded is not None:
                return expanded
        # Let _refresh release expired edge arrays before the new search.
        del ref, inner
        builds = self.n_builds
        ref, cell, pbc, pos = self.topology(atoms)
        if (self.n_builds != builds and self._auto and self.skin == AUTO_SKIN_LARGE
                and "dev" in ref and "roundoff" in ref):
            ref["try_wider"] = True
        current = self._ase_inner(atoms, ref, cell, pos)
        # A stationary-list trial is over. The original device list can
        # still use the fixed-cell test without another neighbour search.
        if (ref.get("inner", 0) is None and "contained" not in ref and not ref.get("try_wider")
                and self._auto and "dev" in ref and "roundoff" in ref and ref["pos"].flags.c_contiguous
                and ref["condition"] * np.sqrt(np.finfo(float).eps) < 1
                and env_get("TM_DETERMINISTIC") in (None, "", "0")):
            from . import _core

            limit = self._ase_limit(ref, self.skin)
            if limit > 0:
                ref["contained"] = limit
                self._small_motion = _core._skin_fixed_motion
        return current, cell, pbc, pos

    def _ase_limit(self, ref, width):
        """Conservative fixed-cell budget for twice the largest displacement."""
        return width - ref["roundoff"] * (self.cutoff + 2 * width + ref["position_scale"])

    @staticmethod
    def _ase_checked_shell(wide, pos):
        """The wider displacement bound passed. Check omitted images before retaining the original graph."""
        if env_get("TM_SM80_ASE_SHELL") == "1" and wide["shell"](pos):
            return wide["inner"]
        del wide["shell"]
        wide["inner"] = None
        return wide

    def _ase_shell(self, ref, wide, pos):
        """Optionally keep the narrower list for bounded oscillations on SM80."""
        import torch
        from . import _core

        cell = ref["cell"]
        if (not AUTO_SKIN_ATOMS <= len(pos) <= 8192 or not ref["pbc"].all()
                or not 0 < ref.n_edges() <= .80 * wide.n_edges() or wide.n_edges() > 128 * len(pos)
                # The FP32 edge mask can extend beyond the host cutoff.
                or not 0 < self.cutoff < 1e4 or float(np.float32(self.cutoff)) > self.cutoff
                or not ref["position_scale"] < 1e4
                or not (np.diag(cell) > 1.).all() or not (np.diag(cell) < 1e4).all()
                or not np.array_equal(cell, np.diag(np.diag(cell)))
                or torch.cuda.get_device_capability(ref["dev"][0].device) != (8, 0)):
            return wide
        # Transfer once at widening. Only atoms exceeding half the narrow
        # skin can pull a missing pair across the cutoff on a later step.
        try:
            host = [edge.cpu().numpy() for edge in wide["dev"]]
            wide["shell"] = _core._skin_shell(ref["pos"], cell, self.cutoff, self.skin, *host)
        except (MemoryError, torch.cuda.OutOfMemoryError):
            return wide
        wide["inner"] = _SkinRecord({k: ref[k] for k in ("dev", "pos", "version", "species", "system")})
        return self._ase_checked_shell(wide, pos)

    def _ase_widen(self, atoms, ref):
        """Try a wider list at the old anchor on an immediate fixed-cell miss.

        Bounded oscillations can displace a pair twice as far between opposite
        excursions as from the original structure. Search around that structure
        once. Keep the normal refresh for drift and for any change in topology.
        """
        from . import _core

        pos = np.asarray(atoms.positions, dtype=np.float64)
        if (not self._auto or self.skin != AUTO_SKIN_LARGE or len(pos) != ref["n"]
                or not pos.flags.c_contiguous or not ref["pos"].flags.c_contiguous
                or atoms.cell.array.tobytes() != ref["cell"].tobytes()
                or not _same_flags(atoms.pbc, ref["pbc"]) or not _same_flags(atoms.numbers, ref["numbers"])
                or ref["condition"] * np.sqrt(np.finfo(float).eps) >= 1
                or env_get("TM_DETERMINISTIC") not in (None, "", "0") or not _device_lists_on()
                or _core._skin_fixed_motion(pos, ref["pos"], self.skin)):
            return
        for width in ASE_WIDER_SKINS:
            limit = self._ase_limit(ref, width)
            if _core._skin_fixed_motion(pos, ref["pos"], limit):
                break
        else:
            return
        if self.reusable(atoms):
            return
        import torch

        device = ref["dev"][0].device
        if (device.index != torch.cuda.current_device()
                or torch.cuda.mem_get_info(device)[0] < (512 << 20) + 128 * ref.n_edges()):
            return
        try:
            dev = _cuda_nl_device(atoms, self.cutoff + width, positions=ref["pos"])
        except torch.cuda.OutOfMemoryError:
            return
        # Keep only anchor metadata. Cached host arrays and both graph versions
        # belong to the old edge set and must never migrate to the new one.
        keys = ("pos", "n", "numbers", "pbc", "cell", "cinv", "frac", "species", "system",
                "roundoff", "position_scale", "condition")
        self._ref = _SkinRecord({k: ref[k] for k in keys}, dev=dev, version=next_graph_version(),
                                inner=None, contained=limit)
        self._small_motion = _core._skin_fixed_motion
        self.n_builds += 1
        self.version = next_graph_version()
        current = self._ref
        if env_get("TM_SM80_ASE_SHELL") == "1":
            current = self._ase_shell(ref, current, pos)
        return current, np.asarray(atoms.cell.array, dtype=np.float64), np.asarray(atoms.pbc, dtype=bool), pos

    def _ase_inner(self, atoms, ref, cell, pos):
        """An optional shorter CUDA list for dense, nearly stationary ASE workloads.

        Keep the original list as fallback. Try once per outer list. A
        failed attempt or a move beyond the inner skin ends the trial
        until the outer list is rebuilt.
        Each graph has a distinct engine version.
        """
        if not self._auto or "dev" not in ref or not pos.flags.c_contiguous:
            return ref
        state = ref.get("inner", 0)
        if state is None:
            return ref
        if isinstance(state, int):
            if not state:
                if ref.n_edges() < 64 * len(pos):
                    ref["inner"] = None
                    return ref
                # A switch costs a search and can invalidate a captured
                # graph. Wait for sustained reuse outside the existing
                # early SM80 and delayed small SM100 trials.
                if len(pos) < ASE_INNER_LIMIT:
                    import torch

                    cap = torch.cuda.get_device_capability(ref["dev"][0].device)
                    # Remember the measured device families on this list. Avoid
                    # querying the device on every fixed-cell calculator hit.
                    if 64 <= len(pos) < AUTO_SKIN_ATOMS and cap in ((8, 0), (10, 0)):
                        ref["ase_short"] = True
                    if cap == (10, 0) and len(pos) < AUTO_SKIN_ATOMS:
                        ref["inner_delay"] = 255
                    elif len(pos) < 384 and cap != (8, 0):
                        ref["inner"] = None
                        return ref
                    elif cap != (8, 0):
                        ref["inner_delay"] = 127
            if state < ref.get("inner_delay", ASE_INNER_DELAY):
                ref["inner"] = state + 1
                return ref
        from . import _core

        # The cell, numbers and periodic flags were already checked against
        # the outer list. With a fixed cell, a component bound of skin/4
        # leaves twice the largest Euclidean displacement below skin.
        skin = 0.1
        if (cell.tobytes() != ref["cell"].tobytes() or env_get("TM_DETERMINISTIC") not in (None, "", "0")):
            ref["inner"] = None
            return ref
        if isinstance(state, dict):
            if _core._skin_small_motion(pos, state["pos"], skin):
                return state
            ref["inner"] = None
            return ref

        # Small cells start with a 1 Å skin. If the narrow list would
        # expire immediately, try a smaller sphere about the *original*
        # positions. Keep the outer list on any miss and never retry it.
        anchored = not _core._skin_small_motion(pos, ref["pos"], skin)
        if anchored:
            skin = ASE_WIDER_SKINS[0]
            if (self.skin != AUTO_SKIN_SMALL or "roundoff" not in ref or not _device_lists_on()
                    or not ref["pos"].flags.c_contiguous or ref["condition"] * np.sqrt(np.finfo(float).eps) >= 1
                    or not _core._skin_fixed_motion(pos, ref["pos"], self._ase_limit(ref, skin))):
                ref["inner"] = None
                return ref

        import torch

        ref["inner"] = None
        device = ref["dev"][0].device
        if (device.index != torch.cuda.current_device()
                or torch.cuda.mem_get_info(device)[0] < (512 << 20) + 96 * ref.n_edges()):
            return ref
        try:
            dev = _cuda_nl_device(atoms, self.cutoff + skin, positions=ref["pos"] if anchored else pos)
        except torch.cuda.OutOfMemoryError:
            return ref
        if not 0 < len(dev[0]) <= (.95 if anchored else .85) * ref.n_edges():
            return ref
        inner = _SkinRecord(dev=dev, pos=ref["pos"] if anchored else pos.copy(), version=next_graph_version(),
                            species=ref["species"], system=ref["system"])
        if anchored:
            self._small_motion = _core._skin_fixed_motion
            inner["contained"] = self._ase_limit(ref, skin)
            ref["inner"] = inner
            return inner
        # The initial component check bounds the separation of the
        # two centres by less than half the remaining budget in norm.
        # A move of less than half the inner skin then fits both lists.
        if ("roundoff" in ref and ref["condition"] * np.sqrt(np.finfo(float).eps) < 1
                and np.isfinite(self.cutoff + self.skin) and ref["pos"].flags.c_contiguous):
            guard = ref["roundoff"] * (self.cutoff + 2 * self.skin + ref["position_scale"])
            remaining = self.skin - guard - skin
            if remaining > 0 and _core._skin_small_motion(pos, ref["pos"], remaining):
                # On larger lists the Euclidean test can keep bounded
                # displacements that exceed the component threshold.
                # Deduct the outer rounding allowance from the inner skin.
                if (self.skin == AUTO_SKIN_LARGE and ASE_INNER_LIMIT <= len(pos) <= 65536
                        and guard < .1 * skin):
                    self._small_motion = _core._skin_fixed_motion
                    inner["contained"] = skin - guard
                else:
                    self._small_motion = _core._skin_small_motion
                    inner["contained"] = skin
        ref["inner"] = inner
        return inner

    def _ase_midpoint(self, atoms, cell, pbc, pos):
        """Choose a search centre for an early miss after a fixed-cell restart."""
        ref = self._ref
        if (not self._auto or not self._cuda or self.skin != AUTO_SKIN_SMALL
                or len(pos) != ref["n"] or not 64 <= len(pos) < AUTO_SKIN_ATOMS
                or "roundoff" not in ref or not pos.flags.c_contiguous or not ref["pos"].flags.c_contiguous
                or cell.tobytes() != ref["cell"].tobytes() or not pbc.all() or not _same_flags(pbc, ref["pbc"])
                or not _same_flags(atoms.numbers, ref["numbers"])
                or ref["condition"] * np.sqrt(np.finfo(float).eps) >= 1
                or env_get("TM_DETERMINISTIC") not in (None, "", "0") or env_get("TM_ASE_MIDPOINT") == "0"):
            return None
        # An early expiry may mean that the first frame was near an
        # extreme of bounded motion. Leave long-lived lists on the
        # ordinary path so that searches can follow sustained drift.
        age = ref.get("inner")
        if not isinstance(age, int) or not 1 <= age <= ASE_INNER_DELAY:
            return None
        import torch
        from . import _core

        if (ref["dev"][0].device.index != torch.cuda.current_device()
                or not _core._skin_fixed_motion(pos, ref["pos"], self._ase_limit(ref, ASE_WIDER_SKINS[-1]))):
            return None
        anchor = ref["pos"] + .5 * (pos - ref["pos"])
        scale = np.max(np.abs(anchor), initial=0.)
        limit = self.skin - ref["roundoff"] * (self.cutoff + 2 * self.skin + scale)
        return anchor if _core._skin_fixed_motion(pos, anchor, limit) else None

    def _refresh(self, atoms):
        cell = np.asarray(atoms.cell.array, dtype=np.float64)
        pbc = np.asarray(atoms.pbc, dtype=bool)
        pos = np.asarray(atoms.positions, dtype=np.float64)
        self._reused = self.reusable(atoms)
        if not self._reused:
            self._kept = None
            self._size_skin(atoms.numbers, cell, pbc)
            device = self.backend == "cuda" and len(atoms) <= self.device_lists and _device_lists_on()
            anchor = None
            # Repeated recentering would move the list behind a drifting system.
            if device and not self._ase_midpoint_used and self._ref is not None and self._ref.get("ase_short"):
                anchor = self._ase_midpoint(atoms, cell, pbc, pos)
            self._ref = None  # (the old list's device arrays go before the search)
            if device:
                try:
                    dev = _cuda_nl_device(atoms, self.cutoff + self.skin, positions=anchor)
                except RuntimeError as exc:
                    # Two sites can swap places without coinciding on either
                    # physical frame. Never suppress errors at the real positions.
                    if anchor is None or not _retry_search(exc):
                        raise
                    anchor = None
                    self._ase_midpoint_used = True
                    dev = _cuda_nl_device(atoms, self.cutoff + self.skin)
                lists = {"dev": dev}
            else:
                # the search's own int32 arrays and integer image shifts, without the int64/float64 copies (#168:
                # 0.1 s of a rebuild at 8M edges); __call__ forms the float64 shifts once per list
                if self.backend == "hip":
                    i, j, S = _single_nl(atoms, self.cutoff + self.skin, "hip", images=True, hip_device=self.hip_device)
                else:
                    i, j, S = _single_nl(atoms, self.cutoff + self.skin, self.backend, images=self.backend != "cuda")
                lists = {"i": i, "j": j, "S": S}
            if not pbc.any():
                cinv = None
            elif abs(np.linalg.det(cell)) > 1e-12 and np.isfinite(cell).all():
                cinv = np.linalg.inv(cell)
            else:
                cinv = False
            # All reuse checks must refer to the actual search centre.
            # Evaluation still receives the caller's positions below.
            centre = pos.copy() if anchor is None else anchor
            self._ref = _SkinRecord(n=len(atoms), radius=self.cutoff + self.skin,
                                    numbers=np.array(atoms.numbers), pbc=pbc.copy(),
                                    pos=centre, cell=cell.copy(), cinv=cinv,
                                    frac=centre @ cinv if cinv is not None and cinv is not False else None,
                                    species=np.asarray(self.species_of(atoms.numbers), dtype=np.int32), **lists)
            if isinstance(cinv, np.ndarray):
                condition = np.linalg.norm(cell, ord=np.inf) * np.linalg.norm(cinv, ord=np.inf)
                self._ref.update(condition=condition, roundoff=64 * np.finfo(float).eps * condition,
                                 position_scale=np.max(np.abs(centre), initial=0.0))
            if anchor is not None:
                self._ase_midpoint_used = True
                # The anchor checks include the original device and cell.
                self._ref.update(inner=None, ase_short=True)
            self.n_builds += 1
            self.version = next_graph_version() if self.skin > 0 else -1
        return cell, pbc, pos
