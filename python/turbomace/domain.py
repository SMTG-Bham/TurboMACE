"""One large system across GPUs: spatial domain decomposition with per-layer feature exchange (#38).

One process per GPU (``torch.distributed`` with NCCL; :func:`init_from_slurm` sets it up under ``srun``). The
system is cut into slabs along its periodic lattice direction with the widest plane spacing, one slab per rank.
A rank owns the atoms in its slab and holds as ghosts every atom (periodic images included) within one cutoff
of it, at explicit image positions, so the split direction is not periodic locally. Only owned atoms receive
edges. Before every interaction layer after the first, the engine sends the owned rows of that layer's input
that other ranks hold as ghosts and fills its own ghost rows; after that layer's backward pass it returns the
ghost rows' gradients to their owners (``CudaEngine.set_halo``). Forces on ghosts go back to their owners at
the end; energies and virials are summed over the ranks. Every rank passes the same full structure (the
positions are replicated) and gets the full result.

Results agree with a single-GPU evaluation to rounding (another summation order). Ghost and slab layout:

- owned atoms: fractional coordinate ``s`` along the split direction in ``[k/P, (k+1)/P)``;
- ghosts: ``s + m`` (any image ``m``) in ``[k/P - c, k/P)`` or ``[(k+1)/P, (k+1)/P + c)``, ``c`` the cutoff over
  the plane spacing; ordered by owner rank, then atom, then image (the order of the halo buffers).
"""

from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np

__all__ = ["DomainDecomposition", "init_from_slurm"]

_RELEASE_ATOMS = 1 << 20  # as TurboMACE.compute: from here the engine gives its workspace back before a new list


def init_from_slurm(backend: str = "nccl"):
    """Initialise ``torch.distributed`` and select this process's GPU. ``RANK``/``WORLD_SIZE``/``LOCAL_RANK``
    (torchrun, or set by hand) take precedence; otherwise Slurm's (``srun -n P``, one task per GPU on a node).
    Returns ``(rank, world_size, device)``."""
    import torch
    import torch.distributed as dist

    env = os.environ
    explicit = "RANK" in env and "WORLD_SIZE" in env
    rank = int(env["RANK"] if explicit else env.get("SLURM_PROCID", "0"))
    size = int(env["WORLD_SIZE"] if explicit else env.get("SLURM_NTASKS", "1"))
    local = int(env.get("LOCAL_RANK", rank) if explicit else env.get("SLURM_LOCALID", rank))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29517")
    device = f"cuda:{local % max(torch.cuda.device_count(), 1)}"
    torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group(backend, rank=rank, world_size=size, device_id=torch.device(device))
    return rank, size, device


def _slabs(frac_a: np.ndarray, P: int, c: float, periodic: bool):
    """Owner rank of every atom and, per rank, its ghosts as (atom, image) arrays ordered (owner, atom, image)."""
    s = np.mod(frac_a, 1.0) if periodic else frac_a
    owner = np.minimum((s * P).astype(np.int64), P - 1)
    owner = np.maximum(owner, 0)
    M = int(math.ceil(c)) + 1 if periodic else 0
    ghosts = []
    for k in range(P):
        lo, hi = k / P, (k + 1) / P
        js, ms = [], []
        for m in range(-M, M + 1):
            t = s + m
            sel = ((t >= lo - c) & (t < lo)) | ((t >= hi) & (t < hi + c))
            idx = np.nonzero(sel)[0]
            js.append(idx)
            ms.append(np.full(len(idx), m, dtype=np.int64))
        j, m = np.concatenate(js), np.concatenate(ms)
        order = np.lexsort((m, j, owner[j]))
        ghosts.append((j[order], m[order]))
    return s, owner, ghosts


class DomainDecomposition:
    """One structure across the ranks of a ``torch.distributed`` group, one GPU per rank.

    Parameters
    ----------
    model : TurboMACE
        The model loaded on this rank's GPU (a CUDA model).
    group : optional
        The ``torch.distributed`` process group (default: the world).
    """

    def __init__(self, model, group=None):
        import torch.distributed as dist

        if not str(model.device).startswith("cuda"):
            raise ValueError("DomainDecomposition needs a CUDA model")
        self.tm = model
        self.group = group
        self.rank = dist.get_rank(group)
        self.size = dist.get_world_size(group)
        self._bufs = None
        self.last = {}  # sizes of the last call (owned, ghosts, edges, halo rows)

    def compute(self, atoms, forces: bool = True, stress: bool = True):
        """Energy, forces and stress of ``atoms`` (the same ``ase.Atoms`` on every rank).

        Returns the :meth:`TurboMACE.compute` format of a single structure, on every rank."""
        import torch
        import torch.distributed as dist

        from ._graph_version import next_graph_version
        from .neighbors import batched_neighbor_list

        tm, P, k = self.tm, self.size, self.rank
        dev = torch.device(tm.device)
        pos = np.asarray(atoms.positions, dtype=np.float64)
        cell = np.asarray(atoms.cell.array, dtype=np.float64)
        pbc = np.asarray(atoms.pbc, dtype=bool).reshape(3)
        N = len(pos)
        if not pbc.any():
            raise ValueError("DomainDecomposition needs a structure periodic along at least one direction")
        cinv = np.linalg.inv(cell)
        spacing = 1.0 / np.linalg.norm(cinv, axis=0)  # distance between lattice planes along each direction
        a = int(np.argmax(np.where(pbc, spacing, -1.0)))
        c = float(tm.r_max) / spacing[a]
        if (2 * c > 1) if P == 1 else (1 / P + 2 * c > 1):
            # an atom would be a ghost of one rank twice (two images): its gradient rows would collide
            raise ValueError(f"{P} slabs of {spacing[a] / P:.2f} A with a {tm.r_max} A cutoff: use fewer ranks or a "
                             "larger cell (each slab plus two cutoffs must fit in one period)")
        frac = pos @ cinv
        pos = pos - np.floor(frac[:, a])[:, None] * cell[a][None, :]  # wrapped along the split direction
        s, owner, ghosts = _slabs(frac[:, a], P, c, True)

        own = np.nonzero(owner == k)[0]
        gj, gm = ghosts[k]
        n_own, n_gh = len(own), len(gj)
        local_pos = np.concatenate([pos[own], pos[gj] + gm[:, None] * cell[a][None, :]])
        local_num = np.concatenate([atoms.numbers[own], atoms.numbers[gj]])
        local_pbc = pbc.copy()
        local_pbc[a] = False

        # halo lists: ghost rows ordered by owner (recv); for each peer, my owned rows it holds as ghosts (send)
        local_of = np.full(N, -1, dtype=np.int64)
        local_of[own] = np.arange(n_own)
        recv_counts = np.bincount(owner[gj], minlength=P)
        send_rows = []
        for r in range(P):
            rj, _ = ghosts[r]
            mine = rj[owner[rj] == k]
            send_rows.append(local_of[mine])
        send_counts = np.array([len(x) for x in send_rows], dtype=np.int64)
        send_off = np.concatenate([[0], np.cumsum(send_counts)]).astype(np.int64)
        recv_off = np.concatenate([[0], np.cumsum(recv_counts)]).astype(np.int64)

        f64 = dict(dtype=torch.float64, device=dev)
        pos_t = torch.as_tensor(local_pos, **f64).contiguous()
        cell_t = torch.as_tensor(cell, **f64)[None].contiguous()
        pbc_t = torch.as_tensor(local_pbc[None], dtype=torch.bool, device=dev)
        system = torch.zeros(n_own + n_gh, dtype=torch.int64, device=dev)
        large = n_own + n_gh >= _RELEASE_ATOMS
        if large:
            tm.engine.release_workspace()  # the new list must fit next to the engine's graph (#32)
        mode = int(getattr(tm.engine, "regen_edges", 0))
        cells = {} if (mode == 1 or (mode < 0 and large)) else None  # edges regenerated per tile (#35)
        snd, rcv, esys, sh = batched_neighbor_list(pos_t, cell_t, pbc_t, tm.r_max, system, 1, compact=True,
                                                   cells=cells)
        del esys
        keep = rcv < n_own  # owned receivers only
        snd, rcv, sh = snd[keep].contiguous(), rcv[keep].contiguous(), sh[keep].contiguous()
        del keep
        if large:  # the unfiltered list sits in torch's cache; the engine's graph build allocates with cudaMalloc
            torch.cuda.empty_cache()
        species_t = torch.as_tensor(tm.species_of(local_num), device=dev)
        system32 = system.to(torch.int32)
        version = next_graph_version()
        tm.prepare_graph(species_t, system32, snd, rcv, sh, 1, version)
        n_edges = int(snd.numel())
        del snd, rcv, sh
        if cells:  # owned receivers keep all their edges, so the search's cell list rebuilds them exactly
            tm.set_cell_list(cells)
        del cells
        if large:
            torch.cuda.empty_cache()  # the engine allocates with cudaMalloc

        width = int(tm.engine.halo_width)
        rows = int(max(send_off[-1], recv_off[-1], 1))
        dtype = torch.float32 if type(tm.engine).__name__.endswith("F32") else torch.float64
        if self._bufs is None or self._bufs[0].numel() < rows * width or self._bufs[0].dtype != dtype:
            self._bufs = (torch.empty(rows * width, dtype=dtype, device=dev),
                          torch.empty(rows * width, dtype=dtype, device=dev))
        sendbuf, recvbuf = self._bufs
        send_idx = torch.as_tensor(np.concatenate(send_rows) if send_off[-1] else np.zeros(0), dtype=torch.int32,
                                   device=dev)
        recv_idx = torch.arange(n_own, n_own + n_gh, dtype=torch.int32, device=dev)
        sc, rc = send_counts.tolist(), recv_counts.tolist()
        group = self.group

        def exchange(kind: int, w: int):
            out_rows, in_rows = (rc, sc) if kind == 0 else (sc, rc)  # forward: send owned, receive ghosts
            n_in, n_out = sum(in_rows) * w, sum(out_rows) * w
            dist.all_to_all_single(recvbuf[:n_out], sendbuf[:n_in], [x * w for x in out_rows],
                                   [x * w for x in in_rows], group=group)
            torch.cuda.synchronize(dev)

        tm.engine.set_halo(send_off.tolist(), send_idx.data_ptr(), recv_off.tolist(), recv_idx.data_ptr(),
                           sendbuf.data_ptr(), recvbuf.data_ptr(), int(sendbuf.numel()), exchange)
        try:
            res = tm.compute_torch(pos_t, species_t, system32, None, None, None, 1, version, forces=forces,
                                   virial=stress, node_energy=True, cells=cell_t)
        finally:
            tm.engine.clear_halo()
        self.last = dict(owned=n_own, ghosts=n_gh, edges=n_edges, send_rows=int(send_off[-1]),
                         recv_rows=int(recv_off[-1]), axis=a)

        energy = res["node_energy"][:n_own].sum().reshape(1)
        dist.all_reduce(energy, group=group)
        out = {"energy": float(energy.item())}
        if forces:
            f = res["forces"]
            # ghost forces back to their owners (rows in owner order), added per peer in rank order
            back = torch.empty((int(send_off[-1]), 3), **f64)
            dist.all_to_all_single(back, f[n_own:].contiguous(), sc, rc, group=group)
            fo = f[:n_own].clone()
            for r in range(P):
                a0, a1 = int(send_off[r]), int(send_off[r + 1])
                if a1 > a0:
                    fo.index_add_(0, send_idx[a0:a1].long(), back[a0:a1])
            full = torch.zeros((N, 3), **f64)
            full[torch.as_tensor(own, device=dev)] = fo
            dist.all_reduce(full, group=group)
            out["forces"] = full.cpu().numpy()
        if stress:
            vir = res["dE_dstrain"].reshape(3, 3).contiguous()
            dist.all_reduce(vir, group=group)
            vol = abs(np.linalg.det(cell))
            out["stress"] = vir.cpu().numpy() / vol if (pbc.all() and vol > 1e-10) else np.zeros((3, 3))
        return out
