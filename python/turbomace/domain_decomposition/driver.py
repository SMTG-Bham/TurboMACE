"""Distributed evaluation of one structure over a 3D domain grid.

Per rank: the owned atoms (:class:`~turbomace.domain_decomposition.system.DistributedAtoms`) and ghosts, the
owned atoms of the neighbouring domains within one halo (cutoff plus skin) of this one, received from the 26
directions and placed in this rank's frame. The local neighbour list (owned and ghosts, no periodicity: ghosts
carry the images) keeps only edges into owned atoms. The engine exchanges the per-layer features of ghost rows
with their owners through the same 26 segments (``CudaEngine.set_halo``; on the CPU ``Engine.set_halo``, the halo
the LAMMPS pair style drives, with the rows moved through shared memory when all ranks share a node, else by
gloo through host memory); forces on ghosts go back the same way. On the CPU each rank is one process, typically
one per socket (#577): its threads and memory stay there.

Also here: atom migration between neighbouring domains (``_migrate``), redistribution after the cut planes move
(``_redistribute``) and per-rank :func:`checkpoint` / :func:`restart`, shared by the MD and relaxation drivers
(:mod:`turbomace.domain_decomposition.md`, :mod:`turbomace.domain_decomposition.relax`).
"""

from __future__ import annotations

import contextlib
import os
import time
import weakref

import numpy as np

from .grid import Grid

__all__ = ["DomainSystem", "checkpoint", "restart"]

_RELEASE_ATOMS = 1 << 20


def _halo_overlap(tm=None) -> bool:
    """Whether the CUDA engine overlaps its halo exchanges with the work that does not need the ghost rows, so
    the exchange callback runs on a thread of its own: ``TM_HALO_OVERLAP`` when set (``1``; ``0`` off, ``2`` the
    overlap's node order without it), else the engine's ``halo_overlap`` (set by DomainSystem). Read per exchange,
    as the engine reads it per call."""
    v = os.environ.get("TM_HALO_OVERLAP", "").strip()
    if v:
        return v == "1"
    return tm is not None and int(getattr(tm.engine, "halo_overlap", -1)) == 1


class DomainSystem:
    """A structure over the ranks of a group, evaluated with one model per rank.

    Parameters
    ----------
    model : TurboMACE
        Loaded on this rank's GPU, or a CPU model (``load(..., device="cpu")``) in a gloo group: one process per
        domain, typically one per socket with its threads bound to it.
    atoms : DistributedAtoms
        This rank's atoms (same grid on every rank).
    comm : Comm
    skin : float, optional
        Extra halo and neighbour-list width (MD reuses the lists while atoms move less than half of it).
    halo_buffer_mb : float, optional
        Size of each of the two per-layer exchange buffers. A layer whose rows do not fit is exchanged in
        column chunks (one message round per chunk); ``0`` sizes them for whole rows.
    features : dict of str to array_like, optional
        Joint-embedding features of the structure (e.g. ``total_charge``, ``total_spin``), one row each, as
        :func:`turbomace.embedding.driver_features` returns them for it. Every rank passes the same row, so owned
        atoms and ghosts get the structure's values. ``None``: the defaults (charge 0, spin multiplicity 1).
    polar : dict, optional
        A polar, MACELES or MACEField model's ``total_charge`` and ``total_spin`` of the structure, and a MACEField
        model's ``external_field`` (V/Angstrom; zero when absent): every rank evaluates its atoms with them. The
        long-range sums of polar and MACELES models over the structure's atoms are all-reduced over the ranks; a
        MACEField model's field blocks act on each atom's own features. ``None``: none of these models.
    halo_overlap : bool, optional
        CUDA: overlap each layer's halo exchange with the work on the atoms that have no ghost neighbour (the
        engine's ``halo_overlap``). The default, ``None``, exchanges first while this rank's owned atoms fit the GPU
        as one untiled graph, whose kernels are faster than the time the overlap hides, and overlaps from the
        neighbour-list rebuild after a call that ran in tiles. ``TM_HALO_OVERLAP`` overrides it (``0`` off). The two
        orders agree to rounding.
    halo_transport : str, optional
        Experimental HIP domains (``TM_HIP_DOMAINS=1``) require synchronous host staging with Gloo
        and a short-range model on the rank's current device. Use ``None`` or ``"host"``.
        On Gaudi2, the default (``None`` or ``"host"``) stages feature rows through Gloo. ``"hccl"``
        uses the optional HCCL library for supported layers and keeps Gloo for the others and for
        reductions. Select the same transport on every rank and call :meth:`close` before teardown.
    charge : float, optional
        The structure's total charge for a model with a D4 correction. ``None``: the charge of the ``Dispersion``, or 0.
        ``polar`` gives it for a polar model.
    """

    _hip = False

    def __init__(self, model, atoms, comm, skin: float = 0.0, halo_buffer_mb: float = 256.0, features=None,
                 polar=None, halo_overlap: bool | None = None, halo_transport: str | None = None,
                 charge: float | None = None):
        if not getattr(model, "supports_domains", True):
            raise NotImplementedError(f"{type(model).__name__} does not support domain decomposition")
        self._hip = getattr(model, "is_hip", False)
        if self._hip:
            from ._hip import validate

            validate(model, atoms, comm, halo_transport, halo_overlap, polar, halo_buffer_mb)
        # the CPU engine (its Python-bound halo): one process per domain, rows exchanged through host memory
        self.cpu = str(getattr(model, "device", "")).split(":")[0] == "cpu" and not getattr(model, "is_metal", False)
        if getattr(model, "is_metal", False):
            raise NotImplementedError("Metal domain decomposition from Python is not implemented")
        self._dispersion = None  # the correction over several ranks; a single one adds it in the model's call
        self._charge = None
        if getattr(model, "dispersion", None) is not None:
            if getattr(getattr(model, "engine", None), "halo_host", False):
                raise NotImplementedError("domains= does not support a dispersion correction on Gaudi: load the model "
                                          "without dispersion=")
            if polar is not None and getattr(model, "is_polar", False):
                charge = polar["total_charge"]
            self._charge = charge
            if comm.size > 1:
                from .dispersion import DomainDispersion

                self._dispersion = DomainDispersion(model, comm, charge)
        if self.cpu:
            if getattr(comm, "nccl", False):
                raise ValueError("CPU domains need a gloo group (init_from_slurm('gloo', device='cpu'))")
        self.tm, self.atoms, self.comm = model, atoms, comm
        engine = getattr(model, "engine", None)
        if engine is not None and hasattr(engine, "halo_overlap"):  # (CUDA engines; TM_HALO_OVERLAP still wins)
            engine.halo_overlap = 1 if halo_overlap else 0
        self._auto_overlap = halo_overlap is None and hasattr(engine, "halo_overlap")
        self.features = features or None
        self.polar = polar
        self.grid: Grid = atoms.grid
        self.skin = float(skin)
        self.halo_buffer_mb = float(halo_buffer_mb)
        self.send_rank, self.recv_rank, image = self.grid.neighbours(comm.rank)
        self._image = image.astype(np.float64)
        self.shift = self._image @ self.grid.cell  # subtracted from atoms sent per direction
        self._bufs = None
        self._shm = None  # CPU ranks on one node: the shared-memory halo (shm.py), set up at the first build
        self.version = None
        self.stats = {}
        self._busy = 0.0  # seconds this rank computed (excluding waits in the exchange) since reset_timing
        self._calls = 0
        self._elapsed = 0.
        self._trial_reference = None
        self._reject_staggered = False
        self._hccl = None
        if getattr(engine, "halo_host", False):  # Gaudi2 (#433)
            import torch

            mode = {None: 0, "host": 0, "hccl": 1}.get(halo_transport, -1)
            # All ranks must enter HCCL initialisation or all keep the host path.
            lo, hi = comm.allreduce(torch.tensor([-mode, mode]), "max").tolist()
            if lo != -hi or hi < 0:
                raise ValueError("halo_transport must be 'host' or 'hccl' and agree on all ranks")
            if hi:
                from ..gaudi.hccl import _HcclHalo

                self._hccl = _HcclHalo(engine.rt, comm)
        elif halo_transport is not None and not self._hip:
            raise ValueError("halo_transport is specific to Gaudi2 or HIP models")

    def close(self):
        """Release the optional HCCL communicator or the current HIP domain graph."""
        if self._hip and self.version is not None:
            self.tm.engine.clear_halo()
            self.tm.engine.set_owned_rows(-1, -1)
            self.version = None
        if self._hccl is not None:
            self._hccl.close()
            self._hccl = None

    # ---------------------------------------------------------------- halo
    def _exchange_rows(self, send_rows, values, recv_counts, width, dtype):
        """Move per-direction rows of ``values`` (owned) to the neighbours; return the received rows in direction
        order (no rows when a single domain has no neighbours)."""
        import torch

        sends = [values[idx] for idx in send_rows]
        recvs = [torch.empty((int(n),) + tuple(values.shape[1:]), dtype=dtype, device=values.device)
                 for n in recv_counts]
        self.comm.exchange(sends, self.send_rank, recvs, self.recv_rank)
        return torch.cat([values[:0].to(dtype)] + recvs)

    def build(self):
        """Ghosts, local neighbour list, prepared graph and engine halo for the current positions."""
        import torch


        at, tm, dev = self.atoms, self.tm, self.atoms.device
        if self._auto_overlap and self.version is not None:  # (here only: the graph's node order depends on it)
            tm.engine.halo_overlap = int(tm.engine.memory_report().get("domain_tiled", 0) > 0)
        if self.version is None:
            # First build. Every later one follows _migrate, which sends the atoms that left this rank's domain to
            # their owners; atoms restored from a checkpoint on the same grid are on the rank that saved them, up
            # to half a skin outside its domain (wrapped on load, possibly across the periodic face), so send
            # them now: the ghosts and the local neighbour list assume owned atoms inside the domain. On fresh
            # input nothing moves.
            _migrate(self)
            if getattr(at, "restored", False):
                check_ids(at, self.comm)
                at.restored = False
        at.wrap()
        n_own = len(at)
        masks = self.grid.send_mask(self.comm.rank, at.frac())  # the grid's halo is cutoff + skin
        send_rows = [torch.nonzero(m).flatten() for m in masks]
        send_counts = torch.tensor([len(x) for x in send_rows], dtype=torch.int64, device=dev)
        recv_counts = torch.empty_like(send_counts)
        # counts first (one int per direction)
        self.comm.exchange([send_counts[d:d + 1] for d in range(len(self.grid.directions))], self.send_rank,
                           [recv_counts[d:d + 1] for d in range(len(self.grid.directions))], self.recv_rank)
        rc = recv_counts.tolist()
        shift = torch.as_tensor(self.shift, dtype=torch.float64, device=dev)
        sent_pos = [at.positions[idx] - shift[d] for d, idx in enumerate(send_rows)]
        recv_pos = [torch.empty((n, 3), dtype=torch.float64, device=dev) for n in rc]
        self.comm.exchange(sent_pos, self.send_rank, recv_pos, self.recv_rank)
        recv_num = self._exchange_rows(send_rows, at.numbers, rc, 1, at.numbers.dtype)
        recv_ids = self._exchange_rows(send_rows, at.ids, rc, 1, at.ids.dtype)
        ghost_pos = torch.cat(recv_pos) if rc else torch.empty((0, 3), dtype=torch.float64, device=dev)
        n_gh = int(ghost_pos.shape[0])
        self.send_rows, self.recv_counts = send_rows, rc
        self.ghost_ids = recv_ids
        self.send_off = [0] + np.cumsum([len(x) for x in send_rows]).tolist()
        self.recv_off = [0] + np.cumsum(rc).tolist()

        if self._hip:
            from ._hip import collective_setup

            try:
                with collective_setup(self.comm, "graph preparation"):
                    n_edges = self._prepare_local(ghost_pos, recv_num)
                self._set_halo()
            except Exception:
                self.close()
                raise
        elif self.cpu:
            # The CPU graph is prepared with this build's halo installed. A failed
            # build must not leave the model bound to the rank or publish its version.
            try:
                n_edges = self._prepare_local(ghost_pos, recv_num)
            except Exception:
                self.version = None
                raise
            finally:
                self.tm.engine.clear_halo()
        else:
            n_edges = self._prepare_local(ghost_pos, recv_num)
            self._set_halo()
        self.stats = dict(owned=n_own, ghosts=n_gh, edges=n_edges)
        # spread over the ranks (max / mean; 1 is perfect balance)
        tot = torch.tensor([n_own, n_gh, n_edges], dtype=torch.float64, device=dev)
        mx = tot.clone()
        self.comm.allreduce(tot)
        self.comm.allreduce(mx, "max")
        self._global_owned = int(tot[0])
        P = self.comm.size
        for k, name in enumerate(("owned", "ghosts", "edges")):
            self.stats[f"{name}_imbalance"] = float(mx[k] * P / tot[k]) if float(tot[k]) > 0 else 1.0

    def _prepare_local(self, ghost_pos, recv_num):
        import torch

        from .._graph_version import next_graph_version
        from ..neighbors import batched_neighbor_list

        at, tm, dev = self.atoms, self.tm, self.atoms.device
        n_own, n_gh = len(at), len(ghost_pos)
        pos = torch.cat([at.positions, ghost_pos]).contiguous()
        numbers = torch.cat([at.numbers, recv_num])
        N = n_own + n_gh
        large = N >= _RELEASE_ATOMS and not self.cpu  # (CUDA or Gaudi memory)
        if large and (dev.type != "cuda" or self._release_needed(dev)):  # Gaudi: host tensors, always release
            tm.engine.release_workspace()
        cell_t = torch.as_tensor(self.grid.cell, dtype=torch.float64, device=dev)[None].contiguous()
        # ghosts carry the images across split axes; axes with one domain stay periodic
        pbc_t = torch.as_tensor(self.grid.periodic_local[None], dtype=torch.bool, device=dev)
        system = torch.zeros(N, dtype=torch.int64, device=dev)
        mode = int(getattr(tm.engine, "regen_edges", 0))
        cells = {} if (mode == 1 or (mode < 0 and large)) else None
        # Counts-only graph: when the engine regenerates edges from the cell list anyway, the search keeps only
        # each atom's degree and no edge arrays (20 bytes per edge in the search, 16 in the engine's build), and the
        # engine rebuilds every tile's edges (or, for a plan that is not fully tiled, all of them once). TM_DD_COUNTS:
        # 0 = stored edges (A/B), 1 = always (with the cell list).
        cmode = os.environ.get("TM_DD_COUNTS", "")
        cuda = getattr(tm, "is_cuda", False) and not getattr(tm, "is_hip", False)
        use_counts = cuda and (cmode == "1" or (cmode != "0" and cells is not None))
        if self._hip:
            use_counts = mode == 1 and cmode != "0"
        if cuda and cmode not in ("0", "1") and mode < 0:  # automatic: stored edges where every rank has room
            use_counts = self._counts_only(use_counts, N, n_own, dev)  # (a collective; regen_edges is every rank's)
        if use_counts and cells is None:
            cells = {}
        snd, rcv, esys, sh = batched_neighbor_list(pos, cell_t, pbc_t, tm.r_max + self.skin, system, 1, compact=True,
                                                   cells=cells, receiver_limit=n_own, counts_only=use_counts)
        del esys
        if self.cpu and snd is not None:  # the CPU search keeps every edge (receiver_limit is CUDA's): owned receivers
            keep = rcv < n_own
            snd, rcv, sh = snd[keep].contiguous(), rcv[keep].contiguous(), sh[keep].to(torch.int32).contiguous()
            del keep
        self.species = torch.as_tensor(tm.species_of(numbers.cpu().numpy()), device=dev)
        self.system32 = system.to(torch.int32)
        self.version = next_graph_version()
        if self.cpu:
            # The CPU engine sorts the halo's ghost rows last when it builds the graph (TM_SKIP_GHOSTS) and keeps that
            # graph while the same halo is installed again: install it for the build, as compute does for each call.
            self.n_own, self.n_gh = n_own, n_gh
            self._set_halo()
            self._install_halo()
        else:
            # One domain has no ghosts and nothing to exchange: the engine runs it as a plain periodic structure
            # (basis kernels, graph replay). The long-range models still sum through the halo's all-reduce.
            self._alone = self.comm.size == 1 and n_gh == 0 and self.polar is None and dev.type == "cuda"
            if self._hip and not N:
                self._alone = True  # no segments to send or receive on this rank
            # ghosts after the owned atoms: tiled layers skip them
            tm.engine.set_owned_rows(*((-1, -1) if self._alone else (n_own, N)))
        if snd is None:  # counts-only (an empty list falls back to the arrays)
            tm.prepare_graph_counts(self.species, self.system32, cells, 1, self.version)  # (and its cell list)
            n_edges = int(cells["n_edges"])
            self.atom_edges = cells["counts"][:n_own].clone()  # work per owned atom
            self.counts_graph = True
        else:
            tm.prepare_graph(self.species, self.system32, snd, rcv, sh, 1, self.version)
            n_edges = int(snd.numel())
            self.atom_edges = torch.bincount(rcv[:n_edges].to(torch.int64), minlength=N)[:n_own]  # work per owned atom
            if cells and (not self._hip or n_edges):
                tm.set_cell_list(cells)
            self.counts_graph = False
        del snd, rcv, sh
        del cells
        if large and dev.type == "cuda":
            torch.cuda.empty_cache()
        self.pos, self.cell_t, self.n_own, self.n_gh = pos, cell_t, n_own, n_gh
        return n_edges

    def _counts_only(self, wanted: bool, n_rows: int, n_own: int, dev) -> bool:
        """The automatic choice of a counts-only graph (``TM_DD_COUNTS`` unset, ``regen_edges`` automatic), made the
        same on every rank.

        A rank whose rows would have the engine regenerate edges (``wanted``: from 2^20 rows)
        keeps a counts-only graph from 2^21 rows, as single-device MD does. Below that, every rank stores its edges
        when each wanting rank has room for the stored list and graph build (36 bytes per edge, plus 2 GiB). Under a
        domain decomposition the stored edges are faster (2-3% per step at 1M atoms per GPU on 2-8 B200 GPUs). The
        edge count is the last build's, scaled to the rows, or on the first build an estimate from the owned-atom
        density within the cutoff plus skin. One all-reduce per build. If a wanting rank lacks room, the wanting
        ranks keep the counts-only graph, as before."""
        import torch

        from .._driver_graph import _MD_COUNTS_ATOMS
        from ..model import _STORED_GRAPH_BYTES_PER_EDGE, _free_bytes

        no_room = 0.0
        if wanted:
            if n_rows >= _MD_COUNTS_ATOMS:
                no_room = 1.0
            else:
                last_edges = self.stats.get("edges")
                last_rows = self.stats.get("owned", 0) + self.stats.get("ghosts", 0)
                if last_edges and last_rows:
                    edges = 1.1 * last_edges * n_rows / last_rows
                else:  # first build: owned atoms per domain volume, times the sphere of the list cutoff, with a margin
                    volume = abs(float(np.linalg.det(self.grid.cell))) / max(self.comm.size, 1)
                    r = float(self.tm.r_max) + self.skin
                    edges = 1.5 * n_rows * (n_own / volume) * 4.0 / 3.0 * np.pi * r ** 3 if volume > 0 else np.inf
                no_room = float(edges > np.iinfo(np.int32).max  # (stored graphs use int32 edge ids)
                                or _free_bytes(dev) < _STORED_GRAPH_BYTES_PER_EDGE * edges + (2 << 30))
        flag = torch.tensor([no_room], dtype=torch.float64, device=dev)
        if self.comm.size > 1:
            self.comm.allreduce(flag, "max")
        return wanted and bool(flag.item())

    def _release_needed(self, dev) -> bool:
        """Whether the engine's workspace must be freed for the neighbour search and graph build: always on the
        first build, else when free memory is under about 64 bytes per edge of the previous list (a counts-only graph:
        256 bytes per atom, the search's cell list and degrees and the engine's node sort). Keeping it saves
        reallocating tens of GB per rebuild (0.7 s per rebuild at 5M atoms per GPU)."""
        import torch

        edges = self.stats.get("edges")
        if not edges:
            return True
        free, _ = torch.cuda.mem_get_info(dev)
        cached = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
        if getattr(self, "counts_graph", False):
            need = 256 * (self.stats["owned"] + self.stats["ghosts"])
        else:
            need = 64 * 1.1 * edges
        return free + cached < need + (1 << 30)

    def _set_halo(self):
        import torch

        tm, dev = self.tm, self.atoms.device
        width = int(tm.engine.halo_width)
        if self._hip:
            width = max(1, width)  # zero exchanges for a one-layer model
        rows = int(max(self.send_off[-1], self.recv_off[-1], 1))
        hd = getattr(tm.engine, "halo_dtype", None)  # Gaudi (#178): float32 features in host buffers
        dtype = (getattr(torch, hd) if isinstance(hd, str) else
                 torch.float32 if type(tm.engine).__name__.endswith("F32") else torch.float64)
        if self._hip:
            dtype = torch.float32 if tm.precision == "fp32" else torch.float64
        cols = width
        if self.halo_buffer_mb > 0:  # column chunks that fit the budget (at least one column per row)
            # Every rank must exchange the same column chunks: a message round per chunk, and each segment's
            # size is rows x chunk width on both sides. Chunks sized from this rank's rows alone gave ranks with
            # more halo rows an extra round, and the run hung in NCCL (6.0M atoms on 6 GPUs).
            rows_all = rows
            if self.comm.size > 1:
                t = torch.tensor([rows], dtype=torch.int64, device=dev)
                rows_all = int(self.comm.allreduce(t, "max")[0])
            per_row = rows_all * torch.empty(0, dtype=dtype).element_size()
            cols = max(1, min(width, int(self.halo_buffer_mb * 2**20 // per_row)))
        if self.cpu:
            self._set_halo_cpu(cols if self.halo_buffer_mb > 0 else 0)
            return
        if self._hip:
            from ._hip import collective_setup

            with collective_setup(self.comm, "halo allocation"):
                self._allocate_halo(rows * cols, dtype)
        else:
            self._allocate_halo(rows * cols, dtype)

    def _allocate_halo(self, need, dtype):
        import torch

        tm, dev = self.tm, self.atoms.device
        # the engine takes cap // (its rows) columns per round: exactly `cols` on every rank
        self._halo_cap = need
        if self._bufs is None or self._bufs[0].numel() < need or self._bufs[0].dtype != dtype:
            self._bufs = None
            self._bufs = (torch.empty(need, dtype=dtype, device=dev), torch.empty(need, dtype=dtype, device=dev))
        sendbuf, recvbuf = self._bufs
        self._send_idx = (torch.cat(self.send_rows) if self.send_off[-1] else torch.zeros(0, device=dev)).to(torch.int32)
        self._recv_idx = torch.arange(self.n_own, self.n_own + self.n_gh, dtype=torch.int32, device=dev)
        so, ro, comm = self.send_off, self.recv_off, self.comm
        me = weakref.proxy(self)  # (self keeps the exchange: a cycle would hold the model's memory until a collection)
        nd = len(self.grid.directions)
        if self._hccl is not None:
            self._hccl.configure(self.send_rank, self.recv_rank, so, ro)

        def segments(buf, off, w):
            return [buf[off[d] * w:off[d + 1] * w] for d in range(nd)]

        cuda = dev.type == "cuda"  # Gaudi (#178) stages its rows through host tensors: no device to synchronise
        side = torch.cuda.Stream(device=dev) if cuda and comm.nccl else None

        def exchange(kind: int, w: int):
            # TM_HALO_OVERLAP: the engine has waited for its pack only and calls this on a thread of its own
            # while it queues the interior rows; the transfer goes on a stream of its own (on this rank's device: the
            # thread's current device may be another) and only that stream is waited for (a device synchronisation
            # would wait for the interior rows too)
            overlap = cuda and not me._hip and _halo_overlap(tm)
            if cuda and not overlap and not me._hip:
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            on_side = torch.cuda.stream(side) if overlap and side is not None else contextlib.nullcontext()
            with torch.cuda.device(dev) if cuda else contextlib.nullcontext(), on_side:
                if kind == 0:  # owned rows to the neighbours, ghost rows from them
                    comm.exchange(segments(sendbuf, so, w), me.send_rank, segments(recvbuf, ro, w), me.recv_rank)
                else:  # ghost rows' gradients back to their owners
                    comm.exchange(segments(sendbuf, ro, w), me.recv_rank, segments(recvbuf, so, w), me.send_rank)
                if overlap or (cuda and me._hip):
                    torch.cuda.current_stream(dev).synchronize()
            if cuda and not overlap and not me._hip:
                torch.cuda.synchronize(dev)
            me._wait += time.perf_counter() - t0

        self._exchange = exchange  # installed in the engine for each compute call only (compute)

    def _set_halo_cpu(self, max_cols: int):
        """The CPU engine's halo for this build: the owned rows each direction needs and the ghost rows (after the
        owned atoms), and the exchange its callback runs. The engine packs a layer's rows into its own buffers
        (``[rows][cols]``, in ``send_off`` order) and hands them over as NumPy views; ``max_cols`` (the same on every
        rank) cuts wide layers into column chunks, one message round each."""
        import torch

        self._send_rows_np = (torch.cat(self.send_rows) if self.send_off[-1] else torch.zeros(0, dtype=torch.int64)
                              ).to(torch.int32).numpy()
        self._recv_rows_np = np.arange(self.n_own, self.n_own + self.n_gh, dtype=np.int32)
        self._max_cols = int(max_cols)
        so, ro, comm = self.send_off, self.recv_off, self.comm
        me = weakref.proxy(self)  # (self keeps the exchange: a cycle would hold the model's memory until a collection)
        nd = len(self.grid.directions)
        if comm.size > 1 and self._shm is None:  # (collective: every rank builds)
            from .shm import ShmHalo

            self._shm = ShmHalo(comm)
        if self._shm is not None:
            item = 4 if type(self.tm.engine).__name__.endswith("F32") else 8
            cols_max = self._max_cols if self._max_cols > 0 else int(self.tm.engine.halo_width)
            if self._shm.setup(so, self.send_rank, ro, self.recv_rank, max(cols_max, 1) * item):
                shm = self._shm

                def exchange_shm(kind: int, cols: int, send, recv):
                    t0 = time.perf_counter()
                    shm.exchange(kind, cols, send, recv)
                    me._wait += time.perf_counter() - t0

                self._exchange = exchange_shm  # all ranks on this node: rows through shared memory (shm.py)
                return

        def exchange(kind: int, cols: int, send, recv):
            t0 = time.perf_counter()
            snd, rcv = torch.from_numpy(send), torch.from_numpy(recv)
            if kind == 0:  # owned rows to the neighbours, ghost rows from them
                comm.exchange([snd[so[d] * cols:so[d + 1] * cols] for d in range(nd)], me.send_rank,
                              [rcv[ro[d] * cols:ro[d + 1] * cols] for d in range(nd)], me.recv_rank)
            else:  # ghost rows' gradients back to their owners
                comm.exchange([snd[ro[d] * cols:ro[d + 1] * cols] for d in range(nd)], me.recv_rank,
                              [rcv[so[d] * cols:so[d + 1] * cols] for d in range(nd)], me.send_rank)
            me._wait += time.perf_counter() - t0

        self._exchange = exchange

    def _install_halo(self):
        """CPU: put this build's halo in the engine (it keeps a graph built under the same halo)."""
        self.tm.engine.set_halo(list(self.send_off), self._send_rows_np, list(self.recv_off), self._recv_rows_np,
                                self._max_cols, self._exchange)

    def update_ghosts(self):
        """Send the owned atoms' current positions to the ranks that hold them as ghosts (same lists)."""
        import torch

        at, dev = self.atoms, self.atoms.device
        shift = torch.as_tensor(self.shift, dtype=torch.float64, device=dev)
        sends = [at.positions[idx] - shift[d] for d, idx in enumerate(self.send_rows)]
        recvs = [self.pos[self.n_own + self.recv_off[d]:self.n_own + self.recv_off[d + 1]] for d in range(len(sends))]
        self.pos[:self.n_own] = at.positions
        bufs = [torch.empty_like(r) for r in recvs]
        self.comm.exchange(sends, self.send_rank, bufs, self.recv_rank)
        for r, b in zip(recvs, bufs):
            r.copy_(b)

    # ---------------------------------------------------------------- load balance
    def reset_timing(self):
        self._busy, self._calls, self._elapsed = 0.0, 0, 0.0

    def imbalance(self) -> dict:
        """Load imbalance over the ranks (max / mean, 1 is perfect) of the measured compute time per call since
        the last :meth:`reset_timing` (waits in the exchange excluded) and of the edges of the last build. Also
        stored in ``stats`` (``time_imbalance``, ``busy_ms``: this rank's mean time per call)."""
        import torch

        busy = self._busy / max(self._calls, 1)
        t = torch.tensor([busy, self._elapsed / max(self._calls, 1)],
                         dtype=torch.float64, device=self.atoms.device)
        mx = t.clone()
        self.comm.allreduce(t)
        self.comm.allreduce(mx, "max")
        ti = float(mx[0] * self.comm.size / t[0]) if self._calls and float(t[0]) > 0 else 1.0
        # The same max on every rank, including waits for the halo. A
        # noisy short epoch is insufficient evidence to reverse a move.
        if self._trial_reference is not None and self._calls >= 8:
            if float(mx[1]) > 1.03 * self._trial_reference:
                self._reject_staggered = True
            self._trial_reference = None
        self.stats.update(time_imbalance=ti, busy_ms=busy * 1e3)
        return dict(time=ti, edges=self.stats.get("edges_imbalance", 1.0))

    def set_cell(self, cell):
        """Follow a deformed cell (NpT, variable-cell relaxation): the grid, the image shifts of sent atoms and the
        cell the engine uses. The caller moves the atoms; ghost positions follow at the next
        :meth:`update_ghosts` (same lists while the skin rule allows) or :meth:`build`."""
        import torch

        self.grid.set_cell(cell)
        self.shift = self._image @ self.grid.cell
        if self.version is not None:
            self.cell_t = torch.as_tensor(self.grid.cell, dtype=torch.float64, device=self.atoms.device)[None].contiguous()

    def rebalance(self, by: str = "auto", extra=None, *, staggered: bool | str = "auto"):
        """Move the grid's cut planes so every slab of ranks along each axis has the same work, send the atoms to
        their new owners and rebuild.

        ``by="edges"`` weighs each atom by its edges (neighbours within cutoff plus skin); ``"time"`` also
        scales each rank's atoms by its measured compute time per edge (it accounts for per-atom work and
        uneven devices); ``"auto"`` uses time when calls were timed since the last :meth:`reset_timing`.
        By default compare conditional cuts for unbalanced four-GPU two-axis grids. Pass
        ``staggered=False`` for shared cuts or True for the first two split axes in order.
        Every rank calls it together. The domains stay at least one halo thick. ``extra``: per-atom tensors that
        move with their atoms (returned in the new order; the return value is then ``(cuts, extra)``)."""
        import torch

        at = self.atoms
        if self.version is None or len(self.atom_edges) != len(at):
            self.build()
        w = self.atom_edges.to(torch.float64)
        if by == "auto":
            by = "time" if self._calls else "edges"
        if by == "time":
            if not self._calls:
                raise ValueError("rebalance(by='time') needs timed compute calls")
            per_edge = (self._busy / self._calls) / max(float(w.sum()), 1.0)
            w = w * per_edge
        elif by != "edges":
            raise ValueError("by must be 'auto', 'edges' or 'time'")
        # Decide from collective statistics only. Neither a rank's local
        # atom count nor its local timing may decide whether to communicate.
        automatic = staggered == "auto"
        if automatic and (self.cpu or self.comm.size != 4 or len(self.grid._split) != 2
                          or self._global_owned < 16384 or self._reject_staggered
                          or (not self.grid.staggered and self.stats["edges_imbalance"] < 1.2)):
            staggered = False
        cuts = self.grid.balance(torch.remainder(at.frac(), 1.0), w, self.comm, staggered=staggered)
        previous = self.grid.staggered
        self.grid.set_cuts(cuts)
        if not (automatic and self.grid.staggered):
            self._trial_reference = None
        elif not previous and self._calls >= 8:
            wall = torch.tensor([self._elapsed / self._calls], device=at.device, dtype=torch.float64)
            self._trial_reference = float(self.comm.allreduce(wall, "max")[0])
        moved = _redistribute(self, extra)
        self.build()
        self.reset_timing()
        return cuts if extra is None else (cuts, moved)

    # ---------------------------------------------------------------- evaluation
    def _allreduce(self, ptr, n):
        """Sum ``n`` float64 values at device address ``ptr`` over the ranks in place: the engine's long-range sums of
        a polar model, called with its stream synchronised."""
        import torch

        t = torch.as_tensor(_DeviceArray(ptr, n), device=self.pos.device)
        w0 = time.perf_counter()
        self.comm.allreduce(t)
        torch.cuda.synchronize(self.pos.device)
        self._wait += time.perf_counter() - w0  # (waiting for the other ranks, as in the halo exchange)

    def _dispersion_inputs(self) -> dict:
        """What the model's call needs to add a dispersion correction itself: on one rank, which has no ghosts."""
        if getattr(self.tm, "dispersion", None) is None:
            return {}
        inputs = dict(pbc=[True, True, True])
        if self._charge is not None and self.tm.dispersion.model == "d4":
            inputs["total_charges"] = [self._charge]
        return inputs

    def _compute_cuda(self, forces: bool, stress: bool):
        """The engine call on this rank's GPU, with the halo (and a polar model's all-reduce) for this call only."""
        import torch

        tm = self.tm
        sendbuf, recvbuf = self._bufs
        # the halo lives only for this call: the model can be used elsewhere in between
        if self._hip:
            from ._hip import install

            install(self, forces, stress)
        try:
            if not self._hip and not self._alone:
                if getattr(tm.engine, "halo_host", False):  # Gaudi (#178): host tensors, the model moves the rows
                    tm.engine.set_halo(list(self.send_off), self._send_idx, list(self.recv_off), self._recv_idx, sendbuf,
                                       recvbuf, self._exchange, cap=int(self._halo_cap), transport=self._hccl)
                else:
                    tm.engine.set_halo(list(self.send_off), self._send_idx.data_ptr(), list(self.recv_off),
                                       self._recv_idx.data_ptr(), sendbuf.data_ptr(), recvbuf.data_ptr(), int(self._halo_cap),
                                       self._exchange)
            polar = self._dispersion_inputs()
            if self.polar is not None:
                field_only = getattr(tm, "is_field", False) and not (getattr(tm, "is_polar", False)
                                                                     or getattr(tm, "is_les", False))
                if not field_only:  # the long-range sums over the ranks (a MACEField model's field blocks are per atom)
                    tm.engine.set_halo_allreduce(self._allreduce, self.comm.rank == 0)
                polar = dict(pbc=[True, True, True], total_charges=[self.polar["total_charge"]],
                             total_spins=[self.polar["total_spin"]],
                             external_fields=[list(self.polar.get("external_field", (0.0, 0.0, 0.0)))]) | polar
            dev = self.pos.device
            cuda = dev.type == "cuda"
            if cuda and not self._hip:
                torch.cuda.synchronize(dev)
            self._wait, t0 = 0.0, time.perf_counter()
            res = tm.compute_torch(self.pos, self.species, self.system32, None, None, None, 1, self.version,
                                   forces=forces, virial=stress, features=self.features, node_energy=True,
                                   cells=self.cell_t, **polar)
            if cuda:
                if self._hip:
                    torch.cuda.current_stream(dev).synchronize()
                else:
                    torch.cuda.synchronize(dev)
        finally:
            tm.engine.clear_halo()
        elapsed = time.perf_counter() - t0
        self._elapsed += elapsed
        self._busy += elapsed - self._wait
        if self._hip:
            self.stats.update(halo_buffer_bytes=2 * sendbuf.numel() * sendbuf.element_size(),
                              halo_exchange_ms=1e3 * self._wait, evaluation_ms=1e3 * elapsed)
        return res

    def _allreduce_host(self, ptr, n):
        """CPU: sum ``n`` float64 values at host address ``ptr`` over the ranks in place (a polar or MACELES model's
        long-range sums, from the engine's call)."""
        import ctypes

        import torch

        t = torch.frombuffer((ctypes.c_double * int(n)).from_address(int(ptr)), dtype=torch.float64)
        w0 = time.perf_counter()
        self.comm.allreduce(t)
        self._wait += time.perf_counter() - w0  # (waiting for the other ranks, as in the halo exchange)

    def _compute_cpu(self, forces: bool, stress: bool):
        """The CPU engine call: the halo installed for this call only (the engine keeps the graph prepared under
        it), so the model can be used elsewhere in between, as on CUDA. A polar or MACELES model sums its
        long-range terms over the ranks through the engine's all-reduce callback."""
        tm = self.tm
        try:
            self._install_halo()
            polar = self._dispersion_inputs()
            if self.polar is not None:  # the long-range sums over the ranks
                tm.engine.set_halo_allreduce(self._allreduce_host, self.comm.rank == 0)
                polar = dict(pbc=[True, True, True], total_charges=[self.polar["total_charge"]],
                             total_spins=[self.polar["total_spin"]], external_fields=[[0.0, 0.0, 0.0]]) | polar
            self._wait, t0 = 0.0, time.perf_counter()
            res = tm.compute_torch(self.pos, self.species, self.system32, None, None, None, 1, self.version,
                                   forces=forces, virial=stress, features=self.features, node_energy=True,
                                   cells=self.cell_t, **polar)
        finally:
            tm.engine.clear_halo()
        self._busy += time.perf_counter() - t0 - self._wait  # this rank's own work, not the waits for others
        return res

    def compute(self, forces: bool = True, stress: bool = True):
        """Energy (all ranks), forces on this rank's owned atoms (rows of ``atoms.ids``) and stress."""
        import torch

        if self.version is None:
            self.build()
        evaluate = self._compute_cpu if self.cpu else self._compute_cuda
        extra = None
        if self._dispersion is None:
            res = evaluate(forces, stress)
        else:  # the model without its correction on this rank's atoms and ghosts, then the correction of the whole structure
            correction, self.tm.dispersion = self.tm.dispersion, None
            try:
                res = evaluate(forces, stress)
            finally:
                self.tm.dispersion = correction
            extra = self._dispersion.compute(self, forces, stress)
        self._calls += 1
        energy = res["node_energy"][:self.n_own].sum().reshape(1)
        if extra is not None:
            energy += extra[0]
        self.comm.allreduce(energy)
        out = {"energy": float(energy.item())}
        if forces:
            f = res["forces"]
            dev = f.device
            # forces on ghosts back to their owners (reverse of the ghost segments), added per direction in order
            nd = len(self.grid.directions)
            sends = [f[self.n_own + self.recv_off[d]:self.n_own + self.recv_off[d + 1]].contiguous() for d in range(nd)]
            backs = [torch.empty((len(self.send_rows[d]), 3), dtype=f.dtype, device=dev) for d in range(nd)]
            self.comm.exchange(sends, self.recv_rank, backs, self.send_rank)
            fo = f[:self.n_own].clone()
            for d in range(nd):
                if len(self.send_rows[d]):
                    fo.index_add_(0, self.send_rows[d], backs[d])
            if extra is not None:
                fo += extra[1]
            out["forces"] = fo
        if stress:
            vir = res["dE_dstrain"].reshape(3, 3).contiguous().clone()
            if extra is not None:
                vir += extra[2]
            self.comm.allreduce(vir)
            vol = abs(np.linalg.det(self.grid.cell))
            out["stress"] = vir / vol
        return out


def check_ids(atoms, comm):
    """Raise ``RuntimeError`` unless the ranks' atoms hold every id ``0 .. N-1`` exactly once (``N`` the total
    count): the count, the sum and the sum of squares of the ids, summed over the ranks in int64 (wrapping, so
    compared modulo 2^64). Run on atoms restored from a checkpoint, where a lost atom used to surface only as a
    device assert in a later gather and a duplicated one would silently skew the temperature."""
    import torch

    ids = atoms.ids.to(torch.int64)
    s = torch.stack([torch.tensor(len(ids), dtype=torch.int64, device=ids.device), ids.sum(), (ids * ids).sum()])
    comm.allreduce(s)
    n, got = int(s[0]), [int(x) for x in s[1:].tolist()]
    want = [n * (n - 1) // 2, (n - 1) * n * (2 * n - 1) // 6]
    if got != [(w + 2**63) % 2**64 - 2**63 for w in want]:
        raise RuntimeError(f"the restored atoms are not ids 0..{n - 1} each exactly once over the ranks "
                           "(an atom was lost or duplicated reading the checkpoint)")


def _migrate(dom, extra=None):
    """Send owned atoms that left this rank's domain to their new owners (neighbours: atoms move less than
    half the skin between rebuilds) and append the ones that arrive. ``extra``: per-atom tensors (first
    dimension the owned atoms, e.g. optimiser state) that move with their atoms; returns them in the new order."""
    import torch

    at, comm = dom.atoms, dom.comm
    at.wrap()
    owner = dom.grid.owner(at.frac())
    leave = owner != comm.rank
    nd = len(dom.grid.directions)
    rows, taken = [], torch.zeros_like(leave)
    for d in range(nd):  # each leaving atom in the first direction that reaches its owner
        r = dom.send_rank[d]
        m = leave & (owner == r) & ~taken if r != comm.rank else torch.zeros_like(leave)
        taken |= m
        rows.append(torch.nonzero(m).flatten())
    missed = (leave & ~taken).any()
    if getattr(dom, "_hip", False) and comm.size > 1:
        # If one rank cannot route an atom, stop every rank before the counts exchange.
        missed = comm.allreduce(missed.to(torch.int32).reshape(1), "max")[0]
    if bool(missed):
        raise RuntimeError("an atom moved further than a neighbouring domain between neighbour-list rebuilds")
    counts = torch.tensor([len(r) for r in rows], dtype=torch.int64, device=at.device)
    incoming = torch.empty_like(counts)
    comm.exchange([counts[d:d + 1] for d in range(nd)], dom.send_rank, [incoming[d:d + 1] for d in range(nd)],
                  dom.recv_rank)
    inc = incoming.tolist()
    fields = [f for f in ["ids", "positions", "velocities", "numbers", "masses", "image"] if getattr(at, f) is not None]
    tensors = {name: getattr(at, name) for name in fields}
    for k, v in (extra or {}).items():
        tensors[("extra", k)] = v
    for k, v in getattr(at, "extra", {}).items():  # the atoms' own extra arrays
        tensors[("atom_extra", k)] = v
    got = {}
    for name, v in tensors.items():
        sends = [v[r] for r in rows]
        recvs = [torch.empty((n,) + tuple(v.shape[1:]), dtype=v.dtype, device=v.device) for n in inc]
        comm.exchange(sends, dom.send_rank, recvs, dom.recv_rank)
        got[name] = torch.cat([v[~leave]] + recvs)
    for name in fields:
        setattr(at, name, got[name])
    at.extra = {k: got[("atom_extra", k)] for k in getattr(at, "extra", {})}
    return {k: got[("extra", k)] for k in (extra or {})}


def _redistribute(dom, extra=None):
    """Send every owned atom to its owner under the grid's current cuts (any rank; after the cuts moved), with the
    per-atom tensors ``extra`` (returned in the new order)."""
    import torch

    at, comm = dom.atoms, dom.comm
    at.wrap()
    owner = dom.grid.owner(torch.remainder(at.frac(), 1.0))
    P = comm.size
    order = torch.argsort(owner, stable=True)
    counts = torch.bincount(owner, minlength=P)
    incoming = torch.empty_like(counts)
    ranks = list(range(P))
    comm.exchange([counts[r:r + 1] for r in ranks], ranks, [incoming[r:r + 1] for r in ranks], ranks)
    split = counts.tolist()
    inc = incoming.tolist()
    tensors = {name: getattr(at, name) for name in ["ids", "positions", "velocities", "numbers", "masses", "image"]
               if getattr(at, name) is not None}
    for k, v in (extra or {}).items():
        tensors[("extra", k)] = v
    for k, v in getattr(at, "extra", {}).items():  # the atoms' own extra arrays
        tensors[("atom_extra", k)] = v
    got = {}
    for name, v in tensors.items():
        sends = list(torch.split(v[order], split))
        recvs = [torch.empty((n,) + tuple(v.shape[1:]), dtype=v.dtype, device=v.device) for n in inc]
        comm.exchange(sends, ranks, recvs, ranks)
        got[name] = torch.cat(recvs)
    for name, v in got.items():
        if not isinstance(name, tuple):
            setattr(at, name, v)
    at.extra = {k: got[("atom_extra", k)] for k in getattr(at, "extra", {})}
    return {k: got[("extra", k)] for k in (extra or {})}


def checkpoint(dom, directory: str, step: int, keep: int = 1, files=None):
    """Save every rank's atoms to ``directory/step<step>/`` and, once all ranks have written, point
    ``directory/latest`` at it (rank 0; older step directories beyond ``keep`` are removed). A job killed while
    writing leaves ``latest`` at the previous complete checkpoint. ``files``: ``{name: JSON-serialisable value}``
    that rank 0 writes into the step directory too (``md`` saves its ensemble this way)."""
    import json
    import os
    import shutil

    import torch

    sub = os.path.join(directory, f"step{int(step):010d}")
    dom.atoms.save(sub, step)
    done = torch.ones(1, dtype=torch.float64, device=dom.atoms.device)
    dom.comm.allreduce(done)  # every rank has written its file
    if dom.comm.rank == 0:
        for name, value in (files or {}).items():
            with open(os.path.join(sub, name + ".tmp"), "w") as f:
                json.dump(value, f)
            os.replace(os.path.join(sub, name + ".tmp"), os.path.join(sub, name))
        with open(os.path.join(directory, "latest.tmp"), "w") as f:
            f.write(os.path.basename(sub) + "\n")
        os.replace(os.path.join(directory, "latest.tmp"), os.path.join(directory, "latest"))
        old = sorted(d for d in os.listdir(directory) if d.startswith("step") and d != os.path.basename(sub))
        for d in old[:max(0, len(old) - (int(keep) - 1))]:
            shutil.rmtree(os.path.join(directory, d), ignore_errors=True)
    dom.comm.allreduce(done)


def restart(directory: str, grid, rank: int, device):
    """``(DistributedAtoms, step)`` from the latest complete :func:`checkpoint` in ``directory`` (any number of
    ranks), or from a single :meth:`DistributedAtoms.save` directory."""
    import os

    from .system import DistributedAtoms

    latest = os.path.join(directory, "latest")
    if os.path.exists(latest):
        with open(latest) as f:
            directory = os.path.join(directory, f.read().strip())
    return DistributedAtoms.load(directory, grid, rank, device)


class _DeviceArray:
    """``n`` values (float64 by default) at a device address, for ``torch.as_tensor`` without a copy
    (__cuda_array_interface__)."""

    def __init__(self, ptr: int, n: int, typestr: str = "<f8"):
        self.__cuda_array_interface__ = {"shape": (int(n),), "typestr": typestr, "data": (int(ptr), False), "version": 3,
                                         "strides": None}
