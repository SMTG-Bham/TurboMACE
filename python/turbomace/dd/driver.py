"""Distributed evaluation of one structure over a 3D domain grid (#39).

Per rank: the owned atoms (:class:`~turbomace.dd.system.DistributedAtoms`) and ghosts, the owned atoms of the
neighbouring domains within one halo (cutoff plus skin) of this one, received from the 26 directions and
placed in this rank's frame. The local neighbour list (owned and ghosts, no periodicity: ghosts carry the
images) keeps only edges into owned atoms. The engine exchanges the per-layer features of ghost rows with
their owners through the same 26 segments (``CudaEngine.set_halo``); forces on ghosts go back the same way.
"""

from __future__ import annotations

import time

import numpy as np

from .grid import Grid

__all__ = ["DomainSystem", "checkpoint", "md", "restart"]

_RELEASE_ATOMS = 1 << 20


class DomainSystem:
    """A structure over the ranks of a group, evaluated with one model per rank.

    Parameters
    ----------
    model : TurboMACE
        Loaded on this rank's GPU.
    atoms : DistributedAtoms
        This rank's atoms (same grid on every rank).
    comm : Comm
    skin : float, optional
        Extra halo and neighbour-list width (MD reuses the lists while atoms move less than half of it).
    halo_buffer_mb : float, optional
        Size of each of the two per-layer exchange buffers. A layer whose rows do not fit is exchanged in
        column chunks (one message round per chunk); ``0`` sizes them for whole rows.
    """

    def __init__(self, model, atoms, comm, skin: float = 0.0, halo_buffer_mb: float = 256.0):
        self.tm, self.atoms, self.comm = model, atoms, comm
        self.grid: Grid = atoms.grid
        self.skin = float(skin)
        self.halo_buffer_mb = float(halo_buffer_mb)
        self.send_rank, self.recv_rank, image = self.grid.neighbours(comm.rank)
        self._image = image.astype(np.float64)
        self.shift = self._image @ self.grid.cell  # subtracted from atoms sent per direction
        self._bufs = None
        self.version = None
        self.stats = {}
        self._busy = 0.0  # seconds this rank computed (excluding waits in the exchange) since reset_timing
        self._calls = 0

    # ---------------------------------------------------------------- halo
    def _exchange_rows(self, send_rows, values, recv_counts, width, dtype):
        """Move per-direction rows of ``values`` (owned) to the neighbours; return the received segments."""
        import torch

        sends = [values[idx] for idx in send_rows]
        recvs = [torch.empty((int(n),) + tuple(values.shape[1:]), dtype=dtype, device=values.device)
                 for n in recv_counts]
        self.comm.exchange(sends, self.send_rank, recvs, self.recv_rank)
        return recvs

    def build(self):
        """Ghosts, local neighbour list, prepared graph and engine halo for the current positions."""
        import torch

        from .._graph_version import next_graph_version
        from ..neighbors import batched_neighbor_list

        at, tm, dev = self.atoms, self.tm, self.atoms.device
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
        self.ghost_ids = torch.cat(recv_ids)
        self.send_off = [0] + np.cumsum([len(x) for x in send_rows]).tolist()
        self.recv_off = [0] + np.cumsum(rc).tolist()

        pos = torch.cat([at.positions, ghost_pos]).contiguous()
        numbers = torch.cat([at.numbers, torch.cat(recv_num)])
        N = n_own + n_gh
        large = N >= _RELEASE_ATOMS
        if large and self._release_needed(dev):
            tm.engine.release_workspace()
        cell_t = torch.as_tensor(self.grid.cell, dtype=torch.float64, device=dev)[None].contiguous()
        # ghosts carry the images across split axes; axes with one domain stay periodic
        pbc_t = torch.as_tensor(self.grid.periodic_local[None], dtype=torch.bool, device=dev)
        system = torch.zeros(N, dtype=torch.int64, device=dev)
        mode = int(getattr(tm.engine, "regen_edges", 0))
        cells = {} if (mode == 1 or (mode < 0 and large)) else None
        snd, rcv, esys, sh = batched_neighbor_list(pos, cell_t, pbc_t, tm.r_max + self.skin, system, 1, compact=True,
                                                   cells=cells, receiver_limit=n_own)
        del esys
        self.species = torch.as_tensor(tm.species_of(numbers.cpu().numpy()), device=dev)
        self.system32 = system.to(torch.int32)
        self.version = next_graph_version()
        tm.engine.set_owned_rows(n_own, N)  # ghosts after the owned atoms: tiled layers skip them (#40)
        tm.prepare_graph(self.species, self.system32, snd, rcv, sh, 1, self.version)
        n_edges = int(snd.numel())
        self.atom_edges = torch.bincount(rcv[:n_edges].to(torch.int64), minlength=N)[:n_own]  # work per owned atom
        del snd, rcv, sh
        if cells:
            tm.set_cell_list(cells)
        del cells
        if large:
            torch.cuda.empty_cache()
        self.pos, self.cell_t, self.n_own, self.n_gh = pos, cell_t, n_own, n_gh
        self._set_halo()
        self.stats = dict(owned=n_own, ghosts=n_gh, edges=n_edges)
        # spread over the ranks (max / mean; 1 is perfect balance)
        tot = torch.tensor([n_own, n_gh, n_edges], dtype=torch.float64, device=dev)
        mx = tot.clone()
        self.comm.allreduce(tot)
        self.comm.allreduce(mx, "max")
        P = self.comm.size
        for k, name in enumerate(("owned", "ghosts", "edges")):
            self.stats[f"{name}_imbalance"] = float(mx[k] * P / tot[k]) if float(tot[k]) > 0 else 1.0

    def _release_needed(self, dev) -> bool:
        """Whether the engine's workspace must be freed for the neighbour search and graph build: always on the
        first build, else when free memory is under about 64 bytes per edge of the previous list. Keeping it
        saves reallocating tens of GB per rebuild (0.7 s per rebuild at 5M atoms per GPU)."""
        import torch

        edges = self.stats.get("edges")
        if not edges:
            return True
        free, _ = torch.cuda.mem_get_info(dev)
        cached = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
        return free + cached < 64 * 1.1 * edges + (1 << 30)

    def _set_halo(self):
        import torch

        tm, dev = self.tm, self.atoms.device
        width = int(tm.engine.halo_width)
        rows = int(max(self.send_off[-1], self.recv_off[-1], 1))
        dtype = torch.float32 if type(tm.engine).__name__.endswith("F32") else torch.float64
        cols = width
        if self.halo_buffer_mb > 0:  # column chunks that fit the budget (at least one column per row)
            per_row = rows * torch.empty(0, dtype=dtype).element_size()
            cols = max(1, min(width, int(self.halo_buffer_mb * 2**20 // per_row)))
        need = rows * cols
        if self._bufs is None or self._bufs[0].numel() < need or self._bufs[0].dtype != dtype:
            self._bufs = None
            self._bufs = (torch.empty(need, dtype=dtype, device=dev), torch.empty(need, dtype=dtype, device=dev))
        sendbuf, recvbuf = self._bufs
        self._send_idx = (torch.cat(self.send_rows) if self.send_off[-1] else torch.zeros(0, device=dev)).to(torch.int32)
        self._recv_idx = torch.arange(self.n_own, self.n_own + self.n_gh, dtype=torch.int32, device=dev)
        so, ro, comm = self.send_off, self.recv_off, self.comm
        nd = len(self.grid.directions)

        def segments(buf, off, w):
            return [buf[off[d] * w:off[d + 1] * w] for d in range(nd)]

        def exchange(kind: int, w: int):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            if kind == 0:  # owned rows to the neighbours, ghost rows from them
                comm.exchange(segments(sendbuf, so, w), self.send_rank, segments(recvbuf, ro, w), self.recv_rank)
            else:  # ghost rows' gradients back to their owners
                comm.exchange(segments(sendbuf, ro, w), self.recv_rank, segments(recvbuf, so, w), self.send_rank)
            torch.cuda.synchronize(dev)
            self._wait += time.perf_counter() - t0

        self._exchange = exchange  # installed in the engine for each compute call only (compute)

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

    # ---------------------------------------------------------------- load balance (#43)
    def reset_timing(self):
        self._busy, self._calls = 0.0, 0

    def imbalance(self) -> dict:
        """Load imbalance over the ranks (max / mean, 1 is perfect) of the measured compute time per call since
        the last :meth:`reset_timing` (waits in the exchange excluded) and of the edges of the last build. Also
        stored in ``stats`` (``time_imbalance``, ``busy_ms``: this rank's mean time per call)."""
        import torch

        busy = self._busy / max(self._calls, 1)
        t = torch.tensor([busy], dtype=torch.float64, device=self.atoms.device)
        mx = t.clone()
        self.comm.allreduce(t)
        self.comm.allreduce(mx, "max")
        ti = float(mx[0] * self.comm.size / t[0]) if self._calls and float(t[0]) > 0 else 1.0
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

    def rebalance(self, by: str = "auto", extra=None):
        """Move the grid's cut planes so every slab of ranks along each axis has the same work, send the atoms to
        their new owners and rebuild.

        ``by="edges"`` weighs each atom by its edges (neighbours within cutoff plus skin); ``"time"`` also
        scales each rank's atoms by its measured compute time per edge (it accounts for per-atom work and
        uneven devices); ``"auto"`` uses time when calls were timed since the last :meth:`reset_timing`.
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
        cuts = self.grid.balance(torch.remainder(at.frac(), 1.0), w, self.comm)
        self.grid.set_cuts(cuts)
        moved = _redistribute(self, extra)
        self.build()
        self.reset_timing()
        return cuts if extra is None else (cuts, moved)

    # ---------------------------------------------------------------- evaluation
    def compute(self, forces: bool = True, stress: bool = True):
        """Energy (all ranks), forces on this rank's owned atoms (rows of ``atoms.ids``) and stress."""
        import torch

        if self.version is None:
            self.build()
        tm = self.tm
        sendbuf, recvbuf = self._bufs
        # the halo lives only for this call: the model can be used elsewhere in between
        tm.engine.set_halo(list(self.send_off), self._send_idx.data_ptr(), list(self.recv_off),
                           self._recv_idx.data_ptr(), sendbuf.data_ptr(), recvbuf.data_ptr(), int(sendbuf.numel()),
                           self._exchange)
        dev = self.pos.device
        torch.cuda.synchronize(dev)
        self._wait, t0 = 0.0, time.perf_counter()
        try:
            res = tm.compute_torch(self.pos, self.species, self.system32, None, None, None, 1, self.version,
                                   forces=forces, virial=stress, node_energy=True, cells=self.cell_t)
            torch.cuda.synchronize(dev)
        finally:
            tm.engine.clear_halo()
        self._busy += time.perf_counter() - t0 - self._wait  # this rank's own work, not the waits for others
        self._calls += 1
        energy = res["node_energy"][:self.n_own].sum().reshape(1)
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
            out["forces"] = fo
        if stress:
            vir = res["dE_dstrain"].reshape(3, 3).contiguous().clone()
            self.comm.allreduce(vir)
            vol = abs(np.linalg.det(self.grid.cell))
            out["stress"] = vir / vol
        return out


def _kinetic(at, comm):
    import torch

    ke = (0.5 * at.masses[:, None] * at.velocities ** 2).sum().reshape(1)
    n = torch.tensor([float(len(at))], dtype=torch.float64, device=ke.device)
    comm.allreduce(ke)
    comm.allreduce(n)
    return float(ke.item()), int(n.item())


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
    if bool((leave & ~taken).any()):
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
    got = {}
    for name, v in tensors.items():
        sends = [v[r] for r in rows]
        recvs = [torch.empty((n,) + tuple(v.shape[1:]), dtype=v.dtype, device=v.device) for n in inc]
        comm.exchange(sends, dom.send_rank, recvs, dom.recv_rank)
        got[name] = torch.cat([v[~leave]] + recvs)
    for name in fields:
        setattr(at, name, got[name])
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
    got = {}
    for name, v in tensors.items():
        sends = list(torch.split(v[order], split))
        recvs = [torch.empty((n,) + tuple(v.shape[1:]), dtype=v.dtype, device=v.device) for n in inc]
        comm.exchange(sends, ranks, recvs, ranks)
        got[name] = torch.cat(recvs)
    for name, v in got.items():
        if not isinstance(name, tuple):
            setattr(at, name, v)
    return {k: got[("extra", k)] for k in (extra or {})}


def _blowup(step: int, what: str, checkpoint_dir):
    where = f"; the last checkpoint in {checkpoint_dir} is intact (restart from it)" if checkpoint_dir else ""
    raise FloatingPointError(f"non-finite {what} at MD step {step} (the simulation blew up: check the timestep, "
                             f"masses and structure){where}")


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


def md(dom, steps: int, timestep: float = 1.0, ensemble=None, temperature: float = 300.0, seed: int = 0,
       log_interval: int = 10, callback=None, first_step: int = 0,
       checkpoint_dir=None, checkpoint_interval: int = 0, trajectory=None, trajectory_interval: int = 0,
       trajectory_velocities: bool = False, trajectory_precision: str = "fp32", balance=None):
    """Molecular dynamics of a :class:`DomainSystem` (all ranks call it together).

    ``ensemble``: ``turbomace.md.NVE()`` (velocity Verlet, the default) or ``turbomace.md.NVT(Langevin(friction))``
    (BAOAB, ``friction`` in 1/fs); :func:`turbomace.md.md` with ``domains=`` runs every ensemble. Units are ASE's
    (velocities in Angstrom per ASE time unit, ``timestep`` in fs). Atoms without velocities get
    Maxwell-Boltzmann ones at ``temperature``. Velocities and Langevin noise are drawn from each atom's id, the
    step and ``seed``, so a trajectory does not depend on the number of ranks. Neighbour lists are rebuilt
    (with atom migration) when an atom has moved more than half the skin. Returns the log rows
    ``(step, potential energy, kinetic energy, temperature)`` (the same on every rank).

    Restarts: steps are numbered from ``first_step + 1`` (the noise depends on the step number, so a run
    continued from a checkpoint at step ``k`` with ``first_step=k`` draws the same noise as an unbroken run).
    With ``checkpoint_dir`` and ``checkpoint_interval``, :func:`checkpoint` runs every ``checkpoint_interval``
    steps and after the last; :func:`restart` reads the latest.

    A non-finite energy or displacement stops the run on every rank with ``FloatingPointError`` before
    anything is written for that step (checkpoints and trajectory frames stay at the last good step).

    Trajectory: with ``trajectory`` (a directory) and ``trajectory_interval``, every rank appends its atoms'
    ids and unwrapped positions (and velocities with ``trajectory_velocities``) to its own file every
    ``trajectory_interval`` steps and at step 0 of a fresh run (:mod:`turbomace.dd.traj`; a restart cuts
    frames after ``first_step`` first).

    Load balance (#43): with ``balance`` (a threshold such as ``1.1``), at each neighbour-list rebuild the
    measured compute-time imbalance since the previous rebuild (max / mean over the ranks) is checked, and above
    the threshold the cut planes move (:meth:`DomainSystem.rebalance`). ``dom.stats`` then holds
    ``rebalances`` and the last ``time_imbalance``."""
    import math

    import torch
    from ase import units

    from .system import _hash_normal

    from ..md.ensembles import NVE, NVT, as_ensemble
    from ..md.domains import _DomainState
    from ..md.stepper import MDStepper
    from ..md.thermostats import Langevin

    ensemble = NVE() if ensemble is None else as_ensemble(ensemble)
    langevin = isinstance(ensemble, NVT) and type(ensemble.thermostat) is Langevin
    if not (langevin or isinstance(ensemble, NVE)):
        raise ValueError("turbomace.dd.md runs NVE() or NVT(Langevin(...)); turbomace.md.md(..., domains=...) runs "
                         "every ensemble")
    at, comm = dom.atoms, dom.comm
    dt = float(timestep) * units.fs
    kt = units.kB * float(temperature)
    if at.velocities is None:
        at.velocities = _hash_normal(at.ids, 2 * int(seed) + 1) * torch.sqrt(kt / at.masses)[:, None]
        p = (at.masses[:, None] * at.velocities).sum(0)  # remove the centre-of-mass motion
        m = at.masses.sum().reshape(1)
        comm.allreduce(p)
        comm.allreduce(m)
        at.velocities = at.velocities - p / m
    if dom.skin <= 0:
        raise ValueError("md needs a DomainSystem with a skin > 0 (the grid halo is cutoff + skin)")
    import os
    trace = (lambda *a: print(f"[dd rank {comm.rank}]", *a, flush=True)) if os.environ.get("TM_DD_TRACE") else \
        (lambda *a: None)
    writer = None
    if trajectory is not None and trajectory_interval:
        from .traj import TrajectoryWriter
        writer = TrajectoryWriter(trajectory, comm.rank, trajectory_precision, trajectory_velocities,
                                  first_step=int(first_step))
        if int(first_step) == 0:
            writer.write(0, at)
    trace("build")
    dom.build()
    ref = at.positions.clone()
    trace("first compute")
    f = dom.compute(forces=True, stress=False)
    forces, epot = f["forces"], f["energy"]
    count = torch.tensor([len(at)], dtype=torch.int64, device=at.device)
    comm.allreduce(count)
    n_total = int(count.item())
    # Keep this API's legacy policy: only generated initial velocities lose COM motion, and logged
    # temperatures use 3N degrees of freedom. The shared stepper owns Verlet/BAOAB integration.
    state = _DomainState(dom, ensemble.components, n_total, 3 * n_total, kt, 0, seed, False, dt,
                         float(timestep), torch.as_tensor(dom.grid.cell, dtype=torch.float64, device=at.device))
    state.forces = forces
    stepper = MDStepper(ensemble)
    log, rebuilds, rebalances = [], 0, 0
    dom.reset_timing()
    for step in range(int(first_step) + 1, int(first_step) + int(steps) + 1):
        state.nstep = step
        stepper.before_forces(state)
        moved = ((at.positions - ref) ** 2).sum(1).max().sqrt().reshape(1) if len(at) else \
            torch.zeros(1, dtype=torch.float64, device=at.device)
        comm.allreduce(moved, "max")
        trace("step", step, "moved", float(moved.item()))
        if not math.isfinite(float(moved.item())):
            _blowup(step, "positions", checkpoint_dir)
        if float(moved.item()) > 0.5 * dom.skin:
            _migrate(dom)
            dom.build()
            if balance is not None and dom.imbalance()["time"] > float(balance):
                dom.rebalance("time")  # new cuts, atoms to their new owners, rebuilt
                rebalances += 1
            state.clear_cache()
            dom.reset_timing()
            ref = at.positions.clone()
            rebuilds += 1
        else:
            dom.update_ghosts()
        trace("compute", step)
        f = dom.compute(forces=True, stress=False)
        trace("computed", step)
        forces, epot = f["forces"], f["energy"]
        if not math.isfinite(epot):  # the energy is summed over all ranks, so every rank stops here together
            _blowup(step, "energy", checkpoint_dir)
        state.forces = forces
        stepper.after_forces(state)
        if writer is not None and step % trajectory_interval == 0:
            writer.write(step, at)
        if checkpoint_dir is not None and checkpoint_interval and \
                (step % checkpoint_interval == 0 or step == int(first_step) + int(steps)):
            checkpoint(dom, checkpoint_dir, step)
        if log_interval and step % log_interval == 0:
            ke, n = _kinetic(at, comm)
            temp = 2 * ke / (3 * n * units.kB)
            log.append((step, epot, ke, temp))
            if callback is not None:
                callback(step, epot, ke, temp)
    if writer is not None:
        writer.close()
    dom.stats["rebuilds"] = rebuilds
    dom.stats["rebalances"] = rebalances
    return log
