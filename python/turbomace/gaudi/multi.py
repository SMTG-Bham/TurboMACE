"""Batches of independent structures on several Gaudi2 cards (#157).

:class:`MultiHPU` is :class:`turbomace.MultiGPU` for the cards of a Gaudi node. Synapse serves one card per process,
so each card gets a worker process (started with ``spawn``) that loads the model once on its card
(``GaudiModel(card=k)``); the kernel and recipe disk caches are shared. A batch is split with
:func:`turbomace.multi_gpu.split_by_work` (atoms as the measure of work, largest structures first to the card with
the least work), every card's share goes to its worker through a pipe, and the results come back in input order.
``turbomace.relax`` and ``turbomace.md`` take a MultiHPU wherever they take a MultiGPU; MD keeps each structure's
global ``structure_ids`` stream, as on CUDA.

Workers are started as ``python -m turbomace.gaudi._hpu_worker`` subprocesses that talk to the caller over a private
socket pair, so the caller's script is not imported again in them (no ``if __name__ == "__main__"`` guard needed,
unlike multiprocessing's spawn). Everything sent to a worker is pickled: structures, options and results. A
``callback`` (or any other option) must therefore be picklable, and it runs in the worker process, not in the
caller's. Each worker gets its own share of the caller's CPUs (``split_cpus``).

The calling process must not itself hold one of the pool's cards (a ``GaudiModel`` on the same card in the caller
would make the worker's device acquisition fail).
"""

from __future__ import annotations

import os
import pickle
import socket
import subprocess
import sys
import traceback
from multiprocessing.connection import Connection, wait
from typing import Optional, Sequence

import numpy as np

from ..multi_gpu import MultiGPU, split_by_work

__all__ = ["MultiHPU", "assigned_cards", "caller_reserve", "cpu_shares", "pin_rank", "work_estimate"]


def assigned_cards() -> int:
    """Number of Gaudi cards assigned to this job: ``HABANA_VISIBLE_MODULES``, else ``SLURM_JOB_GPUS``."""
    for name in ("HABANA_VISIBLE_MODULES", "SLURM_JOB_GPUS"):
        v = os.environ.get(name, "").strip()
        if v:
            return len([x for x in v.split(",") if x.strip()])
    return 0


def _parse_cpu_list(text: str) -> set:
    """CPUs of a sysfs list such as ``0,76`` or ``0-3,8``."""
    out = set()
    for part in text.strip().split(","):
        if part:
            a, _, b = part.partition("-")
            out.update(range(int(a), int(b or a) + 1))
    return out


def _sibling_sets(cpus: Sequence[int], root: str = "/sys/devices/system/cpu") -> list | None:
    """The caller's CPUs grouped by physical core (hyperthread siblings together, each group sorted, groups in
    order of their first CPU), from sysfs ``thread_siblings_list``; None when a CPU's topology cannot be read."""
    allowed, seen, cores = set(cpus), set(), []
    for c in sorted(allowed):
        if c in seen:
            continue
        try:
            with open(f"{root}/cpu{c}/topology/thread_siblings_list") as f:
                sib = _parse_cpu_list(f.read())
        except (OSError, ValueError):
            return None
        core = sorted((sib & allowed) | {c})
        seen.update(core)
        cores.append(core)
    return cores


def cpu_shares(cpus: Sequence[int], k: int, root: str = "/sys/devices/system/cpu", siblings: bool = False) -> list:
    """Split ``cpus`` into ``k`` disjoint shares of whole physical cores (#157): the cores, in order of their first
    CPU, are cut into ``k`` contiguous runs, and each share holds one CPU of each of its cores (every allowed
    hyperthread with ``siblings=True``). A sorted contiguous cut of the CPU numbers instead gives one worker the
    siblings of another's cores whenever siblings are numbered apart (Sol's Gaudi nodes: ``i`` and ``i + 76``;
    Slurm hands out whole cores, so a partial booking such as ``0-17,76-93`` has the same layout). Falls back to
    that cut of the CPU numbers when the topology cannot be read or there are fewer cores than shares; with fewer
    CPUs than shares every share is all of them."""
    cpus = sorted(cpus)
    if len(cpus) < k:
        return [cpus] * k
    cores = _sibling_sets(cpus, root)
    if cores is None or len(cores) < k:
        return [cpus[len(cpus) * i // k: len(cpus) * (i + 1) // k] for i in range(k)]
    if not siblings:
        cores = [core[:1] for core in cores]
    return [sorted(c for core in cores[len(cores) * i // k: len(cores) * (i + 1) // k] for c in core)
            for i in range(k)]


def caller_reserve(cpus: Sequence[int], k: int, root: str = "/sys/devices/system/cpu") -> list:
    """CPUs to hold back from ``k`` worker shares for the calling process (#407): the last physical core of
    ``cpus`` when :func:`cpu_shares` would leave the caller no CPU of its own (no hyperthread sibling left over,
    as on a node without hyperthreading or a booking of one thread per core) and there are more cores than
    shares; else none. On gaudi003 a caller confined to the workers' CPUs made one-shot ``compute`` of mixed Cu
    cells 1.5-3.6x slower: it collects every share's reply and needs a CPU to do it."""
    cpus = sorted(cpus)
    if len(cpus) <= k or set(cpus) - {c for s in cpu_shares(cpus, k, root) for c in s}:
        return []
    cores = _sibling_sets(cpus, root) or [[c] for c in cpus]
    return cores[-1] if len(cores) > k else []


def pin_rank(rank: int, size: int) -> list:
    """Bind this process to its share of the job's cores (:func:`cpu_shares`, one CPU per core) and size its thread
    pools to it: ``OMP_NUM_THREADS`` and the BLAS counts, and torch's if torch is imported. For one process per
    card on one node (domain decomposition, #178): with every rank's pools on all CPUs, 8 ranks on gaudi003 spent
    1.4 of 1.8 s per call in oversubscribed host copies. Call it before the work starts; returns the share."""
    share = cpu_shares(sorted(os.sched_getaffinity(0)), int(size))[int(rank)]
    os.sched_setaffinity(0, share)
    n = str(len(share))
    os.environ.update(OMP_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, MKL_NUM_THREADS=n)
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.set_num_threads(len(share))
    return share


def pack_structures(items) -> dict:
    """Structures as a few contiguous arrays for a worker (#406): positions, numbers, cells, pbc and atom counts,
    plus each structure's ``info`` (charge, spin and other model features). Pickling a share of ``ase.Atoms``
    took about 10x longer on the caller's thread (16 x 108 atoms: 0.33 against 0.03 ms), and the caller pickles
    every card's share in turn."""
    counts = np.fromiter((len(a) for a in items), np.int64, len(items))
    return {"counts": counts,
            "positions": np.concatenate([a.positions for a in items]).astype(np.float64, copy=False),
            "numbers": np.concatenate([a.numbers for a in items]).astype(np.int64, copy=False),
            "cells": np.array([a.cell.array for a in items], np.float64).reshape(len(items), 3, 3),
            "pbc": np.array([a.pbc for a in items], bool).reshape(len(items), 3),
            "info": [dict(a.info) if a.info else None for a in items]}


# card work of one edge relative to one atom (#408): least-squares fit of one card's compute time, MP-0 medium,
# 864-atom Cu cells at two densities, every point above 2^17 edges (bulk fcc 78 edges per atom, 4 and 8 cells:
# 26.6 and 50.9 ms; a periodic gas 12.2 per atom, 16 and 24 cells: 28.9 and 41.8 ms): about 1.04 us per atom and
# 0.082 us per edge (gaudi003, job 2085836)
EDGE_COST = 1.0 / 13.0


def work_estimate(items, r_max: float) -> np.ndarray:
    """Estimated card work of each structure for splitting a batch (#408): atoms + ``EDGE_COST`` x expected edges.
    The edges are n^2 / V x (4/3) pi r_max^3, with V the cell volume when the structure is periodic in all three
    directions, else the product of the cell lengths along periodic directions and the atoms' extent (+1 A) along
    the others; capped at n (n - 1) without periodicity. Exact enough to tell bulk from sparse structures (bulk Cu
    fcc 76.9 against 78 edges per atom, a periodic gas 12.2 against 12.1); atom counts alone treat them alike."""
    sphere = 4.0 / 3.0 * np.pi * float(r_max) ** 3
    out = np.zeros(len(items))
    if not len(items):
        return out
    # fully periodic structures in one pass (the caller does this serially for every batch, #406): stacked
    # determinants, then the same arithmetic per structure as the loop below
    ns = np.array([len(a) for a in items], np.float64)
    full = np.array([bool(np.all(a.pbc)) for a in items])
    vols = np.zeros(len(items))
    if full.any():
        cells = np.array([a.cell.array for a, f in zip(items, full) if f], np.float64).reshape(-1, 3, 3)
        vols[full] = np.abs(np.linalg.det(cells))
    fast = full & (vols > 1e-10) & (ns > 0)
    out[fast] = ns[fast] + EDGE_COST * (ns[fast] * ns[fast] / vols[fast] * sphere)
    for i in np.flatnonzero(~fast):
        a = items[i]
        n = len(a)
        if n == 0:
            continue
        cell, pbc = np.asarray(a.cell.array, np.float64), np.asarray(a.pbc, bool)
        vol = abs(float(np.linalg.det(cell))) if pbc.all() else 0.0
        if vol <= 1e-10:
            ext = np.ptp(np.asarray(a.positions, np.float64), axis=0) + 1.0
            vol = float(np.prod(np.where(pbc, np.linalg.norm(cell, axis=1), ext)))
        if vol <= 1e-10:  # no volume to take a density from (a degenerate cell): atoms only
            out[i] = n
            continue
        edges = n * n / vol * sphere
        if not pbc.any():
            edges = min(edges, n * (n - 1.0))
        out[i] = n + EDGE_COST * edges
    return out


def _merge_stats(a, b):
    """Two RelaxStats of one card's chunks as one (#408): counters and wall times add, lists join, the batch limit
    is the larger and the skin and fitted step times are the later chunk's."""
    import dataclasses

    out = dataclasses.replace(a)
    for f in dataclasses.fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, list):
            setattr(out, f.name, list(x) + list(y))
        elif f.name == "max_atoms":
            setattr(out, f.name, max(x, y))
        elif f.name in ("skin", "step_time_per_atom", "step_overhead"):
            setattr(out, f.name, y)
        else:
            setattr(out, f.name, x + y)
    return out


def unpack_structures(p: dict) -> list:
    """The ``ase.Atoms`` of :func:`pack_structures` (positions, numbers, cell, pbc and info as sent)."""
    from ase import Atoms

    out, s = [], 0
    for i, n in enumerate(p["counts"].tolist()):
        a = Atoms(numbers=p["numbers"][s:s + n], positions=p["positions"][s:s + n], cell=p["cells"][i], pbc=p["pbc"][i])
        if p["info"][i]:
            a.info.update(p["info"][i])
        out.append(a)
        s += n
    return out


def chunk_by_atoms(counts: Sequence[int], target: int) -> list:
    """Consecutive index ranges of about ``target`` atoms each (a structure is never split; at least one per chunk)."""
    out, start, acc = [], 0, 0
    for i, n in enumerate(counts):
        if acc and acc + n > target:
            out.append((start, i))
            start, acc = i, 0
        acc += n
    if start < len(counts):
        out.append((start, len(counts)))
    return out


def _compute_chunked(model, items: list, kw: dict, target: int) -> dict:
    """A worker's share as chunks of about ``target`` atoms through ``GaudiModel.compute_pipelined`` (#405): one
    chunk's host work (neighbour list, graph arrays) overlaps the card's work on the previous one. Results are
    reassembled in the batch layout of one ``compute`` call."""
    ranges = chunk_by_atoms([len(a) for a in items], int(target))
    if len(ranges) < 2:
        return model.compute(items, **kw)
    parts = list(model.compute_pipelined([items[a:b] for a, b in ranges], **kw))
    return {key: np.concatenate([np.atleast_1d(np.asarray(p[key])) if key == "energy" else np.asarray(p[key])
                                 for p in parts]) for key in parts[0]}


def _worker(conn, card: int, program, model_kwargs: dict) -> None:
    """Worker process: load the model on ``card``, then serve requests until told to stop."""
    try:
        from .model import GaudiModel

        model = GaudiModel(program, card=card, **model_kwargs)
    except BaseException as exc:  # reported to the parent, which raises
        conn.send(("err", _describe(exc)))
        return
    conn.send(("ok", {"r_max": float(model.r_max)}))
    while True:
        try:
            op, payload = conn.recv()
        except EOFError:
            return
        if op == "stop":
            return
        try:
            if op == "compute":
                items, kw, *rest = payload
                items = unpack_structures(items) if isinstance(items, dict) else items
                chunk = rest[0] if rest else 0
                res = _compute_chunked(model, items, kw, chunk) if chunk and len(items) > 1 else model.compute(items, **kw)
            elif op == "drive":
                driver, items, kw = payload
                res = driver(items, model, **kw)
            elif op == "release":
                res = model.release_workspace()
            elif op == "memory":
                res = model.memory_report()
            else:
                raise ValueError(f"unknown request {op!r}")
            conn.send(("ok", res))
        except BaseException as exc:
            conn.send(("err", _describe(exc)))


def _describe(exc: BaseException):
    """The exception itself if it pickles, else its type name and message, with the worker's traceback."""
    tb = traceback.format_exc()
    try:
        pickle.dumps(exc)
        return exc, tb
    except Exception:
        return RuntimeError(f"{type(exc).__name__}: {exc}"), tb


class _Card:
    """Stand-in for a per-device model in MultiGPU's bookkeeping (``device`` names the card)."""

    def __init__(self, card: int):
        self.device = f"hpu:{card}"


class MultiHPU(MultiGPU):
    """One worker process per Gaudi card; batches split across the cards.

    Parameters
    ----------
    program : str, os.PathLike or turbomace.Program
        The model (a ``.tmace`` file, or a program, which is pickled to each worker).
    cards : sequence of int, optional
        Indices of the job's cards to use (as in ``device="hpu:N"``). Default: every assigned card.
    split_cpus : bool
        Give each worker a disjoint share of the caller's physical cores, one CPU per core (:func:`cpu_shares`; no
        worker gets the hyperthread sibling of another's core): affinity, and ``OMP_NUM_THREADS`` and the BLAS
        thread counts set to the share's size (default True). Without it every worker's host threads
        (neighbour search, graph preparation, OpenMP/BLAS pools) use all CPUs, and two workers on one job's CPUs ran
        2 cards 1.3-3.2x slower than one card.
    reserve_caller : bool
        With ``split_cpus``, hold one physical core back from the workers when their shares would otherwise
        cover every CPU the caller may use (:func:`caller_reserve`; default True). On Sol the shares take one
        CPU per core, so the hyperthread siblings stay free and nothing is held back. The held CPUs are in
        ``caller_cpus``; the caller's own affinity is not changed.
    **model_kwargs
        Passed to :class:`turbomace.gaudi.GaudiModel` in each worker (``dispersion``, ``radial_path``, ...).

    Notes
    -----
    Batches are split by estimated card work (:func:`work_estimate`: atoms plus expected edges within r_max, #408);
    set ``pool.balance = "atoms"`` to split by atom counts as before. With ``pool.relax_chunks = c`` > 1, relaxations
    go out as c chunks per card from a shared queue, so a card whose structures converge early takes the next chunk;
    it pays only when convergence is very uneven (smaller batches cost more per step), so the default is 1.

    Use it as a context manager, or call :meth:`close`, to stop the workers (they also stop with the caller).
    """

    is_hip = False

    def __init__(self, program, cards: Optional[Sequence[int]] = None, split_cpus: bool = True,
                 reserve_caller: bool = True, **model_kwargs):
        if cards is None:
            cards = range(assigned_cards())
        cards = [int(c) for c in cards]
        if not cards:
            raise ValueError("MultiHPU needs at least one Gaudi card (none assigned: HABANA_VISIBLE_MODULES / "
                             "SLURM_JOB_GPUS unset)")
        if len(set(cards)) != len(cards):
            raise ValueError(f"MultiHPU needs distinct cards, got {cards}")
        if isinstance(program, os.PathLike):
            program = os.fspath(program)
        self.models = [_Card(c) for c in cards]
        self.cards = cards
        self._conns, self._procs = [], []
        cpus = sorted(os.sched_getaffinity(0))
        k = len(cards)
        held = caller_reserve(cpus, k) if split_cpus and reserve_caller else []
        shares = cpu_shares([c for c in cpus if c not in held], k) if split_cpus else [cpus] * k
        self.cpu_shares, self.caller_cpus = shares, held
        self.balance = "edges"  # how batches are split: "edges" (work_estimate) or "atoms" (#408)
        # relaxations: chunks per card handed out from a shared queue (#408); 1 (default) = one fixed share per card.
        # On 2 cards, 3 chunks took a strongly uneven batch 793-800 -> 715-734 ms but 24 mixed cells 1103-1173 ->
        # 1404-1520 ms: each chunk is a smaller batch, with more fixed cost per step
        self.relax_chunks = 1
        # compute: each worker runs its share in chunks of about this many atoms through compute_pipelined, so the
        # host work of one chunk overlaps the card's work on the previous (#405); 0 (default) = one call per share.
        # It pays only with about 8 or more CPUs per worker (the two threads both do host work): on one card with 9
        # cores 64x864 437 -> 280 ms; on 2 cards with 4 CPUs each 227 -> 340 ms, with 8 each 219 -> 195-203 ms
        self.pipeline_atoms = 0
        try:
            for c, share in zip(cards, shares):  # all start loading at once: model load is mostly device acquisition
                mine, theirs = socket.socketpair()
                env = dict(os.environ)
                if split_cpus:
                    n = str(len(share))
                    env.update(OMP_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, MKL_NUM_THREADS=n)
                p = subprocess.Popen([sys.executable, "-m", "turbomace.gaudi._hpu_worker", str(theirs.fileno()), str(c),
                                      ",".join(map(str, share)) if split_cpus else ""],
                                     pass_fds=(theirs.fileno(),), env=env)
                theirs.close()
                conn = Connection(mine.detach())
                self._conns.append(conn)
                self._procs.append(p)
                self._send(len(self._conns) - 1, (program, model_kwargs))
            for conn, c in zip(self._conns, cards):
                info = self._reply(conn, f"loading the model on card {c}")
            self.r_max = float(info["r_max"])
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------ workers
    @staticmethod
    def _reply(conn, what: str):
        try:
            status, val = conn.recv()
        except EOFError:
            raise RuntimeError(f"Gaudi worker exited while {what}") from None
        if status == "err":
            exc, tb = val
            raise exc from RuntimeError(f"in the Gaudi worker, while {what}:\n{tb}")
        return val

    def _send(self, d: int, msg) -> None:
        try:
            self._conns[d].send(msg)
        except (pickle.PicklingError, AttributeError, TypeError) as exc:
            raise TypeError("everything MultiHPU sends to a card's worker is pickled: structures and options must "
                            f"be picklable (a callback runs in the worker process): {exc}") from exc

    def _run(self, request, items: list, work: Sequence[float]):
        """``request(sub_items, indices) -> message`` for every card's share, run in parallel; per-card results."""
        if not self._procs:
            raise RuntimeError("MultiHPU is closed")
        groups = split_by_work(work, len(self.models))
        busy = [d for d in range(len(self.models)) if groups[d]]
        for d in busy:  # send every share before waiting for any: the cards run at once
            self._send(d, request([items[i] for i in groups[d]], groups[d]))
        out, err = {}, None
        for d in busy:  # collect every reply, so no pipe is left holding one, then raise the first error
            try:
                out[d] = self._reply(self._conns[d], f"running card {self.cards[d]}'s share")
            except BaseException as exc:
                err = err or exc
        if err is not None:
            raise err
        return groups, out

    def _work(self, items) -> np.ndarray:
        """Per-structure work for the split: :func:`work_estimate` with ``balance="edges"`` (the default), else
        the atom counts."""
        if self.balance == "atoms":
            return np.array([len(a) for a in items], dtype=np.float64)
        return work_estimate(items, self.r_max)

    def close(self) -> None:
        """Stop the workers (idempotent)."""
        for conn in getattr(self, "_conns", []):
            try:
                conn.send(("stop", None))
            except (OSError, ValueError):
                pass
        for p in getattr(self, "_procs", []):
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.terminate()
        for conn in getattr(self, "_conns", []):
            conn.close()
        self._conns, self._procs = [], []

    def __enter__(self) -> "MultiHPU":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @classmethod
    def load(cls, path_or_program, devices: Optional[Sequence] = None, **load_kwargs) -> "MultiHPU":
        """MultiHPU on ``devices`` (``"hpu:N"`` strings or card indices; default every assigned card)."""
        cards = None
        if devices is not None:
            cards = [int(str(d).split(":")[1]) if str(d).startswith("hpu:") else int(d) for d in devices]
        load_kwargs.pop("precision", None)  # the card computes in fp32
        return cls(path_or_program, cards=cards, **load_kwargs)

    # ------------------------------------------------------------------ API
    def _each(self, op: str, what: str) -> list:
        """Send ``op`` to every worker; their replies in card order."""
        if not self._procs:
            raise RuntimeError("MultiHPU is closed")
        for d in range(len(self._conns)):
            self._send(d, (op, None))
        out, err = [], None
        for d, conn in enumerate(self._conns):  # collect every reply before raising (no pipe left holding one)
            try:
                out.append(self._reply(conn, f"{what} on card {self.cards[d]}"))
            except BaseException as exc:
                err = err or exc
        if err is not None:
            raise err
        return out

    def release_workspace(self) -> list:
        """:meth:`GaudiModel.release_workspace` in every worker (their device workspaces, per-graph arrays and launch
        plans; weights and tables stay); the bytes freed per card. The workers keep their buffers between calls at
        the largest size needed so far (#403)."""
        return self._each("release", "releasing the workspace")

    def memory_report(self) -> list:
        """:meth:`GaudiModel.memory_report` of every worker, in card order."""
        return self._each("memory", "reading the memory report")

    def compute(self, atoms_list, forces: bool = True, stress: bool = True, node_energy: bool = False,
                max_atoms: Optional[int] = None):
        """:meth:`turbomace.TurboMACE.compute` of a batch, split across the cards; same return format."""
        from ase import Atoms

        kw = dict(forces=forces, stress=stress, node_energy=node_energy, max_atoms=max_atoms)
        if isinstance(atoms_list, Atoms) or not list(atoms_list):
            items = atoms_list if isinstance(atoms_list, Atoms) else []
            self._send(0, ("compute", (items, kw)))
            return self._reply(self._conns[0], "computing")
        items = list(atoms_list)
        counts = np.array([len(a) for a in items], dtype=np.int64)
        groups, parts = self._run(lambda sub, idx: ("compute", (pack_structures(sub), kw, self.pipeline_atoms)), items,
                                  self._work(items))
        B, starts = len(items), np.concatenate([[0], np.cumsum(counts)])
        out = {}
        for d, res in parts.items():
            g = np.asarray(groups[d], np.int64)
            sub_counts = counts[g]
            # destination row of each of the share's atoms, in one array (a slice per structure cost ~1 ms per call
            # at 256 structures, serial on the caller, #406)
            rows = np.repeat(starts[g] - np.concatenate([[0], np.cumsum(sub_counts)[:-1]]), sub_counts) + \
                np.arange(int(sub_counts.sum()))
            for key, val in res.items():
                val = np.asarray(val)  # a share is a list, so even one structure comes back in batch layout
                if key in ("forces", "node_energy"):  # per atom
                    if key not in out:
                        out[key] = np.empty((int(starts[-1]),) + val.shape[1:], dtype=val.dtype)
                    out[key][rows] = val
                else:  # per structure
                    if key not in out:
                        out[key] = np.empty((B,) + val.shape[1:], dtype=val.dtype)
                    out[key][groups[d]] = val
        return out

    def _per_structure(self, driver, structures, per_structure_kwargs, kwargs, global_ids=False):
        """turbomace.relax / turbomace.md through the workers (see MultiGPU._per_structure)."""
        from ase import Atoms

        from ..constraints import is_per_structure

        single = isinstance(structures, Atoms)
        items = [structures] if single else list(structures)
        n = len(items)
        split_kw = {}
        for name in per_structure_kwargs:
            val = kwargs.get(name)
            if val is not None and not np.isscalar(val) and not getattr(val, "_md_schedule", False):
                vals = list(val)
                if len(vals) != n:
                    raise ValueError(f"{name} needs one value per structure ({n}), got {len(vals)}")
                split_kw[name] = vals
        if is_per_structure(kwargs.get("constraints"), n):
            split_kw["constraints"] = list(kwargs["constraints"])
        return_stats = bool(kwargs.get("return_stats", False))

        def request(sub, idx):
            kw = dict(kwargs)
            for name, vals in split_kw.items():
                kw[name] = [vals[i] for i in idx]
            if global_ids:
                ids = kwargs.get("structure_ids")
                kw["structure_ids"] = [(ids[i] if ids is not None else i) for i in idx]
            return ("drive", (driver, sub, kw))

        work = self._work(items)
        k = len(self.models)
        if not global_ids and self.relax_chunks > 1 and n > k:  # relaxations: chunks from a shared queue (#408)
            parts = self._run_chunks(request, items, work, k * int(self.relax_chunks))
        else:
            groups, out = self._run(request, items, work)
            parts = {d: [(groups[d], res)] for d, res in out.items()}
        results = [None] * n
        stats = {}
        for d, done in parts.items():
            for idx, res in done:
                sub, st = res if return_stats else (res, None)
                sub = [sub] if not isinstance(sub, list) else sub
                for j, i in enumerate(idx):
                    results[i] = sub[j]
                if return_stats:
                    dev = self.models[d].device
                    stats[dev] = st if dev not in stats else _merge_stats(stats[dev], st)
        out = results[0] if single else results
        return (out, stats) if return_stats else out

    def _run_chunks(self, request, items: list, work: Sequence[float], n_chunks: int) -> dict:
        """Split ``items`` into ``n_chunks`` groups of similar work and hand them out from a shared queue, largest
        first: every worker starts on one, and a worker that finishes gets the next (#408). Relaxations converge
        after different numbers of steps, so a fixed split leaves cards idle while one still runs. Per card, the
        (indices, result) of each chunk it ran."""
        if not self._procs:
            raise RuntimeError("MultiHPU is closed")
        chunks = [g for g in split_by_work(work, min(n_chunks, len(items))) if g]
        chunks.sort(key=lambda g: (-sum(float(work[i]) for i in g), g[0]))
        queue = list(reversed(chunks))  # pop() gives the largest first
        busy, done, err = {}, {}, None

        def send(d):
            idx = queue.pop()
            self._send(d, request([items[i] for i in idx], idx))
            busy[d] = idx

        for d in range(len(self.models)):
            if queue:
                send(d)
        while busy:
            ready = wait([self._conns[d] for d in busy])
            for d in [d for d in list(busy) if self._conns[d] in ready]:
                idx = busy.pop(d)
                try:
                    done.setdefault(d, []).append((idx, self._reply(self._conns[d], f"running card {self.cards[d]}'s share")))
                except BaseException as exc:  # collect the other replies before raising
                    err = err or exc
                    queue.clear()
                    continue
                if queue and err is None:
                    send(d)
        if err is not None:
            raise err
        return done

