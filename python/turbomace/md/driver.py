"""Batched molecular dynamics driving the TurboMACE engine directly.

Structures (or replicas of one structure) are packed into batches on the model's device and every
step evaluates a whole batch in one engine call. Unlike a relaxation, every structure runs the same
number of steps, so a batch never changes while it runs: structures wait in a host-side queue, a
batch is filled up to the atom budget, runs to the end and is returned, then the next one starts.

Each step synchronises with the host once, to read a small status tensor: whether the Verlet-skin
neighbour list must be rebuilt (:func:`turbomace.neighbors.skin_bound`, TurboMACE's own lists) and
whether the previous evaluation produced a non-finite energy or force. Logged quantities and
trajectory frames are copied to the host asynchronously and become valid at the next sync.

The integrators are in :mod:`turbomace.md.integrators` (velocity Verlet, Langevin BAOAB, stochastic
velocity rescaling), written from the papers cited there.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch

from .._graph_version import next_graph_version
from ..neighbors import batched_neighbor_list, image_shifts, skin_bound, skin_reference
from ..relax.driver import (_auto_max_atoms, _dispersion_charges, _dispersion_inputs, _element_groups,
                            _engine_images, _image_shift_engine, _is_oom, _release_for_rebuild, _structure_list,
                            _validate_batch_limits)
from . import integrators as integ

ENSEMBLES = ("nve", "nvt_langevin", "nvt_bussi", "npt_langevin", "npt_bussi")
LOG_DTYPE = np.dtype([("step", np.int64), ("energy", np.float64), ("kinetic", np.float64),
                      ("temperature", np.float64), ("pressure", np.float64), ("volume", np.float64)])


def _thermostat(ensemble: str) -> str:
    return "langevin" if ensemble.endswith("langevin") else "bussi" if ensemble.endswith("bussi") else "none"


@dataclass
class MDResult:
    """Outcome of one structure.

    Attributes
    ----------
    atoms : ase.Atoms
        Final structure with velocities and a ``SinglePointCalculator`` holding the final energy,
        forces and (fully periodic structures) the potential stress. Positions are not wrapped
        into the cell. A failed structure is returned with its input geometry and velocities.
    energy : float
        Final potential energy in eV (NaN if ``failed``).
    failed : bool
        A non-finite energy or force stopped the structure, or it alone did not fit in device
        memory.
    steps : int
        Steps completed.
    log : numpy.ndarray
        Structured array with fields ``step``, ``energy`` (potential, eV), ``kinetic`` (eV),
        ``temperature`` (K) and ``pressure`` (GPa, with the kinetic term; NaN unless the
        structure is periodic in all three directions) and ``volume`` (Angstrom^3, NaN unless periodic),
        every ``log_interval`` steps and at the last step (and step 0 of a fresh start).
    trajectory : numpy.ndarray or None
        Positions ``(frames, n, 3)`` every ``trajectory_interval`` steps, or ``None``.
    trajectory_steps : numpy.ndarray or None
        The step of every frame.
    domain : turbomace.dd.DomainSystem or None
        With ``domains``: this rank's part of the run (its atoms in ``domain.atoms``), also when nothing is
        gathered.
    """

    atoms: object
    energy: float
    failed: bool
    steps: int
    log: np.ndarray
    trajectory: Optional[np.ndarray] = None
    trajectory_steps: Optional[np.ndarray] = None
    domain: Optional[object] = None


@dataclass
class MDStats:
    """Counters of one :func:`md` call (for benchmarks)."""

    steps: int = 0
    atom_steps: int = 0
    rebuilds: int = 0
    host_syncs: int = 0
    oom_retries: int = 0
    batches: int = 0
    wall: float = 0.0
    max_atoms: int = 0
    batch_atoms: List[int] = field(default_factory=list)

    @property
    def atom_steps_per_s(self) -> float:
        return self.atom_steps / self.wall if self.wall > 0 else float("nan")


@dataclass
class MDFrame:
    """What ``callback`` receives at a log step: host arrays over the structures of one batch."""

    step: int
    indices: List[int]
    energy: np.ndarray
    kinetic: np.ndarray
    temperature: np.ndarray
    pressure: np.ndarray
    volume: Optional[np.ndarray] = None


@dataclass
class _Item:
    index: int
    numbers: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    masses: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    kt: float
    dof: int
    sid: int = 0  # structure id: initial-velocity stream and noise keys
    cell_ref: Optional[np.ndarray] = None  # the input cell (anisotropic NpT keeps the box's orientation to it)
    steps_done: int = 0
    log: list = field(default_factory=list)
    frames: list = field(default_factory=list)
    frame_steps: list = field(default_factory=list)

    @property
    def n(self):
        return len(self.numbers)


class _Batch:
    """Packed state of a batch on the device; atoms grouped by system, in system order."""

    def __init__(self, items, dev, species_of, langevin_c1=None, fix_com=True):
        self.items = list(items)
        self.counts = [it.n for it in items]
        self.S = S = len(items)
        cat = np.concatenate
        t = lambda a, dt=torch.float64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)  # noqa: E731
        counts = np.asarray(self.counts, dtype=np.int64)
        self.n_atoms = int(counts.sum())
        self.offsets = np.concatenate([[0], np.cumsum(counts)])
        self.system = t(np.repeat(np.arange(S), counts), torch.int64)
        self.system32 = self.system.to(torch.int32)
        numbers = cat([it.numbers for it in items])
        self.species = t(np.asarray(species_of(numbers), dtype=np.int32), torch.int32)
        self.pos = t(cat([it.positions for it in items]))
        self.vel = t(cat([it.velocities for it in items]))
        self.mass = t(cat([it.masses for it in items]))
        self.inv_mass = 1.0 / self.mass
        self.total_mass = integ.system_sum(self.mass, self.system, S)
        self.cell = t(np.stack([it.cell for it in items]))
        self.cell_ref = t(np.stack([it.cell if it.cell_ref is None else it.cell_ref for it in items]))
        pbc = np.stack([it.pbc for it in items])
        self.pbc = t(pbc, torch.bool)
        periodic = pbc.all(1)
        self.any_periodic = bool(periodic.any())
        vol = np.array([abs(np.linalg.det(it.cell)) if p else np.nan for it, p in zip(items, periodic)])
        self.volume = t(vol)
        self.kt = t([it.kt for it in items])
        self.dof = t([it.dof for it in items])
        self.chi_mask = t(integ.chi_square_mask(self.counts, [it.dof for it in items]))
        self.lang_sigma = None
        if langevin_c1 is not None:
            self.lang_sigma = torch.sqrt((1 - langevin_c1 ** 2) * self.kt[self.system] * self.inv_mass)[:, None]
        self.fix_com = fix_com
        # counter-based noise (noise="hash"): per-atom keys, the atom's index in its structure, its structure's
        # size and degrees of freedom, and each system's key
        idx = np.concatenate([np.arange(n) for n in counts]) if S else np.zeros(0, dtype=np.int64)
        sid = np.repeat([it.sid for it in items], counts)
        self.keys = t((sid.astype(np.int64) << 32) + idx, torch.int64)
        self.flat = t(idx, torch.int64)
        self.n_per_atom = t(np.repeat(counts, counts), torch.int64)
        self.dof_per_atom = t(np.repeat([it.dof for it in items], counts), torch.int64)
        self.sys_keys = t([it.sid for it in items], torch.int64)
        self.step = items[0].steps_done
        self.energy = torch.full((S,), float("nan"), dtype=torch.float64, device=dev)
        self.forces = torch.zeros_like(self.pos)
        self.W = None
        self.bad = torch.zeros(S, dtype=torch.bool, device=dev)
        self.x0, self.v0 = torch.empty_like(self.pos), torch.empty_like(self.vel)
        self.nl = None
        self.logs: list = []    # (step, host tensor (S, 4)) valid after the next sync
        self.frames: list = []  # (step, host tensor (N, 3))


def md(structures: Sequence, model, ensemble: str = "nvt_langevin", temperature=300.0,
       timestep: float = 1.0, steps: int = 1000, friction: float = 0.01, tau: float = 100.0,
       seed: int = 0, fix_com: bool = True, skin: float = 0.5, max_atoms: Optional[int] = None,
       max_systems: Optional[int] = None, log_interval: int = 10, trajectory_interval: int = 0,
       callback: Optional[Callable[[MDFrame], None]] = None, return_stats: bool = False,
       structure_ids: Optional[Sequence[int]] = None, noise: str = "auto", domains=None,
       gather="auto", halo_buffer_mb: float = 256.0, pressure: float = 0.0, compressibility: float = 0.45,
       tau_p: float = 1000.0, checkpoint_dir=None, checkpoint_interval: int = 0, trajectory_dir=None,
       balance=None, barostat: str = "isotropic"):
    """Run molecular dynamics for a list of structures in batches on the model's device.

    Parameters
    ----------
    structures : ase.Atoms or sequence of ase.Atoms
        Structures to run (not modified), at fixed cells; periodic, partially periodic or not.
        Results come back in the same order; a single ``ase.Atoms`` gives a single result. Pass
        copies of one structure for independent replicas.
    model : TurboMACE or str or path-like
        A loaded model or a ``.tmace`` path (loaded on the CPU).
    ensemble : str, optional
        ``"nve"`` (velocity Verlet), ``"nvt_langevin"`` (BAOAB Langevin, default) or
        ``"nvt_bussi"`` (velocity Verlet with stochastic velocity rescaling), or NpT with either thermostat and
        isotropic stochastic cell rescaling: ``"npt_langevin"``, ``"npt_bussi"`` (fully periodic structures).
    temperature : float or sequence of float, optional
        Target temperature in K (default 300), one value or one per structure. It also sets the
        Maxwell-Boltzmann velocities of structures that carry none.
    timestep : float, optional
        Time step in fs (default 1).
    steps : int, optional
        Number of steps (default 1000).
    friction : float, optional
        Langevin friction in 1/fs (default 0.01).
    tau : float, optional
        Bussi thermostat time constant in fs (default 100).
    pressure : float, optional
        NpT: target pressure in GPa (default 0).
    compressibility : float, optional
        NpT: the barostat's estimate of the isothermal compressibility in 1/GPa (default 0.45, water; about
        0.005-0.03 for solids). Any positive value samples the right ensemble; with ``tau_p`` it sets how fast the
        volume relaxes.
    tau_p : float, optional
        NpT: barostat time constant in fs (default 1000).
    barostat : str, optional
        NpT: ``"isotropic"`` (default; the cell keeps its shape) or ``"anisotropic"`` (every cell length and angle
        fluctuates under the hydrostatic target; Del Tatto et al. 2022, rotations removed).
    seed : int, optional
        Seed of the initial velocities (per structure) and of the thermostat noise (per batch).
    structure_ids : sequence of int, optional
        The id of each structure's initial-velocity stream (``default_rng([seed, id])``); default
        ``0 .. n-1``. Pass the same ids to give a structure the same velocities in another call or
        another batch split (``turbomace.MultiGPU.md`` does).
    fix_com : bool, optional
        Remove each system's centre-of-mass momentum from the initial velocities and after every
        Langevin noise step (default ``True``); the temperature then uses ``3n - 3`` degrees of
        freedom instead of ``3n``.
    skin : float, optional
        Verlet skin in Angstrom (default 0.5).
    max_atoms : int, optional
        Atom budget of a batch. Default: from free device memory on CUDA (halved and retried after
        an out-of-memory error), 4096 on the CPU.
    max_systems : int, optional
        Cap on the number of structures in a batch (default unlimited; 1 runs them one at a time).
    log_interval : int, optional
        Log every this many steps (default 10); see :class:`MDResult`.
    trajectory_interval : int, optional
        Keep the positions every this many steps (default 0: none).
    callback : callable, optional
        Called with an :class:`MDFrame` at every log step (one extra host sync per call).
    return_stats : bool, optional
        Also return an :class:`MDStats`.
    noise : str, optional
        Thermostat random numbers: ``"torch"`` (one ``torch.Generator`` per batch: depends on the batching),
        ``"hash"`` (counter-based, from the seed, the atom and the step: the same on one GPU and over many with
        ``domains``) or ``"auto"`` (default: ``"torch"``, and ``"hash"`` with ``domains``).
    domains : None, "auto", tuple or turbomace.dd.Grid, optional
        Run one structure over the ranks of a ``torch.distributed`` job with :mod:`turbomace.dd` (one GPU per
        rank, the model loaded on it): ``"auto"`` picks a grid of domains, ``(px, py, pz)`` sets it. Every rank
        calls ``md`` with the same arguments. ``structures`` is one fully periodic ``ase.Atoms`` (the same on
        every rank) or a :class:`turbomace.dd.DistributedAtoms` (each rank's part, for systems too large to
        replicate). Integrators, logs and results are those of the single-GPU path, and with ``noise="hash"``
        (the default here) the trajectory is the single-GPU one to rounding. See ``docs/workflow/md.md``.
    gather : bool or "auto", optional
        With ``domains``: gather the final structure (and trajectory frames) on every rank (``True``), keep
        per-rank results only (``False``: ``result.atoms`` is ``None``, ``result.domain`` holds this rank's
        atoms), or gather up to 20 million atoms (``"auto"``).
    halo_buffer_mb : float, optional
        With ``domains``: size of each per-layer exchange buffer (see :class:`turbomace.dd.DomainSystem`).
    checkpoint_dir, checkpoint_interval : optional
        With ``domains``: checkpoint every ``checkpoint_interval`` steps and at the end
        (:func:`turbomace.dd.checkpoint`, one file per rank). If ``checkpoint_dir`` already holds a checkpoint the
        run resumes from it (any number of ranks) and runs to ``steps`` in total, so the same call can be
        repeated in a chain of jobs.
    trajectory_dir : str, optional
        With ``domains``: write trajectory frames (every ``trajectory_interval`` steps) to one file per rank
        (:mod:`turbomace.dd.traj`) instead of gathering them.
    balance : float, optional
        With ``domains``: balance the domains by work (:meth:`turbomace.dd.DomainSystem.rebalance`) at the start
        and whenever the measured imbalance passes this threshold at a neighbour-list rebuild (e.g. 1.1).

    Returns
    -------
    list of MDResult or MDResult
        One per input structure, in input order, or one for a single ``ase.Atoms`` (and the stats if
        ``return_stats``). The final structure of each is ``result.atoms``.

    Raises
    ------
    ValueError
        For an unknown ensemble, a non-positive or non-finite ``timestep``, ``friction`` or ``tau``,
        negative ``steps``, a negative temperature, a ``temperature`` sequence of the wrong length,
        a negative or non-finite ``skin``, a ``log_interval`` below 1, invalid batch limits, or a
        structure with non-finite positions, velocities or cell. Batch limits must be positive
        integers or ``None``.
    """
    from ase import units

    from ..model import as_model

    if noise not in ("auto", "torch", "hash"):
        raise ValueError("noise must be 'auto', 'torch' or 'hash'")
    if barostat not in ("isotropic", "anisotropic"):
        raise ValueError("barostat must be 'isotropic' or 'anisotropic'")
    if domains is not None:
        from .domains import md_domains

        return md_domains(structures, model, ensemble=ensemble, temperature=temperature, timestep=timestep,
                          steps=steps, friction=friction, tau=tau, seed=seed, fix_com=fix_com, skin=skin,
                          log_interval=log_interval, trajectory_interval=trajectory_interval, callback=callback,
                          return_stats=return_stats, structure_ids=structure_ids,
                          noise="hash" if noise == "auto" else noise, domains=domains, gather=gather,
                          halo_buffer_mb=halo_buffer_mb, max_atoms=max_atoms, max_systems=max_systems,
                          pressure=pressure, compressibility=compressibility, tau_p=tau_p,
                          checkpoint_dir=checkpoint_dir, checkpoint_interval=checkpoint_interval,
                          trajectory_dir=trajectory_dir, balance=balance, barostat=barostat)
    if checkpoint_dir is not None or trajectory_dir is not None or balance is not None:
        raise ValueError("checkpoint_dir, trajectory_dir and balance need domains= (one structure over many GPUs)")
    if ensemble not in ENSEMBLES:
        raise ValueError(f"unknown ensemble {ensemble!r}; choose one of {', '.join(ENSEMBLES)}")
    for name, value in (("timestep", timestep), ("friction", friction), ("tau", tau), ("tau_p", tau_p),
                        ("compressibility", compressibility)):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be positive and finite")
    if not math.isfinite(pressure):
        raise ValueError("pressure must be finite")
    if not math.isfinite(steps) or int(steps) != steps or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if not math.isfinite(skin) or skin < 0:
        raise ValueError("skin must be finite and non-negative")
    if not math.isfinite(log_interval) or int(log_interval) != log_interval or log_interval < 1:
        raise ValueError("log_interval must be a positive integer")
    if (not math.isfinite(trajectory_interval) or int(trajectory_interval) != trajectory_interval
            or trajectory_interval < 0):
        raise ValueError("trajectory_interval must be a nonnegative integer")
    _validate_batch_limits(max_atoms=max_atoms, max_systems=max_systems)
    structures, single = _structure_list(structures)
    temps = np.broadcast_to(np.asarray(temperature, dtype=np.float64), (len(structures),)) \
        if np.ndim(temperature) == 0 else np.asarray(temperature, dtype=np.float64)
    if temps.shape != (len(structures),):
        raise ValueError("temperature must be one value or one per structure")
    if not np.all(np.isfinite(temps)) or np.any(temps < 0):
        raise ValueError("temperature must be finite and non-negative")
    ids = list(range(len(structures))) if structure_ids is None else [int(k) for k in structure_ids]
    if len(ids) != len(structures):
        raise ValueError("structure_ids needs one id per structure")
    tm = model if hasattr(model, "compute_torch") else as_model(model)
    items = []
    for i, at in enumerate(structures):
        masses = np.asarray(at.get_masses(), dtype=np.float64)
        kt = float(units.kB * temps[i])
        n = len(at)
        if at.has("momenta"):
            vel = np.array(at.get_velocities(), dtype=np.float64)
            if fix_com and n:
                vel -= (masses[:, None] * vel).sum(0) / masses.sum()
        else:
            vel = integ.maxwell_boltzmann(masses, kt, np.random.default_rng([int(seed), ids[i]]), fix_com)
        if not (np.isfinite(at.positions).all() and np.isfinite(vel).all() and np.isfinite(at.cell.array).all()):
            raise ValueError(f"structure {i}: non-finite positions, velocities or cell")
        if ensemble.startswith("npt") and not np.asarray(at.pbc, dtype=bool).all():
            raise ValueError(f"structure {i}: NpT needs periodic boundaries in all three directions")
        items.append(_Item(i, np.asarray(at.numbers, dtype=np.int64),
                           np.array(at.positions, dtype=np.float64), vel, masses,
                           np.array(at.cell.array, dtype=np.float64),
                           np.asarray(at.pbc, dtype=bool).reshape(3), kt,
                           max(3 * n - 3, 0) if fix_com else 3 * n, ids[i],
                           np.array(at.cell.array, dtype=np.float64)))
    dev = torch.device(tm.device) if tm.is_cuda else torch.device("cpu")
    kind = "cuda" if dev.type == "cuda" else "cpu"
    cfg = dict(ensemble=ensemble, dt=float(timestep) * units.fs, steps=int(steps),
               c1=math.exp(-friction * timestep), c_bussi=math.exp(-timestep / tau), seed=int(seed),
               fix_com=fix_com, skin=float(skin), log_interval=int(log_interval),
               traj_interval=int(trajectory_interval), callback=callback, kB=units.kB, GPa=units.GPa,
               hash_noise=noise == "hash", thermostat=_thermostat(ensemble), npt=ensemble.startswith("npt"),
               p0=float(pressure) * units.GPa, beta=float(compressibility) / units.GPa, tau_p=float(tau_p) * units.fs,
               aniso=barostat == "anisotropic")
    stats = MDStats()
    results: list = [None] * len(items)
    t0 = time.perf_counter()
    for elements, part in _element_groups(tm, dev, items):
        tm.engine.set_present_elements(elements)  # spline tables for the group's elements, built once
        _run(part, tm, dev, kind, cfg, max_atoms, max_systems, structures, results, stats)
    stats.wall = time.perf_counter() - t0
    out = results[0] if single else results
    return (out, stats) if return_stats else out


def _admit(queue, budget, max_systems):
    """Pop the next batch: queued items in order with the same completed step count, up to the atom
    budget and ``max_systems`` (always at least one)."""
    taken, atoms = [], 0
    while queue:
        it = queue[0]
        if taken and (it.steps_done != taken[0].steps_done or atoms + it.n > budget
                      or (max_systems is not None and len(taken) >= max_systems)):
            break
        taken.append(queue.popleft())
        atoms += it.n
    return taken


def _run(items, tm, dev, kind, cfg, max_atoms, max_systems, structures, results, stats):
    queue = deque(items)
    budget = int(max_atoms) if max_atoms else _auto_max_atoms(dev, kind, tm)
    stats.max_atoms = budget
    charges = _dispersion_charges(tm, structures)
    r_list = tm.r_max + cfg["skin"]
    ens = cfg["ensemble"]
    dt, half, steps = cfg["dt"], 0.5 * cfg["dt"], cfg["steps"]
    log_every, traj_every = cfg["log_interval"], cfg["traj_interval"]
    f64 = torch.float64

    def evaluate(b, rebuild, virial):
        if rebuild or b.nl is None:
            b.nl = None  # the old list is not needed while the new one is built (about 20 bytes per edge)
            _release_for_rebuild(tm, b.n_atoms)
            snd, rcv, esys, shifts_idx = batched_neighbor_list(b.pos, b.cell, b.pbc, r_list, b.system, b.S,
                                                               compact=True)
            version = next_graph_version()
            if _image_shift_engine(tm, shifts_idx):
                # the engine keeps the graph and image indices (#32); the list's arrays are freed here
                tm.prepare_graph(b.species, b.system32, snd, rcv, _engine_images(shifts_idx), b.S, version)
                b.nl = {"owned": True, "version": version, "ref": skin_reference(b.pos, b.cell, b.pbc, b.system)}
            else:
                b.nl = {"owned": False, "version": version, "sender": snd.to(dev), "receiver": rcv.to(dev),
                        "shifts": image_shifts(shifts_idx.to(dev), b.cell, esys.to(dev)),
                        "ref": skin_reference(b.pos, b.cell, b.pbc, b.system)}
                if cfg["npt"]:  # the cell changes every step: keep the integer images
                    b.nl["shifts_idx"], b.nl["esys"] = shifts_idx.to(dev), esys.to(dev)
            del snd, rcv, esys, shifts_idx
            stats.rebuilds += 1
        nl = b.nl
        kw = _dispersion_inputs(tm, charges, b.cell, b.pbc, b.items)
        if nl["owned"]:
            kw["cells"] = b.cell.contiguous()
            edges = (None, None, None)
        else:
            if cfg["npt"] and not rebuild:
                nl["shifts"] = image_shifts(nl["shifts_idx"], b.cell, nl["esys"])
            edges = (nl["sender"], nl["receiver"], nl["shifts"])
        res = tm.compute_torch(b.pos, b.species, b.system32, *edges, b.S, nl["version"], forces=True, virial=virial,
                               **kw)
        b.energy, b.forces = res["energy"], res["forces"]
        b.W = res.get("dE_dstrain") if virial else None
        bad_atom = (~torch.isfinite(b.forces)).any(1).to(f64)
        b.bad = ~torch.isfinite(b.energy) | (integ.system_sum(bad_atom, b.system, b.S) > 0)

    def record(b):
        """Queue a log row (and run the callback) for the current step."""
        k = integ.kinetic_energy(b.vel, b.mass, b.system, b.S)
        temp = torch.where(b.dof > 0, 2 * k / (b.dof.clamp_min(1) * cfg["kB"]), torch.zeros_like(k))
        if b.W is not None:
            tr = b.W.diagonal(dim1=1, dim2=2).sum(1)
            pressure = (2 * k - tr) / (3 * b.volume) / cfg["GPa"]
        else:
            pressure = torch.full_like(k, float("nan"))
        row = torch.stack([b.energy, k, temp, pressure, b.volume], 1)
        if cfg["callback"] is not None:
            host = row.cpu().numpy()
            stats.host_syncs += 1
            b.logs.append((b.step, torch.from_numpy(host)))
            cfg["callback"](MDFrame(b.step, [it.index for it in b.items], host[:, 0].copy(),
                                    host[:, 1].copy(), host[:, 2].copy(), host[:, 3].copy(), host[:, 4].copy()))
        else:
            b.logs.append((b.step, row.to("cpu", non_blocking=True)))

    def flush(b):
        """Move the queued log rows and frames to the items (after a sync)."""
        for step, row in b.logs:
            row = row.numpy()
            for j, it in enumerate(b.items):
                it.log.append((step, *row[j]))
        for step, pos in b.frames:
            pos = pos.numpy()
            for j, it in enumerate(b.items):
                it.frames.append(pos[b.offsets[j]:b.offsets[j + 1]].copy())
                it.frame_steps.append(step)
        b.logs, b.frames = [], []

    def to_items(b, pos, vel, cell=None):
        """Host items of the batch at ``pos``/``vel``/``cell`` (its state after ``b.step`` steps)."""
        flush(b)
        pos, vel = pos.cpu().numpy(), vel.cpu().numpy()
        cells = (b.cell if cell is None else cell).cpu().numpy()
        out = []
        for j, it in enumerate(b.items):
            sl = slice(b.offsets[j], b.offsets[j + 1])
            it.positions, it.velocities, it.steps_done = pos[sl].copy(), vel[sl].copy(), b.step
            it.cell = cells[j].copy()
            out.append(it)
        return out

    def finish(it, failed, energy=None, forces=None, stress=None):
        from ase.calculators.singlepoint import SinglePointCalculator

        at = structures[it.index].copy()
        if not failed:
            at.set_cell(it.cell)  # NpT: the final cell (positions are set as they are, not scaled)
            at.positions = it.positions
            at.set_velocities(it.velocities)
            props = {"energy": energy, "forces": forces}
            if stress is not None:
                props["stress"] = stress
            at.calc = SinglePointCalculator(at, **props)
        log = np.array([tuple(r) for r in it.log], dtype=LOG_DTYPE)
        traj = np.stack(it.frames) if it.frames else None
        results[it.index] = MDResult(at, float("nan") if failed else float(energy), bool(failed),
                                     int(it.steps_done), log, traj,
                                     np.asarray(it.frame_steps, dtype=np.int64) if it.frames else None)

    def harvest(b):
        bad = b.bad.cpu().numpy()  # also completes the queued host copies
        stats.host_syncs += 1
        items_now = to_items(b, b.pos, b.vel)
        e, f = b.energy.cpu().numpy(), b.forces.cpu().numpy()
        W = b.W.cpu().numpy() if b.W is not None else None
        vol = b.volume.cpu().numpy()
        for j, it in enumerate(items_now):
            stress = None
            if W is not None and np.isfinite(vol[j]):
                s = W[j] / vol[j]
                stress = np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
            finish(it, bool(bad[j]), float(e[j]), f[b.offsets[j]:b.offsets[j + 1]], stress)

    def requeue(b, budget_now):
        """Return the batch's structures to the front of the queue at their last completed step."""
        nonlocal budget
        for it in reversed(to_items(b, b.x0, b.v0, b.c0)):
            queue.appendleft(it)
        budget = budget_now

    while queue:
        b = _Batch(_admit(queue, budget, max_systems), dev, tm.species_of,
                   cfg["c1"] if cfg["thermostat"] == "langevin" else None, cfg["fix_com"])
        stats.batches += 1
        stats.batch_atoms.append(b.n_atoms)
        gen = torch.Generator(device=dev)
        gen.manual_seed(cfg["seed"] * 1_000_003 + stats.batches)
        b.x0.copy_(b.pos)
        b.v0.copy_(b.vel)
        b.c0 = b.cell.clone()
        try:
            evaluate(b, True, b.any_periodic)
        except RuntimeError as exc:
            if kind != "cuda" or not _is_oom(exc):
                raise
            stats.oom_retries += 1
            if b.S == 1:
                finish(to_items(b, b.x0, b.v0, b.c0)[0], True)
                continue
            requeue(b, max(1, b.n_atoms // 2))
            torch.cuda.empty_cache()
            continue
        if b.step == 0 and not any(it.log for it in b.items):  # a fresh start (not a requeued batch)
            record(b)
        outcome = "done"
        while b.step < steps:
            b.x0.copy_(b.pos)
            b.v0.copy_(b.vel)
            b.c0.copy_(b.cell)
            integ.half_kick(b.vel, b.forces, b.inv_mass, half)
            if cfg["thermostat"] == "langevin":
                b.pos.add_(b.vel, alpha=half)
                if cfg["hash_noise"]:
                    integ.langevin_o_hash(b.vel, cfg["c1"], b.lang_sigma, b.keys, b.step + 1, cfg["seed"])
                else:
                    integ.langevin_o(b.vel, cfg["c1"], b.lang_sigma, gen)
                if b.fix_com:
                    integ.remove_com_velocity(b.vel, b.mass, b.system, b.S, b.total_mass)
                b.pos.add_(b.vel, alpha=half)
            else:
                b.pos.add_(b.vel, alpha=dt)
            if cfg["skin"] > 0:
                flag = ~(skin_bound(b.pos, b.cell, b.nl["ref"], r_list) < cfg["skin"])
            else:
                flag = torch.ones((), dtype=torch.bool, device=dev)
            status = torch.stack([flag.to(f64), b.bad.sum().to(f64)]).cpu()  # the one sync per step
            stats.host_syncs += 1
            if status[1] > 0:  # the last evaluation was not finite: drop those structures, go on
                outcome = "bad"
                break
            nxt = b.step + 1
            log_now = nxt % log_every == 0 or nxt == steps
            try:
                evaluate(b, bool(status[0]), b.any_periodic and (log_now or cfg["npt"]))
            except RuntimeError as exc:
                if kind != "cuda" or not _is_oom(exc):
                    raise
                outcome = "oom"
                break
            integ.half_kick(b.vel, b.forces, b.inv_mass, half)
            if cfg["thermostat"] == "bussi" and cfg["hash_noise"]:
                k = integ.kinetic_energy(b.vel, b.mass, b.system, b.S)
                chi_atom, r1 = integ.bussi_hash_terms(b.keys, b.flat, b.n_per_atom, b.dof_per_atom, nxt,
                                                      cfg["seed"], b.sys_keys)
                alpha = integ.bussi_alpha(k, b.dof, b.kt, cfg["c_bussi"], integ.system_sum(chi_atom, b.system, b.S),
                                          r1)
                b.vel.mul_(alpha[b.system][:, None])
            elif cfg["thermostat"] == "bussi":
                integ.bussi_rescale(b.vel, b.mass, b.system, b.S, b.dof, b.kt, cfg["c_bussi"], b.chi_mask, gen)
            if cfg["npt"] and cfg["aniso"]:  # full-cell stochastic cell rescaling (Del Tatto et al. 2022)
                kt_ = integ.kinetic_tensor(b.vel, b.mass, b.system, b.S)
                if cfg["hash_noise"]:
                    r = integ.barostat_normals_aniso(b.sys_keys, nxt, cfg["seed"])
                else:
                    r = torch.randn((b.S, 3, 3), dtype=f64, device=dev, generator=gen)
                mu = integ.crescale_mu_aniso(kt_, b.W, b.volume, b.kt, cfg["p0"], cfg["beta"], cfg["tau_p"], dt, r)
                b.pos.copy_(torch.einsum("ni,nij->nj", b.pos, mu[b.system]))
                b.vel.copy_(torch.einsum("ni,nij->nj", b.vel, torch.linalg.inv(mu)[b.system]))
                b.cell.copy_(b.cell @ mu)
                q = integ.unrotate(b.cell, b.cell_ref)  # keep the box's orientation (a rigid rotation of everything)
                b.cell.copy_(b.cell @ q)
                for x in (b.pos, b.vel, b.forces):
                    x.copy_(torch.einsum("ni,nij->nj", x, q[b.system]))
                b.volume = torch.linalg.det(b.cell).abs()
            elif cfg["npt"]:  # stochastic cell rescaling (Bernetti and Bussi 2020), after the velocity Verlet step
                k = integ.kinetic_energy(b.vel, b.mass, b.system, b.S)
                tr_w = b.W.diagonal(dim1=1, dim2=2).sum(1)
                if cfg["hash_noise"]:
                    xi = integ.hashed_normals(b.sys_keys, nxt, integ.barostat_stream(cfg["seed"]))[:, 0]
                else:
                    xi = torch.randn((b.S,), dtype=f64, device=dev, generator=gen)
                deps = integ.crescale_deps(k, tr_w, b.volume, b.kt, cfg["p0"], cfg["beta"], cfg["tau_p"], dt, xi)
                mu = torch.exp(deps / 3)
                b.pos.mul_(mu[b.system][:, None])
                b.vel.div_(mu[b.system][:, None])
                b.cell.mul_(mu[:, None, None])
                b.volume = b.volume * mu ** 3
            b.step = nxt
            stats.steps += 1
            stats.atom_steps += b.n_atoms
            if log_now:
                record(b)
            if traj_every and nxt % traj_every == 0:
                b.frames.append((nxt, b.pos.to("cpu", non_blocking=True) if b.pos.is_cuda else b.pos.clone()))
        if outcome == "done":
            harvest(b)
        elif outcome == "bad":
            bad = b.bad.cpu().numpy()
            stats.host_syncs += 1
            items_now = to_items(b, b.x0, b.v0, b.c0)
            keep = []
            for j, it in enumerate(items_now):
                if bad[j]:
                    finish(it, True)
                else:
                    keep.append(it)
            for it in reversed(keep):
                queue.appendleft(it)
        else:  # out of memory in the middle of the run: smaller batches from the last completed step
            stats.oom_retries += 1
            if b.S == 1:
                finish(to_items(b, b.x0, b.v0, b.c0)[0], True)
            else:
                requeue(b, max(1, b.n_atoms // 2))
            torch.cuda.empty_cache()
